# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack.core.serialization import default_to_dict
from haystack.dataclasses import ChatMessage, ChatRole
from haystack.hooks.compaction.types import Compactor
from haystack.hooks.compaction.utils import (
    _COMPACTION_META_KEY,
    _current_agent_step_groups,
    _historical_turn_groups,
    _is_compaction_message,
    _latest_user_index,
    _leading_system_end,
    _messages_at,
    _messages_except,
)
from haystack.hooks.structured_output._retries import _preserve_retries
from haystack.token_counters import TokenCounter
from haystack.utils.experimental import _experimental

# Recorded as the strategy on every message this compactor produces, so a later run can recognize its own notes.
_STRATEGY = "sliding_window"

# Placeholder a custom omission note may include to have the number of removed messages substituted in.
_NUM_REMOVED_PLACEHOLDER = "{num_removed}"

_DEFAULT_OMISSION_NOTE = (
    f"[{_NUM_REMOVED_PLACEHOLDER} earlier messages were removed from this conversation to free up context and cannot "
    f"be recovered.]"
)


def _is_compaction_note(message: ChatMessage) -> bool:
    """Whether a message is an omission note this strategy left in place of removed history."""
    return _is_compaction_message(message=message, strategy=_STRATEGY, role=ChatRole.USER)


def _flatten(groups: list[list[int]]) -> list[int]:
    """Join index groups into a single ordered list of indices."""
    return [index for group in groups for index in group]


def _attach_messages_between_steps(
    messages: list[ChatMessage], groups: list[list[int]], start: int
) -> tuple[list[list[int]], list[int]]:
    """
    Group each message in the current task that is not part of a step with the next assistant message and its results.

    This covers system reminders and records other compaction strategies leave, such as a `SummarizationCompactor`
    summary. A `before_llm` hook adds a reminder right before an LLM call, and the next assistant message is that call's
    reply, so the two are kept or removed together. Messages with no assistant message after them were added for the
    LLM call about to happen, and are returned separately so they are always kept. An omission note this strategy left
    is in neither, so it is removed and folded into the next note.

    :param messages: The full conversation, ordered oldest to newest.
    :param groups: Index groups for the current task's Agent steps, oldest first.
    :param start: The index the current task's steps are looked for from.
    :returns: The step groups with each message placed before the step that follows it, and the indices of messages
        with no assistant message after them.
    """
    attached: list[list[int]] = []
    previous_end = start
    for group in groups:
        # The messages between the previous step and this one go with this step.
        between = [index for index in range(previous_end, group[0]) if not _is_compaction_note(message=messages[index])]
        attached.append([*between, *group])
        previous_end = group[-1] + 1
    # The messages after the last step have no reply yet.
    pending = [
        index for index in range(previous_end, len(messages)) if not _is_compaction_note(message=messages[index])
    ]
    return attached, pending


def _removable_groups(
    messages: list[ChatMessage], system_end: int, task_index: int | None
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Group the two stretches of conversation compaction is allowed to remove.

    :param messages: The full conversation, ordered oldest to newest.
    :param system_end: The end of the leading system-message block.
    :param task_index: The index of the user message anchoring the current task, or None when there is none.
    :returns: Index groups for the historical turns preceding the current task, and index groups for the current
        task's own Agent steps. Both are ordered oldest group first. A group is the unit of removal: it is kept or
        removed entire, which is what keeps a tool call with its results and an assistant reply with the user message
        it answers.
    """
    turn_groups = _historical_turn_groups(messages=messages, system_end=system_end, task_index=task_index)
    # The messages between the instructions and the first turn, such as the summary a `SummarizationCompactor` leaves
    # at the start of history, form the oldest group.
    history_end = task_index if task_index is not None else system_end
    first_turn_start = turn_groups[0][0] if turn_groups else history_end
    leading_group = list(range(system_end, first_turn_start))
    # An earlier compaction's note is left out of its group, so keeping the group folds that note into the note this
    # compaction leaves behind.
    historical_groups = [
        [index for index in group if not _is_compaction_note(message=messages[index])]
        for group in [leading_group, *turn_groups]
    ]
    historical_groups = [group for group in historical_groups if group]
    agent_step_groups = _current_agent_step_groups(messages=messages, system_end=system_end, task_index=task_index)
    return historical_groups, agent_step_groups


def _first_group_to_keep(
    messages: list[ChatMessage], groups: list[list[int]], available_tokens: int, token_counter: TokenCounter
) -> int:
    """
    Return the position in `groups` to start keeping from.

    Groups are added up from newest to oldest and counting stops at the first group that does not fit.

    :param messages: The full conversation containing the messages referenced by `groups`.
    :param groups: Ordered index groups to choose from, the oldest group first is at position 0.
    :param available_tokens: The token budget available for these groups.
    :param token_counter: The `TokenCounter` used to measure each group.
    :returns: The position in `groups` to start keeping from: `len(groups)` when nothing fits, `0` when it all fits.
    """
    # We count backwards so first_kept starts such that nothing would be kept
    first_kept = len(groups)
    while first_kept > 0:
        # Calculate the tokens consumed by the group that would be kept next
        group_tokens = token_counter.count(messages=_messages_at(messages=messages, indices=groups[first_kept - 1]))
        # If this group does not fit, we stop
        if group_tokens > available_tokens:
            break
        available_tokens -= group_tokens
        first_kept -= 1
    return first_kept


def _first_turn_and_step_to_keep(
    messages: list[ChatMessage],
    historical_groups: list[list[int]],
    agent_step_groups: list[list[int]],
    available_tokens: int,
    token_counter: TokenCounter,
    min_keep_steps: int,
) -> tuple[int, int]:
    """
    Return which historical turn and which Agent step of the current task to start keeping from.

    :param messages: The full conversation containing the messages referenced by both group lists.
    :param historical_groups: Index groups for the complete historical turns preceding the current task, oldest first.
    :param agent_step_groups: Index groups for the current task's Agent steps, oldest first.
    :param available_tokens: The token budget left once the protected context is paid for.
    :param token_counter: The `TokenCounter` used to measure the groups.
    :param min_keep_steps: The fewest recent Agent steps to keep, even when they exceed the budget.
    :returns: The position in `historical_groups` and the position in `agent_step_groups` to start keeping from.
        Either is the length of its list when nothing from it is kept.
    """
    current_task_tokens = token_counter.count(
        messages=_messages_at(messages=messages, indices=_flatten(groups=agent_step_groups))
    )
    if current_task_tokens > available_tokens:
        # The current task alone overruns the budget, so every historical turn is dropped and the current task's own
        # oldest steps trimmed until what remains fits.
        first_kept_step = _first_group_to_keep(
            messages=messages, groups=agent_step_groups, available_tokens=available_tokens, token_counter=token_counter
        )
        # The newest steps are kept regardless of the budget.
        return len(historical_groups), min(first_kept_step, max(len(agent_step_groups) - min_keep_steps, 0))

    # The entire current task fits, so every step stays and the rest of the budget goes on the newest turns that fit.
    first_kept_turn = _first_group_to_keep(
        messages=messages,
        groups=historical_groups,
        available_tokens=available_tokens - current_task_tokens,
        token_counter=token_counter,
    )
    return first_kept_turn, 0


def _task_and_step_split(
    messages: list[ChatMessage], target_tokens: int, token_counter: TokenCounter, min_keep_steps: int
) -> tuple[list[ChatMessage], int, list[ChatMessage]]:
    """
    Split a conversation into the messages to keep and the messages to remove.

    Leading system messages, the latest real user message, and messages after the last assistant message are always
    kept. Historical turns are kept in full when they fit. If the current task itself exceeds the available budget,
    its oldest Agent steps are removed one at a time, keeping each assistant message together with its tool results
    and the messages before it, such as system reminders or another strategy's summary.

    :param messages: The full conversation to split, ordered oldest to newest.
    :param target_tokens: The token budget for the messages that are kept.
    :param token_counter: The `TokenCounter` used to decide which historical turns and current-task steps fit.
    :param min_keep_steps: The fewest recent current-task Agent steps to keep, even if they exceed the target token
        budget.
    :returns: A tuple containing:

        1. The messages to keep, ordered oldest to newest.
        2. The position in that list where an omission note belongs, which is where the removed messages used to sit:
           directly after the leading system messages when only historical turns were removed, and directly after the
           user message anchoring the current task when the task's own steps were removed.
        3. Every message selected for removal.
    """
    # The landmarks the split is built around: the Agent instructions, and the user message anchoring the current task.
    system_end = _leading_system_end(messages=messages)
    task_index = _latest_user_index(messages=messages)
    task_indices = [task_index] if task_index is not None else []

    # The two stretches compaction may remove. A group is the unit of removal, so a turn or a step is never split.
    historical_groups, agent_step_groups = _removable_groups(
        messages=messages, system_end=system_end, task_index=task_index
    )
    # Each message between steps goes with the reply after it, and the messages with no reply yet are never removed.
    agent_step_groups, pending_messages = _attach_messages_between_steps(
        messages=messages, groups=agent_step_groups, start=task_index + 1 if task_index is not None else system_end
    )

    # The instructions, the current task, and the messages added after the last step are never removed, so they come off
    # the budget first.
    protected = _messages_at(messages=messages, indices=[*range(system_end), *task_indices, *pending_messages])
    first_kept_turn, first_kept_step = _first_turn_and_step_to_keep(
        messages=messages,
        historical_groups=historical_groups,
        agent_step_groups=agent_step_groups,
        available_tokens=target_tokens - token_counter.count(messages=protected),
        token_counter=token_counter,
        min_keep_steps=min_keep_steps,
    )

    # What survives, laid out in conversation order: the instructions, the turns that fit, the task, its steps, then
    # the messages added after the last step.
    kept_turn_indices = _flatten(groups=historical_groups[first_kept_turn:])
    kept_step_indices = _flatten(groups=agent_step_groups[first_kept_step:])
    kept_indices = [*range(system_end), *kept_turn_indices, *task_indices, *kept_step_indices, *pending_messages]

    # The note stands in for what was dropped, so it goes where those messages used to sit. Either right after the
    # instructions when the historical turns were trimmed, or right after the task anchor when its own steps were.
    note_index = system_end if first_kept_step == 0 else system_end + len(kept_turn_indices) + len(task_indices)
    return (
        _messages_at(messages=messages, indices=kept_indices),
        note_index,
        _messages_except(messages=messages, indices=kept_indices),
    )


@_experimental
class SlidingWindowCompactor(Compactor):
    """
    Keeps the Agent's instructions, current task, and as much complete recent conversation as the target allows.

    Leading system messages, the latest user message, and messages after the last assistant message are protected.
    Historical turns are kept in full when they fit, and the current task's history is kept in complete Agent steps,
    where a step is an assistant message together with all immediately following tool results. Any other message in
    the current task, such as a system reminder or another strategy's summary, is kept or removed together with the
    next assistant message and its tool results. A summary at the start of history is kept or removed like the oldest
    historical turn.

    An `omission_note` is left where the removed messages used to sit: directly after the leading system messages when
    only historical turns were removed, and directly after the latest user message when the current task's own steps
    were removed. Only one note is ever present, since a later compaction folds an earlier note into its replacement.

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.hooks.compaction import CompactionHook, SlidingWindowCompactor

    hook = CompactionHook(
        compactor=SlidingWindowCompactor(), context_window=400_000, compact_at=0.7, compact_to=0.4
    )
    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(model="gpt-5.4-nano"),
        tools=[web_search],
        hooks={"before_llm": [hook]},
    )
    ```
    """

    def __init__(self, *, min_keep_steps: int = 1, omission_note: str | None = _DEFAULT_OMISSION_NOTE) -> None:
        """
        Initialize the compactor.

        :param min_keep_steps: The fewest complete recent Agent steps to keep even when they exceed the target. A step
            is an assistant message, all immediately following tool results, and the messages right before it, such as
            system reminders. `0` allows all completed steps to be removed when none fit.
        :param omission_note: The user message left in place of what was removed, or None to remove the messages
            silently. Include `{num_removed}` to have the number of removed messages substituted in.
        :raises ValueError: If `min_keep_steps` is negative.
        """
        if min_keep_steps < 0:
            raise ValueError(f"`min_keep_steps` must be at least 0, got {min_keep_steps}.")
        self.min_keep_steps = min_keep_steps
        self.omission_note = omission_note

    def compact(
        self, messages: list[ChatMessage], target_tokens: int, token_counter: TokenCounter
    ) -> list[ChatMessage] | None:
        """
        Drop older history while preserving the task anchor and a complete recent conversation window.

        :param messages: The conversation to compact, oldest to newest.
        :param target_tokens: The size the kept conversation should come in under.
        :param token_counter: The `TokenCounter` to measure messages with.
        :returns: The conversation that survived, with an omission note if configured standing where the removed
            messages used to sit; or None when compaction cannot save tokens or a silent window would lose the
            current retry count by removing every message.
        """
        before_tokens = token_counter.count(messages=messages)
        if before_tokens <= target_tokens:
            return None
        kept, note_index, removable = _task_and_step_split(
            messages=messages,
            target_tokens=target_tokens,
            token_counter=token_counter,
            min_keep_steps=self.min_keep_steps,
        )
        if not removable:
            return None
        if self.omission_note:
            # Swapping an earlier note for a new one frees nothing.
            if all(_is_compaction_note(message=message) for message in removable):
                return None

            # We prefer user over system since not all providers support multiple system messages
            note = ChatMessage.from_user(
                # `replace` rather than `format`, so a note carrying braces of its own cannot raise.
                self.omission_note.replace(_NUM_REMOVED_PLACEHOLDER, str(len(removable))),
                meta={
                    _COMPACTION_META_KEY: {
                        "strategy": _STRATEGY,
                        "removed_messages": len(removable),
                        "kept_messages": len(kept),
                    }
                },
            )
            kept.insert(note_index, note)
        compacted = _preserve_retries(messages=messages, kept=kept)
        if compacted is not None and self.omission_note and token_counter.count(messages=compacted) >= before_tokens:
            return None
        return compacted

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the compactor.

        :returns: A dictionary representation of the compactor.
        """
        return default_to_dict(self, min_keep_steps=self.min_keep_steps, omission_note=self.omission_note)
