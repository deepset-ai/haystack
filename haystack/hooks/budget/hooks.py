# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

from haystack import logging, tracing
from haystack.components.agents.state.state import State
from haystack.components.agents.state.state_utils import replace_values
from haystack.components.agents.utils import _INPUT_TOKEN_KEYS, _OUTPUT_TOKEN_KEYS, _first_numeric
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY
from haystack.utils.experimental import _experimental

logger = logging.getLogger(__name__)


_FINAL_MESSAGE_TEXT = "The Agent stopped because the token budget was exceeded."

_STEPS_REMAINING_TEMPLATE = (
    "You have {steps_remaining} of {max_agent_steps} steps remaining before this run is stopped. Start working "
    "toward your final answer."
)
_LAST_STEP_TEMPLATE = (
    "This is your last step of {max_agent_steps}. Give your final answer now: you will not see the results of any "
    "further tool calls."
)

# Key in `ToolBudgetHook.budgets` that gives each tool without its own entry a separate allowance.
_ANY_TOOL = "*"

_TOOL_BUDGET_EXCEEDED_TEMPLATE = (
    "Tool budget for '{tool_name}' is used up ({used}/{allowance}). Continue with the results you already have."
)


@_experimental
class TokenBudgetHook:
    """
    Stop an Agent run when its token usage reaches a configured budget.

    The hook runs at the `before_llm` hook point and checks the cumulative token usage recorded in the Agent state.
    When the budget is reached, the run ends before the next LLM call with the exit reason `"token_budget_exceeded"`.

    Only calls made by the Agent's chat generator contribute to `token_usage`; calls made by tools or other hooks are
    not included.

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.hooks.budget import TokenBudgetHook

    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(),
        tools=[web_search],
        hooks={"before_llm": [TokenBudgetHook(max_total_tokens=100_000)]},
    )

    result = agent.run(messages=[...])
    ```
    """

    allowed_hook_points = ("before_llm",)

    def __init__(self, *, max_total_tokens: int, add_final_message: bool = False) -> None:
        """
        Create a token budget hook.

        :param max_total_tokens: Maximum cumulative token usage before the Agent is stopped.
        :param add_final_message: Whether to append an assistant message explaining why the Agent stopped.
        :raises ValueError: If `max_total_tokens` is less than 1.
        """
        if max_total_tokens < 1:
            raise ValueError(f"`max_total_tokens` must be a positive number of tokens, got {max_total_tokens}.")
        self.max_total_tokens = max_total_tokens
        self.add_final_message = add_final_message

    def run(self, state: State) -> None:
        """
        Stop the Agent if its cumulative token usage has reached the budget.

        :param state: Agent state containing the cumulative token usage.
        """
        usage = state.data.get("token_usage") or {}
        # Not every chat generator reports `total_tokens`, so fall back to summing the input and output keys across
        # the known naming conventions.
        total_tokens = _first_numeric(usage, ("total_tokens",))
        if not total_tokens:
            total_tokens = _first_numeric(usage, _INPUT_TOKEN_KEYS) + _first_numeric(usage, _OUTPUT_TOKEN_KEYS)
        if total_tokens >= self.max_total_tokens:
            logger.warning(
                "Agent reached its token budget of {max_total_tokens} ({total_tokens} used); requesting a stop.",
                max_total_tokens=self.max_total_tokens,
                total_tokens=total_tokens,
            )
            state.set("stop_run", "token_budget_exceeded")
            if self.add_final_message:
                state.set("messages", [ChatMessage.from_assistant(_FINAL_MESSAGE_TEXT)])

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this hook to a dictionary.

        :returns: Serialized representation of the hook.
        """
        return default_to_dict(self, max_total_tokens=self.max_total_tokens, add_final_message=self.add_final_message)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenBudgetHook":
        """
        Create a hook from its serialized representation.

        :param data: Serialized hook data.
        :returns: The deserialized hook.
        """
        return default_from_dict(cls, data=data)


@_experimental
class StepBudgetReminderHook:
    """
    Tells the Agent how many steps it has left once it gets close to `max_agent_steps`.

    This `before_llm` hook adds a reminder before each of the Agent's last `remind_within_steps` LLM calls, telling
    the model how many steps are left and asking it to wrap up. On the last step, it asks for the final answer
    directly.

    The reminder is a user message wrapped in `<system-reminder>` tags and marked with
    `meta={"system_reminder": True}`, so compaction hooks don't mistake it for the user's task. Reminders stay in the
    conversation and appear in the Agent's `messages` output.

    The model can still ignore the reminder. Pair it with an `after_run` hook if a run that ends on `max_agent_steps`
    needs a final answer.

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.hooks.budget import StepBudgetReminderHook

    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(model="gpt-5.4-nano"),
        tools=[web_search],
        max_agent_steps=10,
        hooks={"before_llm": [StepBudgetReminderHook()]},
    )
    ```
    """

    allowed_hook_points = ("before_llm",)

    def __init__(self, *, remind_within_steps: int = 3) -> None:
        """
        Create a step budget reminder hook.

        :param remind_within_steps: Number of remaining steps at which reminders start.
        :raises ValueError: If `remind_within_steps` is less than 1.
        """
        if remind_within_steps < 1:
            raise ValueError(f"`remind_within_steps` must be a positive number of steps, got {remind_within_steps}.")
        self.remind_within_steps = remind_within_steps

    def run(self, state: State) -> None:
        """
        Add a reminder if no more than `remind_within_steps` steps are left.

        :param state: Agent state containing `step_count` and `max_agent_steps`.
        """
        max_agent_steps = state.data["max_agent_steps"]
        # Count the step about to run, so this is 1 on the Agent's last LLM call.
        steps_remaining = max_agent_steps - state.data["step_count"]
        if steps_remaining > self.remind_within_steps:
            return
        if steps_remaining == 1:
            text = _LAST_STEP_TEMPLATE.format(max_agent_steps=max_agent_steps)
        else:
            text = _STEPS_REMAINING_TEMPLATE.format(steps_remaining=steps_remaining, max_agent_steps=max_agent_steps)
        reminder = ChatMessage.from_user(
            text=f"<system-reminder>\n{text}\n</system-reminder>", meta={_SYSTEM_REMINDER_META_KEY: True}
        )
        state.set("messages", [reminder])

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this hook to a dictionary.

        :returns: Serialized representation of the hook.
        """
        return default_to_dict(self, remind_within_steps=self.remind_within_steps)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepBudgetReminderHook":
        """
        Create a hook from its serialized representation.

        :param data: Serialized hook data.
        :returns: The deserialized hook.
        """
        return default_from_dict(cls, data=data)


@_experimental
class ToolBudgetHook:
    """
    Caps how often each tool can be called in one Agent run.

    This `before_tool` hook checks each pending tool call against its allowance. A call over budget doesn't run.
    Instead, it gets an error tool result telling the model the budget is used up, so the model can carry on with the
    results it already has and finish. Calls within budget run as usual.

    A key in `budgets` may be a tool name, a tuple of tool names that share one allowance, or `"*"`, which gives each
    tool without its own entry a separate allowance of that size. Tools not covered by any key are not limited.

    Calls already made in the run are read from `tool_call_counts` in `State`. Calls requested in the same step count
    against the remaining allowance in order, so three parallel `search` calls with one call left run the first and
    reject the other two. Rejected calls don't count toward the budget.

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.hooks.budget import ToolBudgetHook

    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(),
        tools=[search, fetch_page, read_file, write_report],
        hooks={"before_tool": [ToolBudgetHook(budgets={"search": 5, ("fetch_page", "read_file"): 10, "*": 20})]},
    )
    ```
    """

    allowed_hook_points = ("before_tool",)

    def __init__(self, *, budgets: dict[str | tuple[str, ...], int]) -> None:
        """
        Create a tool budget hook.

        :param budgets: Maximum number of calls per run, keyed by tool name, by a tuple of tool names sharing one
            allowance, or by `"*"` for each tool without its own entry. An allowance of 0 rejects every call to the
            tool.
        :raises ValueError: If an allowance is negative or a tool name appears under more than one key.
        """
        seen: set[str] = set()
        for key, allowance in budgets.items():
            if allowance < 0:
                raise ValueError(f"Tool budgets must be 0 or more calls, got {allowance} for {key!r}.")
            for name in key if isinstance(key, tuple) else (key,):
                if name in seen:
                    raise ValueError(f"Tool '{name}' appears under more than one key in `budgets`.")
                seen.add(name)
        self.budgets = budgets

    def run(self, state: State) -> None:
        """
        Reject the pending tool calls that are over budget, rewriting `messages` in `state`.

        :param state: Agent state containing `messages` and `tool_call_counts`.
        """
        messages = state.data.get("messages") or []
        if not messages or not messages[-1].tool_calls:
            return

        tool_call_message = messages[-1]
        counts = state.data.get("tool_call_counts") or {}
        # Calls approved earlier in this step, per budget group.
        approved_this_step: dict[tuple[str, ...], int] = {}
        approved: list[ToolCall] = []
        rejection_messages: list[ChatMessage] = []
        rejected: list[dict[str, Any]] = []
        for tool_call in tool_call_message.tool_calls:
            group, allowance = self._resolve(tool_name=tool_call.tool_name)
            # A tool without a budget always runs.
            if group is None or allowance is None:
                approved.append(tool_call)
                continue

            used = sum(counts.get(name, 0) for name in group) + approved_this_step.get(group, 0)
            if used < allowance:
                approved_this_step[group] = approved_this_step.get(group, 0) + 1
                approved.append(tool_call)
                continue

            # Pair the rejected call with an error tool result, the same shape `ConfirmationHook` uses for rejections.
            feedback = _TOOL_BUDGET_EXCEEDED_TEMPLATE.format(
                tool_name=tool_call.tool_name, used=used, allowance=allowance
            )
            rejection_messages.extend(
                [
                    _with_tool_calls(message=tool_call_message, tool_calls=[tool_call]),
                    ChatMessage.from_tool(tool_result=feedback, origin=tool_call, error=True),
                ]
            )
            rejected.append(
                {"tool_name": tool_call.tool_name, "tool_call_id": tool_call.id, "used": used, "allowance": allowance}
            )

        if not rejected:
            return

        logger.warning(
            "Rejected {rejected_count} tool call(s) over their tool budget: {tool_names}.",
            rejected_count=len(rejected),
            tool_names=[r["tool_name"] for r in rejected],
        )
        span = tracing.tracer.current_span()
        if span is not None:
            span.set_tags(
                tags={
                    "haystack.agent.hook.tool_budget.rejected_count": len(rejected),
                    "haystack.agent.hook.tool_budget.rejected_calls": rejected,
                }
            )

        # Replace the pending tool-call message with the rejections, followed by the approved calls so the Agent
        # runs them. When every call was rejected, the Agent runs no tools and goes back to the LLM.
        new_messages = messages[:-1] + rejection_messages
        if approved:
            new_messages.append(_with_tool_calls(message=tool_call_message, tool_calls=approved))
        state.set("messages", new_messages, handler_override=replace_values)

    def _resolve(self, tool_name: str) -> tuple[tuple[str, ...] | None, int | None]:
        """
        Find the budget group a tool belongs to and the group's allowance.

        :param tool_name: Name of the called tool.
        :returns: The tool names sharing the allowance and the allowance, or `(None, None)` if the tool has no budget.
        """
        if tool_name in self.budgets:
            return (tool_name,), self.budgets[tool_name]
        for key, allowance in self.budgets.items():
            if isinstance(key, tuple) and tool_name in key:
                return key, allowance
        # The wildcard gives the tool an allowance of its own rather than one shared with other tools.
        if _ANY_TOOL in self.budgets:
            return (tool_name,), self.budgets[_ANY_TOOL]
        return None, None

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this hook to a dictionary.

        Tuple keys are stored as JSON-array strings, for example `'["fetch_page", "read_file"]'`.

        :returns: Serialized representation of the hook.
        """
        budgets = {(json.dumps(list(key)) if isinstance(key, tuple) else key): v for key, v in self.budgets.items()}
        return default_to_dict(self, budgets=budgets)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolBudgetHook":
        """
        Create a hook from its serialized representation.

        :param data: Serialized hook data.
        :returns: The deserialized hook.
        """
        init_params = data.get("init_parameters", {})
        if init_params.get("budgets") is not None:
            init_params["budgets"] = {
                (tuple(json.loads(key)) if key.startswith("[") else key): v for key, v in init_params["budgets"].items()
            }
        return default_from_dict(cls, data)


def _with_tool_calls(message: ChatMessage, tool_calls: list[ToolCall]) -> ChatMessage:
    """Copy an assistant message, keeping only the given tool calls."""
    return ChatMessage.from_assistant(
        text=message.text, meta=message.meta, name=message.name, tool_calls=tool_calls, reasoning=message.reasoning
    )
