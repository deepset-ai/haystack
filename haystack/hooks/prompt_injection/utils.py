# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import Literal

from haystack import logging
from haystack.dataclasses import ChatMessage, ChatRole, TextContent
from haystack.hooks.prompt_injection.types import PromptInjectionRouter

logger = logging.getLogger(__name__)


def route_prompt_injection(
    *,
    router: PromptInjectionRouter,
    messages: list[ChatMessage],
    roles: list[ChatRole],
    last_message_only: bool,
    on_error: Literal["raise", "injection"],
) -> dict[str, list[ChatMessage]]:
    """
    Check the messages with the given roles for prompt injection and route the full list on the verdict.

    A router component's `run()` can return this directly, so every router picks messages and routes them the same
    way and only implements `classify`:

    ```python
    @component.output_types(benign=list[ChatMessage], injection=list[ChatMessage])
    def run(self, messages: list[ChatMessage]) -> dict[str, list[ChatMessage]]:
        return route_prompt_injection(
            router=self,
            messages=messages,
            roles=self.roles,
            last_message_only=self.last_message_only,
            on_error=self.on_error,
        )
    ```

    :param router: The router that scores the picked messages with `classify`.
    :param messages: The conversation to check. It is not modified.
    :param roles: The roles of the messages to check.
    :param last_message_only: If `True`, only the last message with one of the `roles` is checked. If that message is
        a tool result, the tool results right before it are checked too, so every result of parallel tool calls is
        checked. If `False`, all messages with one of the `roles` are checked.
    :param on_error: What to do when `classify` fails. `"raise"` raises the exception. `"injection"` logs the error and
        routes the messages to `injection`, adding the error to the `prompt_injection_error` meta of the checked
        messages.
    :returns: A dictionary with a single key, `"injection"` if any checked message is an injection and `"benign"`
        otherwise, holding the full list of messages. The checked messages carry the meta added by `classify`.
    """
    indices = [index for index, message in enumerate(messages) if message.role in roles]
    if last_message_only and indices:
        last = indices[-1]
        first = (
            _trailing_tool_results_start(messages=messages, end=last) if messages[last].role == ChatRole.TOOL else last
        )
        indices = [index for index in indices if first <= index]
    if not indices:
        return {"benign": list(messages)}

    routed = list(messages)
    try:
        classified = router.classify([messages[index] for index in indices])
    except Exception as error:
        if on_error != "injection":
            raise
        logger.warning("Prompt injection check failed, routing to `injection`: {error}", error=error)
        for index in indices:
            routed[index] = replace(
                messages[index], _meta={**messages[index].meta, "prompt_injection_error": str(error)}
            )
        return {"injection": routed}

    for index, message in zip(indices, classified, strict=True):
        routed[index] = message
    detected = any(message.meta["prompt_injection_detected"] for message in classified)
    return {"injection" if detected else "benign": routed}


def _trailing_tool_results_start(*, messages: list[ChatMessage], end: int) -> int:
    """
    Return the index of the first tool result in the run of tool results ending at `end`.

    An Agent adds one tool message per parallel tool call, so these are the results of one step.
    """
    start = end
    while start > 0 and messages[start - 1].role == ChatRole.TOOL:
        start -= 1
    return start


def get_message_texts(message: ChatMessage) -> list[str]:
    """
    Return the texts of a message that a `PromptInjectionRouter` checks.

    A router's `classify` can use this, so every router checks the same parts of a message.

    :param message: The message to read. It is not modified.
    :returns: The text parts of the message, followed by the text of its tool results. Other content, such as images,
        files, tool call arguments and reasoning, is left out. The list is empty if the message has no text.
    """
    texts = list(message.texts)
    for tool_call_result in message.tool_call_results:
        if isinstance(tool_call_result.result, str):
            texts.append(tool_call_result.result)
        else:
            texts.extend(part.text for part in tool_call_result.result if isinstance(part, TextContent))
    return texts
