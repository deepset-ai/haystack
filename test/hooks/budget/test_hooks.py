# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import re
from typing import Annotated, Any
from unittest.mock import MagicMock

import pytest

from haystack.components.agents import Agent
from haystack.components.agents.state import State
from haystack.components.generators.chat import MockChatGenerator
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage, ChatRole, ReasoningContent, ToolCall
from haystack.hooks.budget import StepBudgetReminderHook, TokenBudgetHook, ToolBudgetHook
from haystack.hooks.budget.hooks import _FINAL_MESSAGE_TEXT
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY
from haystack.tools import tool

pytestmark = pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")


@tool
def fetch(topic: Annotated[str, "the topic to fetch"]) -> str:
    """Fetch a document about a topic."""
    return "DATA"


def _fetch_reply(total_tokens: int) -> dict:
    message = ChatMessage.from_assistant(
        tool_calls=[ToolCall("fetch", {"topic": "x"})], meta={"usage": {"total_tokens": total_tokens}}
    )
    return {"replies": [message]}


def _state(usage: dict) -> State:
    schema = {
        "token_usage": {"type": dict[str, Any]},
        "stop_run": {"type": str},
        "messages": {"type": list[ChatMessage]},
    }
    return State(schema=schema, data={"token_usage": usage})


class TestTokenBudgetHook:
    @pytest.mark.parametrize(
        "usage",
        [
            {"total_tokens": 100},
            {"prompt_tokens": 60, "completion_tokens": 40},
            {"input_tokens": 60, "output_tokens": 40},
        ],
        ids=["total_tokens", "openai-style", "anthropic-style"],
    )
    def test_stops_when_usage_reaches_the_budget(self, usage, caplog):
        state = _state(usage)
        with caplog.at_level(logging.WARNING):
            TokenBudgetHook(max_total_tokens=100).run(state)
        assert state.data["stop_run"] == "token_budget_exceeded"
        assert state.data.get("messages") is None
        assert "token budget of 100 (100 used)" in caplog.text

    @pytest.mark.parametrize("usage", [{"total_tokens": 99}, {}], ids=["under-budget", "no-usage-reported"])
    def test_does_not_stop_below_the_budget(self, usage):
        state = _state(usage)
        TokenBudgetHook(max_total_tokens=100).run(state)
        assert state.data.get("stop_run") is None

    def test_adds_a_final_message(self):
        state = _state({"total_tokens": 100})
        TokenBudgetHook(max_total_tokens=100, add_final_message=True).run(state)
        assert state.data["messages"][-1].text == _FINAL_MESSAGE_TEXT
        assert state.data["messages"][-1].is_from(ChatRole.ASSISTANT)

    def test_non_positive_budget_raises(self):
        with pytest.raises(ValueError, match="max_total_tokens"):
            TokenBudgetHook(max_total_tokens=0)

    def test_to_dict_from_dict_roundtrip(self):
        hook = TokenBudgetHook(max_total_tokens=5000, add_final_message=True)
        restored = TokenBudgetHook.from_dict(hook.to_dict())
        assert restored.max_total_tokens == 5000
        assert restored.add_final_message is True

    def test_stops_an_agent_run_when_the_budget_is_spent(self):
        agent = Agent(
            chat_generator=MockChatGenerator(),
            tools=[fetch],
            hooks={"before_llm": [TokenBudgetHook(max_total_tokens=100)]},
        )
        agent.warm_up()
        agent.chat_generator.run = MagicMock(  # type: ignore[method-assign]
            side_effect=[_fetch_reply(60), _fetch_reply(60), {"replies": [ChatMessage.from_assistant("done")]}]
        )
        result = agent.run(messages=[ChatMessage.from_user("hi")])
        assert agent.chat_generator.run.call_count == 2
        assert result["tool_call_counts"]["fetch"] == 2
        assert result["exit_reason"] == "token_budget_exceeded"

    def test_counts_every_call_after_a_fallback_to_another_usage_convention(self):
        # A FallbackChatGenerator can switch from OpenAIResponsesChatGenerator, which reports `total_tokens`, to
        # AnthropicChatGenerator, which reports only prompt and completion tokens.
        def fetch_reply(usage: dict) -> dict:
            return {
                "replies": [
                    ChatMessage.from_assistant(tool_calls=[ToolCall("fetch", {"topic": "x"})], meta={"usage": usage})
                ]
            }

        agent = Agent(
            chat_generator=MockChatGenerator(),
            tools=[fetch],
            hooks={"before_llm": [TokenBudgetHook(max_total_tokens=100)]},
        )
        agent.warm_up()
        agent.chat_generator.run = MagicMock(  # type: ignore[method-assign]
            side_effect=[
                fetch_reply({"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}),
                fetch_reply({"prompt_tokens": 50, "completion_tokens": 10}),
                fetch_reply({"prompt_tokens": 50, "completion_tokens": 10}),
                {"replies": [ChatMessage.from_assistant("done")]},
            ]
        )
        result = agent.run(messages=[ChatMessage.from_user("hi")])
        assert agent.chat_generator.run.call_count == 2
        assert result["exit_reason"] == "token_budget_exceeded"
        assert result["token_usage"]["total_tokens"] == 100

    def test_stops_a_text_only_loop_kept_alive_by_continue_run(self):
        class KeepIterating:
            def run(self, state: State) -> None:
                state.set("continue_run", True)

            def to_dict(self) -> dict[str, Any]:
                return default_to_dict(self)

            @classmethod
            def from_dict(cls, data: dict[str, Any]) -> "KeepIterating":
                return default_from_dict(cls, data)

        agent = Agent(
            chat_generator=MockChatGenerator(),
            hooks={"before_llm": [TokenBudgetHook(max_total_tokens=100)], "on_exit": [KeepIterating()]},
        )
        agent.warm_up()
        agent.chat_generator.run = MagicMock(  # type: ignore[method-assign]
            return_value={"replies": [ChatMessage.from_assistant("draft", meta={"usage": {"total_tokens": 60}})]}
        )
        result = agent.run(messages=[ChatMessage.from_user("hi")])
        assert agent.chat_generator.run.call_count == 2
        assert result["exit_reason"] == "token_budget_exceeded"


_TWO_LEFT = (
    "<system-reminder>\nYou have 2 of 4 steps remaining before this run is stopped. Start working toward your "
    "final answer.\n</system-reminder>"
)
_LAST_STEP = (
    "<system-reminder>\nThis is your last step of 4. Give your final answer now: you will not see the results of any "
    "further tool calls.\n</system-reminder>"
)


def _step_state(step_count: int, max_agent_steps: int) -> State:
    schema = {"step_count": {"type": int}, "max_agent_steps": {"type": int}, "messages": {"type": list[ChatMessage]}}
    return State(schema=schema, data={"step_count": step_count, "max_agent_steps": max_agent_steps, "messages": []})


class TestStepBudgetReminderHook:
    @pytest.mark.parametrize(
        ("step_count", "expected"),
        [(1, None), (2, _TWO_LEFT), (3, _LAST_STEP)],
        ids=["outside-window", "2-left", "last"],
    )
    def test_reminds_within_the_window(self, step_count, expected):
        state = _step_state(step_count=step_count, max_agent_steps=4)
        StepBudgetReminderHook(remind_within_steps=2).run(state)
        if expected is None:
            assert state.data["messages"] == []
        else:
            [reminder] = state.data["messages"]
            assert reminder.is_from(ChatRole.USER)
            assert reminder.meta == {_SYSTEM_REMINDER_META_KEY: True}
            assert reminder.text == expected

    def test_non_positive_window_raises(self):
        with pytest.raises(ValueError, match="`remind_within_steps` must be a positive number of steps, got 0."):
            StepBudgetReminderHook(remind_within_steps=0)

    def test_to_dict_from_dict_roundtrip(self):
        restored = StepBudgetReminderHook.from_dict(StepBudgetReminderHook(remind_within_steps=5).to_dict())
        assert restored.remind_within_steps == 5

    def test_reminds_an_agent_before_its_last_llm_calls(self):
        agent = Agent(
            chat_generator=MockChatGenerator(),
            tools=[fetch],
            max_agent_steps=4,
            hooks={"before_llm": [StepBudgetReminderHook(remind_within_steps=2)]},
        )
        agent.warm_up()
        # Record the last message of each LLM call's input, since the Agent keeps appending to the conversation.
        last_messages: list[ChatMessage] = []

        def fake_run(messages: list[ChatMessage], **kwargs: Any) -> dict:
            last_messages.append(messages[-1])
            return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall("fetch", {"topic": "x"})])]}

        agent.chat_generator.run = MagicMock(side_effect=fake_run)  # type: ignore[method-assign]
        result = agent.run(messages=[ChatMessage.from_user("hi")])

        assert result["exit_reason"] == "max_agent_steps"
        assert [message.text for message in last_messages] == ["hi", None, _TWO_LEFT, _LAST_STEP]


def _tool_state(tool_names: list[str], counts: dict[str, int]) -> State:
    schema = {"messages": {"type": list[ChatMessage]}, "tool_call_counts": {"type": dict[str, int]}}
    tool_calls = [ToolCall(tool_name=name, arguments={}, id=f"call_{i}") for i, name in enumerate(tool_names)]
    reasoning = ReasoningContent(reasoning_text="plan", extra={"id": "rs_1"})
    messages = [
        ChatMessage.from_user("hi"),
        ChatMessage.from_assistant(text="thinking", tool_calls=tool_calls, reasoning=reasoning),
    ]
    return State(schema=schema, data={"messages": messages, "tool_call_counts": counts})


def _approved_and_rejected(state: State) -> tuple[list[str], list[str]]:
    """Return the tool names left to run on the last message and the tool names that got a rejection result."""
    messages = state.data["messages"]
    approved = [tc.tool_name for tc in messages[-1].tool_calls]
    rejected = [m.tool_call_result.origin.tool_name for m in messages if m.tool_call_result is not None]
    return approved, rejected


class TestToolBudgetHook:
    @pytest.mark.parametrize(
        ("budgets", "pending", "counts", "expected_approved", "expected_rejected"),
        [
            ({"search": 2}, ["search"], {"search": 1}, ["search"], []),
            ({"search": 2}, ["search", "fetch"], {"search": 2}, ["fetch"], ["search"]),
            ({"search": 2}, ["search", "search", "search"], {"search": 1}, ["search"], ["search", "search"]),
            ({"*": 1}, ["search", "fetch"], {"search": 1}, ["fetch"], ["search"]),
            ({"search": 5, "*": 0}, ["search", "fetch"], {}, ["search"], ["fetch"]),
        ],
        ids=["under-budget", "used-up", "parallel-calls", "wildcard-per-tool", "exact-key-wins"],
    )
    def test_rejects_calls_over_budget(self, budgets, pending, counts, expected_approved, expected_rejected):
        state = _tool_state(tool_names=pending, counts=counts)
        ToolBudgetHook(budgets=budgets).run(state)
        if not expected_rejected:
            assert len(state.data["messages"]) == 2
        assert _approved_and_rejected(state) == (expected_approved, expected_rejected)

    def test_rejections_precede_the_approved_calls_and_keep_reasoning_once(self):
        state = _tool_state(tool_names=["search", "fetch"], counts={"search": 5})
        ToolBudgetHook(budgets={"search": 5}).run(state)

        _, rejected_call, rejected_result, approved_call = state.data["messages"]
        assert rejected_call.text == "thinking"
        assert [tc.id for tc in rejected_call.tool_calls] == ["call_0"]
        assert rejected_result.tool_call_result.error is True
        assert rejected_result.tool_call_result.result == (
            "Tool budget for 'search' is used up (5/5). Continue with the results you already have."
        )
        assert [tc.id for tc in approved_call.tool_calls] == ["call_1"]
        # Only the first copy keeps the text and reasoning, since the OpenAI Responses API rejects duplicates.
        assert rejected_call.reasoning.reasoning_text == "plan"
        assert approved_call.text is None
        assert approved_call.reasoning is None

    def test_records_rejected_calls_on_the_span(self, spying_tracer):
        state = _tool_state(tool_names=["search", "search"], counts={"search": 1})
        with spying_tracer.trace(operation_name="haystack.agent.hook"):
            ToolBudgetHook(budgets={"search": 1}).run(state)

        tags = spying_tracer.spans[0].tags
        assert tags["haystack.agent.hook.tool_budget.rejected_count"] == 2
        assert tags["haystack.agent.hook.tool_budget.rejected_calls"] == [
            {"tool_name": "search", "tool_call_id": "call_0", "used": 1, "allowance": 1},
            {"tool_name": "search", "tool_call_id": "call_1", "used": 1, "allowance": 1},
        ]

    def test_negative_budget_raises(self):
        with pytest.raises(ValueError, match=re.escape("Tool budgets must be 0 or more calls, got -1 for 'search'.")):
            ToolBudgetHook(budgets={"search": -1})

    def test_to_dict_from_dict_roundtrip(self):
        budgets = {"search": 5, "*": 20}
        restored = ToolBudgetHook.from_dict(ToolBudgetHook(budgets=budgets).to_dict())
        assert restored.budgets == budgets

    def test_caps_tool_calls_in_an_agent_run(self):
        agent = Agent(
            chat_generator=MockChatGenerator(),
            tools=[fetch],
            hooks={"before_tool": [ToolBudgetHook(budgets={"fetch": 2})]},
        )
        agent.warm_up()
        agent.chat_generator.run = MagicMock(  # type: ignore[method-assign]
            side_effect=[
                _fetch_reply(10),
                {
                    "replies": [
                        ChatMessage.from_assistant(
                            tool_calls=[
                                ToolCall("fetch", {"topic": "y"}, id="a"),
                                ToolCall("fetch", {"topic": "z"}, id="b"),
                            ]
                        )
                    ]
                },
                {"replies": [ChatMessage.from_assistant("done")]},
            ]
        )
        result = agent.run(messages=[ChatMessage.from_user("hi")])

        assert result["tool_call_counts"]["fetch"] == 2
        assert result["exit_reason"] == "text"
        tool_results = [m.tool_call_result for m in result["messages"] if m.tool_call_result is not None]
        assert [(r.result, r.error) for r in tool_results] == [
            ("DATA", False),
            ("Tool budget for 'fetch' is used up (2/2). Continue with the results you already have.", True),
            ("DATA", False),
        ]
