# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from dataclasses import replace
from typing import Literal

import pytest
from pydantic import BaseModel, Field, RootModel

from haystack.components.agents import Agent
from haystack.components.agents.state import State
from haystack.components.agents.state.state_utils import replace_values
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.hooks import hook
from haystack.hooks.budget import StepBudgetReminderHook
from haystack.hooks.compaction import CompactionHook, SlidingWindowCompactor
from haystack.hooks.structured_output import StructuredOutputHook
from haystack.hooks.structured_output._retries import _CORRECTION_META_KEY
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY, _is_system_reminder
from haystack.token_counters import ApproximateTokenCounter
from haystack.tools import tool


class CityInfo(BaseModel):
    city: str
    population: int


class CityNames(RootModel[list[str]]):
    pass


CITY_JSON_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
}

VALID_REPLY = '{"city": "Paris", "population": 2100000}'


@hook
def _ask_for_sources_once(state: State) -> None:
    if len(state.data["messages"]) <= 2:
        state.set("messages", [ChatMessage.from_user("Add your sources.")])
        state.set("continue_run", True)


def _agent(responses: list[str | ChatMessage], hook: StructuredOutputHook, max_agent_steps: int = 100) -> Agent:
    agent = Agent(
        chat_generator=MockChatGenerator(responses=responses),
        state_schema={hook.state_key: {"type": dict}},
        hooks={"on_exit": [hook]},
        max_agent_steps=max_agent_steps,
    )
    agent.warm_up()
    return agent


class TestStructuredOutputHook:
    @pytest.mark.parametrize("schema", [CityNames, {"type": "array", "items": {"type": "string"}}])
    @pytest.mark.parametrize(
        ("responses", "expected", "steps"),
        [
            (['["Paris"]'], ["Paris"], 1),
            (["invalid", '["Paris"]'], ["Paris"], 2),
            (["invalid"], None, 2),
            ([ChatMessage.from_assistant('["Paris"', meta={"finish_reason": "length"})], None, 1),
        ],
        ids=["success", "successful-retry", "exhausted-retries", "truncated-reply"],
    )
    def test_replaces_list_state_with_the_final_result(self, schema, responses, expected, steps):
        agent = Agent(
            chat_generator=MockChatGenerator(responses=responses),
            state_schema={"structured_output": {"type": list[str]}},
            hooks={"on_exit": [StructuredOutputHook(schema=schema, max_retries=1)]},
        )
        agent.warm_up()

        result = agent.run(messages=[ChatMessage.from_user("List cities")], structured_output=["previous"])

        assert result["structured_output"] == expected
        assert result["step_count"] == steps

    @pytest.mark.parametrize(
        "reply",
        [
            VALID_REPLY,
            f"```json\n{VALID_REPLY}\n```",
            f"```json\r\n{VALID_REPLY}\r\n```",
            f"```\n{VALID_REPLY}\n```",
            f"```\r\n{VALID_REPLY}\r\n```",
            f"\n  ```JSON\n{VALID_REPLY}\n```  \n",
        ],
        ids=["plain", "json-fence", "json-fence-crlf", "bare-fence", "bare-fence-crlf", "padded-fence"],
    )
    @pytest.mark.parametrize("schema", [CityInfo, CITY_JSON_SCHEMA], ids=["pydantic", "json-schema"])
    def test_stores_the_parsed_reply(self, schema, reply):
        agent = _agent(responses=[reply], hook=StructuredOutputHook(schema=schema, state_key="city_info"))
        result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])
        assert result["city_info"] == {"city": "Paris", "population": 2100000}
        assert result["step_count"] == 1

    @pytest.mark.parametrize(
        ("bad_reply", "expected_error"),
        [
            ("Paris has about 2.1 million people.", "The reply is not valid JSON"),
            ('{"city": "Paris"}', "The reply does not match the schema"),
            (f"Here it is:\n```json\n{VALID_REPLY}\n```", "The reply is not valid JSON"),
        ],
        ids=["invalid-json", "schema-mismatch", "text-before-fence"],
    )
    @pytest.mark.parametrize("schema", [CityInfo, CITY_JSON_SCHEMA], ids=["pydantic", "json-schema"])
    def test_retries_with_a_correction_message(self, schema, bad_reply, expected_error):
        agent = _agent(responses=[bad_reply, VALID_REPLY], hook=StructuredOutputHook(schema=schema, max_retries=1))
        result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] == {"city": "Paris", "population": 2100000}
        assert result["step_count"] == 2
        correction = result["messages"][-2]
        assert correction.meta[_CORRECTION_META_KEY] is True
        assert _is_system_reminder(message=correction)
        assert expected_error in correction.text
        assert '"population"' in correction.text

    def test_correction_keeps_non_ascii_schema_readable(self):
        class Review(BaseModel):
            sentiment: Literal["긍정", "부정"] = Field(description="리뷰의 감정")

        agent = _agent(
            responses=["not json", '{"sentiment": "긍정"}'], hook=StructuredOutputHook(schema=Review, max_retries=1)
        )
        result = agent.run(messages=[ChatMessage.from_user("이 리뷰를 분류해 주세요")])

        assert result["structured_output"] == {"sentiment": "긍정"}
        correction = result["messages"][-2]
        assert '"description": "리뷰의 감정"' in correction.text
        assert '"긍정"' in correction.text
        assert "\\u" not in correction.text

    @pytest.mark.parametrize(
        ("hook_kwargs", "max_retries"), [({"max_retries": 0}, 0), ({}, 2)], ids=["no-retries", "default"]
    )
    def test_stores_none_when_retries_are_exhausted(self, hook_kwargs, max_retries, caplog):
        agent = _agent(responses=["not json"], hook=StructuredOutputHook(schema=CityInfo, **hook_kwargs))
        with caplog.at_level(logging.WARNING):
            result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] is None
        assert result["exit_reason"] == "text"
        assert result["step_count"] == max_retries + 1
        assert f"after {max_retries} retries" in caplog.text

    def test_retries_stop_at_max_agent_steps(self):
        agent = _agent(
            responses=["not json"], hook=StructuredOutputHook(schema=CityInfo, max_retries=5), max_agent_steps=2
        )
        result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] is None
        assert result["exit_reason"] == "max_agent_steps"
        assert result["step_count"] == 2

    def test_does_not_parse_a_truncated_reply(self, caplog):
        truncated = ChatMessage.from_assistant('{"city": "Par', meta={"finish_reason": "length"})
        agent = _agent(responses=[truncated], hook=StructuredOutputHook(schema=CityInfo))
        with caplog.at_level(logging.WARNING):
            result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] is None
        assert result["exit_reason"] == "length"
        assert result["step_count"] == 1
        assert "exit reason 'length'" in caplog.text

    def test_corrections_from_earlier_turns_do_not_use_up_retries(self):
        earlier_turn = [
            ChatMessage.from_user("Tell me about Paris"),
            ChatMessage.from_assistant("not json"),
            ChatMessage.from_user("Your previous reply could not be used", meta={_CORRECTION_META_KEY: True}),
            ChatMessage.from_assistant(VALID_REPLY),
        ]
        agent = _agent(responses=["not json", VALID_REPLY], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        result = agent.run(messages=[*earlier_turn, ChatMessage.from_user("Now tell me about Paris again")])

        assert result["structured_output"] == {"city": "Paris", "population": 2100000}

    def test_system_reminders_do_not_reset_the_retry_count(self, caplog):
        agent = Agent(
            chat_generator=MockChatGenerator(responses=["not json"]),
            state_schema={"structured_output": {"type": dict}},
            hooks={
                "before_llm": [StepBudgetReminderHook(remind_within_steps=6)],
                "on_exit": [StructuredOutputHook(schema=CityInfo, max_retries=1)],
            },
            max_agent_steps=6,
        )
        agent.warm_up()
        with caplog.at_level(logging.WARNING):
            result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] is None
        assert result["exit_reason"] == "text"
        assert result["step_count"] == 2
        assert sum(1 for m in result["messages"] if m.meta.get(_CORRECTION_META_KEY)) == 1
        assert "after 1 retries" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("copy_mode", ["original", "replace", "deepcopy", "roundtrip"])
    @pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")
    async def test_compaction_does_not_restore_retries(self, use_async, copy_mode):
        @hook
        def copy_messages(state: State) -> None:
            history = state.data["messages"]
            if copy_mode == "replace":
                history = [replace(history[0]), *history[1:]]
            elif copy_mode == "deepcopy":
                history = state.get("messages")
            elif copy_mode == "roundtrip":
                history = [ChatMessage.from_dict(message.to_dict()) for message in history]
            state.set("messages", history, handler_override=replace_values)

        @tool
        def lookup() -> str:
            """Look up city information."""
            return "Paris " * 1000

        # Each attempt makes a tool call before returning an incomplete reply. Compaction drops the
        # preceding correction along with its tool call once a newer tool result fills the window.
        call = ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="lookup", arguments={})])
        agent = Agent(
            chat_generator=MockChatGenerator(responses=[call, '{"city": "Paris"}'], meta={"usage": {}}),
            tools=[lookup],
            state_schema={"structured_output": {"type": dict}},
            hooks={
                "before_llm": [copy_messages, CompactionHook(compactor=SlidingWindowCompactor(), context_window=1024)],
                "on_exit": [StructuredOutputHook(schema=CityInfo, max_retries=2)],
            },
            max_agent_steps=10,
        )
        messages = [ChatMessage.from_user("Look up Paris and its population", meta={"source": "test"})]
        result = await agent.run_async(messages=messages) if use_async else agent.run(messages=messages)

        assert result["exit_reason"] == "text"
        assert result["step_count"] == 6
        assert result["tool_call_counts"] == {"lookup": 3}
        assert result["structured_output"] is None
        assert sum(1 for m in result["messages"] if m.meta.get(_CORRECTION_META_KEY)) == 1
        assert result["messages"][0].meta == messages[0].meta == {"source": "test"}

    @pytest.mark.parametrize("reuse_message", [False, True], ids=["same-text", "same-object"])
    def test_new_user_message_during_a_run_resets_retries(self, reuse_message):
        @hook
        def repeat_request(state: State) -> None:
            if state.data["step_count"] == 1:
                message = state.data["messages"][0] if reuse_message else ChatMessage.from_user("Tell me about Paris")
                state.set("messages", [message])

        agent = Agent(
            chat_generator=MockChatGenerator(responses=["invalid", "invalid", VALID_REPLY]),
            state_schema={"structured_output": {"type": dict}},
            hooks={"before_llm": [repeat_request], "on_exit": [StructuredOutputHook(schema=CityInfo, max_retries=1)]},
        )
        result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] == {"city": "Paris", "population": 2100000}
        assert result["step_count"] == 3

    @pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")
    @pytest.mark.parametrize("keep_steps", [0, 1])
    def test_silent_compaction_preserves_only_the_current_turn_budget(self, keep_steps):
        metadata = {"source": "test", "_haystack_structured_output_retries": {"used": 1}}
        request = ChatMessage.from_user("Tell me about Paris", meta=metadata.copy())
        agent = _agent(responses=["invalid"], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        history = agent.run(messages=[request])["messages"]
        compactor = SlidingWindowCompactor(min_keep_steps=keep_steps, omission_note=None)
        counter = ApproximateTokenCounter()
        messages = [*history, ChatMessage.from_assistant("details " * 100, meta=metadata.copy())]
        compacted = compactor.compact(messages=messages, target_tokens=1, token_counter=counter)
        assert compacted is not None
        assert not any(m.meta.get(_CORRECTION_META_KEY) for m in compacted)
        assert request.meta == metadata
        assert metadata.items() <= compacted[0].meta.items()
        assert messages[-1].meta == metadata
        assert metadata.items() <= compacted[-1].meta.items()
        assert agent.run(messages=compacted)["step_count"] == 1

        independent = compactor.compact(messages=messages, target_tokens=1, token_counter=counter)
        assert independent is not None
        assert agent.run(messages=[*independent, *compacted])["step_count"] == 1
        if keep_steps:
            assert independent == compacted

        # Restoring older history does not start a new turn or restore the retry budget.
        restored = [ChatMessage.from_user("Earlier question"), ChatMessage.from_assistant("Earlier answer"), *compacted]
        assert agent.run(messages=restored)["step_count"] == 1
        trimmed = compactor.compact(messages=restored, target_tokens=1, token_counter=counter)
        assert trimmed is not None
        assert agent.run(messages=trimmed)["step_count"] == 1

        # Repeating the retained user message starts a new turn, even after the old turn is dropped.
        repeated = [*compacted, ChatMessage.from_dict(compacted[0].to_dict())]
        assert agent.run(messages=repeated)["step_count"] == 2
        trimmed = compactor.compact(messages=repeated, target_tokens=1, token_counter=counter)
        assert trimmed is not None
        assert agent.run(messages=trimmed)["step_count"] == 2
        assert agent.run(messages=[*trimmed, compacted[0]])["step_count"] == 2

    @pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")
    @pytest.mark.parametrize("note", [None, "omitted"])
    def test_compaction_without_a_task_does_not_lose_retries(self, note):
        call = ToolCall(tool_name="lookup", arguments={}, id="c1")
        messages = [
            ChatMessage.from_user("Try again", meta={_CORRECTION_META_KEY: True, _SYSTEM_REMINDER_META_KEY: True}),
            ChatMessage.from_assistant(tool_calls=[call]),
            ChatMessage.from_tool(tool_result="details " * 100, origin=call),
        ]
        compacted = SlidingWindowCompactor(min_keep_steps=0, omission_note=note).compact(
            messages=messages, target_tokens=1, token_counter=ApproximateTokenCounter()
        )
        if note is None:
            assert compacted is None
        else:
            assert compacted is not None and [m.text for m in compacted] == [note]
        agent = _agent(responses=["invalid", VALID_REPLY], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        assert agent.run(messages=messages if compacted is None else compacted)["step_count"] == 1

    @pytest.mark.parametrize("value", [False, "custom", {"source": "client"}])
    def test_user_metadata_does_not_hide_a_new_turn(self, value):
        messages = [
            ChatMessage.from_user("Try again", meta={_CORRECTION_META_KEY: True, _SYSTEM_REMINDER_META_KEY: True}),
            ChatMessage.from_user("New task", meta={"context_compaction": value}),
        ]
        agent = _agent(responses=["invalid", VALID_REPLY], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        assert agent.run(messages=messages)["step_count"] == 2

    @pytest.mark.parametrize(
        "value",
        [
            1,
            True,
            "custom",
            {"used": 1},
            {"kind": "structured_output", "used": True, "turn_id": "custom"},
            {"kind": "structured_output", "used": 1},
        ],
    )
    def test_unrelated_metadata_does_not_spend_retries(self, value):
        request = ChatMessage.from_user("Tell me about Paris", meta={"_haystack_structured_output_retries": value})
        agent = _agent(responses=["invalid", VALID_REPLY], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        result = agent.run(messages=[request])

        assert result["step_count"] == 2
        assert result["structured_output"] == {"city": "Paris", "population": 2100000}

    def test_retries_do_not_require_hook_context(self):
        state = State(
            schema={"structured_output": {"type": dict}, "continue_run": {"type": bool}, "exit_reason": {"type": str}},
            data={
                "messages": [ChatMessage.from_user("Tell me about Paris"), ChatMessage.from_assistant("invalid")],
                "exit_reason": "text",
            },
        )
        StructuredOutputHook(schema=CityInfo).run(state)

        assert state.data["continue_run"] is True
        assert "hook_context" not in state.data

    def test_existing_corrections_tagged_as_system_reminders_use_up_retries(self):
        correction = ChatMessage.from_user(
            "Your previous reply could not be used", meta={_CORRECTION_META_KEY: True, _SYSTEM_REMINDER_META_KEY: True}
        )
        messages = [
            ChatMessage.from_user("Tell me about Paris"),
            ChatMessage.from_assistant("not json"),
            correction,
            ChatMessage.from_assistant("not json"),
            correction,
        ]
        agent = _agent(responses=["not json"], hook=StructuredOutputHook(schema=CityInfo, max_retries=2))
        result = agent.run(messages=messages)

        assert result["step_count"] == 1
        assert result["structured_output"] is None

    def test_skips_parsing_while_another_hook_keeps_the_agent_running(self, caplog):
        hook = StructuredOutputHook(schema=CityInfo, max_retries=0)
        agent = Agent(
            chat_generator=MockChatGenerator(responses=[VALID_REPLY]),
            state_schema={"structured_output": {"type": dict}},
            hooks={"on_exit": [_ask_for_sources_once, hook]},
        )
        agent.warm_up()
        with caplog.at_level(logging.WARNING):
            result = agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] == {"city": "Paris", "population": 2100000}
        assert result["step_count"] == 2
        assert "could not be parsed" not in caplog.text

    def test_missing_state_key_raises(self):
        agent = Agent(
            chat_generator=MockChatGenerator(responses=[VALID_REPLY]),
            hooks={"on_exit": [StructuredOutputHook(schema=CityInfo)]},
        )
        agent.warm_up()
        with pytest.raises(ValueError, match="'structured_output', which is not in the Agent's `state_schema`"):
            agent.run(messages=[ChatMessage.from_user("Tell me about Paris")])

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"schema": {"type": "not-a-type"}}, ValueError, "`schema` is not a valid JSON schema"),
            ({"schema": "CityInfo"}, TypeError, "`schema` must be a Pydantic model or a JSON schema dict, got str."),
            ({"schema": CityInfo, "max_retries": -1}, ValueError, "`max_retries` must be 0 or greater, got -1."),
        ],
        ids=["invalid-json-schema", "wrong-schema-type", "negative-retries"],
    )
    def test_invalid_init_parameters_raise(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            StructuredOutputHook(**kwargs)

    @pytest.mark.parametrize("schema", [CityInfo, CITY_JSON_SCHEMA], ids=["pydantic", "json-schema"])
    def test_to_dict_from_dict_roundtrip(self, schema):
        hook = StructuredOutputHook(schema=schema, state_key="city_info", max_retries=3)
        restored = StructuredOutputHook.from_dict(hook.to_dict())
        assert restored.schema == schema
        assert restored.state_key == "city_info"
        assert restored.max_retries == 3


class TestStructuredOutputHookAsync:
    @pytest.mark.asyncio
    async def test_concurrent_runs_have_independent_retry_budgets(self):
        async def invalid_reply(messages):
            # Let the other run start before this one finishes its retry.
            await asyncio.sleep(0)
            return "invalid"

        agent = Agent(
            chat_generator=MockChatGenerator(response_fn=invalid_reply),
            state_schema={"structured_output": {"type": dict}},
            hooks={"on_exit": [StructuredOutputHook(schema=CityInfo, max_retries=1)]},
        )
        agent.warm_up()
        messages = [ChatMessage.from_user("Tell me about Paris")]
        context = {"request": "shared"}
        results = await asyncio.gather(*(agent.run_async(messages=messages, hook_context=context) for _ in range(2)))

        assert [result["step_count"] for result in results] == [2, 2]
        assert context == {"request": "shared"}
        assert messages == [ChatMessage.from_user("Tell me about Paris")]

    @pytest.mark.asyncio
    async def test_array_retry_preserves_the_validated_result(self):
        agent = Agent(
            chat_generator=MockChatGenerator(responses=["invalid", '["Paris"]']),
            state_schema={"structured_output": {"type": list[str]}},
            hooks={"on_exit": [StructuredOutputHook(schema=CityNames, max_retries=1)]},
        )
        agent.warm_up()

        result = await agent.run_async(messages=[ChatMessage.from_user("List cities")])

        assert result["structured_output"] == ["Paris"]
        assert result["step_count"] == 2

    @pytest.mark.asyncio
    async def test_retries_with_a_correction_message(self):
        agent = _agent(responses=["not json", VALID_REPLY], hook=StructuredOutputHook(schema=CityInfo, max_retries=1))
        result = await agent.run_async(messages=[ChatMessage.from_user("Tell me about Paris")])

        assert result["structured_output"] == {"city": "Paris", "population": 2100000}
        assert result["step_count"] == 2
