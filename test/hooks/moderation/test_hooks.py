# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import APIConnectionError
from openai.types import Moderation

from haystack.components.agents import Agent
from haystack.components.agents.state import State
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall, ToolCallResult
from haystack.hooks.invocation import _run_hooks
from haystack.hooks.moderation import OpenAIModerationHook
from haystack.hooks.moderation.hooks import _CATEGORIES
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY
from haystack.utils import Secret
from haystack.utils.experimental import ExperimentalWarning

pytestmark = pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")


def _moderation(scores: dict[str, float] | None = None, flagged: set[str] | None = None) -> Moderation:
    """Build a Moderation API result with the given category scores and API-flagged categories."""
    scores = scores or {}
    flagged = flagged or set()
    return Moderation.model_validate(
        {
            "flagged": bool(flagged),
            "categories": {category: category in flagged for category in _CATEGORIES},
            "category_scores": {category: scores.get(category, 0.0) for category in _CATEGORIES},
            "category_applied_input_types": {category: ["text"] for category in _CATEGORIES},
        }
    )


_VIOLENT = _moderation(scores={"violence": 0.9}, flagged={"violence"})


def _hook(results: list[Moderation] | Exception, **kwargs: Any) -> OpenAIModerationHook:
    """Return a warmed-up hook whose sync client returns `results`, or raises it when it is an exception."""
    hook = OpenAIModerationHook(api_key=Secret.from_token("test-key"), **kwargs)
    client = MagicMock()
    if isinstance(results, Exception):
        client.moderations.create.side_effect = results
    else:
        client.moderations.create.return_value = SimpleNamespace(results=results)
    hook._client = client
    hook._is_warmed_up = True
    return hook


def _async_hook(results: list[Moderation], **kwargs: Any) -> OpenAIModerationHook:
    """Return a warmed-up hook whose async client returns `results`."""
    hook = OpenAIModerationHook(api_key=Secret.from_token("test-key"), **kwargs)
    client = MagicMock()
    client.moderations.create = AsyncMock(return_value=SimpleNamespace(results=results))
    hook._async_client = client
    hook._is_warmed_up_async = True
    return hook


def _create_mock(client: object) -> MagicMock:
    """Return the mocked `moderations.create` of a client set by `_hook` or `_async_hook`."""
    assert isinstance(client, MagicMock)
    return client.moderations.create


def _state(messages: list[ChatMessage]) -> State:
    state = State(schema={"stop_run": {"type": str}})
    state.set("messages", messages)
    return state


class TestOpenAIModerationHookConfiguration:
    def test_defaults(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        hook = OpenAIModerationHook()
        assert hook.model == "omni-moderation-latest"
        assert hook.categories is None
        assert hook.category_thresholds == {}
        assert hook.action == "block"
        assert hook.on_error == "block"

    @pytest.mark.filterwarnings("always::haystack.utils.experimental.ExperimentalWarning")
    def test_warns_that_the_feature_is_experimental(self):
        with pytest.warns(ExperimentalWarning, match="OpenAIModerationHook.*experimental"):
            OpenAIModerationHook(api_key=Secret.from_token("test-key"))

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"categories": ["violense"]}, "`categories` contains unknown categories: violense"),
            ({"category_thresholds": {"hat": 0.5}}, "`category_thresholds` contains unknown categories: hat"),
            (
                {"categories": ["hate"], "category_thresholds": {"violence": 0.5}},
                "`category_thresholds` contains categories missing from `categories`: violence",
            ),
            ({"category_thresholds": {"violence": 1.5}}, "between 0 and 1"),
            ({"action": "redact"}, "Unknown `action` value 'redact'"),
            ({"on_error": "ignore"}, "Unknown `on_error` value 'ignore'"),
        ],
    )
    def test_invalid_init_parameters_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            OpenAIModerationHook(api_key=Secret.from_token("test-key"), **kwargs)

    def test_to_dict_from_dict_roundtrip(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        hook = OpenAIModerationHook(
            model="omni-moderation-2024-09-26",
            categories=["hate", "violence/graphic"],
            category_thresholds={"violence/graphic": 0.3},
            action="stop",
            on_error="pass",
            block_message="removed",
            timeout=10.0,
            http_client_kwargs={"proxy": "http://localhost:8080"},
        )
        data = hook.to_dict()
        assert data["type"] == "haystack.hooks.moderation.hooks.OpenAIModerationHook"
        assert OpenAIModerationHook.from_dict(data).to_dict() == hook.to_dict()


class TestOpenAIModerationHook:
    def test_unflagged_messages_are_marked_checked_and_sent_once(self):
        hook = _hook([_moderation()])
        system = ChatMessage.from_system("Be helpful.")
        state = _state([system, ChatMessage.from_user("How do I bake bread?")])

        hook.run(state)
        hook.run(state)

        messages = state.data["messages"]
        assert messages[0] is system
        assert messages[1].text == "How do I bake bread?"
        assert messages[1].meta["moderation_checked"] is True
        _create_mock(hook._client).assert_called_once_with(
            model="omni-moderation-latest", input=["How do I bake bread?"]
        )
        assert state.data.get("stop_run") is None

    def test_block_replaces_input_with_note_for_model(self):
        hook = _hook([_VIOLENT])
        state = _state([ChatMessage.from_user("something violent")])

        hook.run(state)

        [blocked] = state.data["messages"]
        assert blocked.text.startswith(hook.block_message)
        assert "Flagged categories: violence." in blocked.text
        assert state.data.get("stop_run") is None

    def test_block_final_reply_without_note(self):
        hook = _hook([_moderation(), _moderation(scores={"hate": 0.8}, flagged={"hate"})])
        state = _state([ChatMessage.from_user("hi"), ChatMessage.from_assistant("something hateful")])

        hook.run(state)

        user, reply = state.data["messages"]
        assert user.text == "hi"
        assert reply.text == hook.block_message

    def test_stop_replaces_message_and_sets_stop_run(self):
        hook = _hook([_VIOLENT], action="stop")
        state = _state([ChatMessage.from_user("something violent")])

        hook.run(state)

        assert state.data["messages"][0].text.startswith(hook.block_message)
        assert state.data["stop_run"] == "content_flagged"

    @pytest.mark.parametrize(
        ("kwargs", "result", "is_blocked"),
        [
            pytest.param(
                {"category_thresholds": {"violence": 0.3}},
                _moderation(scores={"violence": 0.4}),
                True,
                id="threshold-flags-below-api",
            ),
            pytest.param({"category_thresholds": {"violence": 0.95}}, _VIOLENT, False, id="threshold-overrides-api"),
            pytest.param({"categories": ["hate"]}, _VIOLENT, False, id="category-not-selected"),
        ],
    )
    def test_categories_and_thresholds_decide_violation(self, kwargs, result, is_blocked):
        hook = _hook([result], **kwargs)
        state = _state([ChatMessage.from_user("text")])

        hook.run(state)

        assert state.data["messages"][0].text.startswith(hook.block_message) is is_blocked

    def test_blocks_tool_result_and_keeps_its_origin(self):
        tool_call = ToolCall(tool_name="search", arguments={"q": "x"})
        hook = _hook([_VIOLENT])
        state = _state([ChatMessage.from_tool(tool_result="something violent", origin=tool_call)])

        hook.run(state)

        result = state.data["messages"][0].tool_call_result
        assert isinstance(result, ToolCallResult)
        assert result.origin == tool_call
        assert isinstance(result.result, str)
        assert result.result.startswith(hook.block_message)

    def test_skips_system_reminders_and_messages_without_text(self):
        hook = _hook([])
        reminder = ChatMessage.from_user("<system-reminder>x</system-reminder>", meta={_SYSTEM_REMINDER_META_KEY: True})
        tool_call_only = ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="search", arguments={})])
        state = _state([reminder, tool_call_only])

        hook.run(state)

        messages = state.data["messages"]
        assert messages[0] is reminder
        assert messages[1].meta["moderation_checked"] is True
        _create_mock(hook._client).assert_not_called()

    @pytest.mark.parametrize(
        ("on_error", "is_blocked", "stop_run"),
        [("block", True, None), ("stop", True, "content_flagged"), ("pass", False, None)],
    )
    def test_api_error_applies_on_error(self, on_error, is_blocked, stop_run):
        hook = _hook(APIConnectionError(request=MagicMock()), on_error=on_error)
        state = _state([ChatMessage.from_user("text")])

        hook.run(state)

        [message] = state.data["messages"]
        assert message.text.startswith(hook.block_message) is is_blocked
        assert ("The content moderation check failed." in message.text) is is_blocked
        assert message.meta["moderation_checked"] is True
        assert state.data.get("stop_run") == stop_run

    def test_warm_up_creates_client_once_and_close_releases_it(self):
        hook = OpenAIModerationHook(api_key=Secret.from_token("test-key"))
        with patch("haystack.hooks.moderation.hooks.OpenAI") as openai_cls:
            hook.warm_up()
            hook.warm_up()
            hook.close()
        openai_cls.assert_called_once()
        openai_cls.return_value.close.assert_called_once_with()
        assert hook._client is None


class TestOpenAIModerationHookInAgent:
    def test_stops_an_agent_run_on_flagged_input(self):
        hook = _hook([_VIOLENT], action="stop")
        agent = Agent(chat_generator=MockChatGenerator(), hooks={"before_run": [hook], "after_run": [hook]})
        agent.warm_up()
        agent.chat_generator.run = MagicMock()  # type: ignore[method-assign]

        result = agent.run(messages=[ChatMessage.from_user("something violent")])

        agent.chat_generator.run.assert_not_called()
        assert result["exit_reason"] == "content_flagged"
        assert result["last_message"].text.startswith(hook.block_message)

    def test_blocks_a_flagged_final_reply(self):
        hook = _hook([_moderation()])
        agent = Agent(
            chat_generator=MockChatGenerator(responses="something violent"),
            hooks={"before_run": [hook], "after_run": [hook]},
        )
        agent.warm_up()
        # The input check at before_run passes; the reply check at after_run flags the reply.
        _create_mock(hook._client).side_effect = [
            SimpleNamespace(results=[_moderation()]),
            SimpleNamespace(results=[_VIOLENT]),
        ]
        result = agent.run(messages=[ChatMessage.from_user("hi")])

        assert result["last_message"].text == hook.block_message


class TestOpenAIModerationHookAsync:
    @pytest.mark.asyncio
    async def test_run_async_blocks_flagged_input(self):
        hook = _async_hook([_VIOLENT])
        state = _state([ChatMessage.from_user("something violent")])

        await hook.run_async(state)

        assert state.data["messages"][0].text.startswith(hook.block_message)
        _create_mock(hook._async_client).assert_awaited_once_with(
            model="omni-moderation-latest", input=["something violent"]
        )

    @pytest.mark.asyncio
    async def test_warm_up_async_creates_client_once_and_close_async_releases_it(self):
        hook = OpenAIModerationHook(api_key=Secret.from_token("test-key"))
        with patch("haystack.hooks.moderation.hooks.AsyncOpenAI") as async_openai_cls:
            async_openai_cls.return_value.close = AsyncMock()
            await hook.warm_up_async()
            await hook.warm_up_async()
            await hook.close_async()
        async_openai_cls.assert_called_once()
        async_openai_cls.return_value.close.assert_awaited_once_with()
        assert hook._async_client is None

    @pytest.mark.asyncio
    async def test_stops_an_async_agent_run_on_flagged_input(self):
        hook = _async_hook([_VIOLENT], action="stop")
        agent = Agent(chat_generator=MockChatGenerator(), hooks={"before_run": [hook], "after_run": [hook]})
        await agent.warm_up_async()

        result = await agent.run_async(messages=[ChatMessage.from_user("something violent")])

        assert result["exit_reason"] == "content_flagged"
        assert result["last_message"].text.startswith(hook.block_message)


class TestOpenAIModerationHookTracing:
    def test_adds_moderation_tags_to_hook_span(self, spying_tracer):
        hook = _hook([_VIOLENT])
        state = _state([ChatMessage.from_user("something violent")])

        _run_hooks(hooks={"before_run": [hook]}, hook_point="before_run", state=state)

        span = spying_tracer.spans[0]
        assert span.operation_name == "haystack.agent.hook"
        assert span.tags == {
            # From _run_hooks
            "haystack.agent.hook.point": "before_run",
            "haystack.agent.hook.name": "OpenAIModerationHook",
            "haystack.agent.hook.type": "haystack.hooks.moderation.hooks.OpenAIModerationHook",
            # From OpenAIModerationHook
            "haystack.agent.hook.moderation.checked_messages": 1,
            "haystack.agent.hook.moderation.triggered": True,
            "haystack.agent.hook.moderation.action": "block",
            "haystack.agent.hook.moderation.categories": {"violence": 0.9},
            "haystack.agent.hook.moderation.error": False,
            "haystack.agent.hook.moderation.input": ["something violent"],
            "haystack.agent.hook.moderation.output": [state.data["messages"][0].text],
        }
