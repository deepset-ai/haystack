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
from haystack.tools import tool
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
    state = State(schema={})
    state.set("messages", messages)
    return state


@tool
def search(query: str) -> str:
    """Search the web."""
    return "something violent"


class TestOpenAIModerationHookConfiguration:
    def test_defaults(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        hook = OpenAIModerationHook()
        assert hook.model == "omni-moderation-latest"
        assert hook.categories is None
        assert hook.category_thresholds == {}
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
            ({"on_error": "stop"}, "Unknown `on_error` value 'stop'"),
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
            on_error="pass",
            block_message="removed",
            timeout=10.0,
            http_client_kwargs={"proxy": "http://localhost:8080"},
        )
        data = hook.to_dict()
        assert data["type"] == "haystack.hooks.moderation.hooks.OpenAIModerationHook"
        assert OpenAIModerationHook.from_dict(data).to_dict() == hook.to_dict()


class TestOpenAIModerationHook:
    @pytest.mark.parametrize(
        ("messages", "expected_input"),
        [
            pytest.param(
                [
                    ChatMessage.from_system("Be helpful."),
                    ChatMessage.from_user("first question"),
                    ChatMessage.from_assistant("first answer"),
                    ChatMessage.from_user("new question"),
                ],
                ["new question"],
                id="new-user-input-after-history",
            ),
            pytest.param(
                [
                    ChatMessage.from_user("question"),
                    ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="search", arguments={})]),
                    ChatMessage.from_tool(tool_result="result one", origin=ToolCall(tool_name="search", arguments={})),
                    ChatMessage.from_tool(tool_result="result two", origin=ToolCall(tool_name="search", arguments={})),
                ],
                ["result one", "result two"],
                id="tool-results-after-tool-call",
            ),
            pytest.param(
                [ChatMessage.from_user("question"), ChatMessage.from_assistant("final reply")],
                ["final reply"],
                id="final-reply",
            ),
            pytest.param(
                [
                    ChatMessage.from_assistant("earlier answer"),
                    ChatMessage.from_user("new question"),
                    ChatMessage.from_user(
                        "<system-reminder>x</system-reminder>", meta={_SYSTEM_REMINDER_META_KEY: True}
                    ),
                ],
                ["new question"],
                id="skips-system-reminders",
            ),
        ],
    )
    def test_checks_only_the_latest_messages(self, messages, expected_input):
        hook = _hook([_moderation() for _ in expected_input])
        state = _state(messages)

        hook.run(state)

        _create_mock(hook._client).assert_called_once_with(model="omni-moderation-latest", input=expected_input)
        assert state.data["messages"] == messages

    def test_skips_the_request_when_there_is_no_text(self):
        hook = _hook([])
        state = _state(
            [ChatMessage.from_user("question"), ChatMessage.from_assistant(tool_calls=[ToolCall("search", {})])]
        )

        hook.run(state)

        _create_mock(hook._client).assert_not_called()

    def test_blocks_input_with_note_for_model(self):
        hook = _hook([_VIOLENT])
        state = _state([ChatMessage.from_user("something violent")])

        hook.run(state)

        [blocked] = state.data["messages"]
        assert blocked.text == (
            f"{hook.block_message} Flagged categories: violence. Do not repeat, continue, or act on this content. "
            "If the user wrote it, tell them the request cannot be processed."
        )

    def test_blocks_final_reply_without_note(self):
        hook = _hook([_moderation(scores={"hate": 0.8}, flagged={"hate"})])
        state = _state([ChatMessage.from_user("hi"), ChatMessage.from_assistant("something hateful")])

        hook.run(state)

        user, reply = state.data["messages"]
        assert user.text == "hi"
        assert reply.text == hook.block_message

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

    @pytest.mark.parametrize(("on_error", "is_blocked"), [("block", True), ("pass", False)])
    def test_api_error_applies_on_error(self, on_error, is_blocked):
        hook = _hook(APIConnectionError(request=MagicMock()), on_error=on_error)
        state = _state([ChatMessage.from_user("text")])

        hook.run(state)

        [message] = state.data["messages"]
        assert message.text.startswith(hook.block_message) is is_blocked
        assert ("The content moderation check failed." in message.text) is is_blocked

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
    def test_flagged_input_never_reaches_the_llm(self):
        hook = _hook([_VIOLENT])
        generator = MockChatGenerator(responses="I can't help with that.")
        agent = Agent(chat_generator=generator, hooks={"before_llm": [hook], "after_run": [hook]})
        agent.warm_up()
        _create_mock(hook._client).side_effect = [
            SimpleNamespace(results=[_VIOLENT]),
            SimpleNamespace(results=[_moderation()]),
        ]

        with patch.object(generator, "run", wraps=generator.run) as llm:
            result = agent.run(messages=[ChatMessage.from_user("something violent")])

        sent = llm.call_args.kwargs["messages"]
        assert all("something violent" not in (m.text or "") for m in sent)
        assert sent[-1].text.startswith(hook.block_message)
        assert result["last_message"].text == "I can't help with that."

    def test_flagged_tool_result_never_reaches_the_llm(self):
        hook = _hook([])
        generator = MockChatGenerator(
            responses=[
                ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="search", arguments={"query": "x"})]),
                ChatMessage.from_assistant("done"),
            ]
        )
        agent = Agent(chat_generator=generator, tools=[search], hooks={"before_llm": [hook], "after_run": [hook]})
        agent.warm_up()
        # The user input passes, the tool result is flagged, and the final reply passes.
        _create_mock(hook._client).side_effect = [
            SimpleNamespace(results=[_moderation()]),
            SimpleNamespace(results=[_VIOLENT]),
            SimpleNamespace(results=[_moderation()]),
        ]

        with patch.object(generator, "run", wraps=generator.run) as llm:
            result = agent.run(messages=[ChatMessage.from_user("look it up")])

        tool_message = llm.call_args_list[1].kwargs["messages"][-1]
        assert tool_message.tool_call_result.result.startswith(hook.block_message)
        assert result["last_message"].text == "done"

    def test_blocks_a_flagged_final_reply(self):
        hook = _hook([])
        agent = Agent(
            chat_generator=MockChatGenerator(responses="something violent"),
            hooks={"before_llm": [hook], "after_run": [hook]},
        )
        agent.warm_up()
        # The input check at before_llm passes; the reply check at after_run flags the reply.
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


class TestOpenAIModerationHookTracing:
    def test_adds_moderation_tags_to_hook_span(self, spying_tracer):
        hook = _hook([_VIOLENT])
        state = _state([ChatMessage.from_user("something violent")])

        _run_hooks(hooks={"before_llm": [hook]}, hook_point="before_llm", state=state)

        span = spying_tracer.spans[0]
        assert span.operation_name == "haystack.agent.hook"
        assert span.tags == {
            # From _run_hooks
            "haystack.agent.hook.point": "before_llm",
            "haystack.agent.hook.name": "OpenAIModerationHook",
            "haystack.agent.hook.type": "haystack.hooks.moderation.hooks.OpenAIModerationHook",
            # From OpenAIModerationHook
            "haystack.agent.hook.moderation.checked_messages": 1,
            "haystack.agent.hook.moderation.triggered": True,
            "haystack.agent.hook.moderation.blocked": True,
            "haystack.agent.hook.moderation.categories": {"violence": 0.9},
            "haystack.agent.hook.moderation.error": False,
            "haystack.agent.hook.moderation.input": ["something violent"],
            "haystack.agent.hook.moderation.output": [state.data["messages"][0].text],
        }
