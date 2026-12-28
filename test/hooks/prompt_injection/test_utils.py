# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Literal

import pytest

from haystack.dataclasses import ChatMessage, ChatRole, ImageContent, TextContent, ToolCall
from haystack.hooks.prompt_injection import get_message_texts, route_prompt_injection
from test.hooks.prompt_injection.helpers import INJECTION, FakeRouter

BENIGN = "What is the capital of France?"


def _route(
    messages: list[ChatMessage],
    *,
    router: FakeRouter | None = None,
    roles: list[ChatRole] | None = None,
    last_message_only: bool = True,
    on_error: Literal["raise", "injection"] = "raise",
) -> dict[str, list[ChatMessage]]:
    return route_prompt_injection(
        router=router or FakeRouter(),
        messages=messages,
        roles=roles or [ChatRole.USER],
        last_message_only=last_message_only,
        on_error=on_error,
    )


class TestRoutePromptInjection:
    @pytest.mark.parametrize(("text", "route"), [(INJECTION, "injection"), (BENIGN, "benign")])
    def test_routes_full_list_under_one_key(self, text, route):
        messages = [ChatMessage.from_system("You are a helpful assistant."), ChatMessage.from_user(text)]

        result = _route(messages)

        assert list(result) == [route]
        assert result[route][0] is messages[0]
        assert result[route][1].meta["prompt_injection_detected"] is (route == "injection")

    def test_does_not_modify_input(self):
        messages = [ChatMessage.from_user(INJECTION)]

        result = _route(messages)

        assert messages[0].meta == {}
        assert result["injection"] is not messages

    def test_no_message_to_check_is_benign(self):
        router = FakeRouter()
        messages = [ChatMessage.from_system("You are a helpful assistant.")]

        assert _route(messages, router=router) == {"benign": messages}
        assert router.calls == []

    @pytest.mark.parametrize(("last_message_only", "checked"), [(True, [BENIGN]), (False, [INJECTION, BENIGN])])
    def test_last_message_only(self, last_message_only, checked):
        router = FakeRouter()
        messages = [
            ChatMessage.from_user(INJECTION),
            ChatMessage.from_assistant("I can't help with that."),
            ChatMessage.from_user(BENIGN),
        ]

        _route(messages, router=router, last_message_only=last_message_only)

        assert router.classified_texts == checked

    def test_checks_only_given_roles(self):
        router = FakeRouter()
        call = ToolCall(tool_name="fetch_page", arguments={}, id="call_1")
        messages = [
            ChatMessage.from_user(BENIGN),
            ChatMessage.from_assistant(tool_calls=[call]),
            ChatMessage.from_tool(INJECTION, origin=call),
        ]

        result = _route(messages, router=router, last_message_only=False)

        assert router.classified_texts == [BENIGN]
        assert list(result) == ["benign"]

    def test_checks_all_parallel_tool_results(self):
        router = FakeRouter()
        call_1 = ToolCall(tool_name="fetch_page", arguments={}, id="call_1")
        call_2 = ToolCall(tool_name="get_weather", arguments={}, id="call_2")
        messages = [
            ChatMessage.from_user(BENIGN),
            ChatMessage.from_assistant(tool_calls=[call_1, call_2]),
            ChatMessage.from_tool(INJECTION, origin=call_1),
            ChatMessage.from_tool("sunny", origin=call_2),
        ]

        result = _route(messages, router=router, roles=[ChatRole.USER, ChatRole.TOOL])

        assert router.classified_texts == [INJECTION, "sunny"]
        assert list(result) == ["injection"]

    def test_on_error_raise(self):
        with pytest.raises(RuntimeError, match="out of memory"):
            _route([ChatMessage.from_user(BENIGN)], router=FakeRouter(fail=True))

    def test_on_error_injection(self, caplog):
        messages = [ChatMessage.from_system("Be helpful."), ChatMessage.from_user(BENIGN)]

        with caplog.at_level(logging.WARNING):
            result = _route(messages, router=FakeRouter(fail=True), on_error="injection")

        assert list(result) == ["injection"]
        assert result["injection"][0] is messages[0]
        assert result["injection"][1].meta == {"prompt_injection_error": "out of memory"}
        assert "Prompt injection check failed" in caplog.text


class TestGetMessageTexts:
    IMAGE = ImageContent(base64_image="aGVsbG8=", mime_type="image/png", validation=False)
    TOOL_CALL = ToolCall(tool_name="search", arguments={"query": "Lisbon"})

    @pytest.mark.parametrize(
        ("message", "texts"),
        [
            pytest.param(ChatMessage.from_user("hello"), ["hello"], id="text"),
            pytest.param(
                ChatMessage.from_user(content_parts=["first", IMAGE, "second"]), ["first", "second"], id="text-image"
            ),
            pytest.param(ChatMessage.from_tool("result", origin=TOOL_CALL), ["result"], id="tool-result-string"),
            pytest.param(
                ChatMessage.from_tool([TextContent("first"), IMAGE, TextContent("second")], origin=TOOL_CALL),
                ["first", "second"],
                id="tool-result-parts",
            ),
            pytest.param(ChatMessage.from_assistant(tool_calls=[TOOL_CALL]), [], id="no-text"),
        ],
    )
    def test_returns_text_parts_and_tool_result_text(self, message, texts):
        assert get_message_texts(message) == texts
