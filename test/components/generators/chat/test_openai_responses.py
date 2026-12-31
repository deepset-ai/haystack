# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock

import httpx
import pytest
from openai import AsyncOpenAI, AsyncStream, OpenAIError
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel

import haystack.components.generators.chat.openai_responses as openai_responses_module
from haystack import component
from haystack.components.agents import Agent
from haystack.components.generators.chat.openai_responses import OpenAIResponsesChatGenerator
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage, ChatRole, FileContent, ImageContent, StreamingChunk, TextContent, ToolCall
from haystack.tools import ComponentTool, Tool, Toolset, create_tool_from_function
from haystack.utils import Secret


class CalendarEvent(BaseModel):
    event_name: str
    event_date: str
    event_location: str


@pytest.fixture
def calendar_event_model():
    return CalendarEvent


@component
class MessageExtractor:
    @component.output_types(messages=list[str], meta=dict[str, Any])
    def run(self, messages: list[ChatMessage], meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Extracts the text content of ChatMessage objects

        :param messages: List of Haystack ChatMessage objects
        :param meta: Optional metadata to include in the response.
        :returns:
            A dictionary with keys "messages" and "meta".
        """
        if meta is None:
            meta = {}
        return {"messages": [m.text for m in messages], "meta": meta}


def weather_function(city: str) -> dict[str, Any]:
    weather_info = {
        "Berlin": {"weather": "mostly sunny", "temperature": 7, "unit": "celsius"},
        "Paris": {"weather": "mostly cloudy", "temperature": 8, "unit": "celsius"},
        "Rome": {"weather": "sunny", "temperature": 14, "unit": "celsius"},
    }
    return weather_info.get(city, {"weather": "unknown", "temperature": 0, "unit": "celsius"})


@pytest.fixture
def tools():
    weather_tool = Tool(
        name="weather",
        description="useful to determine the weather in a given location",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        function=weather_function,
    )

    # We add a tool that has a more complex parameter signature
    message_extractor_tool = ComponentTool(
        component=MessageExtractor(),
        name="message_extractor",
        description="Useful for returning the text content of ChatMessage objects",
    )
    return [weather_tool, message_extractor_tool]


# Tool Function used in the test_live_run_with_agent_streaming_and_reasoning test
def calculate(expression: str) -> dict:
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


class RecordingCallback:
    def __init__(self):
        self.content = ""
        self.reasoning = ""
        self.tool_calls = []
        self.counter = 0

    def __call__(self, chunk: StreamingChunk) -> None:
        self.counter += 1
        if chunk.content:
            self.content += chunk.content
        if chunk.reasoning:
            self.reasoning += chunk.reasoning.reasoning_text
        if chunk.tool_calls:
            self.tool_calls.extend(chunk.tool_calls)


class TestInitialization:
    def test_supported_models(self) -> None:
        """SUPPORTED_MODELS is a non-empty list of strings."""
        models = OpenAIResponsesChatGenerator.SUPPORTED_MODELS
        assert isinstance(models, list)
        assert len(models) > 0
        assert all(isinstance(m, str) for m in models)

    def test_init_default(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIResponsesChatGenerator()
        assert component.client is None
        assert component.async_client is None
        assert component.api_key == Secret.from_env_var("OPENAI_API_KEY")
        assert component.model == "gpt-5.6-terra"
        assert component.streaming_callback is None
        assert not component.generation_kwargs
        assert component.timeout == 30.0
        assert component.max_retries == 5
        assert component.tools is None
        assert not component.tools_strict
        assert component.http_client_kwargs is None

    def test_init_with_parameters(self) -> None:

        tool = Tool(name="name", description="description", parameters={"x": {"type": "string"}}, function=lambda x: x)

        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            model="gpt-4o-mini",
            streaming_callback=print_streaming_chunk,
            api_base_url="test-base-url",
            generation_kwargs={"max_tokens": 10, "some_test_param": "test-params"},
            timeout=40.0,
            max_retries=1,
            tools=[tool],
            tools_strict=True,
            http_client_kwargs={"proxy": "http://example.com:8080", "verify": False},
        )
        assert component.client is None
        assert component.async_client is None
        assert component.api_key == Secret.from_token("test-api-key")
        assert component.model == "gpt-4o-mini"
        assert component.streaming_callback is print_streaming_chunk
        assert component.generation_kwargs == {"max_tokens": 10, "some_test_param": "test-params"}
        assert component.timeout == 40.0
        assert component.max_retries == 1
        assert component.tools == [tool]
        assert component.tools_strict
        assert component.http_client_kwargs == {"proxy": "http://example.com:8080", "verify": False}

    def test_init_with_toolset(self, tools: list[Tool], monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that the OpenAIChatGenerator can be initialized with a Toolset."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        toolset = Toolset(tools)
        generator = OpenAIResponsesChatGenerator(tools=toolset)
        assert generator.tools == toolset


class TestSerDe:
    def test_to_dict_default(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIResponsesChatGenerator()
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.generators.chat.openai_responses.OpenAIResponsesChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "model": "gpt-5.6-terra",
                "organization": None,
                "streaming_callback": None,
                "api_base_url": None,
                "generation_kwargs": {},
                "tools": None,
                "tools_strict": False,
                "max_retries": 5,
                "timeout": 30.0,
                "http_client_kwargs": None,
                "include_rate_limit_headers": False,
            },
        }

    def test_to_dict_with_parameters(self, monkeypatch: pytest.MonkeyPatch, calendar_event_model: type) -> None:

        tool = Tool(name="name", description="description", parameters={"x": {"type": "string"}}, function=print)

        monkeypatch.setenv("ENV_VAR", "test-api-key")
        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_env_var("ENV_VAR"),
            model="gpt-5-mini",
            streaming_callback=print_streaming_chunk,
            api_base_url="test-base-url",
            generation_kwargs={"max_tokens": 10, "some_test_param": "test-params", "text_format": calendar_event_model},
            tools=[tool],
            tools_strict=True,
            max_retries=10,
            timeout=100.0,
            http_client_kwargs={"proxy": "http://example.com:8080", "verify": False},
        )
        data = component.to_dict()

        assert data == {
            "type": "haystack.components.generators.chat.openai_responses.OpenAIResponsesChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "model": "gpt-5-mini",
                "organization": None,
                "api_base_url": "test-base-url",
                "max_retries": 10,
                "timeout": 100.0,
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {
                    "max_tokens": 10,
                    "some_test_param": "test-params",
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "CalendarEvent",
                            "strict": True,
                            "schema": {
                                "properties": {
                                    "event_name": {"title": "Event Name", "type": "string"},
                                    "event_date": {"title": "Event Date", "type": "string"},
                                    "event_location": {"title": "Event Location", "type": "string"},
                                },
                                "required": ["event_name", "event_date", "event_location"],
                                "title": "CalendarEvent",
                                "type": "object",
                                "additionalProperties": False,
                            },
                        }
                    },
                },
                "tools": [
                    {
                        "type": "haystack.tools.tool.Tool",
                        "data": {
                            "async_function": None,
                            "description": "description",
                            "function": "builtins.print",
                            "inputs_from_state": None,
                            "name": "name",
                            "outputs_to_state": None,
                            "outputs_to_string": None,
                            "parameters": {"x": {"type": "string"}},
                        },
                    }
                ],
                "tools_strict": True,
                "http_client_kwargs": {"proxy": "http://example.com:8080", "verify": False},
                "include_rate_limit_headers": False,
            },
        }

    def test_from_dict(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        data = {
            "type": "haystack.components.generators.chat.openai_responses.OpenAIResponsesChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "model": "gpt-5-mini",
                "api_base_url": "test-base-url",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "max_retries": 10,
                "timeout": 100.0,
                "generation_kwargs": {"max_tokens": 10, "some_test_param": "test-params"},
                "tools": [
                    {
                        "type": "haystack.tools.tool.Tool",
                        "data": {
                            "description": "description",
                            "function": "builtins.print",
                            "name": "name",
                            "parameters": {"x": {"type": "string"}},
                        },
                    }
                ],
                "tools_strict": True,
                "http_client_kwargs": {"proxy": "http://example.com:8080", "verify": False},
                "include_rate_limit_headers": False,
            },
        }
        component = OpenAIResponsesChatGenerator.from_dict(data)

        assert isinstance(component, OpenAIResponsesChatGenerator)
        assert component.model == "gpt-5-mini"
        assert component.streaming_callback is print_streaming_chunk
        assert component.api_base_url == "test-base-url"
        assert component.generation_kwargs == {"max_tokens": 10, "some_test_param": "test-params"}
        assert component.api_key == Secret.from_env_var("OPENAI_API_KEY")
        assert component.tools == [
            Tool(name="name", description="description", parameters={"x": {"type": "string"}}, function=print)
        ]
        assert component.tools_strict
        assert component.timeout == 100.0
        assert component.max_retries == 10
        assert component.http_client_kwargs == {"proxy": "http://example.com:8080", "verify": False}

    def test_from_dict_wo_env_var_does_not_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        data = {
            "type": "haystack.components.generators.chat.openai_responses.OpenAIResponsesChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "model": "gpt-5-mini",
                "organization": None,
                "api_base_url": "test-base-url",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {"max_tokens": 10, "some_test_param": "test-params"},
                "tools": None,
            },
        }
        component = OpenAIResponsesChatGenerator.from_dict(data)
        assert component.client is None
        assert component.async_client is None
        assert component.api_key == Secret.from_env_var("OPENAI_API_KEY")

    def test_from_dict_with_toolset(self, tools: list[Tool], monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that the OpenAIChatGenerator can be deserialized from a dictionary with a Toolset."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        toolset = Toolset(tools)
        component = OpenAIResponsesChatGenerator(tools=toolset)
        data = component.to_dict()

        deserialized_component = OpenAIResponsesChatGenerator.from_dict(data)

        assert isinstance(deserialized_component.tools, Toolset)
        assert len(deserialized_component.tools) == len(tools)
        assert all(isinstance(tool, Tool) for tool in deserialized_component.tools)

    def test_from_dict_with_component_tool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component_tool = ComponentTool(
            name="message_extractor", description="Extracts messages", component=MessageExtractor()
        )
        generator = OpenAIResponsesChatGenerator(tools=[component_tool])
        data = generator.to_dict()

        deserialized_generator = OpenAIResponsesChatGenerator.from_dict(data)

        assert deserialized_generator.tools is not None
        assert isinstance(deserialized_generator.tools[0], ComponentTool)
        assert deserialized_generator.tools[0].name == "message_extractor"

    def test_from_dict_with_raw_openai_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        raw_tools: list[dict[str, Any]] = [{"type": "function", "name": "custom_func", "parameters": {}}]
        generator = OpenAIResponsesChatGenerator(tools=raw_tools)
        data = generator.to_dict()

        deserialized_generator = OpenAIResponsesChatGenerator.from_dict(data)

        assert deserialized_generator.tools == raw_tools


@pytest.fixture
def mock_openai_clients(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    sync_cls = MagicMock(name="OpenAI")
    async_cls = MagicMock(name="AsyncOpenAI")
    async_cls.return_value.close = AsyncMock()
    monkeypatch.setattr(openai_responses_module, "OpenAI", sync_cls)
    monkeypatch.setattr(openai_responses_module, "AsyncOpenAI", async_cls)
    return sync_cls, async_cls


class TestComponentLifecycle:
    def test_warm_up_uses_default_timeout_and_max_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        generator = OpenAIResponsesChatGenerator()
        generator.warm_up()
        assert generator.client is not None

        assert generator.client.max_retries == 5
        assert generator.client is not None

        assert generator.client.timeout == 30.0

    def test_warm_up_uses_timeout_and_max_retries_from_parameters(self) -> None:

        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("fake-api-key"), timeout=40.0, max_retries=1)
        generator.warm_up()
        assert generator.client is not None

        assert generator.client.max_retries == 1
        assert generator.client is not None

        assert generator.client.timeout == 40.0

    def test_key_resolved_at_warm_up_not_init(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        generator = OpenAIResponsesChatGenerator()
        with pytest.raises(ValueError, match="None of the .* environment variables are set"):
            generator.warm_up()

    def test_sync_lifecycle(self, mock_openai_clients: tuple[MagicMock, MagicMock]) -> None:

        sync_cls, _ = mock_openai_clients
        generator = OpenAIResponsesChatGenerator()
        assert generator.client is None
        assert generator.async_client is None

        generator.warm_up()
        assert generator.client is sync_cls.return_value
        assert generator.async_client is None

        generator.close()

        sync_cls.return_value.close.assert_called_once()  # type: ignore[attr-defined]
        assert generator.client is None

    async def test_async_lifecycle(self, mock_openai_clients: tuple[MagicMock, MagicMock]) -> None:

        _, async_cls = mock_openai_clients
        generator = OpenAIResponsesChatGenerator()

        await generator.warm_up_async()
        assert generator.async_client is async_cls.return_value
        assert generator.client is None

        await generator.close_async()

        async_cls.return_value.close.assert_awaited_once()  # type: ignore[union-attr]
        assert generator.async_client is None

    async def test_close_is_safe_without_warm_up(self, mock_openai_clients: tuple[MagicMock, MagicMock]) -> None:

        generator = OpenAIResponsesChatGenerator()
        generator.close()
        await generator.close_async()
        assert generator.client is None
        assert generator.async_client is None

    async def test_close_and_close_async_are_independent(
        self, mock_openai_clients: tuple[MagicMock, MagicMock]
    ) -> None:

        generator = OpenAIResponsesChatGenerator()
        generator.warm_up()
        await generator.warm_up_async()

        generator.close()
        assert generator.client is None
        assert generator.async_client is not None

        await generator.close_async()
        assert generator.async_client is None


class TestRun:
    def test_run_fail_with_duplicate_tool_names(self, monkeypatch: pytest.MonkeyPatch, tools: list[Tool]) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

        duplicate_tools = [tools[0], tools[0]]
        with pytest.raises(ValueError):
            chat_messages = [ChatMessage.from_user("What's the weather like in Paris and Berlin?")]
            component = OpenAIResponsesChatGenerator(tools=duplicate_tools)
            component.run(chat_messages)

    def test_prepare_api_call_does_not_mutate_tool_parameters(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        tool = Tool(name="weather", description="get the weather", parameters=parameters, function=print)

        generator = OpenAIResponsesChatGenerator(tools_strict=False)
        api_args = generator._prepare_api_call(messages=[ChatMessage.from_user("hi")], tools=[tool])

        # The tool's own schema must not be modified in place, otherwise the same Tool passed to
        # another generator (or serialized) would carry an additionalProperties flag it never had.
        assert "additionalProperties" not in tool.parameters
        assert tool.parameters == {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        # ...while the payload actually sent to the API still carries additionalProperties=False.
        assert api_args["tools"][0]["parameters"]["additionalProperties"] is False

    def test_run_with_wrong_model(self) -> None:

        mock_client = MagicMock()
        mock_client.responses.create.side_effect = OpenAIError("Invalid model name")

        generator = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"), model="something-obviously-wrong"
        )

        generator.client = mock_client

        with pytest.raises(OpenAIError):
            generator.run([ChatMessage.from_user("irrelevant")])

    def test_run(self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-4", generation_kwargs={"include": ["message.output_text.logprobs"]}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "Paris" in message.text
        assert "gpt-5" in message.meta["model"]
        assert message.meta["usage"]["total_tokens"] > 0
        assert message.meta["id"] is not None

    def test_run_with_string_input(self, openai_mock_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = component.run("What's the capital of France?")

        assert openai_mock_responses.call_args.kwargs["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "What's the capital of France?"}]}
        ]
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert isinstance(response["replies"][0], ChatMessage)

    def test_run_with_empty_tools_override(self, tools: list[Tool], openai_mock_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"), tools=tools[:1])
        component.run([ChatMessage.from_user("What's the capital of France?")], tools=[])

        assert "tools" not in openai_mock_responses.call_args.kwargs

    def test_run_with_generation_kwargs(self, openai_mock_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"), generation_kwargs={"max_output_tokens": 10, "temperature": 0.5}
        )
        component.run([ChatMessage.from_user("What's the capital of France")], generation_kwargs={"temperature": 0.9})

        kwargs = openai_mock_responses.call_args.kwargs
        assert kwargs["temperature"] == 0.9
        assert kwargs["max_output_tokens"] == 10

    def test_run_with_flattened_generation_kwargs(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna",
            generation_kwargs={
                "reasoning_effort": "low",
                "reasoning_summary": "auto",
                "reasoning_mode": "pro",
                "verbosity": "low",
            },
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert openai_mock_responses.call_args.kwargs["reasoning"] == {
            "effort": "low",
            "summary": "auto",
            "mode": "pro",
        }
        assert openai_mock_responses.call_args.kwargs["text"] == {"verbosity": "low"}

    def test_run_with_reasoning_mode_only(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(model="gpt-5.6-luna", generation_kwargs={"reasoning_mode": "standard"})
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert openai_mock_responses.call_args.kwargs["reasoning"] == {"mode": "standard"}

    def test_run_with_reasoning_mode_merges_with_existing_reasoning_dict(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna", generation_kwargs={"reasoning": {"effort": "high"}, "reasoning_mode": "pro"}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert openai_mock_responses.call_args.kwargs["reasoning"] == {"effort": "high", "mode": "pro"}

    def test_run_with_include_reasoning_encrypted_content(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna", generation_kwargs={"include_reasoning_encrypted_content": True}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert openai_mock_responses.call_args.kwargs["include"] == ["reasoning.encrypted_content"]

    def test_run_with_include_reasoning_encrypted_content_merges_with_existing_include_list(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna",
            generation_kwargs={
                "include": ["message.output_text.logprobs"],
                "include_reasoning_encrypted_content": True,
            },
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert openai_mock_responses.call_args.kwargs["include"] == [
            "message.output_text.logprobs",
            "reasoning.encrypted_content",
        ]

    def test_run_with_include_reasoning_encrypted_content_false_does_not_set_include(
        self, openai_mock_responses: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna", generation_kwargs={"include_reasoning_encrypted_content": False}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        assert "include" not in openai_mock_responses.call_args.kwargs

    def test_run_with_params_streaming(self, openai_mock_responses_stream_text_delta: MagicMock) -> None:

        streaming_callback_called = False

        def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"), streaming_callback=streaming_callback
        )
        response = component.run([ChatMessage.from_user("What's the capital of France")])

        # check we called the streaming callback
        assert streaming_callback_called

        # check that the component still returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]
        assert response["replies"][0].text is not None
        assert "The capital of France is Paris." in response["replies"][0].text

    def test_run_with_params_streaming_reasoning_summary_delta(
        self, openai_mock_responses_reasoning_summary_delta: MagicMock
    ) -> None:

        streaming_callback_called = False

        def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"), streaming_callback=streaming_callback
        )
        response = component.run(
            [ChatMessage.from_user("What's the capital of France")],
            generation_kwargs={"reasoning": {"summary": "auto", "effort": "low"}},
        )

        # check we called the streaming callback
        assert streaming_callback_called

        # check that the component still returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        print(response["replies"])
        assert len(response["replies"]) == 1
        assert response["replies"][0].reasoning is not None
        assert "I need to check the capital of France." in response["replies"][0].reasoning.reasoning_text


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY", None),
    reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
)
@pytest.mark.integration
class TestIntegration:
    def test_live_run(self) -> None:

        # The trailing assistant message has no content parts, as a reply whose only tool call was discarded does.
        # It serializes with empty content, so this also checks the API accepts that, not just the converter.
        chat_messages = [ChatMessage.from_user("What's the capital of France"), ChatMessage.from_assistant(text=None)]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna",
            generation_kwargs={"reasoning": {"effort": "none"}, "include": ["message.output_text.logprobs"]},
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "paris" in message.text.lower()
        assert "gpt-5.6-luna" in message.meta["model"]
        assert message.meta["status"] == "completed"
        assert message.meta["usage"]["total_tokens"] > 0
        assert message.meta["id"] is not None
        assert message.meta["logprobs"] is not None

    def test_live_run_with_web_search_annotations(self) -> None:
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna",
            tools=[{"type": "web_search", "search_context_size": "low", "external_web_access": False}],
            # no reasoning, so max_output_tokens is spent on the answer
            generation_kwargs={
                "tool_choice": "required",
                "max_tool_calls": 1,
                "max_output_tokens": 128,
                "reasoning": {"effort": "none"},
            },
        )
        results = component.run(
            messages="Search for the Python 3.13 release date. Reply with only the date and one citation."
        )
        component.close()

        reply = results["replies"][0]
        assert reply.text
        assert reply.meta["status"] == "completed"
        annotations = reply.meta["annotations"]
        offsets = reply.meta["annotation_offsets"]
        assert len(annotations) == len(offsets) > 0
        assert annotations[0]["type"] == "url_citation"
        assert annotations[0]["url"]

    def test_live_run_with_reasoning(self) -> None:

        chat_messages = [ChatMessage.from_user("Explain in 2 lines why is there a Moon?")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna", generation_kwargs={"reasoning": {"summary": "auto", "effort": "medium"}}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.reasoning is not None
        assert message.text is not None
        assert any(word in message.text.lower() for word in ["moon", "earth", "debris", "mars"])
        assert "gpt-6-luna" in message.meta["model"]
        assert message.meta["status"] == "completed"
        assert message.meta["usage"]["output_tokens"] > 0
        assert "reasoning_tokens" in message.meta["usage"]["output_tokens_details"]

    def test_live_run_with_text_format(self, calendar_event_model: type) -> None:

        chat_messages = [
            ChatMessage.from_user("The marketing summit takes place on October 12th at the Hilton Hotel downtown.")
        ]
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna", generation_kwargs={"reasoning_effort": "none", "text_format": calendar_event_model}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        print(message.text)
        assert message.text is not None
        msg = json.loads(message.text)
        assert "marketing summit" in msg["event_name"].lower()
        assert isinstance(msg["event_date"], str)
        assert isinstance(msg["event_location"], str)

    # So far from documentation, responses.parse only supports BaseModel
    def test_live_run_with_text_format_json_schema(self) -> None:

        json_schema = {
            "format": {
                "type": "json_schema",
                "name": "person",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "age": {"type": "number", "minimum": 0, "maximum": 130},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            }
        }
        chat_messages = [ChatMessage.from_user("Jane 54 years old")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna", generation_kwargs={"reasoning_effort": "none", "text": json_schema}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        msg = json.loads(message.text)
        assert "jane" in msg["name"].lower()
        assert msg["age"] == 54
        assert message.meta["status"] == "completed"
        assert message.meta["usage"]["output_tokens"] > 0

    @pytest.mark.skip(
        reason="Streaming plus pydantic based model does not work due to known issue in openai python "
        "sdk https://github.com/openai/openai-python/issues/2305"
    )
    def test_live_run_with_text_format_and_streaming(self, calendar_event_model: type) -> None:

        chat_messages = [
            ChatMessage.from_user("The marketing summit takes place on October12th at the Hilton Hotel downtown.")
        ]
        component = OpenAIResponsesChatGenerator(
            streaming_callback=print_streaming_chunk, generation_kwargs={"text_format": calendar_event_model}
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        msg = json.loads(message.text)
        assert "marketing summit" in msg["event_name"].lower()
        assert isinstance(msg["event_date"], str)
        assert isinstance(msg["event_location"], str)

    def test_live_run_streaming(self) -> None:

        callback = RecordingCallback()
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna",
            streaming_callback=callback,
            generation_kwargs={"reasoning": {"effort": "none"}, "include": ["message.output_text.logprobs"]},
        )
        results = component.run([ChatMessage.from_user("What's the capital of France?")])

        # Basic response checks
        assert "replies" in results
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "paris" in message.text.lower()
        assert isinstance(message.meta, dict)

        # Metadata checks
        metadata = message.meta
        assert "gpt-5.6-luna" in metadata["model"]
        assert metadata["logprobs"] is not None
        # Usage information checks
        assert isinstance(metadata.get("usage"), dict), "meta.usage not a dict"
        usage = metadata["usage"]
        assert "output_tokens" in usage and usage["output_tokens"] > 0

        # Detailed token information checks
        assert isinstance(usage.get("output_tokens_details"), dict), "usage.output_tokens_details not a dict"

        # Streaming callback verification
        assert callback.counter > 1
        assert "paris" in callback.content.lower()

    def test_live_run_with_reasoning_and_streaming(self) -> None:

        callback = RecordingCallback()
        chat_messages = [ChatMessage.from_user("Explain in 2 lines why is there a Moon?")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna",
            generation_kwargs={"reasoning": {"summary": "auto", "effort": "medium"}},
            streaming_callback=callback,
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.reasoning is not None
        assert callback.reasoning == message.reasoning.reasoning_text
        assert any(word in callback.content.lower() for word in ["moon", "earth", "debris", "mars"])
        assert "gpt-6-luna" in message.meta["model"]
        assert message.reasonings is not None
        assert message.meta["status"] == "completed"
        assert message.meta["usage"]["output_tokens"] > 0
        assert "reasoning_tokens" in message.meta["usage"]["output_tokens_details"]

    def test_live_run_with_tools_streaming(self, tools: list[Tool]) -> None:

        chat_messages = [ChatMessage.from_user("What's the weather like in Paris and Berlin?")]

        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna",
            generation_kwargs={"reasoning_effort": "none"},
            tools=tools,
            streaming_callback=print_streaming_chunk,
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]

        assert not message.texts
        assert not message.text
        assert message.tool_calls
        tool_calls = message.tool_calls
        assert len(tool_calls) == 2

        for tool_call in tool_calls:
            assert isinstance(tool_call, ToolCall)
            assert tool_call.tool_name == "weather"

        arguments = [tool_call.arguments for tool_call in tool_calls]
        # Extract city names (handle cases like "Berlin, Germany" -> "Berlin")
        city_values = [arg["city"].split(",")[0].strip().lower() for arg in arguments]
        assert "berlin" in city_values and "paris" in city_values
        assert len(city_values) == 2

    def test_live_run_with_toolset(self, tools: list[Tool]) -> None:

        chat_messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        toolset = Toolset(tools)
        component = OpenAIResponsesChatGenerator(
            model="gpt-6-luna", generation_kwargs={"reasoning_effort": "none"}, tools=toolset
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]

        assert not message.texts
        assert not message.text
        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments.keys() == {"city"}
        assert "paris" in tool_call.arguments["city"].lower()

    def test_live_run_multimodal(self, test_files_path: Path) -> None:

        image_path = test_files_path / "images" / "apple.jpg"

        # we resize the image to keep this test fast (around 1s) - increase the size in case of errors
        image_content = ImageContent.from_file_path(file_path=image_path, size=(100, 100), detail="low")

        chat_messages = [ChatMessage.from_user(content_parts=["What does this image show? Max 5 words", image_content])]

        generator = OpenAIResponsesChatGenerator(model="gpt-6-luna", generation_kwargs={"reasoning_effort": "none"})
        results = generator.run(chat_messages)

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]

        assert message.text
        assert "apple" in message.text.lower()

        assert message.is_from(ChatRole.ASSISTANT)
        assert not message.tool_calls
        assert not message.tool_call_results

    def test_live_run_with_file_content(self, test_files_path: Path) -> None:

        pdf_path = test_files_path / "pdf" / "sample_pdf_3.pdf"

        file_content = FileContent.from_file_path(file_path=pdf_path)

        chat_messages = [
            ChatMessage.from_user(
                content_parts=[file_content, "Is this document a paper about LLMs? Respond with 'yes' or 'no' only."]
            )
        ]

        generator = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna", generation_kwargs={"reasoning": {"effort": "none"}}
        )
        results = generator.run(chat_messages)

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]

        assert message.is_from(ChatRole.ASSISTANT)

        assert message.text
        assert "no" in message.text.lower()

    @pytest.mark.skip(reason="The tool calls time out resulting in failing")
    def test_live_run_with_openai_tools(self) -> None:
        """
        Test the use of generator with a list of OpenAI tools and MCP tools.
        """
        chat_messages = [ChatMessage.from_user("What was a positive news story from today?")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-6.2-sol",
            tools=[
                {"type": "web_search_preview"},
                {
                    "type": "mcp",
                    "server_label": "dmcp",
                    "server_description": "A Dungeons and Dragons MCP server to assist with dice rolling.",
                    "server_url": "https://dmcp-server.deno.dev/sse",
                    "require_approval": "never",
                },
            ],
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]
        assert message.meta["status"] == "completed"

        chat_messages = [ChatMessage.from_user("Roll 2d4+1")]
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]
        assert message.meta["status"] == "completed"

    def test_live_run_with_tools_streaming_and_reasoning(self, tools: list[Tool]) -> None:

        chat_messages = [
            ChatMessage.from_user(
                "Call the weather tool for the cities with codes 3^1234 mod 101 and 7^432 mod 101. "
                "City codes: Rome 28, Paris 82, Madrid 29, Berlin 92."
            )
        ]

        component = OpenAIResponsesChatGenerator(
            model="gpt-6.2-sol",
            tools=tools,
            streaming_callback=print_streaming_chunk,
            generation_kwargs={"reasoning": {"summary": "auto", "effort": "low"}},
        )
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]

        assert message.reasonings is not None
        # model sometimes skips reasoning
        # needs to be cross checked
        assert message.reasonings[0].extra is not None
        # no assertion on message.text: the model sometimes writes a short text before the tool calls
        assert message.tool_calls
        tool_calls = message.tool_calls
        assert len(tool_calls) > 0

        for tool_call in tool_calls:
            assert isinstance(tool_call, ToolCall)
            assert tool_call.tool_name == "weather"

        arguments = [tool_call.arguments for tool_call in tool_calls]
        assert sorted(arguments, key=lambda x: x["city"]) == [{"city": "Berlin"}, {"city": "Paris"}]

    @pytest.mark.flaky(reruns=3, reruns_delay=5)
    def test_live_run_with_agent_streaming_and_reasoning(self) -> None:

        # Tool Definition
        calculator_tool = Tool(
            name="calculator",
            description="Evaluate basic math expressions.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression to evaluate"}},
                "required": ["expression"],
            },
            function=calculate,
            outputs_to_state={"calc_result": {"source": "result"}},
        )

        # Agent Setup
        agent = Agent(
            chat_generator=OpenAIResponsesChatGenerator(
                model="gpt-6-luna",
                tools_strict=True,
                generation_kwargs={"reasoning": {"summary": "auto", "effort": "low"}},
            ),
            streaming_callback=print_streaming_chunk,
            tools=[calculator_tool],
            exit_conditions=["text"],
            state_schema={"calc_result": {"type": int}},
        )

        # Run the Agent
        response = agent.run(
            messages=[
                ChatMessage.from_user("What is 7 * (4 + 2)? Make sure to call the calculator tool to get the answer.")
            ]
        )

        tool_call_results = []
        tool_calls = []

        for message in response["messages"]:
            if message.tool_call_results is not None:
                tool_call_results.extend(message.tool_call_results)
            if message.tool_calls is not None:
                tool_calls.extend(message.tool_calls)

        assert len(tool_calls) > 0
        assert len(tool_call_results) > 0

        # Verify state was updated
        assert "calc_result" in response
        assert response["messages"][-1].text is not None

    def test_live_run_agent_with_images_in_tool_result(self, test_files_path: Path) -> None:

        def retrieve_image():
            return [
                TextContent("Here is the retrieved image."),
                ImageContent.from_file_path(test_files_path / "images" / "apple.jpg", size=(100, 100), detail="low"),
            ]

        image_retriever_tool = create_tool_from_function(
            name="retrieve_image",
            description="Tool to retrieve an image",
            function=retrieve_image,
            outputs_to_string={"raw_result": True},
        )

        agent = Agent(
            chat_generator=OpenAIResponsesChatGenerator(
                model="gpt-6-luna", generation_kwargs={"reasoning_effort": "none"}
            ),
            system_prompt="You are an Agent that can retrieve images and describe them.",
            tools=[image_retriever_tool],
        )

        user_message = ChatMessage.from_user("Retrieve the image and describe it in max 5 words.")
        result = agent.run(messages=[user_message])

        assert any(word in result["last_message"].text.lower() for word in ["apple", "fruit"])

    def test_live_run_agent_with_file_in_tool_result(self, test_files_path: Path) -> None:

        def retrieve_document():
            return [
                TextContent("Here is the retrieved document."),
                FileContent.from_file_path(test_files_path / "pdf" / "sample_pdf_3.pdf"),
            ]

        document_retriever_tool = create_tool_from_function(
            name="retrieve_document",
            description="Tool to retrieve a document",
            function=retrieve_document,
            outputs_to_string={"raw_result": True},
        )

        agent = Agent(
            chat_generator=OpenAIResponsesChatGenerator(
                model="gpt-5.6-luna", generation_kwargs={"reasoning": {"effort": "none"}}
            ),
            system_prompt="You are an Agent that can retrieve documents and answer questions about them.",
            tools=[document_retriever_tool],
        )

        user_message = ChatMessage.from_user(
            "Retrieve the document and tell me if it is a paper about LLMs. Respond with 'yes' or 'no' only."
        )
        result = agent.run(messages=[user_message])

        assert "no" in result["last_message"].text.lower()


def _mock_async_responses_stream(count: int) -> AsyncMock:
    """Return a mocked AsyncStream that yields *count* text delta events."""

    async def mock_event_generator():
        for i in range(count):
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=f"chunk{i}",
                item_id="item_1",
                logprobs=[],
                output_index=0,
                sequence_number=i,
                type="response.output_text.delta",
            )
            await asyncio.sleep(0.01)

    mock_stream = AsyncMock(spec=AsyncStream)
    mock_stream.__aiter__ = lambda _: mock_event_generator()
    return mock_stream


class TestOpenAIResponsesChatGeneratorAsync:
    async def test_warm_up_async_creates_async_client_with_expected_args(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            api_base_url="test-base-url",
            organization="test-organization",
            timeout=30,
            max_retries=5,
        )
        assert component.async_client is None

        await component.warm_up_async()

        assert isinstance(component.async_client, AsyncOpenAI)
        assert component.async_client.api_key == "test-api-key"
        assert component.async_client.organization == "test-organization"
        assert component.async_client.base_url == "test-base-url/"
        assert component.async_client.timeout == 30
        assert component.async_client.max_retries == 5

    @pytest.mark.asyncio
    async def test_run_async(self, openai_mock_async_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = await component.run_async([ChatMessage.from_user("What's the capital of France")])

        # check that the component returns the correct ChatMessage response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

    async def test_run_async_with_string_input(self, openai_mock_async_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = await component.run_async("What's the capital of France?")

        assert openai_mock_async_responses.call_args.kwargs["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "What's the capital of France?"}]}
        ]
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert isinstance(response["replies"][0], ChatMessage)

    async def test_run_async_with_generation_kwargs(self, openai_mock_async_responses: MagicMock) -> None:

        component = OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"), generation_kwargs={"max_output_tokens": 10, "temperature": 0.5}
        )
        await component.run_async(
            [ChatMessage.from_user("What's the capital of France")], generation_kwargs={"temperature": 0.9}
        )

        kwargs = openai_mock_async_responses.call_args.kwargs
        assert kwargs["temperature"] == 0.9
        assert kwargs["max_output_tokens"] == 10

    @pytest.mark.asyncio
    async def test_async_stream_closes_on_cancellation(self) -> None:
        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
        mock_stream = _mock_async_responses_stream(count=100)
        mock_stream.close = AsyncMock()

        received_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            received_chunks.append(chunk)

        task = asyncio.create_task(generator._handle_async_stream_response(mock_stream, streaming_callback))

        # trigger the task, process a few chunks, then cancel
        await asyncio.sleep(0.05)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        mock_stream.close.assert_awaited_once()

        # we received some chunks before cancellation but not all of them
        assert 0 < len(received_chunks) < 100

    @pytest.mark.asyncio
    async def test_async_stream_close_error_does_not_mask_cancellation(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.WARNING)
        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_stream = _mock_async_responses_stream(count=100)
        mock_stream.close = AsyncMock(side_effect=RuntimeError("close failed"))

        async def streaming_callback(chunk: StreamingChunk) -> None:
            pass

        task = asyncio.create_task(generator._handle_async_stream_response(mock_stream, streaming_callback))
        await asyncio.sleep(0.05)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        mock_stream.close.assert_awaited_once()
        assert "Failed to close the OpenAI Responses stream" in caplog.text
        assert "close failed" in caplog.text

    @pytest.mark.asyncio
    async def test_async_stream_closes_on_callback_error(self) -> None:
        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_stream = _mock_async_responses_stream(count=100)
        mock_stream.close = AsyncMock()
        received_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            received_chunks.append(chunk)
            raise ValueError("callback failed")

        with pytest.raises(ValueError, match="callback failed"):
            await generator._handle_async_stream_response(mock_stream, streaming_callback)

        mock_stream.close.assert_awaited_once()
        assert len(received_chunks) == 1

    @pytest.mark.asyncio
    async def test_async_stream_close_error_does_not_mask_callback_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_stream = _mock_async_responses_stream(count=100)
        mock_stream.close = AsyncMock(side_effect=RuntimeError("close failed"))

        async def streaming_callback(chunk: StreamingChunk) -> None:
            raise ValueError("callback failed")

        with pytest.raises(ValueError, match="callback failed"):
            await generator._handle_async_stream_response(mock_stream, streaming_callback)

        mock_stream.close.assert_awaited_once()
        assert "Failed to close the OpenAI Responses stream" in caplog.text

    @pytest.mark.asyncio
    async def test_async_stream_not_closed_again_after_completion(self) -> None:
        generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_stream = _mock_async_responses_stream(count=2)
        mock_stream.close = AsyncMock()
        received_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            received_chunks.append(chunk)

        replies = await generator._handle_async_stream_response(mock_stream, streaming_callback)

        assert [chunk.content for chunk in received_chunks] == ["chunk0", "chunk1"]
        assert len(replies) == 1
        assert replies[0].text == "chunk0chunk1"
        # The OpenAI SDK closes a fully consumed stream itself; we only close streams left open by an error.
        mock_stream.close.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    async def test_live_run_async(self) -> None:

        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = OpenAIResponsesChatGenerator(
            model="gpt-5.6-luna",
            generation_kwargs={"reasoning": {"effort": "none"}, "include": ["message.output_text.logprobs"]},
        )
        results = await component.run_async(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "paris" in message.text.lower()
        assert "gpt-5.6-luna" in message.meta["model"]
        assert message.meta["status"] == "completed"
        assert message.meta["usage"]["total_tokens"] > 0
        assert message.meta["id"] is not None
        assert message.meta["logprobs"] is not None


RESPONSE_PAYLOAD = {
    "id": "resp_123",
    "object": "response",
    "created_at": 1786704941,
    "status": "completed",
    "model": "gpt-5-mini",
    "output": [
        {
            "id": "msg_123",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Paris", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 17,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 10,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 27,
    },
}

RATE_LIMIT_HEADERS = {"x-ratelimit-remaining-requests": "4999", "x-ratelimit-remaining-tokens": "3999975"}

SERIALIZED_RESPONSE_USAGE = {
    "input_tokens": 17,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 10,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 27,
}

META_WITH_RATE_LIMIT_HEADERS = {
    "id": "resp_123",
    "created_at": 1786704941.0,
    "model": "gpt-5-mini",
    "object": "response",
    "status": "completed",
    "usage": SERIALIZED_RESPONSE_USAGE,
    "finish_reason": "stop",
    "rate_limit_headers": RATE_LIMIT_HEADERS,
}


def _mock_sync_responses_stream(count: int) -> MagicMock:
    """Return a mocked Stream that yields *count* text delta events."""
    events = [
        ResponseTextDeltaEvent(
            content_index=0,
            delta=f"chunk{i}",
            item_id="item_1",
            logprobs=[],
            output_index=0,
            sequence_number=i,
            type="response.output_text.delta",
        )
        for i in range(count)
    ]
    mock_stream = MagicMock()
    mock_stream.__iter__.return_value = iter(events)
    return mock_stream


def test_sync_stream_closes_on_callback_error() -> None:
    generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
    mock_stream = _mock_sync_responses_stream(count=5)
    received_chunks = []

    def streaming_callback(chunk: StreamingChunk) -> None:
        received_chunks.append(chunk)
        raise ValueError("callback failed")

    with pytest.raises(ValueError, match="callback failed"):
        generator._handle_stream_response(mock_stream, streaming_callback)

    mock_stream.close.assert_called_once()
    assert len(received_chunks) == 1


def test_sync_stream_closes_on_keyboard_interrupt() -> None:
    generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
    mock_stream = _mock_sync_responses_stream(count=5)
    received_chunks = []

    def streaming_callback(chunk: StreamingChunk) -> None:
        received_chunks.append(chunk)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generator._handle_stream_response(mock_stream, streaming_callback)

    mock_stream.close.assert_called_once()
    assert len(received_chunks) == 1


def test_sync_stream_close_error_does_not_mask_callback_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
    mock_stream = _mock_sync_responses_stream(count=5)
    mock_stream.close.side_effect = RuntimeError("close failed")

    def streaming_callback(chunk: StreamingChunk) -> None:
        raise ValueError("callback failed")

    with pytest.raises(ValueError, match="callback failed"):
        generator._handle_stream_response(mock_stream, streaming_callback)

    mock_stream.close.assert_called_once()
    assert "Failed to close the OpenAI Responses stream" in caplog.text
    assert "close failed" in caplog.text


def test_sync_stream_not_closed_again_after_completion() -> None:
    generator = OpenAIResponsesChatGenerator(api_key=Secret.from_token("test-api-key"))
    mock_stream = _mock_sync_responses_stream(count=2)
    received_chunks = []

    def streaming_callback(chunk: StreamingChunk) -> None:
        received_chunks.append(chunk)

    replies = generator._handle_stream_response(mock_stream, streaming_callback)

    assert [chunk.content for chunk in received_chunks] == ["chunk0", "chunk1"]
    assert len(replies) == 1
    assert replies[0].text == "chunk0chunk1"
    # The OpenAI SDK closes a fully consumed stream itself; we only close streams left open by an error.
    mock_stream.close.assert_not_called()


class TestRateLimitHeaders:
    @staticmethod
    def _generator(response: httpx.Response, **kwargs: Any) -> OpenAIResponsesChatGenerator:
        return OpenAIResponsesChatGenerator(
            api_key=Secret.from_token("fake-api-key"),
            http_client_kwargs={"transport": httpx.MockTransport(lambda _: response)},
            **kwargs,
        )

    def test_not_included_by_default(self) -> None:
        response = httpx.Response(200, json=RESPONSE_PAYLOAD, headers=RATE_LIMIT_HEADERS)
        result = self._generator(response).run("What's the capital of France?")

        assert result["replies"][0].text == "Paris"
        assert "rate_limit_headers" not in result["replies"][0].meta

    def test_included_in_meta(self) -> None:
        response = httpx.Response(200, json=RESPONSE_PAYLOAD, headers=RATE_LIMIT_HEADERS)
        result = self._generator(response, include_rate_limit_headers=True).run("What's the capital of France?")

        assert result["replies"][0].text == "Paris"
        assert result["replies"][0].meta == META_WITH_RATE_LIMIT_HEADERS

    def test_included_in_meta_when_streaming(self) -> None:
        events = [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_123",
                "output_index": 0,
                "content_index": 0,
                "delta": "Paris",
                "sequence_number": 0,
            },
            {"type": "response.completed", "response": RESPONSE_PAYLOAD, "sequence_number": 1},
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
        response = httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream", **RATE_LIMIT_HEADERS}
        )
        streamed: list[StreamingChunk] = []
        generator = self._generator(response, include_rate_limit_headers=True, streaming_callback=streamed.append)
        result = generator.run("What's the capital of France?")

        assert all("rate_limit_headers" not in chunk.meta for chunk in streamed)
        assert result["replies"][0].text == "Paris"
        assert result["replies"][0].meta == {**META_WITH_RATE_LIMIT_HEADERS, "completion_start_time": ANY}

    async def test_included_in_meta_run_async(self) -> None:
        response = httpx.Response(200, json=RESPONSE_PAYLOAD, headers=RATE_LIMIT_HEADERS)
        generator = self._generator(response, include_rate_limit_headers=True)
        result = await generator.run_async("What's the capital of France?")

        assert result["replies"][0].text == "Paris"
        assert result["replies"][0].meta == META_WITH_RATE_LIMIT_HEADERS
