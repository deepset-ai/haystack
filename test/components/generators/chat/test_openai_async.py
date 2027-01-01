# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
import os
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import AsyncOpenAI, AsyncStream, OpenAIError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    chat_completion_chunk,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_function_tool_call import Function
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage, PromptTokensDetails

from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, StreamingChunk, ToolCall
from haystack.tools import Tool
from haystack.utils.auth import Secret


@pytest.fixture
def chat_messages():
    return [
        ChatMessage.from_system("You are a helpful assistant"),
        ChatMessage.from_user("What's the capital of France"),
    ]


@pytest.fixture
def mock_chat_completion_chunk_with_tools(openai_mock_stream_async):
    """
    Mock the OpenAI API completion chunk response and reuse it for tests
    """

    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create", new_callable=AsyncMock
    ) as mock_chat_completion_create:
        completion = ChatCompletionChunk(
            id="foo",
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[
                chat_completion_chunk.Choice(
                    finish_reason="tool_calls",
                    logprobs=None,
                    index=0,
                    delta=chat_completion_chunk.ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            chat_completion_chunk.ChoiceDeltaToolCall(
                                index=0,
                                id="123",
                                type="function",
                                function=chat_completion_chunk.ChoiceDeltaToolCallFunction(
                                    name="weather", arguments='{"city": "Paris"}'
                                ),
                            )
                        ],
                    ),
                )
            ],
            created=int(datetime.now().timestamp()),
            usage=None,
        )
        mock_chat_completion_create.return_value = openai_mock_stream_async(completion)
        yield mock_chat_completion_create


@pytest.fixture
def tools():
    tool_parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tool = Tool(
        name="weather",
        description="useful to determine the weather in a given location",
        parameters=tool_parameters,
        function=lambda x: x,
    )
    return [tool]


class TestOpenAIChatGeneratorAsync:
    async def test_warm_up_async_should_create_async_client_with_same_args(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            api_base_url="test-base-url",
            organization="test-organization",
            timeout=30,
            max_retries=5,
        )
        await component.warm_up_async()

        assert isinstance(component.async_client, AsyncOpenAI)
        assert component.async_client.api_key == "test-api-key"
        assert component.async_client.organization == "test-organization"
        assert component.async_client.base_url == "test-base-url/"
        assert component.async_client.timeout == 30
        assert component.async_client.max_retries == 5

    async def test_http_client_kwargs_are_used_for_requests(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        requests: list[httpx.Request] = []
        # trimmed capture of a real /chat/completions response
        completion = {
            "id": "chatcmpl-ECjrZ3klFGP0kTdMQgSCTPnNr0z87",
            "object": "chat.completion",
            "created": 1786704941,
            "model": "gpt-5-mini-2025-08-07",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 10, "total_tokens": 27},
        }

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=completion)

        component = OpenAIChatGenerator(
            http_client_kwargs={
                "transport": httpx.MockTransport(handler),
                "cookies": {"session": "abc"},
                "follow_redirects": False,
            }
        )
        result = await component.run_async("What's the capital of France?")

        assert len(requests) == 1
        assert requests[0].headers["cookie"] == "session=abc"
        assert result["replies"][0].text == "Paris"
        assert component.async_client is not None
        assert component.async_client._client.follow_redirects is False

    async def test_rate_limit_headers_included_in_meta(self) -> None:
        rate_limit_headers = {"x-ratelimit-remaining-requests": "4999", "x-ratelimit-remaining-tokens": "3999975"}
        completion = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1786704941,
            "model": "gpt-5-mini-2025-08-07",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 10, "total_tokens": 27},
        }

        async def handler(request: httpx.Request) -> httpx.Response:  # noqa: RUF029
            return httpx.Response(200, json=completion, headers={**rate_limit_headers, "x-request-id": "req_123"})

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("fake-api-key"),
            http_client_kwargs={"transport": httpx.MockTransport(handler)},
            include_rate_limit_headers=True,
        )
        result = await component.run_async("What's the capital of France?")

        assert result["replies"][0].text == "Paris"
        assert result["replies"][0].meta == {
            "model": "gpt-5-mini-2025-08-07",
            "index": 0,
            "finish_reason": "stop",
            "usage": {
                "completion_tokens": 10,
                "prompt_tokens": 17,
                "total_tokens": 27,
                "completion_tokens_details": None,
                "prompt_tokens_details": None,
            },
            "rate_limit_headers": rate_limit_headers,
        }

    async def test_rate_limit_headers_included_in_meta_when_streaming(self) -> None:
        rate_limit_headers = {"x-ratelimit-remaining-requests": "4999", "x-ratelimit-remaining-tokens": "3999975"}
        chunk = {"id": "chatcmpl-123", "object": "chat.completion.chunk", "created": 1786704941, "model": "gpt-5-mini"}
        body = (
            f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': {'content': 'Paris'}}]})}\n\n"
            f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            "data: [DONE]\n\n"
        )

        async def handler(request: httpx.Request) -> httpx.Response:  # noqa: RUF029
            return httpx.Response(
                200, content=body.encode(), headers={"content-type": "text/event-stream", **rate_limit_headers}
            )

        streamed: list[StreamingChunk] = []

        async def callback(chunk: StreamingChunk) -> None:  # noqa: RUF029
            streamed.append(chunk)

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("fake-api-key"),
            http_client_kwargs={"transport": httpx.MockTransport(handler)},
            streaming_callback=callback,
            include_rate_limit_headers=True,
        )
        result = await component.run_async("What's the capital of France?")

        assert [c.content for c in streamed] == ["Paris", ""]
        assert all("rate_limit_headers" not in c.meta for c in streamed)
        assert result["replies"][0].text == "Paris"
        meta = result["replies"][0].meta
        completion_start_time = meta.pop("completion_start_time")
        assert isinstance(completion_start_time, str)
        assert meta == {
            "model": "gpt-5-mini",
            "index": 0,
            "finish_reason": "stop",
            "usage": None,
            "rate_limit_headers": rate_limit_headers,
        }

    @pytest.mark.asyncio
    async def test_run_async(
        self, chat_messages: list[ChatMessage], openai_mock_async_chat_completion: MagicMock
    ) -> None:

        component = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = await component.run_async(chat_messages)

        # check that the component returns the correct ChatMessage response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

    async def test_run_async_with_string_input(self, openai_mock_async_chat_completion: MagicMock) -> None:

        component = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = await component.run_async("What's the capital of France?")

        _, kwargs = openai_mock_async_chat_completion.call_args
        assert kwargs["messages"] == [{"role": "user", "content": "What's the capital of France?"}]

        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert isinstance(response["replies"][0], ChatMessage)

    @pytest.mark.asyncio
    async def test_run_with_params_async(
        self, chat_messages: list[ChatMessage], openai_mock_async_chat_completion: MagicMock
    ) -> None:

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            generation_kwargs={"max_completion_tokens": 10, "temperature": 0.5},
        )
        response = await component.run_async(chat_messages)

        # check that the component calls the OpenAI API with the correct parameters
        _, kwargs = openai_mock_async_chat_completion.call_args
        assert kwargs["max_completion_tokens"] == 10
        assert kwargs["temperature"] == 0.5

        # check that the tools are not passed to the OpenAI API (the generator is initialized without tools)
        assert "tools" not in kwargs

        # check that the component returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

    @pytest.mark.asyncio
    async def test_run_with_generation_kwargs_async(
        self, chat_messages: list[ChatMessage], openai_mock_async_chat_completion: MagicMock
    ) -> None:

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            generation_kwargs={"max_completion_tokens": 10, "temperature": 0.5},
        )
        await component.run_async(chat_messages, generation_kwargs={"temperature": 0.9})

        _, kwargs = openai_mock_async_chat_completion.call_args
        assert kwargs["temperature"] == 0.9
        assert kwargs["max_completion_tokens"] == 10

    @pytest.mark.asyncio
    async def test_run_with_params_streaming_async(
        self, chat_messages: list[ChatMessage], openai_mock_async_chat_completion_chunk: MagicMock
    ) -> None:

        streaming_callback_called = False

        async def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"), streaming_callback=streaming_callback
        )
        response = await component.run_async(chat_messages)

        # check we called the streaming callback
        assert streaming_callback_called

        # check that the component still returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]
        assert response["replies"][0].text is not None
        assert "Hello" in response["replies"][0].text  # see openai_mock_chat_completion_chunk

    @pytest.mark.asyncio
    async def test_run_with_streaming_callback_in_run_method_async(
        self, chat_messages: list[ChatMessage], openai_mock_async_chat_completion_chunk: MagicMock
    ) -> None:

        streaming_callback_called = False

        async def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        component = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"))
        response = await component.run_async(chat_messages, streaming_callback=streaming_callback)

        # check we called the streaming callback
        assert streaming_callback_called

        # check that the component still returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]
        assert response["replies"][0].text is not None
        assert "Hello" in response["replies"][0].text  # see openai_mock_chat_completion_chunk

    @pytest.mark.asyncio
    async def test_run_with_tools_async(self, tools: list[Tool]) -> None:

        with patch(
            "openai.resources.chat.completions.AsyncCompletions.create", new_callable=AsyncMock
        ) as mock_chat_completion_create:
            completion = ChatCompletion(
                id="foo",
                model="gpt-4",
                object="chat.completion",
                choices=[
                    Choice(
                        finish_reason="tool_calls",
                        logprobs=None,
                        index=0,
                        message=ChatCompletionMessage(
                            role="assistant",
                            tool_calls=[
                                ChatCompletionMessageFunctionToolCall(
                                    id="123",
                                    type="function",
                                    function=Function(name="weather", arguments='{"city": "Paris"}'),
                                )
                            ],
                        ),
                    )
                ],
                created=int(datetime.now().timestamp()),
                usage=CompletionUsage(
                    completion_tokens=40,
                    prompt_tokens=57,
                    total_tokens=97,
                    completion_tokens_details=CompletionTokensDetails(
                        accepted_prediction_tokens=0, audio_tokens=0, reasoning_tokens=0, rejected_prediction_tokens=0
                    ),
                    prompt_tokens_details=PromptTokensDetails(audio_tokens=0, cached_tokens=0),
                ),
            )

            mock_chat_completion_create.return_value = completion

            component = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"), tools=tools, tools_strict=True)
            response = await component.run_async([ChatMessage.from_user("What's the weather like in Paris?")])

        # ensure that the tools are passed to the OpenAI API
        function_spec = {**tools[0].tool_spec}
        function_spec["strict"] = True
        function_spec["parameters"]["additionalProperties"] = False
        assert mock_chat_completion_create.call_args[1]["tools"] == [{"type": "function", "function": function_spec}]

        assert len(response["replies"]) == 1
        message = response["replies"][0]

        assert not message.texts
        assert not message.text

        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}
        assert message.meta["finish_reason"] == "tool_calls"
        assert message.meta["usage"]["completion_tokens"] == 40

    @pytest.mark.asyncio
    async def test_run_with_tools_streaming_async(
        self, mock_chat_completion_chunk_with_tools: Any, tools: list[Tool]
    ) -> None:

        streaming_callback_called = False

        async def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        component = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"), streaming_callback=streaming_callback
        )
        chat_messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        response = await component.run_async(chat_messages, tools=tools)

        # check we called the streaming callback
        assert streaming_callback_called

        # check that the component still returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

        message = response["replies"][0]

        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}
        assert message.meta["finish_reason"] == "tool_calls"

    @pytest.mark.asyncio
    async def test_async_stream_closes_on_callback_error(
        self, openai_mock_async_chat_completion_chunk: MagicMock
    ) -> None:
        generator = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"))
        stream = openai_mock_async_chat_completion_chunk.return_value
        stream.close = AsyncMock()
        error = ValueError("callback failed")

        with pytest.raises(ValueError, match="callback failed") as exc_info:
            await generator._handle_async_stream_response(chat_completion=stream, callback=AsyncMock(side_effect=error))

        assert exc_info.value is error
        stream.close.assert_awaited_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close_error", [None, RuntimeError("close failed")], ids=["success", "close_error"])
    async def test_async_stream_closes_on_cancellation(
        self, monkeypatch: pytest.MonkeyPatch, close_error: RuntimeError | None
    ) -> None:

        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        generator = OpenAIChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            api_base_url="test-base-url",
            organization="test-organization",
            timeout=30,
            max_retries=5,
        )

        # mocked the async stream that will be passed to the _handle_async_stream_response() method
        mock_stream = AsyncMock(spec=AsyncStream)
        mock_stream.close = AsyncMock(side_effect=close_error)

        async def mock_chunk_generator():
            for i in range(10):
                yield MagicMock(
                    choices=[
                        MagicMock(
                            index=0,
                            delta=MagicMock(content=f"chunk{i}", role=None, tool_calls=None),
                            finish_reason=None,
                            logprobs=None,
                        )
                    ],
                    model="gpt-4",
                    usage=None,
                )
                await asyncio.sleep(0.005)  # delay between chunks

        mock_stream.__aiter__ = lambda _: mock_chunk_generator()

        received_chunks = []

        async def test_callback(chunk: StreamingChunk) -> None:

            received_chunks.append(chunk)

        # the task that will be cancelled
        task = asyncio.create_task(generator._handle_async_stream_response(mock_stream, test_callback))

        # trigger the task, process a few chunks, then cancel
        await asyncio.sleep(0.01)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        mock_stream.close.assert_awaited_once()

        # we received some chunks before cancellation but not all of them
        assert len(received_chunks) > 0
        assert len(received_chunks) < 10

    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_async(self) -> None:

        component = OpenAIChatGenerator(model="gpt-5.6-luna", generation_kwargs={"reasoning_effort": "none", "n": 1})
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        results = await component.run_async(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "Paris" in message.text
        assert message.meta["model"]
        assert message.meta["finish_reason"] == "stop"
        # Close async client; suppress RuntimeError if the event loop is already closed
        with contextlib.suppress(RuntimeError):
            assert component.async_client is not None
            await component.async_client.close()

    @pytest.mark.asyncio
    async def test_run_with_wrong_model_async(self) -> None:

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = OpenAIError("Invalid model name")

        generator = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"), model="something-obviously-wrong")

        generator.async_client = mock_client

        with pytest.raises(OpenAIError):
            await generator.run_async([ChatMessage.from_user("irrelevant")])

    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_streaming_async(self) -> None:

        counter = 0
        responses = ""

        async def callback(chunk: StreamingChunk) -> None:
            nonlocal counter
            nonlocal responses
            counter += 1
            responses += chunk.content if chunk.content else ""

        component = OpenAIChatGenerator(
            model="gpt-5.6-luna",
            generation_kwargs={"reasoning_effort": "none", "stream_options": {"include_usage": True}},
            streaming_callback=callback,
        )
        results = await component.run_async([ChatMessage.from_user("What's the capital of France?")])

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.text is not None
        assert "Paris" in message.text

        assert message.meta["model"]
        assert message.meta["finish_reason"] == "stop"

        assert counter > 1
        assert "Paris" in responses

        # check that the completion_start_time is set and valid ISO format
        assert "completion_start_time" in message.meta
        assert datetime.fromisoformat(message.meta["completion_start_time"]) <= datetime.now()

        assert isinstance(message.meta["usage"], dict)
        assert message.meta["usage"]["prompt_tokens"] > 0
        assert message.meta["usage"]["completion_tokens"] > 0
        assert message.meta["usage"]["total_tokens"] > 0

        # Close async client; suppress RuntimeError if the event loop is already closed
        with contextlib.suppress(RuntimeError):
            assert component.async_client is not None
            await component.async_client.close()

    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_with_tools_async(self, tools: list[Tool]) -> None:

        component = OpenAIChatGenerator(
            model="gpt-5.6-luna", generation_kwargs={"reasoning_effort": "none"}, tools=tools
        )
        chat_messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        results = await component.run_async(chat_messages)
        assert len(results["replies"]) == 1
        message = results["replies"][0]

        assert not message.texts
        assert not message.text
        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name == "weather"
        # Check that Paris is in the city argument (case-insensitive, allowing for variations like "Paris, France")
        assert "paris" in tool_call.arguments["city"].lower()
        assert message.meta["finish_reason"] == "tool_calls"

        # Close async client; suppress RuntimeError if the event loop is already closed
        with contextlib.suppress(RuntimeError):
            assert component.async_client is not None
            await component.async_client.close()

    @pytest.mark.asyncio
    async def test_run_with_wrapped_stream_simulation_async(
        self, chat_messages: list[ChatMessage], openai_mock_stream_async: MagicMock
    ) -> None:

        streaming_callback_called = False

        async def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True
            assert isinstance(chunk, StreamingChunk)

        chunk = ChatCompletionChunk(
            id="id",
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[chat_completion_chunk.Choice(index=0, delta=chat_completion_chunk.ChoiceDelta(content="Hello"))],
            created=int(datetime.now().timestamp()),
        )

        # Here we wrap the OpenAI async stream in an AsyncMock
        # This is to simulate the behavior of some tools like Weave (https://github.com/wandb/weave)
        # which wrap the OpenAI async stream in their own stream
        wrapped_openai_async_stream = AsyncMock()
        wrapped_openai_async_stream.__aiter__.return_value = iter([chunk])

        component = OpenAIChatGenerator(api_key=Secret.from_token("test-api-key"))
        await component.warm_up_async()

        # Patch the async client's create method
        assert component.async_client is not None
        with patch.object(
            component.async_client.chat.completions,
            "create",
            return_value=wrapped_openai_async_stream,
            new_callable=AsyncMock,
        ) as mock_create:
            response = await component.run_async(chat_messages, streaming_callback=streaming_callback)

            mock_create.assert_called_once()
            assert streaming_callback_called
            assert "replies" in response
            assert response["replies"][0].text is not None
            assert "Hello" in response["replies"][0].text
