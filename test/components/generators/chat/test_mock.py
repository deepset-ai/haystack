# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
from collections.abc import Callable

import pytest

from haystack import Pipeline
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, StreamingChunk, ToolCall
from haystack.tools import Tool


def _add(a: float, b: float) -> float:
    return a + b


ADD_TOOL = Tool(
    name="add",
    description="Add two numbers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
    function=_add,
)


def _exclaim(messages: list[ChatMessage]) -> str:
    """Module-level response function (returns a string) used to test `response_fn` and its serialization."""
    return f"{messages[-1].text}!"


def _assistant_reply(messages: list[ChatMessage]) -> ChatMessage:
    """Module-level response function that returns a full ChatMessage."""
    return ChatMessage.from_assistant("canned message")


def _call_first_tool(messages: list[ChatMessage], tools: "list[Tool] | None") -> ChatMessage:
    """
    Tool-aware response function: builds a tool call from the runtime tool schema passed to run().

    Its `tools` annotation is deferred (a string) to check that tool-awareness detection does not resolve annotations.
    """
    if not tools:
        return ChatMessage.from_assistant("no tools available")
    tool = tools[0]
    argument = next(iter(tool.parameters["properties"]))
    return ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name=tool.name, arguments={argument: 1})])


async def _async_exclaim(messages: list[ChatMessage]) -> str:
    """Coroutine response function used to test async `response_fn` support and its serialization."""
    await asyncio.sleep(0)
    return f"{messages[-1].text}!"


async def _async_call_first_tool(messages: list[ChatMessage], tools: "list[Tool] | None") -> ChatMessage:
    """Tool-aware coroutine response function."""
    await asyncio.sleep(0)
    return _call_first_tool(messages, tools)


def _noop_callback(chunk: StreamingChunk) -> None:
    """Module-level streaming callback used to test init-level callback serialization."""


class TestMockChatGenerator:
    @pytest.mark.parametrize(
        ("args", "kwargs", "exception", "match"),
        [
            (("a",), {"response_fn": _exclaim}, ValueError, "either 'responses' or 'response_fn'"),
            (([],), {}, ValueError, "must not be an empty list"),
            ((123,), {}, TypeError, "must be a string, ChatMessage, or a sequence"),
            (([123],), {}, TypeError, "Each response must be a string or ChatMessage"),
            ((ChatMessage.from_user("hi"),), {}, ValueError, "must have the 'assistant' role"),
            ((), {"delay": -1}, ValueError, "'delay' must be zero or greater"),
        ],
    )
    def test_init_rejects_invalid_config(
        self, args: tuple, kwargs: dict, exception: type[Exception], match: str
    ) -> None:

        with pytest.raises(exception, match=match):
            MockChatGenerator(*args, **kwargs)

    def test_fixed_response(self) -> None:

        gen = MockChatGenerator("the same answer")
        for _ in range(3):
            result = gen.run([ChatMessage.from_user("anything")])
            assert result["replies"][0].text == "the same answer"

    def test_cycling_responses(self) -> None:

        # a mix of strings and ChatMessage objects, returned in order and wrapping around
        gen = MockChatGenerator(["one", ChatMessage.from_assistant("two"), "three"])
        texts = [gen.run([ChatMessage.from_user("hi")])["replies"][0].text for _ in range(4)]
        assert texts == ["one", "two", "three", "one"]

    @pytest.mark.parametrize(
        ("messages", "expected"),
        [
            (
                [ChatMessage.from_system("sys"), ChatMessage.from_user("first"), ChatMessage.from_user("second")],
                "second",
            ),
            ([ChatMessage.from_system("only system")], "only system"),  # falls back to the last message with text
            ([], None),  # nothing to echo
        ],
    )
    def test_echo_default(self, messages: list[ChatMessage], expected: str | None) -> None:

        replies = MockChatGenerator().run(messages)["replies"]
        if expected is None:
            assert replies == []
        else:
            assert replies[0].text == expected

    @pytest.mark.parametrize(("fn", "expected"), [(_exclaim, "hello!"), (_assistant_reply, "canned message")])
    def test_response_fn(self, fn: Callable, expected: str | None) -> None:

        result = MockChatGenerator(response_fn=fn).run([ChatMessage.from_user("hello")])
        assert result["replies"][0].text == expected

    @pytest.mark.parametrize(
        ("fn", "exception", "match"),
        [
            (lambda messages: 123, TypeError, "must return a string or ChatMessage"),
            (lambda messages: ChatMessage.from_user("nope"), ValueError, "must return an assistant ChatMessage"),
        ],
    )
    def test_response_fn_invalid_return_raises(self, fn: Callable, exception: type[Exception], match: str) -> None:

        with pytest.raises(exception, match=match):
            MockChatGenerator(response_fn=fn).run([ChatMessage.from_user("hi")])

    def test_string_input_is_normalized(self) -> None:

        gen = MockChatGenerator(response_fn=_exclaim)
        assert gen.run("plain string")["replies"][0].text == "plain string!"

    def test_response_fn_receives_tools(self) -> None:

        # a response_fn taking a second argument builds a tool call from the tool schema passed to run()
        gen = MockChatGenerator(response_fn=_call_first_tool)
        reply = gen.run([ChatMessage.from_user("add 2 and 3")], tools=[ADD_TOOL])["replies"][0]
        assert reply.tool_calls == [ToolCall(tool_name="add", arguments={"a": 1})]
        # the same response_fn is still called when no tools are passed; it receives None
        assert gen.run([ChatMessage.from_user("hi")])["replies"][0].text == "no tools available"

    def test_messages_only_response_fn_ignores_tools(self) -> None:

        # passing tools to run() must not break a response_fn that only accepts the messages
        gen = MockChatGenerator(response_fn=_exclaim)
        assert gen.run([ChatMessage.from_user("hi")], tools=[ADD_TOOL])["replies"][0].text == "hi!"

    async def test_response_fn_receives_tools_async(self) -> None:

        gen = MockChatGenerator(response_fn=_call_first_tool)
        result = await gen.run_async([ChatMessage.from_user("add")], tools=[ADD_TOOL])
        assert result["replies"][0].tool_calls == [ToolCall(tool_name="add", arguments={"a": 1})]

    async def test_async_response_fn_in_run_async(self) -> None:

        result = await MockChatGenerator(response_fn=_async_exclaim).run_async([ChatMessage.from_user("hello")])
        assert result["replies"][0].text == "hello!"

        # a tool-aware coroutine also receives the tools passed to run_async()
        gen = MockChatGenerator(response_fn=_async_call_first_tool)
        result = await gen.run_async([ChatMessage.from_user("add")], tools=[ADD_TOOL])
        assert result["replies"][0].tool_calls == [ToolCall(tool_name="add", arguments={"a": 1})]

    def test_async_response_fn_in_run_raises(self) -> None:

        gen = MockChatGenerator(response_fn=_async_exclaim)
        with pytest.raises(
            ValueError,
            match=r"^'response_fn' returned an awaitable and can only be used with run_async\(\); "
            r"pass a synchronous function to use run\(\)\.$",
        ):
            gen.run([ChatMessage.from_user("hi")])

    async def test_async_callable_instance_response_fn(self) -> None:

        # `async def __call__` returns an awaitable without the instance being a coroutine function
        class _AsyncExclaim:
            async def __call__(self, messages: list[ChatMessage]) -> str:
                return f"{messages[-1].text}!"

        gen = MockChatGenerator(response_fn=_AsyncExclaim())
        result = await gen.run_async([ChatMessage.from_user("hi")])
        assert result["replies"][0].text == "hi!"
        with pytest.raises(ValueError, match="can only be used with run_async"):
            gen.run([ChatMessage.from_user("hi")])

    async def test_async_response_fn_does_not_block_event_loop(self) -> None:

        # concurrent run_async() calls overlap their awaited latency instead of running one after another
        in_flight = 0
        max_in_flight = 0

        async def slow_reply(messages: list[ChatMessage]) -> str:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return "slow"

        gen = MockChatGenerator(response_fn=slow_reply)
        results = await asyncio.gather(*(gen.run_async([ChatMessage.from_user("hi")]) for _ in range(10)))
        assert [result["replies"][0].text for result in results] == ["slow"] * 10
        assert max_in_flight > 1  # a blocked event loop would finish each call before starting the next

    async def test_async_response_fn_serialization_roundtrip(self) -> None:

        data = MockChatGenerator(response_fn=_async_exclaim).to_dict()
        restored = MockChatGenerator.from_dict(data)
        assert restored.to_dict() == data
        assert (await restored.run_async([ChatMessage.from_user("hi")]))["replies"][0].text == "hi!"

    def test_delay_waits_before_the_first_chunk(self, monkeypatch: pytest.MonkeyPatch) -> None:

        events: list[object] = []
        monkeypatch.setattr("time.sleep", events.append)
        gen = MockChatGenerator("hello", delay=0.5)
        result = gen.run([ChatMessage.from_user("hi")], streaming_callback=events.append)
        assert result["replies"][0].text == "hello"
        assert events[0] == 0.5
        assert all(isinstance(event, StreamingChunk) for event in events[1:])

    async def test_delay_does_not_block_event_loop(self) -> None:

        # concurrent run_async() calls overlap their delays instead of running one after another
        in_flight = 0
        max_in_flight = 0
        gen = MockChatGenerator("slow", delay=0.01)

        async def call() -> str | None:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            result = await gen.run_async([ChatMessage.from_user("hi")])
            in_flight -= 1
            return result["replies"][0].text

        assert await asyncio.gather(*(call() for _ in range(10))) == ["slow"] * 10
        assert max_in_flight > 1  # a blocking wait would finish each call before starting the next

    async def test_zero_delay_does_not_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:

        def fail(*_: object) -> None:
            raise AssertionError("no wait expected")

        monkeypatch.setattr("time.sleep", fail)
        monkeypatch.setattr("asyncio.sleep", fail)
        gen = MockChatGenerator("hello")
        assert gen.run([ChatMessage.from_user("hi")])["replies"][0].text == "hello"
        assert (await gen.run_async([ChatMessage.from_user("hi")]))["replies"][0].text == "hello"

    def test_tool_call_response(self) -> None:

        tool_call = ToolCall(tool_name="search", arguments={"query": "Haystack"})
        gen = MockChatGenerator(ChatMessage.from_assistant(tool_calls=[tool_call]))
        reply = gen.run([ChatMessage.from_user("search for Haystack")])["replies"][0]
        assert reply.tool_calls == [tool_call]
        assert reply.meta["finish_reason"] == "tool_calls"

    def test_meta_defaults(self) -> None:

        meta = MockChatGenerator("hello world").run([ChatMessage.from_user("a b c")])["replies"][0].meta
        assert meta["model"] == "mock-model"
        assert meta["finish_reason"] == "stop"
        assert meta["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    def test_meta_merging_precedence(self) -> None:

        # init meta overrides defaults; per-response meta overrides init meta
        response = ChatMessage.from_assistant("hi", meta={"custom": "from-response", "finish_reason": "length"})
        gen = MockChatGenerator(response, model="custom-model", meta={"custom": "from-init", "extra": "init"})
        meta = gen.run([ChatMessage.from_user("x")])["replies"][0].meta
        assert meta["model"] == "custom-model"
        assert meta["custom"] == "from-response"
        assert meta["finish_reason"] == "length"
        assert meta["extra"] == "init"

    def test_does_not_mutate_stored_responses(self) -> None:

        gen = MockChatGenerator("hello")
        gen.run([ChatMessage.from_user("a b")])
        responses = gen._responses
        assert responses
        assert responses[0].meta == {}

    async def test_run_async(self) -> None:

        gen = MockChatGenerator(["one", "two"])
        assert (await gen.run_async([ChatMessage.from_user("hi")]))["replies"][0].text == "one"
        assert (await gen.run_async([ChatMessage.from_user("hi")]))["replies"][0].text == "two"
        # echo mode with empty input returns no replies (async path)
        assert (await MockChatGenerator().run_async([]))["replies"] == []

    def test_streaming_callback_sync(self) -> None:

        chunks: list[StreamingChunk] = []
        result = MockChatGenerator("hello there friend").run(
            [ChatMessage.from_user("hi")], streaming_callback=chunks.append
        )
        assert "".join(chunk.content for chunk in chunks) == "hello there friend"
        assert chunks[0].start is True
        assert chunks[-1].finish_reason == "stop"
        # the returned reply matches the predefined response
        assert result["replies"][0].text == "hello there friend"

    @pytest.mark.parametrize("reply_text", ["\n\nhello there", "  indented reply\n", "   "])
    def test_streamed_chunks_join_back_into_the_reply(self, reply_text: str) -> None:
        """Chunks must concatenate to the reply that run() returns."""

        chunks: list[StreamingChunk] = []
        result = MockChatGenerator(reply_text).run([ChatMessage.from_user("hi")], streaming_callback=chunks.append)

        assert result["replies"][0].text == reply_text
        assert "".join(chunk.content for chunk in chunks) == reply_text
        assert chunks[0].start is True
        assert chunks[-1].finish_reason == "stop"

    def test_run_signature_matches_openai_order(self) -> None:

        # run()/run_async() must mirror OpenAIChatGenerator's parameter order so the mock is a positional drop-in.
        expected = [
            ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ("messages", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ("streaming_callback", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ("generation_kwargs", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ("tools", inspect.Parameter.KEYWORD_ONLY),
            ("tools_strict", inspect.Parameter.KEYWORD_ONLY),
        ]
        for method in ("run", "run_async"):
            params = list(inspect.signature(getattr(MockChatGenerator, method)).parameters.values())
            assert [(p.name, p.kind) for p in params] == expected

        # passing the callback as the 2nd positional arg must be treated as streaming_callback, not generation_kwargs
        chunks: list[StreamingChunk] = []
        MockChatGenerator("hi").run([ChatMessage.from_user("x")], chunks.append)
        assert chunks

    async def test_streaming_callback_async(self) -> None:

        chunks: list[StreamingChunk] = []

        async def callback(chunk: StreamingChunk) -> None:
            chunks.append(chunk)

        await MockChatGenerator("hello world").run_async([ChatMessage.from_user("hi")], streaming_callback=callback)
        assert "".join(chunk.content for chunk in chunks) == "hello world"
        assert chunks[-1].finish_reason == "stop"

    def test_streaming_empty_reply(self) -> None:

        chunks: list[StreamingChunk] = []
        MockChatGenerator("").run([ChatMessage.from_user("hi")], streaming_callback=chunks.append)
        assert chunks[-1].finish_reason == "stop"

    def test_streaming_callback_with_tool_call(self) -> None:

        chunks: list[StreamingChunk] = []
        tool_call = ToolCall(tool_name="search", arguments={"query": "x"})
        gen = MockChatGenerator(ChatMessage.from_assistant(tool_calls=[tool_call]))
        gen.run([ChatMessage.from_user("hi")], streaming_callback=chunks.append)
        assert any(chunk.tool_calls for chunk in chunks)
        assert chunks[-1].finish_reason == "tool_calls"

    @pytest.mark.parametrize(
        "generator",
        [
            MockChatGenerator(["a", ChatMessage.from_assistant("b")], model="m", meta={"k": "v"}),
            MockChatGenerator(response_fn=_exclaim),
            MockChatGenerator(),  # echo mode
            MockChatGenerator("hi", streaming_callback=_noop_callback),  # serialized init-level callback
            MockChatGenerator("hi", delay=0.01),
        ],
        ids=["responses", "response_fn", "echo", "streaming_callback", "delay"],
    )
    def test_serialization_roundtrip(self, generator: MockChatGenerator) -> None:

        data = generator.to_dict()
        restored = MockChatGenerator.from_dict(data)
        assert isinstance(restored, MockChatGenerator)
        assert data == generator.to_dict()
        assert restored.delay == generator.delay
        restored_again = MockChatGenerator.from_dict(data)
        # behavior is preserved across the roundtrip
        messages = [ChatMessage.from_user("hi")]
        expected = generator.run(messages)["replies"][0].text
        assert restored.run(messages)["replies"][0].text == expected
        assert restored_again.run(messages)["replies"][0].text == expected

    def test_in_pipeline(self) -> None:

        pipeline = Pipeline()
        pipeline.add_component("generator", MockChatGenerator("from the pipeline"))
        restored = Pipeline.from_dict(pipeline.to_dict())
        result = restored.run({"generator": {"messages": [ChatMessage.from_user("hi")]}})
        assert result["generator"]["replies"][0].text == "from the pipeline"
