# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import datetime
import functools
import gc
import json
import threading
import time
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from haystack import Document, component
from haystack.components.agents.state import State
from haystack.components.agents.tool_calling import (
    ToolNotFoundException,
    _build_tool_result_message,
    _inject_state_args,
    _merge_tool_outputs_into_state,
    _process_tool_output,
    _result_to_string,
    _run_tool,
    _run_tool_async,
    _schedule_tool_calls,
    _ThreadSafeStreamingCallback,
    _validate_and_prepare_tools,
)
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.generators.chat.mock import MockChatGenerator
from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    ImageContent,
    StreamingCallbackT,
    StreamingChunk,
    TextContent,
    ToolCall,
    ToolCallResult,
)
from haystack.tools import ComponentTool, Tool, Toolset
from haystack.tools.errors import ToolInvocationError


def weather_function(location):
    weather_info = {
        "Berlin": {"weather": "mostly sunny", "temperature": 7, "unit": "celsius"},
        "Paris": {"weather": "mostly cloudy", "temperature": 8, "unit": "celsius"},
        "Rome": {"weather": "sunny", "temperature": 14, "unit": "celsius"},
    }
    return weather_info.get(location, {"weather": "unknown", "temperature": 0, "unit": "celsius"})


async def async_weather_function(location):
    return weather_function(location)


def weather_with_postponed_state_annotation(city: str, state: "State") -> str:
    return f"Weather in {city}"


weather_parameters = {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}


@pytest.fixture
def weather_tool():
    return Tool(
        name="weather_tool",
        description="Provides weather information for a given location.",
        parameters=weather_parameters,
        function=weather_function,
    )


@pytest.fixture
def async_weather_tool():
    return Tool(
        name="weather_tool",
        description="Provides weather information for a given location.",
        parameters=weather_parameters,
        async_function=async_weather_function,
    )


@pytest.fixture
def whole_result_tool():
    return Tool(
        name="whole_result_tool",
        description="Stores its whole result in state.",
        parameters={"type": "object", "properties": {}},
        function=lambda: [0, 1, 2],
        outputs_to_state={"value": {}},
    )


@pytest.fixture
def weather_tool_with_outputs_to_state():
    return Tool(
        name="weather_tool",
        description="Provides weather information for a given location.",
        parameters=weather_parameters,
        function=weather_function,
        outputs_to_state={"weather": {"source": "weather"}},
    )


@pytest.fixture
def faulty_tool():
    def faulty_tool_func(location):
        raise Exception("This tool always fails.")

    faulty_tool_parameters = {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    }

    return Tool(
        name="faulty_tool",
        description="A tool that always fails when invoked.",
        parameters=faulty_tool_parameters,
        function=faulty_tool_func,
    )


def add_function(num1: int, num2: int) -> int:
    return num1 + num2


@pytest.fixture
def tool_set():
    return Toolset(
        tools=[
            Tool(
                name="weather_tool",
                description="Provides weather information for a given location.",
                parameters=weather_parameters,
                function=weather_function,
            ),
            Tool(
                name="addition_tool",
                description="A tool that adds two numbers.",
                parameters={
                    "type": "object",
                    "properties": {"num1": {"type": "integer"}, "num2": {"type": "integer"}},
                    "required": ["num1", "num2"],
                },
                function=add_function,
            ),
        ]
    )


class TestCore:
    def test_validate_and_prepare_tools(self, weather_tool, faulty_tool):
        result = _validate_and_prepare_tools([weather_tool, faulty_tool])
        assert result == {"weather_tool": weather_tool, "faulty_tool": faulty_tool}

        toolset = Toolset([weather_tool, faulty_tool])
        result = _validate_and_prepare_tools(toolset)
        assert result == {"weather_tool": weather_tool, "faulty_tool": faulty_tool}

    def test_validate_and_prepare_tools_validation_failures(self, weather_tool):
        with pytest.raises(ValueError):
            _validate_and_prepare_tools([])

        with pytest.raises(ValueError):
            _validate_and_prepare_tools([weather_tool, weather_tool])

    def test_inject_state_args_no_tool_inputs_does_not_match_by_name(self):
        # Without an explicit `inputs_from_state`, a matching State key name must NOT be injected.
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
        )
        state = State(schema={"location": {"type": str}}, data={"location": "Berlin"})
        args = _inject_state_args(tool=weather_tool, llm_args={}, state=state)
        assert args == {}

    def test_inject_state_args_no_tool_inputs_component_tool_does_not_match_by_name(self):
        # Without an explicit `inputs_from_state`, a matching State key name must NOT be injected.
        comp = PromptBuilder(template="Hello, {{name}}!")
        prompt_tool = ComponentTool(
            component=comp, name="prompt_tool", description="Creates a personalized greeting prompt."
        )
        state = State(schema={"name": {"type": str}}, data={"name": "James"})
        args = _inject_state_args(tool=prompt_tool, llm_args={}, state=state)
        assert args == {}

    def test_inject_state_args_with_tool_inputs(self):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            inputs_from_state={"loc": "location"},
        )
        state = State(schema={"location": {"type": str}}, data={"loc": "Berlin"})
        args = _inject_state_args(tool=weather_tool, llm_args={}, state=state)
        assert args == {"location": "Berlin"}

    def test_inject_state_args_param_in_state_and_llm(self):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
        )
        state = State(schema={"location": {"type": str}}, data={"location": "Berlin"})
        args = _inject_state_args(tool=weather_tool, llm_args={"location": "Paris"}, state=state)
        assert args == {"location": "Paris"}

    def test_inject_state_args_injects_state_object_for_state_annotated_param(self):
        def function_with_state(city: str, state: State) -> str:
            return f"Weather in {city}"

        state_tool = Tool(
            name="state_tool",
            description="A tool that receives the live State object.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=function_with_state,
        )
        state = State(schema={"city": {"type": str}}, data={"city": "Berlin"})
        args = _inject_state_args(tool=state_tool, llm_args={"city": "Paris"}, state=state)
        assert args["city"] == "Paris"
        assert args["state"] is state

    def test_inject_state_args_injects_state_object_for_optional_state_annotated_param(self):
        def function_with_optional_state(city: str, state: State | None = None) -> str:
            return f"Weather in {city}"

        state_tool = Tool(
            name="state_tool",
            description="A tool that receives an optional State object.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=function_with_optional_state,
        )
        state = State(schema={})
        args = _inject_state_args(tool=state_tool, llm_args={"city": "Paris"}, state=state)
        assert args["city"] == "Paris"
        assert args["state"] is state

    def test_inject_state_args_injects_state_object_for_postponed_state_annotation(self):
        state_tool = Tool(
            name="state_tool",
            description="A tool whose annotations are postponed.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=weather_with_postponed_state_annotation,
        )
        state = State(schema={"city": {"type": str}}, data={"city": "Berlin"})
        args = _inject_state_args(tool=state_tool, llm_args={"city": "Paris"}, state=state)
        assert args["city"] == "Paris"
        assert args["state"] is state

    def test_inject_state_args_falls_back_to_live_value_when_deepcopy_fails(self):
        # Regression: when a state value cannot be deepcopied (locks, DB connections,
        # open files, generators), `_inject_state_args` must fall back to the live
        # reference instead of raising TypeError from argument injection.
        lock = threading.Lock()

        def tool_using_lock(resource: threading.Lock) -> str:
            return "ok"

        tool = Tool(
            name="lock_tool",
            description="A tool that receives a non-deepcopyable resource from state.",
            parameters={"type": "object", "properties": {}},
            function=tool_using_lock,
            inputs_from_state={"shared": "resource"},
        )
        state = State(schema={"shared": {"type": object}}, data={"shared": lock})

        args = _inject_state_args(tool=tool, llm_args={}, state=state)

        # The injected value must be the live lock, not a copy.
        assert args["resource"] is lock

    def test_inject_state_args_tool_mutation_does_not_leak_into_state(self):
        # A tool that mutates its argument in place must not change the value
        # held in State when it has not declared `outputs_to_state`.
        docs = [Document(content="a"), Document(content="b"), Document(content="c")]

        def newest(documents: list[Document]) -> str:
            documents.sort(key=lambda d: d.content or "", reverse=True)
            top = documents.pop(0)
            return top.content or ""

        tool = Tool(
            name="newest",
            description="Returns the newest document and mutates its input list.",
            parameters={"type": "object", "properties": {}},
            function=newest,
            inputs_from_state={"docs": "documents"},
        )
        state = State(schema={"docs": {"type": list[Document]}}, data={"docs": docs})

        args = _inject_state_args(tool=tool, llm_args={}, state=state)
        # Simulate the tool mutating its argument.
        newest(**args)

        # State must be untouched - the tool did not declare outputs_to_state.
        assert [d.content for d in state.data["docs"]] == ["a", "b", "c"]


class TestRunTool:
    def test_run_with_streaming_callback_finish_reason(self, weather_tool):
        streaming_chunks = []

        def streaming_callback(chunk: StreamingChunk) -> None:
            streaming_chunks.append(chunk)

        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = _run_tool(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages) == 1
        assert len(streaming_chunks) >= 2
        final_chunk = streaming_chunks[-1]
        assert final_chunk.finish_reason == "tool_call_results"
        assert final_chunk.meta["finish_reason"] == "tool_call_results"
        assert final_chunk.content == ""

    @pytest.mark.asyncio
    async def test_run_async_with_streaming_callback_finish_reason(self, weather_tool):
        streaming_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            streaming_chunks.append(chunk)

        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = await _run_tool_async(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages) == 1
        assert len(streaming_chunks) >= 2
        final_chunk = streaming_chunks[-1]
        assert final_chunk.finish_reason == "tool_call_results"
        assert final_chunk.meta["finish_reason"] == "tool_call_results"
        assert final_chunk.content == ""

    @pytest.mark.parametrize("tool_names", [["non_existent_tool"], ["non_existent_tool", "weather_tool"]])
    def test_run_streams_tool_not_found_results(self, weather_tool, tool_names):
        streaming_chunks: list[StreamingChunk] = []
        tool_calls = [ToolCall(tool_name=name, arguments={"location": "Berlin"}) for name in tool_names]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        tool_messages, _ = _run_tool(
            messages=[message],
            state=State(schema={}),
            tools=[weather_tool],
            streaming_callback=streaming_chunks.append,
            raise_on_failure=False,
        )

        streamed_results = [chunk.tool_call_result for chunk in streaming_chunks if chunk.tool_call_result]
        assert streamed_results == [message.tool_call_result for message in tool_messages]
        assert streaming_chunks[-1].finish_reason == "tool_call_results"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_names", [["non_existent_tool"], ["non_existent_tool", "weather_tool"]])
    async def test_run_async_streams_tool_not_found_results(self, weather_tool, tool_names):
        streaming_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            streaming_chunks.append(chunk)

        tool_calls = [ToolCall(tool_name=name, arguments={"location": "Berlin"}) for name in tool_names]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        tool_messages, _ = await _run_tool_async(
            messages=[message],
            state=State(schema={}),
            tools=[weather_tool],
            streaming_callback=streaming_callback,
            raise_on_failure=False,
        )

        streamed_results = [chunk.tool_call_result for chunk in streaming_chunks if chunk.tool_call_result]
        assert streamed_results == [message.tool_call_result for message in tool_messages]
        assert streaming_chunks[-1].finish_reason == "tool_call_results"

    def test_enable_streaming_callback_passthrough(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        llm_tool = ComponentTool(
            component=OpenAIChatGenerator(),
            name="chat_generator_tool",
            description="A tool that generates chat messages using OpenAI's GPT model.",
        )
        with patch("haystack.components.generators.chat.OpenAIChatGenerator.run") as mock_run:
            mock_run.return_value = {"replies": [ChatMessage.from_assistant("Hello! How can I help you?")]}
            _run_tool(
                messages=[
                    ChatMessage.from_assistant(
                        tool_calls=[
                            ToolCall(
                                tool_name="chat_generator_tool",
                                arguments={"messages": [{"role": "user", "content": [{"text": "Hello!"}]}]},
                                id="12345",
                            )
                        ]
                    )
                ],
                state=State(schema={}),
                tools=[llm_tool],
                streaming_callback=print_streaming_chunk,
                enable_streaming_callback_passthrough=True,
            )
            mock_run.assert_called_once_with(
                messages=[ChatMessage.from_user(text="Hello!")], streaming_callback=print_streaming_chunk
            )

    def test_run_tool_calls_across_list_of_toolsets(self, weather_tool):
        """Tool calls should resolve against tools spread across a list of multiple Toolsets."""
        add_tool = Tool(
            name="add",
            description="A tool that adds two numbers.",
            parameters={
                "type": "object",
                "properties": {"num1": {"type": "integer"}, "num2": {"type": "integer"}},
                "required": ["num1", "num2"],
            },
            function=add_function,
        )
        toolset1 = Toolset([weather_tool])
        toolset2 = Toolset([add_tool])

        weather_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})
        add_call = ToolCall(tool_name="add", arguments={"num1": 5, "num2": 3})
        message = ChatMessage.from_assistant(tool_calls=[weather_call, add_call])

        tool_messages, _ = _run_tool(messages=[message], state=State(schema={}), tools=[toolset1, toolset2])

        assert len(tool_messages) == 2
        assert "mostly sunny" in tool_messages[0].tool_call_results[0].result
        assert "8" in tool_messages[1].tool_call_results[0].result

    def test_run_no_messages(self, weather_tool):
        tool_messages, state = _run_tool(messages=[], state=State(schema={}), tools=[weather_tool])
        assert tool_messages == []

    def test_run_no_tool_calls(self, weather_tool):
        user_message = ChatMessage.from_user(text="Hello!")
        assistant_message = ChatMessage.from_assistant(text="How can I help you?")

        tool_messages, _ = _run_tool(
            messages=[user_message, assistant_message], state=State(schema={}), tools=[weather_tool]
        )
        assert tool_messages == []

    def test_run_multiple_tool_calls(self, weather_tool):
        tool_calls = [
            ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Paris"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Rome"}),
        ]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        tool_messages, _ = _run_tool(messages=[message], state=State(schema={}), tools=[weather_tool])
        assert len(tool_messages) == 3

        for i, tool_message in enumerate(tool_messages):
            assert isinstance(tool_message, ChatMessage)
            assert tool_message.is_from(ChatRole.TOOL)
            assert tool_message.tool_call_results
            tool_call_result = tool_message.tool_call_result
            assert isinstance(tool_call_result, ToolCallResult)
            assert not tool_call_result.error
            assert tool_call_result.origin == tool_calls[i]

    def test_run_tool_calls_with_empty_args(self):
        hello_world_tool = Tool(
            name="hello_world",
            description="A tool that returns a greeting.",
            parameters={"type": "object", "properties": {}},
            function=lambda: "Hello, world!",
        )
        tool_call = ToolCall(tool_name="hello_world", arguments={})
        tool_call_message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = _run_tool(messages=[tool_call_message], state=State(schema={}), tools=[hello_world_tool])
        assert len(tool_messages) == 1

        tool_call_result = tool_messages[0].tool_call_result
        assert isinstance(tool_call_result, ToolCallResult)
        assert not tool_call_result.error
        assert tool_call_result.result == "Hello, world!"

    def test_run_with_tools(self, weather_tool):
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = _run_tool(messages=[message], state=State(schema={}), tools=[weather_tool])

        tool_call_result = tool_messages[0].tool_call_result
        assert tool_call_result is not None
        assert not tool_call_result.error
        assert tool_call_result.result == '{"weather": "mostly sunny", "temperature": 7, "unit": "celsius"}'
        assert tool_call_result.origin == tool_call

    @pytest.mark.asyncio
    async def test_run_async_with_tools(self, weather_tool):
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = await _run_tool_async(messages=[message], state=State(schema={}), tools=[weather_tool])
        tool_call_result = tool_messages[0].tool_call_result
        assert tool_call_result is not None
        assert not tool_call_result.error
        assert tool_call_result.result == '{"weather": "mostly sunny", "temperature": 7, "unit": "celsius"}'
        assert tool_call_result.origin == tool_call

    def test_parallel_tool_calling_with_state_updates(self):
        """Test that parallel tool execution with state updates works correctly with the state lock."""
        execution_log = []

        def function_1():
            time.sleep(0.01)
            execution_log.append("tool_1_executed")
            return {"counter": 1, "tool_name": "tool_1"}

        def function_2():
            time.sleep(0.01)
            execution_log.append("tool_2_executed")
            return {"counter": 2, "tool_name": "tool_2"}

        def function_3():
            time.sleep(0.01)
            execution_log.append("tool_3_executed")
            return {"counter": 3, "tool_name": "tool_3"}

        tool_1 = Tool(
            name="state_tool_1",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_1,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )
        tool_2 = Tool(
            name="state_tool_2",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_2,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )
        tool_3 = Tool(
            name="state_tool_3",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_3,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )

        state = State(schema={"counter": {"type": int}, "last_tool": {"type": str}})
        tool_calls = [
            ToolCall(tool_name="state_tool_1", arguments={}),
            ToolCall(tool_name="state_tool_2", arguments={}),
            ToolCall(tool_name="state_tool_3", arguments={}),
        ]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)
        _run_tool(messages=[message], state=state, tools=[tool_1, tool_2, tool_3])

        assert len(execution_log) == 3
        assert "tool_1_executed" in execution_log
        assert "tool_2_executed" in execution_log
        assert "tool_3_executed" in execution_log
        assert state.has("counter")
        assert state.has("last_tool")
        assert state.get("counter") in [1, 2, 3]
        assert state.get("last_tool") in ["tool_1", "tool_2", "tool_3"]

    @pytest.mark.asyncio
    async def test_async_parallel_tool_calling_with_state_updates(self):
        """Test that parallel tool execution with state updates works correctly with the state lock."""
        execution_log = []

        def function_1():
            time.sleep(0.01)
            execution_log.append("tool_1_executed")
            return {"counter": 1, "tool_name": "tool_1"}

        def function_2():
            time.sleep(0.01)
            execution_log.append("tool_2_executed")
            return {"counter": 2, "tool_name": "tool_2"}

        def function_3():
            time.sleep(0.01)
            execution_log.append("tool_3_executed")
            return {"counter": 3, "tool_name": "tool_3"}

        tool_1 = Tool(
            name="state_tool_1",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_1,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )
        tool_2 = Tool(
            name="state_tool_2",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_2,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )
        tool_3 = Tool(
            name="state_tool_3",
            description="A tool that updates state counter",
            parameters={"type": "object", "properties": {}},
            function=function_3,
            outputs_to_state={"counter": {"source": "counter"}, "last_tool": {"source": "tool_name"}},
        )

        state = State(schema={"counter": {"type": int}, "last_tool": {"type": str}})
        tool_calls = [
            ToolCall(tool_name="state_tool_1", arguments={}),
            ToolCall(tool_name="state_tool_2", arguments={}),
            ToolCall(tool_name="state_tool_3", arguments={}),
        ]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)
        await _run_tool_async(messages=[message], state=state, tools=[tool_1, tool_2, tool_3])

        assert len(execution_log) == 3
        assert "tool_1_executed" in execution_log
        assert "tool_2_executed" in execution_log
        assert "tool_3_executed" in execution_log
        assert state.has("counter")
        assert state.has("last_tool")
        assert state.get("counter") in [1, 2, 3]
        assert state.get("last_tool") in ["tool_1", "tool_2", "tool_3"]

    def test_two_subsequent_run_tool_calls(self, weather_tool):
        tool_calls = [
            ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Paris"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Rome"}),
        ]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        streaming_callback_called = False

        def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        tool_messages_1, _ = _run_tool(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages_1) == 3

        tool_messages_2, _ = _run_tool(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages_2) == 3

    @pytest.mark.asyncio
    async def test_two_subsequent_run_tool_async_calls(self, weather_tool):
        tool_calls = [
            ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Paris"}),
            ToolCall(tool_name="weather_tool", arguments={"location": "Rome"}),
        ]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        streaming_callback_called = False

        async def streaming_callback(chunk: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        tool_messages_1, _ = await _run_tool_async(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages_1) == 3

        tool_messages_2, _ = await _run_tool_async(
            messages=[message], state=State(schema={}), tools=[weather_tool], streaming_callback=streaming_callback
        )
        assert len(tool_messages_2) == 3

    @pytest.mark.parametrize("state_annotation", [State, Annotated[State, "Live agent state"]])
    def test_run_injects_state_object_into_tool(self, state_annotation: Any) -> None:
        received_state = {}

        def function_with_state(city: str, state: State) -> str:
            received_state["state"] = state
            return f"Weather in {city}: sunny"

        function_with_state.__annotations__["state"] = state_annotation
        state_tool = Tool(
            name="state_tool",
            description="A tool that receives the live State object.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=function_with_state,
        )
        state = State(schema={"city": {"type": str}})

        tool_call = ToolCall(tool_name="state_tool", arguments={"city": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])
        tool_messages, _ = _run_tool(messages=[message], state=state, tools=[state_tool])

        assert len(tool_messages) == 1
        assert not tool_messages[0].tool_call_results[0].error
        assert received_state["state"] is state

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state_annotation", [State, Annotated[State, "Live agent state"]])
    async def test_run_async_injects_state_object_into_tool(self, state_annotation: Any) -> None:
        received_state = {}

        def function_with_state(city: str, state: State) -> str:
            received_state["state"] = state
            return f"Weather in {city}: sunny"

        function_with_state.__annotations__["state"] = state_annotation
        state_tool = Tool(
            name="state_tool",
            description="A tool that receives the live State object.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=function_with_state,
        )
        state = State(schema={"city": {"type": str}})

        tool_call = ToolCall(tool_name="state_tool", arguments={"city": "Berlin"})
        message = ChatMessage.from_assistant(tool_calls=[tool_call])
        tool_messages, _ = await _run_tool_async(messages=[message], state=state, tools=[state_tool])

        assert len(tool_messages) == 1
        assert not tool_messages[0].tool_call_results[0].error
        assert received_state["state"] is state


def _make_retrieval_tool():
    """A retrieval-like tool that both reads and writes the `documents` state key.

    Each invocation returns a single Document labelled with the number of documents it observed in state,
    so the result reveals whether it saw writes from earlier tool calls in the same step.
    """

    def retrieval_function(documents=None):
        seen = len(documents) if documents else 0
        return {"documents": [Document(content=f"doc-{seen}")]}

    return Tool(
        name="retrieval_tool",
        description="Retrieves documents.",
        parameters={"type": "object", "properties": {}},
        function=retrieval_function,
        inputs_from_state={"documents": "documents"},
        outputs_to_state={"documents": {"source": "documents"}},
    )


class TestRunToolErrorHandling:
    def test_tool_not_found_error(self, weather_tool):
        tool_call = ToolCall(tool_name="non_existent_tool", arguments={"location": "Berlin"})
        tool_call_message = ChatMessage.from_assistant(tool_calls=[tool_call])

        with pytest.raises(ToolNotFoundException):
            _run_tool(messages=[tool_call_message], state=State(schema={}), tools=[weather_tool])

    def test_tool_not_found_does_not_raise_exception(self, weather_tool):
        tool_call = ToolCall(tool_name="non_existent_tool", arguments={"location": "Berlin"})
        tool_call_message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = _run_tool(
            messages=[tool_call_message], state=State(schema={}), tools=[weather_tool], raise_on_failure=False
        )
        tool_message = tool_messages[0]
        assert tool_message.tool_call_results[0].error
        assert "not found" in tool_message.tool_call_results[0].result

    def test_tool_invocation_error(self, faulty_tool):
        tool_call = ToolCall(tool_name="faulty_tool", arguments={"location": "Berlin"})
        tool_call_message = ChatMessage.from_assistant(tool_calls=[tool_call])

        with pytest.raises(ToolInvocationError):
            _run_tool(messages=[tool_call_message], state=State(schema={}), tools=[faulty_tool])

    def test_tool_invocation_error_does_not_raise_exception(self, faulty_tool):
        tool_call = ToolCall(tool_name="faulty_tool", arguments={"location": "Berlin"})
        tool_call_message = ChatMessage.from_assistant(tool_calls=[tool_call])

        tool_messages, _ = _run_tool(
            messages=[tool_call_message], state=State(schema={}), tools=[faulty_tool], raise_on_failure=False
        )
        tool_message = tool_messages[0]
        assert tool_message.tool_call_results[0].error
        assert "Failed to invoke" in tool_message.tool_call_results[0].result

    @pytest.mark.parametrize("output_key", ["weather", "source", "handler", "raw_result"])
    def test_outputs_to_string_with_multiple_outputs(self, output_key):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_string={output_key: {"source": "weather"}, "temp": {"source": "temperature"}},
        )
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})

        tool_result = {"weather": "sunny", "temperature": 25, "unit": "celsius"}
        chat_message = _build_tool_result_message(tool_result, tool_call, weather_tool, raise_on_failure=False)
        assert chat_message.tool_call_results[0].result == json.dumps({output_key: "sunny", "temp": "25"})

    @pytest.mark.parametrize(
        "handler",
        [
            pytest.param(json.dumps, id="named-handler"),
            pytest.param(functools.partial(json.dumps, ensure_ascii=False), id="handler-without-name"),
        ],
    )
    def test_output_handler_failure_falls_back_to_string(self, handler):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_string={"handler": handler},
        )
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})

        tool_result = datetime.datetime.now()
        tool_message = _build_tool_result_message(tool_result, tool_call, weather_tool, raise_on_failure=False)

        assert not tool_message.tool_call_results[0].error
        assert isinstance(tool_message.tool_call_results[0].result, str)

    def test_output_handler_failure_falls_back_to_string_raw_result(self):
        def handler(result):
            raise ValueError("Handler error")

        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_string={"handler": handler, "raw_result": True},
        )
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})

        tool_message = _build_tool_result_message("something", tool_call, weather_tool, raise_on_failure=False)
        assert not tool_message.tool_call_results[0].error
        assert tool_message.tool_call_results[0].result == "something"

    def test_output_handler_failure_raises_when_raise_on_failure(self):
        def handler(result):
            raise ValueError("Handler error")

        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_string={"handler": handler},
        )
        tool_call = ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})

        with pytest.raises(ValueError, match="Handler error"):
            _build_tool_result_message("something", tool_call, weather_tool, raise_on_failure=True)

    def test_run_state_merge_error_always_raises(self, weather_tool_with_outputs_to_state):
        class ProblematicState(State):
            def set(self, key: str, value: Any, handler_override: Callable[[Any, Any], Any] | None = None) -> None:
                raise ValueError("State set operation failed")

        state = ProblematicState(schema={"test_key": {"type": str}})
        tool_calls = [ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        with pytest.raises(RuntimeError, match="weather_tool"):
            _run_tool(
                messages=[message], state=state, tools=[weather_tool_with_outputs_to_state], raise_on_failure=False
            )

    @pytest.mark.asyncio
    async def test_run_async_state_merge_error_always_raises(self, weather_tool_with_outputs_to_state):
        class ProblematicState(State):
            def set(self, key: str, value: Any, handler_override: Callable[[Any, Any], Any] | None = None) -> None:
                raise ValueError("State set operation failed")

        state = ProblematicState(schema={"test_key": {"type": str}})
        tool_calls = [ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})]
        message = ChatMessage.from_assistant(tool_calls=tool_calls)

        with pytest.raises(RuntimeError, match="weather_tool"):
            await _run_tool_async(
                messages=[message], state=state, tools=[weather_tool_with_outputs_to_state], raise_on_failure=False
            )


class TestUtilities:
    def test_result_to_string(self):
        assert _result_to_string("hello") == "hello"
        assert _result_to_string(42) == "42"
        assert _result_to_string(3.14) == "3.14"
        assert _result_to_string(True) == "true"
        assert _result_to_string(None) == "null"

        assert _result_to_string([1, 2, 3]) == "[1, 2, 3]"
        assert _result_to_string({"key": "value"}) == '{"key": "value"}'

        assert _result_to_string("Hello 🌍") == "Hello 🌍"

    def test_result_to_string_with_serializable_objects(self):
        class MockObject:
            def __init__(self, value):
                self.value = value

            def to_dict(self):
                return {"value": self.value}

        mock_obj = MockObject("test_value")
        result = _result_to_string(mock_obj)

        assert "test_value" in result
        assert "value" in result

    def test_result_to_string_with_common_python_types(self):
        class Color(Enum):
            RED = "red"

        @dataclass
        class Point:
            x: int
            color: Color = Color.RED

        class Order(BaseModel):
            id: uuid.UUID
            placed_at: datetime.datetime
            point: Point

        order = Order(id=uuid.UUID(int=1), placed_at=datetime.datetime(2026, 1, 2, 3, 4, 5), point=Point(x=1))

        assert json.loads(_result_to_string(order)) == {
            "id": "00000000-0000-0000-0000-000000000001",
            "placed_at": "2026-01-02T03:04:05",
            "point": {"x": 1, "color": "red"},
        }
        assert json.loads(_result_to_string([Point(x=1), Point(x=2)])) == [
            {"x": 1, "color": "red"},
            {"x": 2, "color": "red"},
        ]
        assert json.loads(
            _result_to_string(
                {
                    "color": Color.RED,
                    "tags": {"a"},
                    "day": datetime.date(2026, 1, 2),
                    "price": Decimal("1.50"),
                    "path": Path("a.txt"),
                }
            )
        ) == {"color": "red", "tags": ["a"], "day": "2026-01-02", "price": "1.50", "path": "a.txt"}

    def test_result_to_string_falls_back_to_str_for_unsupported_types(self):
        class Unsupported:
            def __str__(self):
                return "unsupported"

        assert _result_to_string(Unsupported()) == "unsupported"

        class BrokenToDict:
            def to_dict(self):
                raise ValueError("boom")

            def __str__(self):
                return "broken"

        assert _result_to_string(BrokenToDict()) == "broken"

    def test_merge_tool_outputs_result_not_a_dict(self, weather_tool_with_outputs_to_state):
        state = State(schema={"weather": {"type": str}})
        _merge_tool_outputs_into_state(tool=weather_tool_with_outputs_to_state, result="test", state=state)
        assert state.data == {}

    def test_merge_tool_outputs_empty_dict(self, weather_tool):
        state = State(schema={"weather": {"type": str}})
        _merge_tool_outputs_into_state(tool=weather_tool, result={}, state=state)
        assert state.data == {}

    def test_merge_tool_outputs_no_output_mapping(self, weather_tool):
        state = State(schema={"weather": {"type": str}})
        _merge_tool_outputs_into_state(
            tool=weather_tool, result={"weather": "sunny", "temperature": 14, "unit": "celsius"}, state=state
        )
        assert state.data == {}

    def test_merge_tool_outputs_with_output_mapping(self):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_state={"weather": {"source": "weather"}},
        )
        state = State(schema={"weather": {"type": str}})
        _merge_tool_outputs_into_state(
            tool=weather_tool, result={"weather": "sunny", "temperature": 14, "unit": "celsius"}, state=state
        )
        assert state.data == {"weather": "sunny"}

    def test_merge_tool_outputs_with_output_mapping_2(self):
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_state={"all_weather_results": {}},
        )
        state = State(schema={"all_weather_results": {"type": str}})
        _merge_tool_outputs_into_state(
            tool=weather_tool, result={"weather": "sunny", "temperature": 14, "unit": "celsius"}, state=state
        )
        assert state.data == {"all_weather_results": {"weather": "sunny", "temperature": 14, "unit": "celsius"}}

    def test_merge_tool_outputs_non_dict_result_without_source(self, whole_result_tool):
        state = State(schema={"value": {"type": list[int]}})
        _merge_tool_outputs_into_state(tool=whole_result_tool, result=[0, 1, 2], state=state)
        assert state.data == {"value": [0, 1, 2]}

    def test_merge_tool_outputs_none_result_without_source_leaves_state_unchanged(self, whole_result_tool):
        state = State(schema={"value": {"type": list[str]}})
        state.set("value", ["kept"])
        _merge_tool_outputs_into_state(tool=whole_result_tool, result=None, state=state)
        assert state.data == {"value": ["kept"]}

    def test_merge_tool_outputs_source_key_absent_does_not_corrupt_list_state(self):
        """
        Simulates a PipelineTool wrapping a pipeline with a conditional branch that may not execute, resulting in the
        source key being absent from the tool result. The test verifies that in this case, the existing list in state
        is not corrupted by appending None.
        """
        tool = Tool(
            name="retrieval",
            description="mock",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            function=lambda query: {},
            outputs_to_state={"documents": {"source": "documents_output"}},
        )
        existing_doc = Document(content="from first call")
        state = State(schema={"documents": {"type": list[Document]}})
        state.set("documents", [existing_doc])

        _merge_tool_outputs_into_state(tool=tool, result={"result": "no web results found"}, state=state)

        assert state.data["documents"] == [existing_doc]
        assert None not in state.data["documents"]

    def test_merge_tool_outputs_with_output_mapping_and_handler(self):
        handler = lambda _, new: f"{new}"  # noqa: E731
        weather_tool = Tool(
            name="weather_tool",
            description="Provides weather information for a given location.",
            parameters=weather_parameters,
            function=weather_function,
            outputs_to_state={"temperature": {"source": "temperature", "handler": handler}},
        )
        state = State(schema={"temperature": {"type": str}})
        _merge_tool_outputs_into_state(
            tool=weather_tool, result={"weather": "sunny", "temperature": 14, "unit": "celsius"}, state=state
        )
        assert state.data == {"temperature": "14"}

    def test_process_output_empty_config(self, base64_image_string):
        image_content = ImageContent(base64_image=base64_image_string, mime_type="image/png")

        result = _process_tool_output(
            config={"raw_result": True},
            result=[image_content],
            tool_call=ToolCall(tool_name="retrieve_image", arguments={}),
            raise_on_failure=False,
        )
        assert result == [image_content]

    def test_process_output_source_only(self, base64_image_string):
        image_content = ImageContent(base64_image=base64_image_string, mime_type="image/png")

        result = _process_tool_output(
            config={"source": "images", "raw_result": True},
            result={"images": [image_content]},
            tool_call=ToolCall(tool_name="retrieve_image", arguments={}),
            raise_on_failure=False,
        )
        assert result == [image_content]

    def test_process_output_handler_only(self, base64_image_string):
        def handler(result: dict) -> list[ImageContent]:
            return [ImageContent(base64_image=result["base64_image_string"], mime_type=result["mime_type"])]

        result = _process_tool_output(
            config={"handler": handler, "raw_result": True},
            result={"base64_image_string": base64_image_string, "mime_type": "image/png"},
            tool_call=ToolCall(tool_name="retrieve_image", arguments={}),
            raise_on_failure=False,
        )
        assert result == [ImageContent(base64_image=base64_image_string, mime_type="image/png")]

    def test_process_output_source_and_handler(self, base64_image_string):
        def handler(result: dict) -> list[ImageContent]:
            return [ImageContent(base64_image=result["base64_image_string"], mime_type=result["mime_type"])]

        result = _process_tool_output(
            config={"source": "images", "handler": handler, "raw_result": True},
            result={
                "images": {"base64_image_string": base64_image_string, "mime_type": "image/png"},
                "other_key": "other_value",
            },
            tool_call=ToolCall(tool_name="retrieve_image", arguments={}),
            raise_on_failure=False,
        )
        assert result == [ImageContent(base64_image=base64_image_string, mime_type="image/png")]

    def test_output_to_result_e2e(self, weather_tool):
        def handler(result):
            return [
                TextContent(text=f"weather: {result['weather']}"),
                TextContent(text=f"temperature: {result['temperature']} {result['unit']}"),
            ]

        weather_tool.outputs_to_string = {"handler": handler, "raw_result": True}

        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(tool_name="weather_tool", arguments={"location": "Berlin"})]
        )

        tool_messages, _ = _run_tool(messages=[message], state=State(schema={}), tools=[weather_tool])

        assert tool_messages[0].tool_call_results[0].result == [
            TextContent(text="weather: mostly sunny"),
            TextContent(text="temperature: 7 celsius"),
        ]


def _reader_tool(state_key: str = "documents", seen: list[Any] | None = None) -> Tool:
    """A tool that reads `state_key` from State into its `value` param (no writes).

    If `seen` is provided, the value the tool received is appended to it, so behavioral tests can assert what the
    reader observed.
    """

    def reader_fn(value=None):
        if seen is not None:
            seen.append(value)
        return {"ok": True}

    return Tool(
        name="reader_tool",
        description="Reads from state.",
        parameters={"type": "object", "properties": {}},
        function=reader_fn,
        inputs_from_state={state_key: "value"},
    )


def _writer_tool(state_key: str = "documents", value: str = "written") -> Tool:
    """A tool that writes `value` to `state_key` in State (no reads)."""

    def writer_fn():
        return {"out": value}

    return Tool(
        name="writer_tool",
        description="Writes to state.",
        parameters={"type": "object", "properties": {}},
        function=writer_fn,
        outputs_to_state={state_key: {"source": "out"}},
    )


def _state_param_tool(state_annotation: Any = State) -> Tool:
    """A tool that receives the live State object, so it may read/write any key."""

    def fn(state: State) -> str:
        return "done"

    fn.__annotations__["state"] = state_annotation
    return Tool(
        name="state_tool",
        description="Receives the live State.",
        parameters={"type": "object", "properties": {}},
        function=fn,
    )


class TestScheduleToolCalls:
    def test_no_calls_returns_no_batches(self):
        assert _schedule_tool_calls([], []) == []

    def test_single_call_is_one_batch(self):
        assert _schedule_tool_calls([ToolCall(tool_name="writer_tool", arguments={})], [_writer_tool()]) == [[0]]

    def test_read_only_calls_run_in_one_batch(self):
        # Two readers of the same key: no writer, so no dependency — they run together.
        calls = [ToolCall(tool_name="reader_tool", arguments={}), ToolCall(tool_name="reader_tool", arguments={})]
        tools = [_reader_tool(), _reader_tool()]
        assert _schedule_tool_calls(calls, tools) == [[0, 1]]

    def test_disjoint_keys_run_in_one_batch(self):
        # A writer of "a" and a reader of "b" don't overlap, so they run in parallel.
        calls = [ToolCall(tool_name="writer_tool", arguments={}), ToolCall(tool_name="reader_tool", arguments={})]
        tools = [_writer_tool("a"), _reader_tool("b")]
        assert _schedule_tool_calls(calls, tools) == [[0, 1]]

    def test_writer_then_reader_serializes(self):
        # Writer listed first, reader second: reader depends on writer -> two batches.
        calls = [ToolCall(tool_name="writer_tool", arguments={}), ToolCall(tool_name="reader_tool", arguments={})]
        tools = [_writer_tool("docs"), _reader_tool("docs")]
        assert _schedule_tool_calls(calls, tools) == [[0], [1]]

    def test_reader_before_writer_is_reordered(self):
        # Reader listed first, writer second: the writer must still run first.
        calls = [ToolCall(tool_name="reader_tool", arguments={}), ToolCall(tool_name="writer_tool", arguments={})]
        tools = [_reader_tool("docs"), _writer_tool("docs")]
        assert _schedule_tool_calls(calls, tools) == [[1], [0]]

    def test_pure_write_write_runs_in_one_batch(self):
        # Two writers of the same key, neither reads it: no read-after-write dependency, so they run together.
        calls = [ToolCall(tool_name="writer_tool", arguments={}), ToolCall(tool_name="writer_tool", arguments={})]
        tools = [_writer_tool("docs"), _writer_tool("docs")]
        assert _schedule_tool_calls(calls, tools) == [[0, 1]]

    def test_read_write_cycle_breaks_by_call_order(self):
        # Two retrieval tools that both read and write "documents" form a cycle; broken by call order.
        calls = [ToolCall(tool_name="retrieval_tool", arguments={}), ToolCall(tool_name="retrieval_tool", arguments={})]
        tools = [_make_retrieval_tool(), _make_retrieval_tool()]
        assert _schedule_tool_calls(calls, tools) == [[0], [1]]

    @pytest.mark.parametrize("state_annotation", [State, Annotated[State, "Live agent state"]])
    def test_state_param_tool_is_a_barrier(self, state_annotation: Any) -> None:
        # A State-typed tool reads/writes every key, so it serializes everything around it even when the other
        # calls touch disjoint keys ("a" and "b"): writer("b") must run before the state tool (which reads "b"),
        # and reader("a") must run after it (the state tool may write "a").
        calls = [
            ToolCall(tool_name="reader_tool", arguments={}),
            ToolCall(tool_name="state_tool", arguments={}),
            ToolCall(tool_name="writer_tool", arguments={}),
        ]
        tools = [_reader_tool("a"), _state_param_tool(state_annotation=state_annotation), _writer_tool("b")]
        assert _schedule_tool_calls(calls, tools) == [[2], [1], [0]]

    def test_llm_supplied_arg_is_not_a_state_read(self):
        # The reader's `value` param is supplied by the LLM, so it is not read from state -> no dep on the writer.
        calls = [
            ToolCall(tool_name="reader_tool", arguments={"value": "provided"}),
            ToolCall(tool_name="writer_tool", arguments={}),
        ]
        tools = [_reader_tool("docs"), _writer_tool("docs")]
        assert _schedule_tool_calls(calls, tools) == [[0, 1]]


class TestStateDependencyScheduling:
    def test_read_write_same_key_runs_sequentially(self):
        """Two calls to a tool that reads and writes the same key must serialize; the second sees the first's write."""
        retrieval_tool = _make_retrieval_tool()
        state = State(schema={"documents": {"type": list[Document]}})
        message = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id="1", tool_name="retrieval_tool", arguments={}),
                ToolCall(id="2", tool_name="retrieval_tool", arguments={}),
            ]
        )
        _run_tool(messages=[message], state=state, tools=[retrieval_tool])
        assert [doc.content for doc in state.get("documents")] == ["doc-0", "doc-1"]

    def test_reader_requested_before_writer_still_sees_write(self):
        """A reader listed before a writer of the same key must still run after the writer (forced read-after-write)."""
        seen: list[Any] = []
        reader_tool = _reader_tool("value", seen=seen)
        writer_tool = _writer_tool("value")
        state = State(schema={"value": {"type": str}})
        # Reader is listed *before* the writer; it must still observe the writer's output.
        message = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id="1", tool_name="reader_tool", arguments={}),
                ToolCall(id="2", tool_name="writer_tool", arguments={}),
            ]
        )
        _run_tool(messages=[message], state=state, tools=[reader_tool, writer_tool])
        assert seen == ["written"]


def write_report(topic: str, streaming_callback: Callable[[StreamingChunk], None]) -> str:
    for word in ["drafting", "report", "on", topic]:
        streaming_callback(StreamingChunk(content=word))
    return f"report on {topic}"


class LoopThreadTool(Tool):
    """A sync tool that runs on the event loop's thread instead of in a worker thread."""

    async def invoke_async(self, **kwargs: Any) -> Any:
        return self.invoke(**kwargs)


def make_report_tool(tool_class: type[Tool] = Tool) -> Tool:
    return tool_class(
        name="write_report",
        description="Writes a report and streams its progress.",
        parameters={"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        function=write_report,
    )


def report_tool_call() -> ChatMessage:
    return ChatMessage.from_assistant(
        tool_calls=[ToolCall(id="1", tool_name="write_report", arguments={"topic": "Berlin"})]
    )


class TestRunToolAsync:
    @pytest.mark.asyncio
    async def test_async_tool_is_awaited_directly(self, async_weather_tool):
        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(id="1", tool_name="weather_tool", arguments={"location": "Berlin"})]
        )

        with patch.object(asyncio, "to_thread") as to_thread_mock:
            tool_messages, _ = await _run_tool_async(
                messages=[message], state=State(schema={}), tools=[async_weather_tool]
            )

        to_thread_mock.assert_not_called()
        result = tool_messages[0].tool_call_results[0].result
        assert isinstance(result, str)
        assert json.loads(result)["weather"] == "mostly sunny"

    @pytest.mark.asyncio
    async def test_sync_tool_is_dispatched_to_thread(self, weather_tool):
        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(id="1", tool_name="weather_tool", arguments={"location": "Berlin"})]
        )

        with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as to_thread_spy:
            tool_messages, _ = await _run_tool_async(messages=[message], state=State(schema={}), tools=[weather_tool])

        assert to_thread_spy.call_count == 1
        assert tool_messages[0].tool_call_results[0].result is not None

    @pytest.mark.asyncio
    async def test_max_workers_serializes_async_tool_calls(self):
        active = 0
        max_active = 0

        async def slow_async(location: str) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return location

        slow_tool = Tool(
            name="weather_tool",
            description="Slow async tool.",
            parameters=weather_parameters,
            async_function=slow_async,
        )
        message = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id=str(i), tool_name="weather_tool", arguments={"location": f"city-{i}"}) for i in range(4)
            ]
        )

        await _run_tool_async(messages=[message], state=State(schema={}), tools=[slow_tool], max_workers=1)

        assert max_active == 1

    @pytest.mark.asyncio
    async def test_read_write_same_key_runs_sequentially(self):
        """Two calls to a tool that reads and writes the same key must serialize; the second sees the first's write."""
        retrieval_tool = _make_retrieval_tool()
        state = State(schema={"documents": {"type": list[Document]}})
        message = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id="1", tool_name="retrieval_tool", arguments={}),
                ToolCall(id="2", tool_name="retrieval_tool", arguments={}),
            ]
        )

        await _run_tool_async(messages=[message], state=state, tools=[retrieval_tool])

        assert [doc.content for doc in state.get("documents")] == ["doc-0", "doc-1"]

    @pytest.mark.asyncio
    async def test_async_streaming_callback_passthrough_to_sync_tool(self):
        """A sync tool runs in a worker thread, so it must get a callback it can call there without awaiting it."""
        streamed: list[str] = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            await asyncio.sleep(0)
            streamed.append(chunk.content)

        tool_messages, _ = await _run_tool_async(
            messages=[report_tool_call()],
            state=State(schema={}),
            tools=[make_report_tool()],
            streaming_callback=streaming_callback,
            enable_streaming_callback_passthrough=True,
        )

        result = tool_messages[0].tool_call_results[0]
        assert not result.error
        assert result.result == "report on Berlin"
        # The chunks streamed by the tool arrive in order, before the tool result chunks emitted by the Agent loop
        assert streamed[:4] == ["drafting", "report", "on", "Berlin"]

    @pytest.mark.asyncio
    async def test_async_streaming_callback_passthrough_to_sync_component_tool(self):
        """A sync-only component that forwards the callback to a Chat Generator's `run` must not get a coroutine."""

        @component
        class Summarizer:
            def __init__(self) -> None:
                self.chat_generator = MockChatGenerator(responses=["A short summary."])

            @component.output_types(summary=str)
            def run(self, text: str, streaming_callback: StreamingCallbackT | None = None) -> dict[str, str | None]:
                result = self.chat_generator.run(
                    messages=[ChatMessage.from_user(text)], streaming_callback=streaming_callback
                )
                return {"summary": result["replies"][0].text}

        summarizer_tool = ComponentTool(component=Summarizer(), name="summarizer", description="Summarizes text.")
        streamed: list[StreamingChunk] = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            streamed.append(chunk)

        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(id="1", tool_name="summarizer", arguments={"text": "A long text."})]
        )

        tool_messages, _ = await _run_tool_async(
            messages=[message],
            state=State(schema={}),
            tools=[summarizer_tool],
            streaming_callback=streaming_callback,
            enable_streaming_callback_passthrough=True,
            raise_on_failure=True,
        )

        result = tool_messages[0].tool_call_results[0].result
        assert isinstance(result, str)
        assert json.loads(result) == {"summary": "A short summary."}
        assert "A short summary." in "".join(chunk.content for chunk in streamed)

    @pytest.mark.asyncio
    async def test_async_streaming_callback_passthrough_to_async_tool_is_unchanged(self):
        received: list[Any] = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            pass

        async def async_tool(location: str, streaming_callback: Any) -> str:
            received.append(streaming_callback)
            return location

        tool = Tool(
            name="weather_tool",
            description="Async tool that accepts a streaming callback.",
            parameters=weather_parameters,
            async_function=async_tool,
        )
        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(id="1", tool_name="weather_tool", arguments={"location": "Berlin"})]
        )

        await _run_tool_async(
            messages=[message],
            state=State(schema={}),
            tools=[tool],
            streaming_callback=streaming_callback,
            enable_streaming_callback_passthrough=True,
        )

        assert received == [streaming_callback]

    @pytest.mark.asyncio
    async def test_async_callable_instance_passthrough_to_sync_tool(self):
        class StreamingCollector:
            def __init__(self) -> None:
                self.contents: list[str] = []

            async def __call__(self, chunk: StreamingChunk) -> None:
                self.contents.append(chunk.content)

        collector = StreamingCollector()

        await _run_tool_async(
            messages=[report_tool_call()],
            state=State(schema={}),
            tools=[make_report_tool()],
            streaming_callback=collector,
            enable_streaming_callback_passthrough=True,
        )

        assert collector.contents[:4] == ["drafting", "report", "on", "Berlin"]

    @pytest.mark.asyncio
    async def test_async_streaming_callback_passthrough_to_tool_on_loop_thread(self):
        """A sync tool running on the event loop's thread streams its chunks before its result, without deadlocking."""
        streamed: list[str] = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            streamed.append("tool_result" if chunk.tool_call_result else chunk.finish_reason or chunk.content)
            await asyncio.sleep(0)

        tool_messages, _ = await asyncio.wait_for(
            _run_tool_async(
                messages=[report_tool_call()],
                state=State(schema={}),
                tools=[make_report_tool(LoopThreadTool)],
                streaming_callback=streaming_callback,
                enable_streaming_callback_passthrough=True,
            ),
            timeout=5,
        )

        assert tool_messages[0].tool_call_results[0].result == "report on Berlin"
        assert streamed == ["drafting", "report", "on", "Berlin", "tool_result", "tool_call_results"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Tool, LoopThreadTool])
    async def test_async_streaming_callback_error_in_sync_tool_is_not_lost(self, tool_class: type[Tool]) -> None:
        async def streaming_callback(chunk: StreamingChunk) -> None:
            if not chunk.tool_call_result and chunk.finish_reason is None:
                raise RuntimeError("Streaming failed")

        with pytest.raises(ToolInvocationError, match="Streaming failed"):
            await _run_tool_async(
                messages=[report_tool_call()],
                state=State(schema={}),
                tools=[make_report_tool(tool_class)],
                streaming_callback=streaming_callback,
                enable_streaming_callback_passthrough=True,
                raise_on_failure=True,
            )

        tool_messages, _ = await _run_tool_async(
            messages=[report_tool_call()],
            state=State(schema={}),
            tools=[make_report_tool(tool_class)],
            streaming_callback=streaming_callback,
            enable_streaming_callback_passthrough=True,
            raise_on_failure=False,
        )
        result = tool_messages[0].tool_call_results[0]
        assert result.error
        assert "Streaming failed" in str(result.result)

    @pytest.mark.parametrize("close_loop", [False, True])
    def test_thread_safe_streaming_callback_raises_when_loop_is_not_running(self, close_loop: bool) -> None:
        async def streaming_callback(chunk: StreamingChunk) -> None:
            pass

        loop = asyncio.new_event_loop()
        if close_loop:
            loop.close()
        callback = _ThreadSafeStreamingCallback(callback=streaming_callback, loop=loop)

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(RuntimeError, match="event loop is not running"):
                    callback(StreamingChunk(content="hello"))
                gc.collect()
        finally:
            loop.close()

        assert not [w for w in caught if "never awaited" in str(w.message)]
