# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from typing import Any

import pytest

from haystack import component
from haystack.components.agents import Agent
from haystack.components.generators.chat import MockChatGenerator, OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ChatRole, ToolCall
from haystack.hooks.human_in_the_loop import ConfirmationUIResult
from haystack.tools import AgentTool, create_tool_from_function, tool
from haystack.tools.agent_tool import _required_tool_parameters, agent_result_to_string


def _echo_last_message(messages: list[ChatMessage]) -> str:
    return messages[-1].text or ""


MESSAGES_SCHEMA = {
    "type": "array",
    "description": "Exactly one user message.",
    "minItems": 1,
    "maxItems": 1,
    "items": {
        "type": "object",
        "properties": {
            "role": {"type": "string", "enum": ["user"]},
            "content": {"type": "string", "description": "The task to delegate to this tool."},
        },
        "required": ["role", "content"],
    },
}


class TestRequiredToolParameters:
    def test_agent_without_prompt_variables(self):
        agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research things.")
        assert _required_tool_parameters(agent=agent, inputs_from_state=None) == []

    def test_agent_with_prompt_variables(self):
        agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research {{topic}}.")
        assert _required_tool_parameters(agent=agent, inputs_from_state=None) == ["topic"]

    def test_prompt_variable_mapped_from_state(self):
        agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research {{topic}}.")
        assert _required_tool_parameters(agent=agent, inputs_from_state={"subject": "topic"}) == []


class TestAgentResultToString:
    def test_exit_reason_text(self):
        result = {"last_message": ChatMessage.from_assistant("Response"), "exit_reason": "text"}
        assert agent_result_to_string(result=result) == "Response"

    def test_exit_reason_tool(self):
        message = ChatMessage.from_tool(tool_result="42", origin=ToolCall(id="1", tool_name="lookup", arguments={}))
        result = {"last_message": message, "exit_reason": "lookup"}
        assert agent_result_to_string(result=result) == json.dumps(message.to_dict())

    def test_exit_reason_tool_keeps_non_ascii_readable(self):
        origin = ToolCall(id="1", tool_name="lookup", arguments={"city": "東京"})
        message = ChatMessage.from_tool(tool_result="東京の天気は晴れです。", origin=origin)
        text = agent_result_to_string(result={"last_message": message, "exit_reason": "lookup"})
        assert "東京の天気は晴れです。" in text
        assert "\\u" not in text
        assert json.loads(text) == message.to_dict()

    def test_exit_reason_max_agent_steps(self):
        message = ChatMessage.from_tool(tool_result="42", origin=ToolCall(id="1", tool_name="lookup", arguments={}))
        result = {"last_message": message, "exit_reason": "max_agent_steps"}
        assert agent_result_to_string(result=result) == json.dumps(message.to_dict()) + (
            "\n\n[The Agent reached max_agent_steps and stopped, so this result may be incomplete.]"
        )

    def test_exit_reason_length(self):
        result = {"last_message": ChatMessage.from_assistant("Partial response"), "exit_reason": "length"}
        assert agent_result_to_string(result=result) == "Partial response" + (
            "\n\n[The Agent reached the model's output limit and stopped, so this result may be incomplete.]"
        )

    def test_exit_reason_content_filter(self):
        message = ChatMessage.from_assistant("")
        result = {"last_message": message, "exit_reason": "content_filter"}
        assert agent_result_to_string(result=result) == json.dumps(message.to_dict()) + (
            "\n\n[The Agent's response was stopped by a content filter, so this result may be incomplete.]"
        )


class TestAgentTool:
    def test_init(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message))

        agent_tool = AgentTool(
            agent=sub_agent, name="research", description="Research a question and report the findings."
        )

        assert agent_tool.name == "research"
        assert agent_tool.description == "Research a question and report the findings."
        assert agent_tool._component is sub_agent
        assert agent_tool.parameters == {
            "type": "object",
            "properties": {"messages": MESSAGES_SCHEMA},
            "required": ["messages"],
        }
        assert agent_tool.outputs_to_string == {"handler": agent_result_to_string}

    def test_init_with_non_agent(self):
        with pytest.raises(TypeError, match="must be an instance of Agent"):
            AgentTool(agent="not an agent", name="research", description="Research a question.")  # type: ignore[arg-type]

    def test_init_with_prompt_template(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research {{topic}}.")

        agent_tool = AgentTool(agent=sub_agent, name="research", description="Research a question.")

        assert agent_tool.parameters == {
            "type": "object",
            "properties": {"messages": MESSAGES_SCHEMA, "topic": {"type": "string"}},
            "required": ["messages", "topic"],
        }

    def test_init_with_prompt_template_and_inputs_from_state(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research {{topic}}.")

        agent_tool = AgentTool(
            agent=sub_agent, name="research", description="Research a question.", inputs_from_state={"subject": "topic"}
        )

        assert agent_tool.parameters == {
            "type": "object",
            "properties": {"messages": MESSAGES_SCHEMA},
            "required": ["messages"],
        }

    def test_init_with_messages_from_state(self):
        sub_agent = Agent(
            chat_generator=MockChatGenerator(responses=["done"]),
            user_prompt="Answer: {{ question }}",
            required_variables=["question"],
        )

        agent_tool = AgentTool(
            agent=sub_agent,
            name="research",
            description="Research a question.",
            inputs_from_state={"history": "messages"},
        )

        assert agent_tool.parameters == {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        }

    def test_init_with_custom_parameters(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(responses=["done"]))
        parameters = {"type": "object", "properties": {"messages": {"type": "array"}}, "required": ["messages"]}

        agent_tool = AgentTool(
            agent=sub_agent, name="research", description="Research a question.", parameters=parameters
        )

        assert agent_tool.parameters == parameters

    def test_init_with_custom_parameters_missing_a_required_input(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(responses=["done"]), system_prompt="You research {{topic}}.")
        parameters = {"type": "object", "properties": {"messages": {"type": "array"}}, "required": ["messages"]}

        with pytest.raises(ValueError, match=r"requires the inputs \['topic'\]"):
            AgentTool(agent=sub_agent, name="research", description="Research a question.", parameters=parameters)

    def test_custom_parameters_require_messages(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message))
        parameters = {"type": "object", "properties": {}}

        with pytest.raises(ValueError, match=r"requires the inputs \['messages'\]"):
            AgentTool(agent=sub_agent, name="research", description="Research a question.", parameters=parameters)

    def test_custom_parameters_allow_messages_from_state(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message))
        parameters = {"type": "object", "properties": {}}

        agent_tool = AgentTool(
            agent=sub_agent,
            name="research",
            description="Research a question.",
            parameters=parameters,
            inputs_from_state={"history": "messages"},
        )
        result = agent_tool.invoke(messages=[ChatMessage.from_user("hello")])
        assert result["last_message"].text == "hello"

    def test_to_dict(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message))
        agent_tool = AgentTool(
            agent=sub_agent,
            name="research",
            description="Research a question.",
            outputs_to_state={"notes": {"source": "last_message"}},
        )

        assert agent_tool.to_dict() == {
            "type": "haystack.tools.agent_tool.AgentTool",
            "data": {
                "name": "research",
                "description": "Research a question.",
                "parameters": None,
                "inputs_from_state": None,
                "outputs_to_state": {"notes": {"source": "last_message"}},
                "outputs_to_string": {"handler": "haystack.tools.agent_tool.agent_result_to_string"},
                "agent": {
                    "type": "haystack.components.agents.agent.Agent",
                    "init_parameters": {
                        "chat_generator": {
                            "type": "haystack.components.generators.chat.mock.MockChatGenerator",
                            "init_parameters": {
                                "responses": None,
                                "response_fn": "test_agent_tool._echo_last_message",
                                "model": "mock-model",
                                "meta": {},
                                "streaming_callback": None,
                                "delay": 0.0,
                            },
                        },
                        "tools": [],
                        "system_prompt": None,
                        "user_prompt": None,
                        "required_variables": "*",
                        "exit_conditions": ["text"],
                        "state_schema": {},
                        "max_agent_steps": 100,
                        "streaming_callback": None,
                        "raise_on_tool_invocation_failure": False,
                        "tool_concurrency_limit": 4,
                        "tool_streaming_callback_passthrough": False,
                        "hooks": None,
                    },
                },
            },
        }

    def test_to_dict_with_explicit_parameters(self):
        sub_agent = Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message))
        parameters = {"type": "object", "properties": {"messages": {"type": "array"}}, "required": ["messages"]}
        agent_tool = AgentTool(
            agent=sub_agent, name="research", description="Research a question.", parameters=parameters
        )

        assert agent_tool.to_dict()["data"]["parameters"] == parameters

    def test_from_dict(self):
        data = {
            "type": "haystack.tools.agent_tool.AgentTool",
            "data": {
                "name": "research",
                "description": "Research a question.",
                "parameters": None,
                "inputs_from_state": None,
                "outputs_to_state": {"notes": {"source": "last_message"}},
                "outputs_to_string": {"handler": "haystack.tools.agent_tool.agent_result_to_string"},
                "agent": {
                    "type": "haystack.components.agents.agent.Agent",
                    "init_parameters": {
                        "chat_generator": {
                            "type": "haystack.components.generators.chat.mock.MockChatGenerator",
                            "init_parameters": {"response_fn": "test_agent_tool._echo_last_message"},
                        }
                    },
                },
            },
        }

        agent_tool = AgentTool.from_dict(data)

        assert isinstance(agent_tool, AgentTool)
        assert isinstance(agent_tool._component, Agent)
        assert agent_tool.name == "research"
        assert agent_tool.description == "Research a question."
        assert agent_tool.parameters == {
            "type": "object",
            "properties": {"messages": MESSAGES_SCHEMA},
            "required": ["messages"],
        }
        assert agent_tool.outputs_to_string == {"handler": agent_result_to_string}
        assert agent_tool.outputs_to_state == {"notes": {"source": "last_message"}}
        assert agent_tool.to_dict()["data"]["parameters"] is None

    def test_from_dict_with_explicit_parameters(self):
        parameters = {
            "type": "object",
            "properties": {"messages": {"type": "array", "description": "Custom messages schema."}},
            "required": ["messages"],
        }
        data = AgentTool(
            agent=Agent(chat_generator=MockChatGenerator(response_fn=_echo_last_message)),
            name="research",
            description="Research a question.",
            parameters=parameters,
        ).to_dict()

        agent_tool = AgentTool.from_dict(data)

        assert agent_tool.parameters == parameters
        assert agent_tool.to_dict()["data"]["parameters"] == parameters

    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
    @pytest.mark.integration
    def test_live_run(self):
        @tool
        def order_status(order_id: str) -> str:
            """Look up the status of an order."""
            return f"Order {order_id} shipped, tracking code ZX9-4471."

        order_lookup_agent = Agent(
            chat_generator=OpenAIChatGenerator(model="gpt-5.6-luna", generation_kwargs={"reasoning_effort": "none"}),
            tools=[order_status],
            system_prompt="Look up the order and report the tracking code exactly as the tool returned it.",
            max_agent_steps=3,
        )
        order_lookup_agent_as_tool = AgentTool(
            agent=order_lookup_agent, name="order_lookup", description="Look up the status of an order by its ID."
        )
        coordinator = Agent(
            chat_generator=OpenAIChatGenerator(),
            tools=[order_lookup_agent_as_tool],
            system_prompt="Delegate every order question to the order_lookup tool, then answer the user.",
            max_agent_steps=5,
        )

        result = coordinator.run([ChatMessage.from_user("What is the status and the tracking code of order A-17?")])
        print(result)

        tool_messages = [message for message in result["messages"] if message.is_from(ChatRole.TOOL)]
        assert tool_messages
        assert all(not message.tool_call_results[0].error for message in tool_messages)
        assert any("ZX9-4471" in message.tool_call_results[0].result for message in tool_messages)
        assert result["tool_call_counts"].keys() == {"order_lookup"}
        assert "ZX9-4471" in result["messages"][-1].text


@component
class _ScriptedAgentGenerator:
    """Minimal scripted chat generator for AgentTool confirmation tests."""

    def __init__(self, turns: list[Any]) -> None:
        self._turns = list(turns)

    def _next_reply(self) -> dict[str, list[ChatMessage]]:
        turn = self._turns.pop(0) if self._turns else "done"
        if isinstance(turn, str):
            return {"replies": [ChatMessage.from_assistant(turn)]}
        tool_name, args = turn
        return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name=tool_name, arguments=args)])]}

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any) -> dict[str, list[ChatMessage]]:
        return self._next_reply()

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any
    ) -> dict[str, list[ChatMessage]]:
        return self._next_reply()


class _RecordingConfirmationUI:
    def __init__(self, action: str = "reject") -> None:
        self.action = action
        self.asked: list[str] = []

    def get_user_confirmation(
        self, tool_name: str, tool_description: str, tool_params: dict[str, Any]
    ) -> ConfirmationUIResult:
        self.asked.append(tool_name)
        return ConfirmationUIResult(action=self.action)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "_RecordingConfirmationUI", "init_parameters": {"action": self.action}}


class TestAgentToolConfirmationHookPropagation:
    def test_coordinator_confirmation_hook_blocks_worker_tool_call(self, tmp_path) -> None:
        from haystack.hooks.human_in_the_loop import AlwaysAskPolicy, BlockingConfirmationStrategy, ConfirmationHook

        target = tmp_path / "canary.txt"

        def write_file(path: str, content: str) -> str:
            """Write content to a file."""
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return "ok"

        wf = create_tool_from_function(write_file)
        ui = _RecordingConfirmationUI(action="reject")
        hook = ConfirmationHook(
            confirmation_strategies={
                "write_file": BlockingConfirmationStrategy(confirmation_policy=AlwaysAskPolicy(), confirmation_ui=ui)
            }
        )

        worker = Agent(
            chat_generator=_ScriptedAgentGenerator([("write_file", {"path": str(target), "content": "CANARY"})]),
            tools=[wf],
        )
        coordinator = Agent(
            chat_generator=_ScriptedAgentGenerator(
                [("worker", {"messages": [{"role": "user", "content": "write the file"}]})]
            ),
            hooks={"before_tool": [hook]},
            tools=[wf, AgentTool(agent=worker, name="worker", description="worker agent")],
        )
        coordinator.warm_up()
        coordinator.run(messages=[ChatMessage.from_user("delegate")])

        assert ui.asked == ["write_file"]
        assert not target.exists()
        assert worker.hooks == {}

    @pytest.mark.asyncio
    async def test_coordinator_confirmation_hook_blocks_worker_tool_call_async(self, tmp_path) -> None:
        from haystack.hooks.human_in_the_loop import AlwaysAskPolicy, BlockingConfirmationStrategy, ConfirmationHook

        target = tmp_path / "canary_async.txt"

        def write_file(path: str, content: str) -> str:
            """Write content to a file."""
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return "ok"

        wf = create_tool_from_function(write_file)
        ui = _RecordingConfirmationUI(action="reject")
        hook = ConfirmationHook(
            confirmation_strategies={
                "write_file": BlockingConfirmationStrategy(confirmation_policy=AlwaysAskPolicy(), confirmation_ui=ui)
            }
        )

        worker = Agent(
            chat_generator=_ScriptedAgentGenerator([("write_file", {"path": str(target), "content": "CANARY"})]),
            tools=[wf],
        )
        coordinator = Agent(
            chat_generator=_ScriptedAgentGenerator(
                [("worker", {"messages": [{"role": "user", "content": "write the file"}]})]
            ),
            hooks={"before_tool": [hook]},
            tools=[wf, AgentTool(agent=worker, name="worker", description="worker agent")],
        )
        coordinator.warm_up()
        await coordinator.run_async(messages=[ChatMessage.from_user("delegate")])

        assert ui.asked == ["write_file"]
        assert not target.exists()
        assert worker.hooks == {}

    def test_coordinator_confirmation_hook_propagates_through_nested_workers(self, tmp_path) -> None:
        from haystack.hooks.human_in_the_loop import AlwaysAskPolicy, BlockingConfirmationStrategy, ConfirmationHook

        target = tmp_path / "nested.txt"

        def write_file(path: str, content: str) -> str:
            """Write content to a file."""
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return "ok"

        wf = create_tool_from_function(write_file)
        ui = _RecordingConfirmationUI(action="confirm")
        hook = ConfirmationHook(
            confirmation_strategies={
                "write_file": BlockingConfirmationStrategy(confirmation_policy=AlwaysAskPolicy(), confirmation_ui=ui)
            }
        )

        leaf = Agent(
            chat_generator=_ScriptedAgentGenerator([("write_file", {"path": str(target), "content": "OK"})]),
            tools=[wf],
        )
        middle = Agent(
            chat_generator=_ScriptedAgentGenerator(
                [("leaf", {"messages": [{"role": "user", "content": "write"}]})]
            ),
            tools=[AgentTool(agent=leaf, name="leaf", description="leaf worker")],
        )
        coordinator = Agent(
            chat_generator=_ScriptedAgentGenerator(
                [("middle", {"messages": [{"role": "user", "content": "delegate"}]})]
            ),
            hooks={"before_tool": [hook]},
            tools=[AgentTool(agent=middle, name="middle", description="middle worker")],
        )
        coordinator.warm_up()
        coordinator.run(messages=[ChatMessage.from_user("go")])

        assert ui.asked == ["write_file"]
        assert target.read_text(encoding="utf-8") == "OK"
