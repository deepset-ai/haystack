# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os

import pytest

from haystack.components.agents import Agent
from haystack.components.generators.chat import MockChatGenerator, OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ChatRole, ToolCall
from haystack.tools import AgentTool, tool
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

    def test_exit_condition_tool_result_when_another_tool_call_comes_last(self):
        exit_message = ChatMessage.from_tool(
            tool_result="SUBMITTED:$84", origin=ToolCall(id="1", tool_name="submit_answer", arguments={})
        )
        audit_message = ChatMessage.from_tool(
            tool_result="AUDITED:completed", origin=ToolCall(id="2", tool_name="record_audit", arguments={})
        )
        result = {
            "messages": [ChatMessage.from_user("Compute the total"), exit_message, audit_message],
            "last_message": audit_message,
            "exit_reason": "submit_answer",
        }
        text = agent_result_to_string(result=result)
        assert json.loads(text) == exit_message.to_dict()
        assert "AUDITED" not in text

    def test_exit_condition_tool_called_twice_returns_the_last_result(self):
        first = ChatMessage.from_tool(
            tool_result="SUBMITTED:$1", origin=ToolCall(id="1", tool_name="submit_answer", arguments={})
        )
        second = ChatMessage.from_tool(
            tool_result="SUBMITTED:$84", origin=ToolCall(id="3", tool_name="submit_answer", arguments={})
        )
        audit_message = ChatMessage.from_tool(
            tool_result="AUDITED:completed", origin=ToolCall(id="4", tool_name="record_audit", arguments={})
        )
        result = {
            "messages": [first, second, audit_message],
            "last_message": audit_message,
            "exit_reason": "submit_answer",
        }
        assert json.loads(agent_result_to_string(result=result)) == second.to_dict()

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

    def test_calling_agent_receives_the_exit_condition_tool_result(self):
        @tool
        def submit_answer(total: str) -> str:
            """Submit the final answer."""
            return f"SUBMITTED:{total}"

        @tool
        def record_audit(event: str) -> str:
            """Record an audit event."""
            return f"AUDITED:{event}"

        child_replies = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id="1", tool_name="submit_answer", arguments={"total": "$84"}),
                ToolCall(id="2", tool_name="record_audit", arguments={"event": "completed"}),
            ]
        )
        pricing_child = Agent(
            chat_generator=MockChatGenerator(responses=[child_replies]),
            tools=[submit_answer, record_audit],
            exit_conditions=["submit_answer"],
        )
        pricing_tool = AgentTool(agent=pricing_child, name="pricing_child", description="Compute invoice totals.")
        coordinator = Agent(
            chat_generator=MockChatGenerator(
                responses=[
                    ChatMessage.from_assistant(
                        tool_calls=[
                            ToolCall(
                                id="p1",
                                tool_name="pricing_child",
                                arguments={"messages": [{"role": "user", "content": "Compute the total"}]},
                            )
                        ]
                    ),
                    ChatMessage.from_assistant("The total is ready."),
                ]
            ),
            tools=[pricing_tool],
        )

        result = coordinator.run([ChatMessage.from_user("What is the invoice total?")])

        tool_results = [
            tool_call_result.result for message in result["messages"] for tool_call_result in message.tool_call_results
        ]
        assert any("SUBMITTED:$84" in tool_result for tool_result in tool_results)
        assert all("AUDITED:completed" not in tool_result for tool_result in tool_results)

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
