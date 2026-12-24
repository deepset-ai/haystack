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

    def test_exit_reason_tool_selects_matching_tool_message(self):
        submit_msg = ChatMessage.from_tool(
            tool_result="SUBMITTED:$84", origin=ToolCall(id="1", tool_name="submit_answer", arguments={"answer": "$84"})
        )
        audit_msg = ChatMessage.from_tool(
            tool_result="AUDITED:completed",
            origin=ToolCall(id="2", tool_name="record_audit", arguments={"event": "completed"}),
        )
        result = {"messages": [submit_msg, audit_msg], "last_message": audit_msg, "exit_reason": "submit_answer"}
        assert agent_result_to_string(result=result) == json.dumps(submit_msg.to_dict(), ensure_ascii=False)

    def test_exit_reason_tool_selects_last_matching_tool_message(self):
        first_submit = ChatMessage.from_tool(
            tool_result="error",
            origin=ToolCall(id="1", tool_name="submit_answer", arguments={"answer": "$0"}),
            error=True,
        )
        second_submit = ChatMessage.from_tool(
            tool_result="SUBMITTED:$84", origin=ToolCall(id="2", tool_name="submit_answer", arguments={"answer": "$84"})
        )
        audit_msg = ChatMessage.from_tool(
            tool_result="AUDITED:completed",
            origin=ToolCall(id="3", tool_name="record_audit", arguments={"event": "completed"}),
        )
        result = {
            "messages": [first_submit, second_submit, audit_msg],
            "last_message": audit_msg,
            "exit_reason": "submit_answer",
        }
        assert agent_result_to_string(result=result) == json.dumps(second_submit.to_dict(), ensure_ascii=False)

    def test_exit_reason_custom_hook_falls_back_to_last_message(self):
        tool_msg = ChatMessage.from_tool(tool_result="42", origin=ToolCall(id="1", tool_name="lookup", arguments={}))
        reply = ChatMessage.from_assistant("Stopped by hook")
        result = {"messages": [tool_msg, reply], "last_message": reply, "exit_reason": "custom_stop"}
        assert agent_result_to_string(result=result) == "Stopped by hook"

    def test_exit_reason_tool_preserves_hook_appended_last_message(self):
        submit_msg = ChatMessage.from_tool(
            tool_result="SUBMITTED:$84",
            origin=ToolCall(id="1", tool_name="submit_answer", arguments={"answer": "$84"}),
        )
        hook_reply = ChatMessage.from_assistant("REPORT")
        result = {
            "messages": [submit_msg, hook_reply],
            "last_message": hook_reply,
            "exit_reason": "submit_answer",
        }
        assert agent_result_to_string(result=result) == "REPORT"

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

    def test_parent_agent_receives_exit_condition_tool_result_with_parallel_tool_calls(self):
        @tool
        def submit_answer(answer: str) -> str:
            """Submit the final answer."""
            return f"SUBMITTED:{answer}"

        @tool
        def record_audit(event: str) -> str:
            """Record an audit event."""
            return f"AUDITED:{event}"

        child_reply = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(id="c1", tool_name="submit_answer", arguments={"answer": "$84"}),
                ToolCall(id="c2", tool_name="record_audit", arguments={"event": "completed"}),
            ]
        )
        child = Agent(
            chat_generator=MockChatGenerator(responses=[child_reply]),
            tools=[submit_answer, record_audit],
            exit_conditions=["submit_answer"],
            max_agent_steps=3,
        )
        pricing_child = AgentTool(
            agent=child,
            name="pricing_child",
            description="Calculate and submit an invoice total and record an audit event.",
        )
        parent_call = ChatMessage.from_assistant(
            tool_calls=[
                ToolCall(
                    id="p1",
                    tool_name="pricing_child",
                    arguments={"messages": [{"role": "user", "content": "Bill two boxes at $42 each."}]},
                )
            ]
        )
        parent = Agent(
            chat_generator=MockChatGenerator(responses=[parent_call, ChatMessage.from_assistant("Done")]),
            tools=[pricing_child],
            max_agent_steps=3,
        )

        result = parent.run([ChatMessage.from_user("Bill two boxes at $42 each.")])
        child_results = [
            msg.tool_call_result.result
            for msg in result["messages"]
            if msg.tool_call_result is not None and msg.tool_call_result.origin.tool_name == "pricing_child"
        ]
        assert len(child_results) == 1
        payload = json.loads(child_results[0])
        assert payload["content"][0]["tool_call_result"]["origin"]["tool_name"] == "submit_answer"
        assert payload["content"][0]["tool_call_result"]["result"] == "SUBMITTED:$84"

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
