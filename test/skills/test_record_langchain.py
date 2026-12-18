# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import pytest

# LangChain is not a test dependency of Haystack, so these tests only run where it is installed, for example in the
# environment of a LangChain project: `python -m pytest --noconftest -c /dev/null test/skills/test_record_langchain.py`.
pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_core.tools import BaseTool, tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parents[2] / "skills" / "langchain-to-haystack" / "scripts"


def _load(name):
    """Load a script of the skill once. The recorders import `behavior_record` by its name."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


ScriptUsedUpError = _load("behavior_record").ScriptUsedUpError
LangChainRecorder = _load("record_langchain").LangChainRecorder

_WEATHER_CALL = {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}
_E1 = {
    "name": "E1",
    "input": "What is the weather in Berlin?",
    "replies": [{"tool_calls": [_WEATHER_CALL]}, {"text": "It is cloudy in Berlin."}],
    "tool_results": {"get_weather": ["Cloudy, 12 degrees"]},
}
_MESSAGES = [SystemMessage(content="You are a weather assistant."), HumanMessage(content=_E1["input"])]
_HEARD = [
    {"role": "system", "text": "You are a weather assistant."},
    {"role": "user", "text": "What is the weather in Berlin?"},
]


def get_weather(city: str, days: float = 1) -> str:
    """Return the weather in a city."""
    raise AssertionError("A stand-in must not run the tool.")


def get_time(city: str) -> str:
    """Return the time in a city."""
    return f"09:00 in {city}"


class GraphRecursionError(RecursionError):
    """Has the name of the exception that LangGraph raises at its limit of steps."""


class WeatherTool(BaseTool):
    name: str = "get_weather"
    description: str = "Return the weather in a city."

    def _run(self, city: str, days: float = 1) -> str:
        raise AssertionError("A stand-in must not run the tool.")

    async def _arun(self, city: str, days: float = 1) -> str:
        raise AssertionError("A stand-in must not run the tool.")


def _answer(call, old_tool):
    """Run a tool for one tool call of the model, the way an agent does, and give the message with its result."""
    return ToolMessage(content=str(old_tool.invoke(call["args"])), tool_call_id=call["id"])


class TestScriptedModel:
    def test_run_is_written_down_with_what_the_model_and_the_tool_got(self):
        recorder = LangChainRecorder("scripted")
        weather = recorder.stand_in(tool(get_weather))
        model = recorder.model().bind_tools([weather])

        with recorder.run(_E1) as run:
            first = model.invoke(_MESSAGES)
            result = _answer(first.tool_calls[0], weather)
            recorder.finish(model.invoke([*_MESSAGES, first, result]))

        asked = [{"id": "call_1_0", **_WEATHER_CALL}]
        tools = [
            {
                "name": "get_weather",
                "description": "Return the weather in a city.",
                "parameters": convert_to_openai_tool(get_weather)["function"]["parameters"],
            }
        ]
        written = run.to_dict()
        tool_message = written["model_calls"][1]["messages"][3]
        assert written == {
            "scenario": "E1",
            "model_calls": [
                {"messages": _HEARD, "tools": tools, "reply": {"text": "", "tool_calls": asked}},
                {
                    "messages": [*_HEARD, {"role": "assistant", "text": "", "tool_calls": asked}, tool_message],
                    "tools": tools,
                    "reply": {"text": "It is cloudy in Berlin.", "tool_calls": []},
                },
            ],
            # LangChain turns the `2` of the model into `2.0`, because the argument is a `float`.
            "tool_calls": [
                {
                    "turn": 1,
                    "name": "get_weather",
                    "arguments": {"city": "Berlin", "days": 2.0},
                    "result": "Cloudy, 12 degrees",
                }
            ],
            "exit": "finished",
            "exit_detail": None,
            "final_answer": "It is cloudy in Berlin.",
        }
        assert (tool_message["role"], tool_message["text"], tool_message["tool_call_id"]) == (
            "tool",
            "Cloudy, 12 degrees",
            "call_1_0",
        )

    @pytest.mark.parametrize("make", [lambda: get_weather, lambda: tool(get_weather), WeatherTool], ids=repr)
    def test_model_reads_the_same_about_a_stand_in_as_about_the_tool(self, make):
        old_tool = make()

        stand_in = LangChainRecorder("scripted").stand_in(old_tool)

        assert convert_to_openai_tool(stand_in) == convert_to_openai_tool(old_tool)

    def test_stand_in_of_a_tool_class_answers_from_the_scenario(self):
        recorder = LangChainRecorder("scripted")
        weather = recorder.stand_in(WeatherTool())

        with recorder.run(_E1) as run:
            result = weather.invoke({"city": "Berlin", "days": 2})

        assert result == "Cloudy, 12 degrees"
        assert [call["name"] for call in run.tool_calls] == ["get_weather"]

    def test_watched_tool_runs_as_it_is_and_its_call_is_written_down(self):
        recorder = LangChainRecorder("scripted")
        watched = recorder.watch(tool(get_time))

        with recorder.run(_E1) as run:
            result = watched.invoke({"city": "Berlin"})

        assert result == "09:00 in Berlin"
        assert run.tool_calls == [
            {"turn": 0, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00 in Berlin"}
        ]

    def test_watched_tool_answers_from_a_scenario_that_has_results_for_it(self):
        recorder = LangChainRecorder("scripted")
        watched = recorder.watch(tool(get_time))
        scenario = {**_E1, "tool_results": {"get_time": [{"raises": "The clock is broken.", "type": "OSError"}]}}

        with recorder.run(scenario) as run, pytest.raises(OSError, match="The clock is broken."):
            watched.invoke({"city": "Berlin"})

        assert run.tool_calls == [
            {"turn": 0, "name": "get_time", "arguments": {"city": "Berlin"}, "error": "OSError: The clock is broken."}
        ]
        assert (recorder.record.stand_ins, recorder.record.watched) == ([], ["get_time"])

    def test_model_call_fails_the_way_the_scenario_says(self):
        recorder = LangChainRecorder("scripted")
        scenario = {**_E1, "replies": [{"raises": "The provider is down.", "type": "ConnectionError"}]}

        with recorder.run(scenario) as run, pytest.raises(ConnectionError, match="The provider is down."):
            recorder.model().invoke(_MESSAGES)

        assert run.model_calls == [{"messages": _HEARD, "tools": [], "error": "ConnectionError: The provider is down."}]

    def test_function_call_form_writes_the_call_the_way_old_agents_read_it(self):
        recorder = LangChainRecorder("scripted", form="function_call")

        with recorder.run(_E1) as run:
            reply = recorder.model().invoke(_MESSAGES)

        assert reply.additional_kwargs == {
            "function_call": {"name": "get_weather", "arguments": '{"city": "Berlin", "days": 2}'}
        }
        assert run.model_calls[0]["reply"]["tool_calls"] == [{"id": "function_call_1", **_WEATHER_CALL}]

    def test_function_as_form_writes_every_reply_as_text(self):
        def as_action(reply):
            calls = reply["tool_calls"]
            return f"Action: {calls[0]['name']}" if calls else f"Final Answer: {reply['text']}"

        recorder = LangChainRecorder("scripted", form=as_action)

        with recorder.run(_E1):
            model = recorder.model()
            replies = [model.invoke(_MESSAGES).content, model.invoke(_MESSAGES).content]

        assert replies == ["Action: get_weather", "Final Answer: It is cloudy in Berlin."]

    def test_structured_reply_becomes_a_call_to_the_format_that_is_named(self):
        scenario = {**_E1, "replies": [{"structured": {"city": "Berlin", "degrees": 12}}] * 2}
        forecast = {"name": "Forecast", "description": "The forecast.", "parameters": {"type": "object"}}
        recorder = LangChainRecorder("scripted", structured_output_tools=["Forecast"])

        with recorder.run(scenario):
            with_format = recorder.model().bind_tools([get_weather, forecast]).invoke(_MESSAGES)
            without_format = recorder.model().bind_tools([get_weather]).invoke(_MESSAGES)

        assert [(call["name"], call["args"]) for call in with_format.tool_calls] == [
            ("Forecast", {"city": "Berlin", "degrees": 12})
        ]
        assert (without_format.content, without_format.tool_calls) == ('{"city": "Berlin", "degrees": 12}', [])

    def test_scenario_with_too_few_replies_stops_the_model_and_is_marked(self):
        recorder = LangChainRecorder("scripted")
        scenario = {**_E1, "replies": []}

        with recorder.run(scenario) as run, pytest.raises(ScriptUsedUpError, match="has 0 replies"):
            recorder.model().invoke(_MESSAGES)

        assert run.to_dict()["used_up"] == ["Scenario 'E1' has 0 replies, and the code asked for one more."]


class TestEndOfARun:
    @pytest.mark.parametrize(
        "answer, expected",
        [
            ("It is cloudy.", ("finished", None)),
            (AIMessage(content="It is cloudy."), ("finished", None)),
            ("Agent stopped due to max iterations.", ("limit", "Agent stopped due to max iterations.")),
        ],
    )
    def test_answer_that_langchain_gives_at_its_limit_counts_as_limit(self, answer, expected):
        recorder = LangChainRecorder("scripted")

        with recorder.run(_E1) as run:
            recorder.finish(answer)

        assert (run.to_dict()["exit"], run.to_dict()["exit_detail"]) == expected

    def test_exception_ends_the_run_as_error_and_the_one_of_langgraph_as_limit(self):
        recorder = LangChainRecorder("scripted")

        with recorder.run(_E1) as failed:
            raise ValueError("The service is down.")
        with recorder.run({**_E1, "name": "limit"}) as stopped:
            raise GraphRecursionError("Recursion limit of 5 reached.\nFor troubleshooting, see the docs.")

        assert (failed.to_dict()["exit"], failed.to_dict()["exit_detail"]) == (
            "error",
            "ValueError: The service is down.",
        )
        assert (stopped.to_dict()["exit"], stopped.to_dict()["exit_detail"]) == (
            "limit",
            "GraphRecursionError: Recursion limit of 5 reached. For troubleshooting, see the docs.",
        )


class TestRunsOnARealModel:
    def test_listener_writes_down_every_call_of_a_model_that_it_does_not_replace(self):
        # The model of a second recorder plays the real model, so the test calls none.
        real = LangChainRecorder("scripted")
        recorder = LangChainRecorder("model")

        with real.run(_E1), recorder.run(_E1) as run:
            reply = real.model().invoke(_MESSAGES, config={"callbacks": [recorder.listener()]})
            recorder.finish(reply)

        assert run.model_calls == [
            {
                "messages": _HEARD,
                "tools": None,
                "reply": {"text": "", "tool_calls": [{"id": "call_1_0", **_WEATHER_CALL}]},
            }
        ]
        assert sorted(recorder.record.not_recorded) == ["tool_descriptions", "tool_names", "tool_parameters"]

    def test_scripted_model_and_listener_belong_to_one_kind_of_record_each(self):
        with pytest.raises(ValueError, match="A record of kind 'model' runs on the real model."):
            LangChainRecorder("model").model()
        with pytest.raises(ValueError, match="In a scripted run the model from 'model\\(\\)' writes the calls down."):
            LangChainRecorder("scripted").listener()
