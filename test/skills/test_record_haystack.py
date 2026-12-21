# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import functools
import json
from pathlib import Path
from typing import Any

import pytest
from behavior_record import replay_scenarios
from compare_runs import compare_records
from pydantic import BaseModel
from record_haystack import HaystackRecorder

import haystack
from haystack import component
from haystack.components.agents import Agent, State
from haystack.dataclasses import ChatMessage
from haystack.hooks.structured_output import StructuredOutputHook
from haystack.tools import ComponentTool, Tool

_ROOT = Path(__file__).resolve().parents[2]
# Written by `record_langchain.py` with langchain 1.5.3: a `create_agent` with the system prompt, the tool and the
# scenarios below, run on the scripted model.
_OLD_RECORD = _ROOT / "test" / "test_files" / "json" / "langchain_weather_agent_record.json"


_SYSTEM_PROMPT = "You are a weather assistant."
_PARAMETERS = {
    "properties": {"city": {"type": "string"}, "days": {"default": 1, "type": "number"}},
    "required": ["city"],
    "type": "object",
}
_WEATHER_CALL = {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}
_E1: dict[str, Any] = {
    "name": "E1",
    "input": "What is the weather in Berlin?",
    "replies": [{"tool_calls": [_WEATHER_CALL]}, {"text": "It is cloudy in Berlin."}],
    "tool_results": {"get_weather": ["Cloudy, 12 degrees"]},
}
_FAILING_TOOL: dict[str, Any] = {
    "name": "failing-tool",
    "input": "What is the weather in Atlantis?",
    "replies": [
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Atlantis", "days": 1}}]},
        {"text": "I could not get the weather."},
    ],
    "tool_results": {"get_weather": [{"raises": "The service is down.", "type": "ValueError"}]},
}
_SYSTEM_MESSAGE = {"role": "system", "text": _SYSTEM_PROMPT}
_WEATHER_TOOL = {"name": "get_weather", "description": "Return the weather in a city.", "parameters": _PARAMETERS}
_ASKED = [{"id": "call_1_0", **_WEATHER_CALL}]


class Forecast(BaseModel):
    city: str
    degrees: int


def _get_weather(city: str, days: float = 1) -> str:
    raise AssertionError("A stand-in must not run the tool.")


def _get_time(city: str) -> str:
    return f"09:00 in {city}"


async def _get_time_async(city: str) -> str:
    return f"09:00 in {city}"


def _with_client(function):
    """Hand a client to a tool function, as a decorator of a project does."""

    @functools.wraps(function)
    def wrapper(**arguments):
        return function(client="the real client", **arguments)

    return wrapper


@_with_client
def _get_time_with_client(city: str, client: str) -> str:
    raise AssertionError("A stand-in must not run the tool.")


def _remember_city(city: str, state: State) -> str:
    state.set("city", city)
    return f"Noted {city}."


def _greet(city: str, user: str) -> str:
    return f"Hello {user} in {city}."


def _forecast_text(forecast: dict[str, Any]) -> str:
    return f"{forecast['sky']}, {forecast['degrees']} degrees"


@component
class _Search:
    """A component that says what ran of it."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def warm_up(self) -> None:
        self.ran.append("warm_up")

    @component.output_types(documents=list[str])
    def run(self, query: str) -> dict[str, list[str]]:
        self.ran.append("run")
        return {"documents": [f"A real document about {query}."]}


def _weather_tool(**options):
    return Tool(
        name="get_weather",
        description="Return the weather in a city.",
        parameters=_PARAMETERS,
        function=_get_weather,
        **options,
    )


def _time_tool(**functions):
    parameters = {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}
    return Tool(name="get_time", description="Return the time in a city.", parameters=parameters, **functions)


def _record(recorder, scenarios, tmp_path, **agent_options):
    """Run the scenarios on an agent with the stand-in of the weather tool, and give the record as it is written."""
    options = {"system_prompt": _SYSTEM_PROMPT, **agent_options}
    if "tools" not in options:
        options["tools"] = [recorder.stand_in(_weather_tool())]
    agent = Agent(chat_generator=recorder.generator(), **options)
    for scenario in scenarios:
        with recorder.run(scenario):
            result = agent.run(messages=[ChatMessage.from_user(scenario["input"])])
            recorder.finish_agent(result, structured_output_key=options.get("state_schema") and "structured_output")
    recorder.write(tmp_path / "new.json")
    return json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))


class TestScriptedRuns:
    def test_run_is_written_down_with_what_the_model_and_the_tool_got(self, tmp_path):
        record = _record(HaystackRecorder("scripted"), [_E1], tmp_path)

        user = {"role": "user", "text": "What is the weather in Berlin?"}
        assert record == {
            "format": 1,
            "side": "new",
            "kind": "scripted",
            "made_with": f"haystack-ai {haystack.__version__}",
            "not_recorded": {},
            "structured_output_tools": [],
            "stand_ins": ["get_weather"],
            "watched": [],
            "runs": [
                {
                    "scenario": "E1",
                    "model_calls": [
                        {
                            "messages": [_SYSTEM_MESSAGE, user],
                            "tools": [_WEATHER_TOOL],
                            "reply": {"text": "", "tool_calls": _ASKED},
                        },
                        {
                            "messages": [
                                _SYSTEM_MESSAGE,
                                user,
                                {"role": "assistant", "text": "", "tool_calls": _ASKED},
                                {
                                    "role": "tool",
                                    "text": "Cloudy, 12 degrees",
                                    "tool_call_id": "call_1_0",
                                    "error": False,
                                },
                            ],
                            "tools": [_WEATHER_TOOL],
                            "reply": {"text": "It is cloudy in Berlin.", "tool_calls": []},
                        },
                    ],
                    "tool_calls": [
                        {
                            "turn": 1,
                            "name": "get_weather",
                            "arguments": {"city": "Berlin", "days": 2},
                            "result": "Cloudy, 12 degrees",
                        }
                    ],
                    "exit": "finished",
                    "exit_detail": "text",
                    "final_answer": "It is cloudy in Berlin.",
                }
            ],
        }

    def test_stand_in_fails_the_way_the_scenario_says_and_the_error_goes_back_to_the_model(self, tmp_path):
        run = _record(HaystackRecorder("scripted"), [_FAILING_TOOL], tmp_path)["runs"][0]

        assert run["tool_calls"] == [
            {
                "turn": 1,
                "name": "get_weather",
                "arguments": {"city": "Atlantis", "days": 1},
                "error": "ValueError: The service is down.",
            }
        ]
        assert run["model_calls"][1]["messages"][-1] == {
            "role": "tool",
            "text": "Failed to invoke Tool `get_weather` with parameters {'city': 'Atlantis', 'days': 1}. "
            "Error: The service is down.",
            "tool_call_id": "call_1_0",
            "error": True,
        }
        assert (run["exit"], run["final_answer"]) == ("finished", "I could not get the weather.")

    def test_watched_tool_runs_as_it_is_and_its_call_is_written_down(self, tmp_path):
        recorder = HaystackRecorder("scripted")
        scenario: dict[str, Any] = {
            "name": "time",
            "input": "What time is it in Berlin?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {"city": "Berlin"}}]}, {"text": "09:00."}],
        }

        run = _record(recorder, [scenario], tmp_path, tools=[recorder.watch(_time_tool(function=_get_time))])["runs"][0]

        assert run["tool_calls"] == [
            {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00 in Berlin"}
        ]
        assert run["model_calls"][1]["messages"][-1]["text"] == "09:00 in Berlin"

    def test_stand_in_that_is_passed_to_the_run_takes_the_place_of_the_tool_of_the_agent(self):
        recorder = HaystackRecorder("scripted")
        agent = Agent(chat_generator=recorder.generator(), tools=[_weather_tool()], system_prompt=_SYSTEM_PROMPT)

        with recorder.run(_E1) as run:
            messages = [ChatMessage.from_user(_E1["input"])]
            recorder.finish_agent(agent.run(messages=messages, tools=[recorder.stand_in(_weather_tool())]))

        assert [call["result"] for call in run.tool_calls] == ["Cloudy, 12 degrees"]
        assert run.to_dict()["final_answer"] == "It is cloudy in Berlin."

    def test_watched_tool_answers_from_a_scenario_that_has_results_for_it(self, tmp_path):
        recorder = HaystackRecorder("scripted")
        scenario = {
            "name": "failing-time",
            "input": "What time is it in Berlin?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {"city": "Berlin"}}]}, {"text": "No idea."}],
            "tool_results": {"get_time": [{"raises": "The clock is broken.", "type": "OSError"}]},
        }

        record = _record(recorder, [scenario], tmp_path, tools=[recorder.watch(_time_tool(function=_get_time))])

        assert record["runs"][0]["tool_calls"] == [
            {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "error": "OSError: The clock is broken."}
        ]
        assert (record["stand_ins"], record["watched"]) == ([], ["get_time"])

    def test_call_that_python_refuses_is_not_written_down_as_a_call_of_the_tool(self, tmp_path):
        scenario = {
            **_E1,
            "replies": [{"tool_calls": [{"name": "get_weather", "arguments": {"days": 2}}]}, {"text": "Which city?"}],
        }

        run = _record(HaystackRecorder("scripted"), [scenario], tmp_path)["runs"][0]

        # The stand-in doesn't call the function, so the error is not word for word the one of the call.
        assert run["tool_calls"] == []
        assert run["model_calls"][1]["messages"][-1] == {
            "role": "tool",
            "text": "Failed to invoke Tool `get_weather` with parameters {'days': 2}. "
            "Error: missing a required argument: 'city'",
            "tool_call_id": "call_1_0",
            "error": True,
        }

    def test_call_of_a_watched_tool_that_python_refuses_fails_with_the_error_of_the_call(self, tmp_path):
        recorder = HaystackRecorder("scripted")
        scenario = {
            "name": "time",
            "input": "What time is it?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {}}]}, {"text": "Which city?"}],
        }

        run = _record(recorder, [scenario], tmp_path, tools=[recorder.watch(_time_tool(function=_get_time))])["runs"][0]

        assert run["tool_calls"] == []
        assert run["model_calls"][1]["messages"][-1]["text"] == (
            "Failed to invoke Tool `get_time` with parameters {}. "
            "Error: _get_time() missing 1 required positional argument: 'city'"
        )

    def test_stand_in_does_not_run_a_function_behind_a_decorator_that_adds_an_argument(self, tmp_path):
        recorder = HaystackRecorder("scripted")
        scenario = {
            "name": "time",
            "input": "What time is it in Berlin?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {"city": "Berlin"}}]}, {"text": "09:00."}],
            "tool_results": {"get_time": ["09:00 in Berlin"]},
        }
        stand_in = recorder.stand_in(_time_tool(function=_get_time_with_client))

        run = _record(recorder, [scenario], tmp_path, tools=[stand_in])["runs"][0]

        assert run["tool_calls"] == [
            {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00 in Berlin"}
        ]
        assert run["model_calls"][1]["messages"][-1]["text"] == "09:00 in Berlin"

    def test_stand_in_of_a_component_tool_runs_nothing_of_the_component(self):
        search = _Search()
        search_tool = ComponentTool(
            component=search,
            name="search",
            description="Search the documents.",
            outputs_to_string={"source": "documents", "handler": " | ".join},
            outputs_to_state={"documents": {"source": "documents"}},
        )
        recorder = HaystackRecorder("scripted")
        stand_in = recorder.stand_in(search_tool)
        agent = Agent(
            chat_generator=recorder.generator(), tools=[stand_in], state_schema={"documents": {"type": list[str]}}
        )
        scenario: dict[str, Any] = {
            "name": "search",
            "input": "What is the weather in Berlin?",
            "replies": [{"tool_calls": [{"name": "search", "arguments": {"query": "Berlin"}}]}, {"text": "Cloudy."}],
            "tool_results": {"search": [{"documents": ["Berlin is cloudy.", "Berlin is cold."]}]},
        }

        with recorder.run(scenario) as run:
            result = agent.run(messages=[ChatMessage.from_user(scenario["input"])])
            recorder.finish_agent(result)

        assert search.ran == []
        assert type(stand_in) is Tool
        assert stand_in.tool_spec == search_tool.tool_spec
        # The stand-in turns its result into text and into state the way the tool does.
        assert run.model_calls[1]["messages"][-1]["text"] == "Berlin is cloudy. | Berlin is cold."
        assert result["documents"] == ["Berlin is cloudy.", "Berlin is cold."]
        assert run.tool_calls[0]["arguments"] == {"query": "Berlin"}

    def test_watched_tool_gets_the_state_and_what_haystack_takes_from_it(self):
        parameters = {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}
        remember = Tool(name="remember", description="Remember a city.", parameters=parameters, function=_remember_city)
        greet = Tool(
            name="greet",
            description="Greet the user.",
            parameters=parameters,
            function=_greet,
            inputs_from_state={"user_name": "user"},
        )
        recorder = HaystackRecorder("scripted")
        agent = Agent(
            chat_generator=recorder.generator(),
            tools=[recorder.watch(remember), recorder.watch(greet)],
            state_schema={"city": {"type": str}, "user_name": {"type": str}},
        )
        calls = [
            {"name": "remember", "arguments": {"city": "Berlin"}},
            {"name": "greet", "arguments": {"city": "Berlin"}},
        ]
        scenario: dict[str, Any] = {
            "name": "state",
            "input": "I am in Berlin.",
            "replies": [{"tool_calls": calls}, {"text": "Hello."}],
        }

        with recorder.run(scenario) as run:
            result = agent.run(messages=[ChatMessage.from_user(scenario["input"])], user_name="Ada")
            recorder.finish_agent(result)

        assert result["city"] == "Berlin"
        # The record has the arguments that the model can send, not the ones that Haystack adds.
        assert sorted(run.tool_calls, key=lambda call: call["name"]) == [
            {"turn": 1, "name": "greet", "arguments": {"city": "Berlin"}, "result": "Hello Ada in Berlin."},
            {"turn": 1, "name": "remember", "arguments": {"city": "Berlin"}, "result": "Noted Berlin."},
        ]

    def test_model_call_fails_the_way_the_scenario_says(self, tmp_path):
        scenario = {**_E1, "replies": [{"raises": "The provider is down.", "type": "ConnectionError"}]}

        run = _record(HaystackRecorder("scripted"), [scenario], tmp_path)["runs"][0]

        assert run["model_calls"][0]["error"] == "ConnectionError: The provider is down."
        assert (run["exit"], "used_up" in run) == ("error", False)

    def test_error_that_the_new_code_raises_at_its_limit_ends_the_run_as_limit(self):
        recorder = HaystackRecorder("scripted", limit_errors=(TimeoutError,))

        with recorder.run(_E1) as run:
            raise TimeoutError("The agent did not finish within its limit of 12 model calls.")

        assert (run.to_dict()["exit"], run.to_dict()["exit_detail"]) == (
            "limit",
            "TimeoutError: The agent did not finish within its limit of 12 model calls.",
        )

    def test_run_that_stops_at_the_step_limit_is_written_down_as_limit(self, tmp_path):
        scenario = {**_E1, "replies": [_E1["replies"][0]] * 4, "tool_results": {"get_weather": ["Cloudy"] * 4}}

        run = _record(HaystackRecorder("scripted"), [scenario], tmp_path, max_agent_steps=2)["runs"][0]

        assert (len(run["model_calls"]), run["exit"], run["exit_detail"]) == (2, "limit", "max_agent_steps")

    def test_structured_reply_reaches_the_agent_as_json_text(self, tmp_path):
        scenario = {**_E1, "replies": [_E1["replies"][0], {"structured": {"city": "Berlin", "degrees": 12}}]}
        structured = {
            "state_schema": {"structured_output": {"type": dict}},
            "hooks": {"on_exit": [StructuredOutputHook(schema=Forecast, max_retries=0)]},
        }

        run = _record(HaystackRecorder("scripted"), [scenario], tmp_path, **structured)["runs"][0]

        assert run["model_calls"][1]["reply"] == {"text": '{"city": "Berlin", "degrees": 12}', "tool_calls": []}
        assert run["structured_output"] == {"city": "Berlin", "degrees": 12}

    def test_scenario_with_too_few_replies_ends_the_run_and_is_marked(self, tmp_path):
        scenario = {**_E1, "replies": _E1["replies"][:1]}
        problem = "Scenario 'E1' has 1 replies, and the code asked for one more."

        run = _record(HaystackRecorder("scripted"), [scenario], tmp_path)["runs"][0]

        assert run["used_up"] == [problem]
        assert run["model_calls"][1]["error"] == f"ScriptUsedUpError: {problem}"
        assert (run["exit"], run["exit_detail"]) == ("error", f"ScriptUsedUpError: {problem}")

    @pytest.mark.asyncio
    async def test_async_run_is_written_down_with_the_call_of_an_async_tool(self):
        recorder = HaystackRecorder("scripted")
        tools = [recorder.watch(_time_tool(async_function=_get_time_async))]
        agent = Agent(chat_generator=recorder.generator(), tools=tools, system_prompt=_SYSTEM_PROMPT)
        scenario: dict[str, Any] = {
            "name": "time",
            "input": "What time is it in Berlin?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {"city": "Berlin"}}]}, {"text": "09:00."}],
        }

        with recorder.run(scenario) as run:
            recorder.finish_agent(await agent.run_async(messages=[ChatMessage.from_user(scenario["input"])]))

        assert run.to_dict()["tool_calls"] == [
            {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00 in Berlin"}
        ]
        assert (len(run.model_calls), run.to_dict()["final_answer"]) == (2, "09:00.")

    def test_record_without_a_wrapped_tool_says_that_it_has_no_tool_calls(self, tmp_path):
        recorder = HaystackRecorder("scripted")
        scenario = {"name": "chat", "input": "Hello", "replies": [{"text": "Hello."}]}

        record = _record(recorder, [scenario], tmp_path, tools=[_time_tool(function=_get_time)])

        assert record["not_recorded"] == {"tool_calls": "no tool was wrapped with 'stand_in' or 'watch'"}

    def test_kind_of_the_old_side_is_refused(self):
        with pytest.raises(ValueError, match=r"on the replies of a record \('replay'\), not 'model'"):
            HaystackRecorder("model")


class TestAgainstTheOldCode:
    def test_runs_are_compared_with_the_record_of_a_langchain_agent(self, tmp_path):
        old = json.loads(_OLD_RECORD.read_text(encoding="utf-8"))
        new = _record(HaystackRecorder("scripted"), [_E1, _FAILING_TOOL], tmp_path)

        comparison = compare_records(old, new)

        # LangChain turns `2` into `2.0` for a `float`, and a failing tool stops its run. In Haystack the model
        # gets the error and answers.
        assert {item.behavior: (item.status, item.note) for item in comparison.summary} == {
            "system_prompt": ("same", ""),
            "tool_names": ("same", ""),
            "tool_descriptions": ("same", ""),
            "tool_parameters": ("same", ""),
            "messages": ("same", ""),
            "model_calls": ("different", "in 1 of 2 scenarios: failing-tool"),
            "tool_calls": ("different", "in all 2 scenarios"),
            "exit": ("different", "in 1 of 2 scenarios: failing-tool"),
            "structured_output": ("not compared", "neither run has a structured output"),
            "final_answer": ("different", "in 1 of 2 scenarios: failing-tool"),
        }
        days = next(item for item in comparison.scenarios if (item.scenario, item.behavior) == ("E1", "tool_calls"))
        assert (days.where, days.note, days.old, days.new) == (
            "after model call 1",
            "`get_weather`, argument days",
            2.0,
            2,
        )

    def test_replay_runs_on_the_replies_and_the_tool_results_of_a_record(self, tmp_path):
        old = {**json.loads(_OLD_RECORD.read_text(encoding="utf-8")), "kind": "model"}

        new = _record(HaystackRecorder("replay"), replay_scenarios([_E1, _FAILING_TOOL], old), tmp_path)
        comparison = compare_records(old, new)

        statuses = {(item.scenario, item.behavior): item.status for item in comparison.scenarios}
        assert [statuses["E1", behavior] for behavior in ("messages", "model_calls", "exit", "final_answer")] == [
            "same"
        ] * 4
        # The run of the old code ended with the failing tool, so its record has no reply for what comes after.
        assert comparison.used_up == [
            "failing-tool: on the new side, Scenario 'failing-tool' has 1 replies, and the code asked for one more."
        ]
        assert statuses["failing-tool", "exit"] == "not compared"

    def test_stand_in_of_a_replay_hands_the_model_the_text_that_the_old_model_read(self, tmp_path):
        # The new tool gives back an object and makes the text of it. The record of the old code has the text.
        weather = _weather_tool(outputs_to_string={"handler": _forecast_text})
        old = {**json.loads(_OLD_RECORD.read_text(encoding="utf-8")), "kind": "model"}
        old["runs"] = [run for run in old["runs"] if run["scenario"] == "E1"]
        scripted = {**_E1, "tool_results": {"get_weather": [{"sky": "Cloudy", "degrees": 12}]}}

        recorders = HaystackRecorder("replay"), HaystackRecorder("scripted")
        replay = _record(recorders[0], replay_scenarios([_E1], old), tmp_path, tools=[recorders[0].stand_in(weather)])
        on_a_scenario = _record(recorders[1], [scripted], tmp_path, tools=[recorders[1].stand_in(weather)])

        assert replay["runs"][0]["tool_calls"][0]["result"] == "Cloudy, 12 degrees"
        assert on_a_scenario["runs"][0]["tool_calls"][0]["result"] == {"sky": "Cloudy", "degrees": 12}
        for record in (replay, on_a_scenario):
            assert record["runs"][0]["model_calls"][1]["messages"][-1]["text"] == "Cloudy, 12 degrees"
        comparison = compare_records(old, replay)
        assert {item.status for item in comparison.scenarios if item.behavior == "messages"} == {"same"}
        assert comparison.tool_results == []

    def test_watched_tool_runs_in_a_replay_that_has_a_result_for_it(self, tmp_path):
        recorder = HaystackRecorder("replay")
        scenario = {
            "name": "time",
            "input": "What time is it in Berlin?",
            "replies": [{"tool_calls": [{"name": "get_time", "arguments": {"city": "Berlin"}}]}, {"text": "09:00."}],
            "tool_results": {"get_time": ["What the old model read."]},
        }

        run = _record(recorder, [scenario], tmp_path, tools=[recorder.watch(_time_tool(function=_get_time))])["runs"][0]

        assert run["tool_calls"][0]["result"] == "09:00 in Berlin"
