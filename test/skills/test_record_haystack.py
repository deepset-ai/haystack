# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import haystack
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.hooks.structured_output import StructuredOutputHook
from haystack.tools import Tool

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _ROOT / "skills" / "langchain-to-haystack" / "scripts"
# Written by `record_langchain.py` with langchain 1.5.3: a `create_agent` with the system prompt, the tool and the
# scenarios below, run on the scripted model.
_OLD_RECORD = _ROOT / "test" / "test_files" / "json" / "langchain_weather_agent_record.json"


def _load(name):
    """Load a script of the skill once. The recorders import `behavior_record` by its name."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


replay_scenarios = _load("behavior_record").replay_scenarios
compare_records = _load("compare_runs").compare_records
HaystackRecorder = _load("record_haystack").HaystackRecorder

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


def _weather_tool():
    return Tool(
        name="get_weather", description="Return the weather in a city.", parameters=_PARAMETERS, function=_get_weather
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

        assert run["tool_calls"] == []
        assert run["model_calls"][1]["messages"][-1] == {
            "role": "tool",
            "text": "Failed to invoke Tool `get_weather` with parameters {'days': 2}. "
            "Error: _get_weather() missing 1 required positional argument: 'city'",
            "tool_call_id": "call_1_0",
            "error": True,
        }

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
