# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import enum
import threading
from datetime import date
from typing import Annotated, Any

import pytest
from pydantic import BaseModel

# LangChain is not a test dependency of Haystack, so these tests only run where it is installed, for example in the
# environment of a LangChain project. There, leave out the settings and the `conftest.py` files of Haystack, except
# the one of this folder: `python -m pytest -c /dev/null --confcutdir=test/skills test/skills/test_record_langchain.py`.
pytest.importorskip("langchain_core")

import record_langchain  # noqa: E402
from behavior_record import ScriptUsedUpError  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_core.tools import BaseTool, InjectedToolArg, InjectedToolCallId, Tool, ToolException, tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from record_langchain import LangChainRecorder  # noqa: E402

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


def search(query: str, config: dict) -> str:
    """Search with a configuration."""
    return f"Found {query}."


@dataclasses.dataclass
class Session:
    """An object as an agent hands it to a tool function: it holds what can't be copied."""

    lock: Any = dataclasses.field(default_factory=threading.Lock)


@tool
def book_trip(
    city: str, tool_call_id: Annotated[str, InjectedToolCallId], session: Annotated[Any, InjectedToolArg]
) -> str:
    """Book a trip to a city."""
    return f"Booked {city} with {tool_call_id}."


@tool(response_format="content_and_artifact")
def search_documents(query: str) -> tuple[str, list[dict[str, int]]]:
    """Search the documents."""
    raise AssertionError("A stand-in must not run the tool.")


class Seat(enum.Enum):
    WINDOW = "window"
    AISLE = "aisle"


class Trip(BaseModel):
    start: date
    nights: int = 1


def book_seat(day: date, seat: Seat, trip: Trip) -> str:
    """Book a seat."""
    return f"Booked a {seat.value} seat for {day.isoformat()}, {trip.nights} nights from {trip.start.isoformat()}."


class GraphRecursionError(RecursionError):
    """Has the name of the exception that LangGraph raises at its limit of steps."""


class GraphInterrupt(Exception):
    """Has the name of the exception that LangGraph pauses a run with when a tool calls ``interrupt()``."""


class TimeTool(BaseTool):
    name: str = "get_time"
    description: str = "Return the time in a city."

    def _run(self, city: str, run_manager: Any = None) -> str:
        return f"09:00 in {city}"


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

    def test_call_is_written_down_without_what_langchain_hands_to_the_function(self):
        recorder = LangChainRecorder("scripted")
        booking, time_of_day = recorder.watch(book_trip), recorder.watch(TimeTool())
        call = {
            "name": "book_trip",
            "args": {"city": "Berlin", "session": Session()},
            "id": "call_7",
            "type": "tool_call",
        }

        with recorder.run(_E1) as run:
            booked = booking.invoke(call)
            time_of_day.invoke({"city": "Berlin"})

        # The ID of the tool call, the session and the `run_manager` are not arguments of the model.
        assert booked.content == "Booked Berlin with call_7."
        assert run.tool_calls == [
            {"turn": 0, "name": "book_trip", "arguments": {"city": "Berlin"}, "result": "Booked Berlin with call_7."},
            {"turn": 0, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00 in Berlin"},
        ]

    def test_typed_argument_is_written_down_the_way_the_model_sent_it(self):
        recorder = LangChainRecorder("scripted")
        watched = recorder.watch(tool(book_seat))
        sent = {"day": "2026-01-02", "seat": "window", "trip": {"start": "2026-01-02", "nights": 2}}

        with recorder.run(_E1) as run:
            result = watched.invoke(sent)

        # LangChain hands the function a `date`, a member of the enum and the Pydantic model.
        assert result == "Booked a window seat for 2026-01-02, 2 nights from 2026-01-02."
        assert run.tool_calls[0]["arguments"] == sent

    def test_call_that_pauses_the_run_is_written_down_once_when_it_ran_to_its_end(self):
        pauses = [GraphInterrupt("Send the mail?")]

        def send_mail(to: str) -> str:
            """Send a mail."""
            if pauses:
                raise pauses.pop()
            return f"Sent to {to}."

        recorder = LangChainRecorder("scripted")
        watched = recorder.watch(tool(send_mail))

        with recorder.run(_E1) as run:
            with pytest.raises(GraphInterrupt, match="Send the mail"):
                watched.invoke({"to": "ada"})
            # After the resume, LangGraph runs the tool again from its start.
            watched.invoke({"to": "ada"})

        assert run.tool_calls == [
            {"turn": 0, "name": "send_mail", "arguments": {"to": "ada"}, "result": "Sent to ada."}
        ]

    def test_object_of_langchain_is_left_out_where_langchain_cannot_say_what_the_model_sends(self, monkeypatch):
        def plan_day(day: date, session: Any) -> str:
            """Plan a day."""
            return f"Planned {day.isoformat()}."

        # LangChain 0.0.x has no `convert_to_openai_tool`, so the names of the arguments of the model are not known.
        monkeypatch.setattr(record_langchain, "convert_to_openai_tool", None)
        recorder = LangChainRecorder("scripted")

        with recorder.run(_E1) as run:
            result = recorder.watch(plan_day)(date(2026, 1, 2), session=Session())

        assert result == "Planned 2026-01-02."
        assert run.tool_calls[0]["arguments"] == {"day": "2026-01-02"}

    def test_argument_of_the_model_is_written_down_under_the_name_that_the_function_has_for_it(self):
        recorder = LangChainRecorder("scripted")
        one_text = recorder.watch(Tool(name="get_time", func=get_time, description="Return the time in a city."))

        with recorder.run(_E1) as run:
            # `config` is the name of an argument of LangChain, and here it is one of the model.
            recorder.watch(search)("weather", config={"top": 3})
            # A tool without a schema takes one text.
            one_text.invoke("Berlin")

        assert [(call["name"], call["arguments"]) for call in run.tool_calls] == [
            ("search", {"query": "weather", "config": {"top": 3}}),
            ("get_time", {"city": "Berlin"}),
        ]

    @pytest.mark.parametrize(
        "entry, artifact", [("2 documents", None), ({"content": "2 documents", "artifact": [{"id": 1}]}, [{"id": 1}])]
    )
    def test_stand_in_of_a_tool_with_an_artifact_gives_the_content_of_the_scenario(self, entry, artifact):
        recorder = LangChainRecorder("scripted")
        stand_in = recorder.stand_in(search_documents)
        call = {"name": "search_documents", "args": {"query": "weather"}, "id": "call_1", "type": "tool_call"}

        with recorder.run({**_E1, "tool_results": {"search_documents": [entry]}}) as run:
            result = stand_in.invoke(call)

        assert (result.content, result.artifact) == ("2 documents", artifact)
        assert run.tool_calls[0]["result"] == entry

    def test_stand_in_raises_an_exception_class_of_langchain_that_the_recorder_got(self):
        recorder = LangChainRecorder("scripted", error_classes={"ToolException": ToolException})
        stand_in = recorder.stand_in(tool(get_weather))
        failing = {"raises": "The service is down.", "type": "ToolException"}

        with (
            recorder.run({**_E1, "tool_results": {"get_weather": [failing]}}) as run,
            pytest.raises(ToolException, match="The service is down."),
        ):
            stand_in.invoke({"city": "Berlin"})

        assert run.tool_calls[0]["error"] == "ToolException: The service is down."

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
        with recorder.run({**_E1, "name": "limit-in-a-group"}) as in_a_group:
            raise ExceptionGroup("unhandled errors in a TaskGroup", [GraphRecursionError("Recursion limit reached.")])

        assert (failed.to_dict()["exit"], failed.to_dict()["exit_detail"]) == (
            "error",
            "ValueError: The service is down.",
        )
        assert (stopped.to_dict()["exit"], stopped.to_dict()["exit_detail"]) == (
            "limit",
            "GraphRecursionError: Recursion limit of 5 reached. For troubleshooting, see the docs.",
        )
        assert in_a_group.to_dict()["exit"] == "limit"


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

    def test_watched_tool_runs_also_when_the_scenario_has_a_result_for_it(self):
        recorder = LangChainRecorder("model")
        watched = recorder.watch(tool(get_time))

        with recorder.run({**_E1, "tool_results": {"get_time": ["A result for the scripted runs."]}}) as run:
            result = watched.invoke({"city": "Berlin"})

        assert result == "09:00 in Berlin"
        assert run.tool_calls[0]["result"] == "09:00 in Berlin"

    def test_scripted_model_and_listener_belong_to_one_kind_of_record_each(self):
        with pytest.raises(ValueError, match="A record of kind 'model' runs on the real model."):
            LangChainRecorder("model").model()
        with pytest.raises(ValueError, match="In a scripted run the model from 'model\\(\\)' writes the calls down."):
            LangChainRecorder("scripted").listener()
