# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import copy
import dataclasses
import datetime
import decimal
import enum
import json
import pathlib
import threading
import uuid

import behavior_record
import pytest
from behavior_record import (
    Record,
    Recorder,
    Run,
    ScenarioError,
    ScriptUsedUpError,
    check_scenarios,
    data_arguments,
    describe,
    load_scenarios,
    message,
    plain,
    raise_scripted,
    replay_scenarios,
    tool,
    tool_call,
)
from pydantic import BaseModel

_SCENARIO = {
    "name": "E1",
    "input": "What is the weather in Berlin?",
    "replies": [
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}]},
        {"text": "It is cloudy in Berlin."},
    ],
    "tool_results": {"get_weather": ["Cloudy, 12 degrees"]},
    "extra": {"answers": ["approve"]},
}


@dataclasses.dataclass
class _Forecast:
    city: str
    degrees: int


@dataclasses.dataclass
class _Runtime:
    """An object as a framework hands it to a tool function: it holds what can't be copied."""

    state: dict
    lock: object = dataclasses.field(default_factory=threading.Lock, repr=False)


class _Seat(enum.Enum):
    WINDOW = "window"
    AISLE = "aisle"


class _Trip(BaseModel):
    start: datetime.date
    nights: int = 1


class _ToolError(Exception):
    """An exception class of a framework, which is not built in."""


class _Pause(Exception):
    """An exception that a framework pauses a run with."""


class _PausingRecorder(Recorder):
    def pauses_run(self, error):
        return isinstance(error, _Pause)


def _write(tmp_path, change=None):
    data = {"format": 1, "scenarios": [copy.deepcopy(_SCENARIO)]}
    if change:
        change(data)
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestScenarioFile:
    def test_scenarios_are_loaded_as_they_stand_in_the_file(self, tmp_path):
        assert load_scenarios(_write(tmp_path)) == [_SCENARIO]

    @pytest.mark.parametrize(
        "change, problem",
        [
            (lambda data: data.update(format=2), "'format' is 1"),
            (lambda data: data.update(scenarios=[]), "'scenarios' is a list with at least one scenario"),
            (lambda data: data["scenarios"][0].update(reply=[]), "scenario 'E1': unknown key 'reply'"),
            (lambda data: data["scenarios"][0].pop("name"), "scenario 1: 'name' is missing"),
            (lambda data: data["scenarios"][0].pop("input"), "scenario 'E1': 'input' is missing"),
            (lambda data: data["scenarios"][0].pop("replies"), "scenario 'E1': 'replies' is the list of the replies"),
            (
                lambda data: data["scenarios"][0]["replies"][0]["tool_calls"][0].update(id=1),
                "tool call 1: a tool call has a 'name' and an 'arguments' object, and no other key but an 'id'",
            ),
            (
                lambda data: data["scenarios"][0]["replies"].append({"content": "Cloudy."}),
                "scenario 'E1', reply 3: unknown key 'content'",
            ),
            (
                lambda data: data["scenarios"][0]["replies"].append({"structured": {"city": "Berlin"}, "text": "x"}),
                "reply 3: a reply with 'structured' has no other key",
            ),
            (
                lambda data: data["scenarios"][0]["replies"][0]["tool_calls"][0].pop("arguments"),
                "reply 1, tool call 1: a tool call has a 'name' and an 'arguments' object",
            ),
            (
                lambda data: data["scenarios"][0].update(tool_results={"get_weather": "Cloudy"}),
                "'tool_results' maps the name of a tool to the list of its results",
            ),
            (lambda data: data["scenarios"].append(data["scenarios"][0]), "scenario 'E1': the name is used twice"),
        ],
    )
    def test_file_that_does_not_fit_the_format_is_refused(self, tmp_path, change, problem):
        with pytest.raises(ScenarioError, match=problem):
            load_scenarios(_write(tmp_path, change))

    def test_scenario_can_have_no_reply_and_a_tool_call_can_have_its_id(self, tmp_path):
        def change(data):
            data["scenarios"][0]["replies"][0]["tool_calls"][0]["id"] = "call_1"
            data["scenarios"].append({"name": "E2", "input": "Index the handbook.", "replies": []})

        scenarios = load_scenarios(_write(tmp_path, change))

        assert scenarios[0]["replies"][0]["tool_calls"][0]["id"] == "call_1"
        assert scenarios[1]["replies"] == []

    def test_every_problem_of_a_file_is_named(self, tmp_path):
        def change(data):
            data["scenarios"][0].pop("input")
            data["scenarios"][0]["replies"][1]["text"] = 5

        path = _write(tmp_path, change)
        expected = f"{path}: scenario 'E1': 'input' is missing; scenario 'E1', reply 2: 'text' is a string"
        with pytest.raises(ScenarioError) as error:
            load_scenarios(path)
        assert str(error.value) == expected

    def test_file_that_is_not_json_is_refused(self, tmp_path):
        path = tmp_path / "scenarios.json"
        path.write_text("not json", encoding="utf-8")
        with pytest.raises(ScenarioError, match="can't read the scenario file"):
            load_scenarios(path)


class TestRun:
    def test_replies_are_handed_out_in_order_and_never_twice(self):
        run = Run(_SCENARIO)
        problem = "Scenario 'E1' has 2 replies, and the code asked for one more."

        assert [run.next_reply(), run.next_reply()] == _SCENARIO["replies"]
        with pytest.raises(ScriptUsedUpError, match=problem):
            run.next_reply()
        assert run.to_dict()["used_up"] == [problem]

    def test_results_are_handed_out_per_tool_and_never_twice(self):
        run = Run({**_SCENARIO, "tool_results": {"get_weather": ["Cloudy", {"error": "no data"}], "get_time": ["9"]}})

        assert [run.next_result("get_weather"), run.next_result("get_time"), run.next_result("get_weather")] == [
            "Cloudy",
            "9",
            {"error": "no data"},
        ]
        with pytest.raises(ScriptUsedUpError, match="has 1 results for the tool 'get_time'"):
            run.next_result("get_time")

    @pytest.mark.parametrize(
        "entry, raised",
        [
            ({"raises": "The service is down."}, RuntimeError),
            ({"raises": "The service is down.", "type": "ValueError"}, ValueError),
            ({"raises": "The service is down.", "type": "print"}, RuntimeError),
            # It is not built in, and no class was given for it.
            ({"raises": "The service is down.", "type": "ToolException"}, RuntimeError),
            # It can't be made from a message alone.
            ({"raises": "The service is down.", "type": "UnicodeDecodeError"}, RuntimeError),
        ],
    )
    def test_entry_that_raises_makes_the_stand_in_fail(self, entry, raised):
        run = Run({**_SCENARIO, "tool_results": {"get_weather": [entry]}})
        with pytest.raises(raised, match="The service is down.") as error:
            run.next_result("get_weather")
        assert type(error.value) is raised
        assert str(error.value) == "The service is down."

    def test_entry_can_raise_an_exception_class_that_the_recorder_got(self):
        recorder = Recorder("old", "scripted", error_classes={"ToolException": _ToolError})
        entry = {"raises": "The service is down.", "type": "ToolException"}

        with recorder.run({**_SCENARIO, "tool_results": {"get_weather": [entry]}}) as run:
            with pytest.raises(_ToolError, match="The service is down."):
                recorder.stand_in_result("get_weather", {"city": "Berlin"})
            with pytest.raises(_ToolError):
                raise_scripted(entry, run.error_classes)

        assert run.tool_calls[0]["error"] == "_ToolError: The service is down."

    def test_reply_that_raises_is_a_reply_of_a_scenario(self, tmp_path):
        failing = {"raises": "The provider is down.", "type": "ConnectionError"}

        scenarios = load_scenarios(_write(tmp_path, lambda data: data["scenarios"][0]["replies"].append(failing)))

        assert scenarios[0]["replies"][2] == failing
        with pytest.raises(ScenarioError, match="a reply that fails has 'raises' with the message"):
            load_scenarios(_write(tmp_path, lambda data: data["scenarios"][0]["replies"][0].update(raises="x")))

    def test_answer_can_be_a_list_for_a_run_with_several_questions(self):
        run = Run(_SCENARIO)
        run.finish("finished", final_answer=[{"answer": "Cloudy."}, {"answer": "09:00."}])
        assert run.to_dict()["final_answer"] == [{"answer": "Cloudy."}, {"answer": "09:00."}]

    def test_run_is_written_down_in_the_form_of_the_record(self):
        run = Run(_SCENARIO)
        tools = [tool("get_weather", "Return the weather in a city.", {"type": "object"})]
        asked = [tool_call("get_weather", {"city": "Berlin"}, "call_1")]
        messages = [message("system", "Be brief."), message("user", "What is the weather in Berlin?")]
        answered = [
            *messages,
            message("assistant", tool_calls=asked),
            message("tool", "Cloudy", tool_call_id="call_1", error=False),
        ]
        run.model_call(messages, tools, reply={"text": "", "tool_calls": asked})
        run.tool_call("get_weather", {"city": "Berlin", "days": (1, 2)}, result=_Forecast(city="Berlin", degrees=12))
        run.tool_call("get_weather", {"city": "Atlantis"}, error="ValueError: unknown city")
        run.model_call(answered, tools, error="ScriptUsedUpError: no reply left")
        run.finish("limit", detail="max_agent_steps", final_answer="It is cloudy.", structured_output=None)

        assert run.to_dict() == {
            "scenario": "E1",
            "model_calls": [
                {
                    "messages": [
                        {"role": "system", "text": "Be brief."},
                        {"role": "user", "text": "What is the weather in Berlin?"},
                    ],
                    "tools": [
                        {
                            "name": "get_weather",
                            "description": "Return the weather in a city.",
                            "parameters": {"type": "object"},
                        }
                    ],
                    "reply": {
                        "text": "",
                        "tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"city": "Berlin"}}],
                    },
                },
                {
                    "messages": [
                        {"role": "system", "text": "Be brief."},
                        {"role": "user", "text": "What is the weather in Berlin?"},
                        {
                            "role": "assistant",
                            "text": "",
                            "tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"city": "Berlin"}}],
                        },
                        {"role": "tool", "text": "Cloudy", "tool_call_id": "call_1", "error": False},
                    ],
                    "tools": [
                        {
                            "name": "get_weather",
                            "description": "Return the weather in a city.",
                            "parameters": {"type": "object"},
                        }
                    ],
                    "error": "ScriptUsedUpError: no reply left",
                },
            ],
            # Both tools ran after the first model call.
            "tool_calls": [
                {
                    "turn": 1,
                    "name": "get_weather",
                    "arguments": {"city": "Berlin", "days": [1, 2]},
                    "result": {"city": "Berlin", "degrees": 12},
                },
                {
                    "turn": 1,
                    "name": "get_weather",
                    "arguments": {"city": "Atlantis"},
                    "error": "ValueError: unknown city",
                },
            ],
            "exit": "limit",
            "exit_detail": "max_agent_steps",
            "final_answer": "It is cloudy.",
            "structured_output": None,
        }

    def test_structured_output_is_left_out_unless_it_is_given(self):
        run = Run(_SCENARIO)
        run.finish("finished", final_answer="Cloudy.")
        assert "structured_output" not in run.to_dict()

    def test_run_that_was_not_finished_counts_as_an_error(self):
        ending = {key: value for key, value in Run(_SCENARIO).to_dict().items() if key.startswith(("exit", "final"))}
        assert ending == {"exit": "error", "exit_detail": "the run was not finished", "final_answer": None}

    def test_unknown_exit_is_refused(self):
        with pytest.raises(ValueError, match="'exit' is one of finished, limit, error, not 'done'."):
            Run(_SCENARIO).finish("done")


class TestRecord:
    def test_record_is_written_as_json(self, tmp_path):
        record = Record(
            "old",
            "model",
            made_with="langchain 0.3.30",
            not_recorded={"tool_calls": "no tool was wrapped"},
            structured_output_tools=["Forecast"],
        )
        record.start(_SCENARIO).finish("finished", final_answer="Cloudy.")
        record.write(tmp_path / "old-model.json")

        assert json.loads((tmp_path / "old-model.json").read_text(encoding="utf-8")) == {
            "format": 1,
            "side": "old",
            "kind": "model",
            "made_with": "langchain 0.3.30",
            "not_recorded": {"tool_calls": "no tool was wrapped"},
            "structured_output_tools": ["Forecast"],
            "stand_ins": [],
            "watched": [],
            "runs": [
                {
                    "scenario": "E1",
                    "model_calls": [],
                    "tool_calls": [],
                    "exit": "finished",
                    "exit_detail": None,
                    "final_answer": "Cloudy.",
                }
            ],
        }

    def test_record_can_be_added_to_the_runs_of_other_scenarios_in_a_file(self, tmp_path):
        path = tmp_path / "old-model.json"
        for name, answer in (("E1", "Cloudy."), ("E2", "Sunny."), ("E1", "Rainy.")):
            record = Record("old", "model")
            record.start({**_SCENARIO, "name": name}).finish("finished", final_answer=answer)
            record.write(path, add=True)

        runs = json.loads(path.read_text(encoding="utf-8"))["runs"]

        assert [(run["scenario"], run["final_answer"]) for run in runs] == [("E2", "Sunny."), ("E1", "Rainy.")]
        with pytest.raises(ScenarioError, match="is not a record of the new side and of the kind 'replay'."):
            Record("new", "replay").write(path, add=True)

    @pytest.mark.parametrize(
        "side, kind, problem",
        [("before", "scripted", "'side' is one of old, new"), ("old", "live", "'kind' is one of scripted, model")],
    )
    def test_unknown_side_or_kind_is_refused(self, side, kind, problem):
        with pytest.raises(ValueError, match=problem):
            Record(side, kind)


class TestRecorder:
    def test_exception_ends_a_run_as_error_and_the_next_scenario_runs(self):
        recorder = Recorder("new", "scripted")

        with recorder.run(_SCENARIO):
            raise ValueError("There is no such city.\nTraceback follows")
        with recorder.run({**_SCENARIO, "name": "E2"}):
            recorder.finish("Cloudy.")

        endings = [(run["scenario"], run["exit"], run["exit_detail"]) for run in recorder.record.to_dict()["runs"]]
        assert endings == [
            ("E1", "error", "ValueError: There is no such city. Traceback follows"),
            ("E2", "finished", None),
        ]

    def test_typed_argument_of_a_tool_call_is_written_down_the_way_a_model_can_send_it(self):
        recorder = Recorder("old", "scripted")
        # A framework can turn the arguments of the model into the types that the tool names for them.
        arguments = {
            "city": "Berlin",
            "day": datetime.date(2026, 1, 2),
            "at": datetime.datetime(2026, 1, 2, 10, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=1))),
            "seat": _Seat.WINDOW,
            "price": decimal.Decimal("12.50"),
            "booking": uuid.UUID("12345678-1234-5678-1234-567812345678"),
            "ticket": pathlib.PurePosixPath("tickets/berlin.pdf"),
            "trip": _Trip(start=datetime.date(2026, 1, 2)),
            "forecast": _Forecast(city="Berlin", degrees=12),
        }

        with recorder.run(_SCENARIO) as run:
            result = recorder.stand_in_result("get_weather", arguments)

        assert result == "Cloudy, 12 degrees"
        assert run.tool_calls == [
            {
                "turn": 0,
                "name": "get_weather",
                "arguments": {
                    "city": "Berlin",
                    "day": "2026-01-02",
                    "at": "2026-01-02T10:30:00+01:00",
                    "seat": "window",
                    "price": "12.50",
                    "booking": "12345678-1234-5678-1234-567812345678",
                    "ticket": "tickets/berlin.pdf",
                    "trip": {"start": "2026-01-02", "nights": 1},
                    "forecast": {"city": "Berlin", "degrees": 12},
                },
                "result": "Cloudy, 12 degrees",
            }
        ]

    def test_guard_for_arguments_with_unknown_names_leaves_out_the_objects_that_a_framework_adds(self):
        arguments = {
            "city": "Berlin",
            "day": datetime.date(2026, 1, 2),
            "trip": _Trip(start=datetime.date(2026, 1, 2)),
            "state": object(),
            "runtime": _Runtime(state={"city": "Berlin"}),
        }

        assert data_arguments(arguments) == {
            "city": "Berlin",
            "day": "2026-01-02",
            "trip": {"start": "2026-01-02", "nights": 1},
        }

    def test_call_that_pauses_the_run_is_not_written_down_as_a_failed_call(self):
        recorder = _PausingRecorder("old", "model")

        def paused():
            raise _Pause("Send the mail?")

        with recorder.run(_SCENARIO) as run:
            with pytest.raises(_Pause, match="Send the mail"):
                recorder.call_tool("send_mail", {"to": "ada"}, paused)
            # After the resume, the framework runs the tool again from its start.
            recorder.call_tool("send_mail", {"to": "ada"}, lambda: "Sent.")

        assert run.tool_calls == [{"turn": 0, "name": "send_mail", "arguments": {"to": "ada"}, "result": "Sent."}]

    def test_error_of_the_code_is_named_with_the_error_that_a_framework_wrapped_it_in(self):
        recorder = Recorder("new", "scripted")

        with recorder.run(_SCENARIO) as run:
            wrapped = RuntimeError("The following component failed to run:\nComponent name: 'draft'")
            raise wrapped from ValueError("The draft is empty.")

        assert run.to_dict()["exit_detail"] == (
            "RuntimeError: The following component failed to run: Component name: 'draft' "
            "(from ValueError: The draft is empty.)"
        )

    def test_error_inside_an_exception_group_is_named(self):
        recorder = Recorder("old", "scripted")

        with recorder.run(_SCENARIO) as run:
            closed = ConnectionError("The MCP server closed the stream.")
            raise ExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("in a task", [closed])])

        assert run.to_dict()["exit_detail"] == (
            "ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) "
            "(the first one: ConnectionError: The MCP server closed the stream.)"
        )

    def test_error_of_a_missing_key_is_written_so_that_a_replay_raises_the_same_error(self):
        recorder = Recorder("old", "model")
        with recorder.run(_SCENARIO) as run:
            with pytest.raises(KeyError):
                recorder.call_tool("get_weather", {"city": "Atlantis"}, lambda: {"Berlin": "Cloudy"}["Atlantis"])
        entry = replay_scenarios([_SCENARIO], recorder.record.to_dict())[0]["tool_results"]["get_weather"][0]

        assert run.tool_calls[0]["error"] == "KeyError: Atlantis"
        assert entry == {"raises": "Atlantis", "type": "KeyError"}
        with pytest.raises(KeyError) as error:
            raise_scripted(entry)
        assert describe(error.value) == "KeyError: Atlantis"

    def test_long_error_of_a_tool_with_line_breaks_is_raised_again_in_full_by_a_replay(self):
        text = "The request failed:\n" + "\n".join(f"  field_{number}: not a valid integer" for number in range(20))
        recorder = Recorder("old", "model")

        def failing():
            raise ValueError(text)

        with recorder.run(_SCENARIO) as run:
            with pytest.raises(ValueError, match="The request failed:"):
                recorder.call_tool("get_weather", {"city": "Berlin"}, failing)
        entry = replay_scenarios([_SCENARIO], recorder.record.to_dict())[0]["tool_results"]["get_weather"][0]

        assert run.tool_calls[0]["error"] == f"ValueError: {text}"
        assert entry == {"raises": text, "type": "ValueError"}

    def test_error_that_the_code_raises_at_its_limit_ends_a_run_as_limit(self):
        recorder = Recorder("new", "scripted", limit_errors=(TimeoutError,))

        with recorder.run(_SCENARIO) as run:
            raise TimeoutError("The agent did not finish within 5 model calls.")
        with recorder.run({**_SCENARIO, "name": "E2"}) as in_a_group:
            raise ExceptionGroup("unhandled errors in a TaskGroup", [TimeoutError("The agent did not finish.")])

        assert (run.to_dict()["exit"], in_a_group.to_dict()["exit"]) == ("limit", "limit")

    def test_watched_tool_answers_from_a_scenario_that_has_results_for_it(self):
        recorder = Recorder("new", "scripted")

        with recorder.run(_SCENARIO):
            from_scenario = [
                recorder.answers_from_scenario("get_weather", real=True),
                recorder.answers_from_scenario("get_time", real=True),
                recorder.answers_from_scenario("get_time", real=False),
            ]

        assert from_scenario == [True, False, True]

    @pytest.mark.parametrize("side, kind", [("old", "model"), ("new", "replay")])
    def test_watched_tool_always_runs_on_a_real_model_and_in_a_replay(self, side, kind):
        recorder = Recorder(side, kind)

        with recorder.run(_SCENARIO):
            from_scenario = [
                recorder.answers_from_scenario("get_weather", real=True),
                recorder.answers_from_scenario("get_weather", real=False),
            ]

        assert from_scenario == [False, True]

    def test_value_that_cannot_be_copied_or_written_never_stops_a_record(self):
        class Broken:
            def model_dump(self):
                raise ValueError("This model can't be dumped.")

            def __repr__(self):
                raise ValueError("This object can't be written.")

        itself: list = []
        itself.append(itself)
        runtime = _Runtime(state={"city": "Berlin"})

        assert plain(runtime) == {"state": {"city": "Berlin"}, "lock": repr(runtime.lock)}
        assert plain({"broken": Broken()}) == {"broken": "<Broken>"}
        assert json.dumps(plain(itself))

    def test_record_names_the_tools_that_ran_as_stand_ins_and_the_watched_ones(self):
        recorder = Recorder("old", "scripted")
        recorder.wrapped("submit_expense", real=False)
        recorder.wrapped("lookup_policy", real=True)
        recorder.wrapped("lookup_policy", real=True)

        record = recorder.record.to_dict()

        assert (record["stand_ins"], record["watched"]) == (["submit_expense"], ["lookup_policy"])

    def test_stand_in_outside_a_run_is_refused(self):
        with pytest.raises(RuntimeError, match="No run is active."):
            Recorder("new", "scripted").stand_in_result("get_weather", {"city": "Berlin"})


class TestDigest:
    def test_digest_gives_one_line_per_run_and_names_a_scenario_that_ran_out(self, tmp_path, capsys):
        recorder = Recorder("old", "scripted", made_with="langchain 1.5.3")
        recorder.wrapped("get_weather", real=False)
        with recorder.run(_SCENARIO) as run:
            run.model_call([message("user", "What is the weather in Berlin?")], [], reply={"text": "Cloudy."})
            recorder.finish("Cloudy.", structured_output={"degrees": 12})
        with recorder.run({**_SCENARIO, "name": "E2", "replies": []}) as run:
            run.next_reply()
        recorder.write(tmp_path / "old.json")

        assert behavior_record.main([str(tmp_path / "old.json")]) == 0
        assert capsys.readouterr().out.splitlines() == [
            str(tmp_path / "old.json"),
            "old side, scripted runs, langchain 1.5.3",
            "stand-ins: get_weather",
            'E1: 1 model call(s), 0 tool call(s), finished, answer "Cloudy.", structured output {"degrees": 12}',
            "E2: 0 model call(s), 0 tool call(s), error (ScriptUsedUpError: Scenario 'E2' has 0 replies, and the code "
            "asked for one more.)",
            "  ran out: Scenario 'E2' has 0 replies, and the code asked for one more.",
        ]

    def test_digest_of_a_file_that_is_no_record_gives_exit_code_2(self, tmp_path, capsys):
        (tmp_path / "old.json").write_text("not json", encoding="utf-8")

        assert behavior_record.main([str(tmp_path / "old.json")]) == 2
        assert "can't read the record" in capsys.readouterr().err


class TestReplay:
    @staticmethod
    def _record(*, watched=True):
        """The record of a run in which the model asks for the weather of two cities and gets one error."""
        record = Record("old", "model", structured_output_tools=["Forecast"])
        run = record.start(_SCENARIO)
        asked = [tool_call("get_weather", {"city": "Atlantis"}, "a"), tool_call("get_weather", {"city": "Berlin"}, "b")]
        final = [tool_call("Forecast", {"city": "Berlin", "degrees": 12}, "c")]
        history = [
            message("user", "What is the weather in Berlin?"),
            message("assistant", "One moment.", tool_calls=asked),
            message("tool", "Cloudy, 12 degrees", tool_call_id="b", error=False),
            message("tool", "Error: unknown city", tool_call_id="a", error=True),
        ]
        run.model_call(history[:1], None, reply={"text": "One moment.", "tool_calls": asked})
        if watched:
            # The two calls ran side by side, and the second one ended first.
            record.watched.append("get_weather")
            run.tool_call("get_weather", {"city": "Berlin"}, result={"sky": "cloudy", "degrees": 12})
            run.tool_call("get_weather", {"city": "Atlantis"}, error="ValueError: unknown city")
        run.model_call(history, None, reply={"text": "", "tool_calls": final})
        run.finish("finished", structured_output={"city": "Berlin", "degrees": 12})
        return record.to_dict(), asked

    def test_runs_of_a_record_become_scenarios_with_what_the_model_read_in_the_order_it_asked(self):
        record, asked = self._record()

        replayed = replay_scenarios([_SCENARIO], record)

        assert replayed == [
            {
                "name": "E1",
                "input": "What is the weather in Berlin?",
                "replies": [
                    {"text": "One moment.", "tool_calls": asked},
                    {"structured": {"city": "Berlin", "degrees": 12}},
                ],
                "tool_results": {
                    "get_weather": [{"raises": "unknown city", "type": "ValueError"}, "Cloudy, 12 degrees"]
                },
                "extra": {"answers": ["approve"]},
            }
        ]
        assert check_scenarios({"format": 1, "scenarios": replayed}) == []

    def test_record_without_tool_calls_gives_what_the_model_read_as_the_results(self):
        record, _ = self._record(watched=False)

        results = replay_scenarios([_SCENARIO], record)[0]["tool_results"]

        assert results == {"get_weather": [{"raises": "Error: unknown city"}, "Cloudy, 12 degrees"]}

    def test_call_that_did_not_reach_the_function_of_a_watched_tool_gets_no_result(self):
        record = Record("old", "model")
        record.watched.append("delete_file")
        run = record.start(_SCENARIO)
        asked = [tool_call("delete_file", {"path": "a.txt"}, "a"), tool_call("delete_file", {"path": "b.txt"}, "b")]
        history = [
            message("user", "Delete both files."),
            message("assistant", "", tool_calls=asked),
            message("tool", "The user rejected this call.", tool_call_id="a", error=False),
            message("tool", "Deleted b.txt", tool_call_id="b", error=False),
        ]
        run.model_call(history[:1], None, reply={"text": "", "tool_calls": asked})
        run.tool_call("delete_file", {"path": "b.txt"}, result=True)
        run.model_call(history, None, reply={"text": "One file is deleted.", "tool_calls": []})
        run.finish("finished", final_answer="One file is deleted.")

        replayed = replay_scenarios([_SCENARIO], record.to_dict())

        assert replayed[0]["tool_results"] == {"delete_file": ["Deleted b.txt"]}
        assert replayed[0]["replies"][1] == {"text": "One file is deleted."}

    def test_call_that_no_model_read_the_result_of_gives_what_the_function_gave_back(self):
        record = Record("old", "model")
        run = record.start(_SCENARIO)
        # The code calls the search itself, before the model. The last tool ends the run.
        run.tool_call("search", {"query": "weather"}, result=["Berlin is cloudy."])
        asked = [tool_call("hand_over", {"to": "support"}, "a")]
        run.model_call([message("user", "Help.")], None, reply={"text": "", "tool_calls": asked})
        run.tool_call("hand_over", {"to": "support"}, result={"ticket": 7})
        run.finish("finished")

        results = replay_scenarios([_SCENARIO], record.to_dict())[0]["tool_results"]

        assert results == {"search": [["Berlin is cloudy."]], "hand_over": [{"ticket": 7}]}

    def test_run_without_a_reply_becomes_a_scenario_without_replies(self):
        record = Record("old", "model")
        record.start(_SCENARIO).finish("error", detail="ConnectionError: The provider is down.")

        replayed = replay_scenarios([_SCENARIO], record.to_dict())

        assert (replayed[0]["replies"], replayed[0]["tool_results"]) == ([], {})
        assert check_scenarios({"format": 1, "scenarios": replayed}) == []

    def test_record_with_a_run_of_an_unknown_scenario_is_refused(self):
        record = Record("old", "model")
        record.start({**_SCENARIO, "name": "E9"}).finish("finished")
        with pytest.raises(ScenarioError, match="has a run for the scenario 'E9', which is not given"):
            replay_scenarios([_SCENARIO], record.to_dict())

    @pytest.mark.parametrize(
        "record, problem",
        [
            ({"format": 2, "runs": []}, "The record can't be used: 'format' is 1"),
            (
                {"format": 1, "side": "old", "kind": "model", "runs": [{"scenario": "E1", "exit": "finished"}]},
                "run 'E1': 'model_calls' is a list",
            ),
        ],
    )
    def test_record_that_does_not_fit_the_format_is_refused(self, record, problem):
        with pytest.raises(ScenarioError, match=problem):
            replay_scenarios([_SCENARIO], record)
