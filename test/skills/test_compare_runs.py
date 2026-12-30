# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from behavior_record import Record, message, tool, tool_call
from compare_runs import RecordError, Status, compare_records, main

_PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
_ONLY_SPACES = "only spaces or line breaks at the start or the end differ"
_SAME_RUN = {
    "system_prompt": "same",
    "tool_names": "same",
    "tool_descriptions": "same",
    "tool_parameters": "same",
    "messages": "same",
    "model_calls": "same",
    "tool_calls": "same",
    "exit": "same",
    "structured_output": "not compared",
    "final_answer": "same",
}


def _record(side, *, kind="scripted", call_id="call_1", scenarios=("E1",)):
    """A record of a weather agent that calls one tool and then answers."""
    record = Record(side, kind, made_with=f"{side} framework 1.0")
    for name in scenarios:
        run = record.start({"name": name, "input": "What is the weather in Berlin?", "replies": []})
        tools = [
            tool("get_weather", "Return the weather in a city.", _PARAMETERS),
            tool("get_time", "Return the time in a city.", _PARAMETERS),
        ]
        asked = [tool_call("get_weather", {"city": "Berlin", "days": 2}, call_id)]
        first = [message("system", "You are a weather assistant."), message("user", "What is the weather in Berlin?")]
        second = [
            *first,
            message("assistant", tool_calls=asked),
            message("tool", "Cloudy, 12 degrees", tool_call_id=call_id, error=False),
        ]
        run.model_call(first, tools, reply={"text": "", "tool_calls": asked})
        run.tool_call("get_weather", {"city": "Berlin", "days": 2}, result={"sky": "cloudy", "degrees": 12})
        run.model_call(second, tools, reply={"text": "It is cloudy in Berlin."})
        run.finish("finished", final_answer="It is cloudy in Berlin.")
    return json.loads(json.dumps(record.to_dict()))


def _pair(**options):
    """The records of two sides that behave the same and only name their tool calls differently."""
    return _record("old", call_id="call_abc", **options), _record("new", call_id="x-1", **options)


def _statuses(old, new):
    return {item.behavior: item for item in compare_records(old, new).scenarios}


def _each_call(record):
    return record["runs"][0]["model_calls"]


def _trailing_line_break(old, new):
    for call in _each_call(new):
        call["messages"][0]["text"] += "\n"


def _one_tool_less(old, new):
    for call in _each_call(new):
        call["tools"].pop()


def _tools_in_another_order(old, new):
    for call in _each_call(new):
        call["tools"].reverse()


def _other_description(old, new):
    _each_call(new)[1]["tools"][0]["description"] = "Return the weather."


def _described_argument(old, new):
    for call in _each_call(new):
        call["tools"][0]["parameters"]["properties"]["city"]["description"] = "The city."


def _other_tool_result_text(old, new):
    _each_call(new)[1]["messages"][3]["text"] = "Cloudy, 12 degrees "


def _float_argument_in_history(old, new):
    _each_call(new)[1]["messages"][2]["tool_calls"][0]["arguments"]["days"] = 2.0


def _one_message_more(old, new):
    _each_call(new)[1]["messages"].append({"role": "user", "text": "Go on."})


def _tool_result_marked_as_error(old, new):
    _each_call(new)[1]["messages"][3]["error"] = True


def _float_argument_at_the_tool(old, new):
    new["runs"][0]["tool_calls"][0]["arguments"]["days"] = 2.0


def _other_tool_result(old, new):
    new["runs"][0]["tool_calls"][0]["result"]["degrees"] = "12"


def _tool_fails_on_one_side(old, new):
    failed = {"turn": 1, "name": "get_weather", "arguments": {"city": "Berlin", "days": 2}, "error": "x"}
    new["runs"][0]["tool_calls"][0] = failed


def _one_tool_call_more(old, new):
    extra = {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00"}
    # The tool calls of one reply can run in any order, so the extra call is put first.
    new["runs"][0]["tool_calls"].insert(0, extra)


def _stops_at_the_limit(old, new):
    old["runs"][0].update(exit="limit", exit_detail="Agent stopped due to max iterations.")
    new["runs"][0].update(exit="finished", exit_detail="text")


def _other_structured_value(old, new):
    old["runs"][0]["structured_output"] = {"city": "Berlin", "degrees": 12}
    new["runs"][0]["structured_output"] = {"degrees": 12.0, "city": "Berlin"}


def _structured_output_on_one_side(old, new):
    old["runs"][0]["structured_output"] = None


def _other_final_answer(old, new):
    new["runs"][0]["final_answer"] = "It is cloudy in Berlin.\n"


_DIFFERENCES = [
    (
        _trailing_line_break,
        {
            "behavior": "system_prompt",
            "where": "model calls 1 and 2",
            "note": _ONLY_SPACES,
            "old": "You are a weather assistant.",
            "new": "You are a weather assistant.\n",
        },
    ),
    (
        _one_tool_less,
        {
            "behavior": "tool_names",
            "where": "model calls 1 and 2",
            "old": ["get_weather", "get_time"],
            "new": ["get_weather"],
        },
    ),
    (
        _tools_in_another_order,
        {
            "behavior": "tool_names",
            "where": "model calls 1 and 2",
            "note": "the same tools in another order",
            "old": ["get_weather", "get_time"],
            "new": ["get_time", "get_weather"],
        },
    ),
    (
        _other_description,
        {
            "behavior": "tool_descriptions",
            "where": "model call 2, tool `get_weather`",
            "old": "Return the weather in a city.",
            "new": "Return the weather.",
        },
    ),
    (
        _described_argument,
        {
            "behavior": "tool_parameters",
            "where": "model calls 1 and 2, tool `get_weather`, properties.city.description",
            "old": "(not there)",
            "new": "The city.",
        },
    ),
    (
        _other_tool_result_text,
        {
            "behavior": "messages",
            "where": "model call 2, message 3 after the system prompt (tool)",
            "note": f"the text differs: {_ONLY_SPACES}",
            "old": "Cloudy, 12 degrees",
            "new": "Cloudy, 12 degrees ",
        },
    ),
    (
        _float_argument_in_history,
        {
            "behavior": "messages",
            "where": "model call 2, message 2 after the system prompt (assistant)",
            "note": "the tool calls differ",
            "old": [{"id": "call 1", "name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}],
            "new": [{"id": "call 1", "name": "get_weather", "arguments": {"city": "Berlin", "days": 2.0}}],
        },
    ),
    (
        _one_message_more,
        {
            "behavior": "messages",
            "where": "model call 2, message 4 after the system prompt",
            "note": "only the new side has this message",
            "old": None,
            "new": {"role": "user", "text": "Go on.", "tool_calls": [], "tool_call_id": None, "error": None},
        },
    ),
    (
        _tool_result_marked_as_error,
        {
            "behavior": "messages",
            "where": "model call 2, message 3 after the system prompt (tool)",
            "note": "only one side marks it as an error",
            "old": False,
            "new": True,
        },
    ),
    (
        _float_argument_at_the_tool,
        {
            "behavior": "tool_calls",
            "where": "after model call 1",
            "note": "`get_weather`, argument days",
            "old": 2,
            "new": 2.0,
        },
    ),
    (
        _tool_fails_on_one_side,
        {
            "behavior": "tool_calls",
            "where": "after model call 1",
            "note": "`get_weather`, only the new side failed",
            "old": {"sky": "cloudy", "degrees": 12},
            "new": "x",
        },
    ),
    (
        _one_tool_call_more,
        {
            "behavior": "tool_calls",
            "where": "after model call 1",
            "note": "only the new side called `get_time`",
            "old": None,
            "new": {"turn": 1, "name": "get_time", "arguments": {"city": "Berlin"}, "result": "09:00"},
        },
    ),
    (
        _stops_at_the_limit,
        {
            "behavior": "exit",
            "note": "old: Agent stopped due to max iterations.; new: text",
            "old": "limit",
            "new": "finished",
        },
    ),
    (_other_structured_value, {"behavior": "structured_output", "where": "degrees", "old": 12, "new": 12.0}),
    (
        _structured_output_on_one_side,
        {
            "behavior": "structured_output",
            "note": "only the old run has a structured output",
            "old": None,
            "new": "(not there)",
        },
    ),
    (
        _other_final_answer,
        {
            "behavior": "final_answer",
            "note": _ONLY_SPACES,
            "old": "It is cloudy in Berlin.",
            "new": "It is cloudy in Berlin.\n",
        },
    ),
]


class TestStatuses:
    def test_runs_that_only_name_their_tool_calls_differently_are_the_same(self):
        comparison = compare_records(*_pair())

        assert {item.behavior: item.status for item in comparison.scenarios} == _SAME_RUN
        assert {item.behavior: item.status for item in comparison.summary} == _SAME_RUN
        assert not comparison.differs

    @pytest.mark.parametrize("change, expected", _DIFFERENCES, ids=[change.__name__ for change, _ in _DIFFERENCES])
    def test_difference_is_reported_for_its_behavior_only_with_its_place(self, change, expected):
        old, new = _pair()
        change(old, new)

        statuses = _statuses(old, new)

        assert statuses[expected["behavior"]] == Status(scenario="E1", status="different", **expected)
        others = {behavior: item.status for behavior, item in statuses.items() if behavior != expected["behavior"]}
        assert others == {behavior: status for behavior, status in _SAME_RUN.items() if behavior in others}

    def test_what_a_tool_function_gave_back_is_listed_and_not_counted_as_a_difference(self):
        old, new = _pair(scenarios=("E1", "E2"))
        _other_tool_result(old, new)
        new["runs"][1]["tool_calls"][0] = {**new["runs"][1]["tool_calls"][0], "error": "KeyError: city"}
        old["runs"][1]["tool_calls"][0] = {**old["runs"][1]["tool_calls"][0], "error": "ValueError: no such city"}
        for record in (old, new):
            del record["runs"][1]["tool_calls"][0]["result"]

        comparison = compare_records(old, new)

        assert not comparison.differs
        assert {item.status for item in comparison.scenarios if item.behavior == "tool_calls"} == {"same"}
        assert comparison.tool_results == [
            {
                "scenario": "E1",
                "where": "after model call 1",
                "tool": "get_weather",
                "old": {"sky": "cloudy", "degrees": 12},
                "new": {"sky": "cloudy", "degrees": "12"},
            },
            {
                "scenario": "E2",
                "where": "after model call 1",
                "tool": "get_weather",
                "old": "ValueError: no such city",
                "new": "KeyError: city",
            },
        ]

    def test_result_of_a_stand_in_in_a_replay_is_not_listed(self):
        # In a replay, a stand-in of the new side gives back the text that the model of the old side read.
        old, new = _pair(kind="model")
        new["kind"] = "replay"
        new["stand_ins"] = ["get_weather"]
        new["runs"][0]["tool_calls"][0]["result"] = "Cloudy, 12 degrees"

        comparison = compare_records(old, new)

        assert (comparison.differs, comparison.tool_results) == (False, [])

    def test_every_difference_of_a_behavior_is_reported(self):
        old, new = _pair()
        for call in _each_call(new):
            call["tools"][0]["description"] = "Return the weather."
            call["tools"][1]["description"] = "Return the time."
        _each_call(new)[1]["messages"][3].update(text="Failed to invoke Tool `get_weather`.", error=True)

        statuses = _statuses(old, new)

        assert statuses["tool_descriptions"].more == [
            {
                "where": "model calls 1 and 2, tool `get_time`",
                "note": "",
                "old": "Return the time in a city.",
                "new": "Return the time.",
            }
        ]
        assert [item["note"] for item in statuses["messages"].more] == ["only one side marks it as an error"]

    def test_finding_that_an_earlier_scenario_has_names_that_scenario(self):
        old, new = _pair(scenarios=("E1", "E2"))
        for run in new["runs"]:
            run["final_answer"] = "It rains in Berlin."
            run["model_calls"][0]["messages"][0]["text"] += "\n"
        # In E2 the prompt differs in the first model call only. It is still the same finding.
        new["runs"][0]["model_calls"][1]["messages"][0]["text"] += "\n"

        found = {(item.scenario, item.behavior): item.as_in for item in compare_records(old, new).scenarios}

        assert [found["E1", "system_prompt"], found["E2", "system_prompt"]] == ["", "E1"]
        assert [found["E1", "final_answer"], found["E2", "final_answer"]] == ["", "E1"]
        assert [found["E1", "structured_output"], found["E2", "structured_output"]] == ["", "E1"]
        assert found["E2", "tool_names"] == ""

    def test_another_number_of_model_calls_is_reported_with_the_scenario_that_ran_out(self):
        old, new = _pair()
        _each_call(new).append({**_each_call(new)[1], "error": "ScriptUsedUpError: no reply left"})
        _each_call(new)[2].pop("reply")

        statuses = _statuses(old, new)

        assert statuses["model_calls"] == Status(
            scenario="E1",
            behavior="model_calls",
            status="different",
            note="new: ScriptUsedUpError: no reply left",
            old=2,
            new=3,
        )
        assert statuses["messages"] == Status(
            scenario="E1",
            behavior="messages",
            status="same",
            note="only the first 2 model calls, which both sides made",
        )

    def test_tool_that_a_side_adds_for_its_structured_output_is_left_out_and_named(self):
        old, new = _pair()
        old["structured_output_tools"] = ["Forecast"]
        new["structured_output_tools"] = ["Answer"]
        for call in _each_call(old):
            call["tools"].append(tool("Forecast", "The forecast for a city.", _PARAMETERS))

        assert _statuses(old, new)["tool_names"] == Status(
            scenario="E1",
            behavior="tool_names",
            status="same",
            note="without `Forecast`, which the old side adds for its structured output",
        )


class TestNotCompared:
    def test_behavior_that_a_record_does_not_have_is_not_compared_and_gives_the_reason(self):
        old, new = _pair(kind="model")
        new["kind"] = "replay"
        old["not_recorded"] = {"tool_calls": "the tools ran as they are"}
        new["runs"][0]["tool_calls"] = []

        assert _statuses(old, new)["tool_calls"] == Status(
            scenario="E1",
            behavior="tool_calls",
            status="not compared",
            note="the old record doesn't have it: the tools ran as they are",
        )

    def test_tools_are_not_compared_when_a_side_did_not_record_them(self):
        old, new = _pair()
        for call in _each_call(old):
            call["tools"] = None

        statuses = _statuses(old, new)

        note = "no model call has the tools of both sides"
        assert {
            behavior: (statuses[behavior].status, statuses[behavior].note)
            for behavior in ("tool_names", "tool_descriptions", "tool_parameters")
        } == {
            "tool_names": ("not compared", note),
            "tool_descriptions": ("not compared", note),
            "tool_parameters": ("not compared", note),
        }

    def test_runs_without_a_tool_and_without_an_answer_have_nothing_to_compare_there(self):
        old, new = _pair()
        for record in (old, new):
            record["runs"][0]["final_answer"] = None
            for call in _each_call(record):
                call["tools"] = []

        statuses = _statuses(old, new)

        behaviors = ("tool_names", "tool_descriptions", "final_answer")
        assert {behavior: statuses[behavior].note for behavior in behaviors} == {
            "tool_names": "neither side gives the model a tool",
            "tool_descriptions": "neither side gives the model a tool",
            "final_answer": "neither run has a final answer",
        }
        assert {statuses[behavior].status for behavior in behaviors} == {"not compared"}

    def test_what_the_model_gets_is_not_compared_when_a_side_made_no_model_call(self):
        old, new = _pair()
        new["runs"][0]["model_calls"] = []

        statuses = _statuses(old, new)

        assert {behavior: (statuses[behavior].status, statuses[behavior].note) for behavior in statuses} == {
            "system_prompt": ("not compared", "a side made no model call"),
            "tool_names": ("not compared", "no model call has the tools of both sides"),
            "tool_descriptions": ("not compared", "no model call has the tools of both sides"),
            "tool_parameters": ("not compared", "no model call has the tools of both sides"),
            "messages": ("not compared", "a side made no model call"),
            "model_calls": ("different", ""),
            "tool_calls": ("same", "1 on each side"),
            "exit": ("same", "finished"),
            "structured_output": ("not compared", "neither run has a structured output"),
            "final_answer": ("same", ""),
        }

    def test_scenario_that_ran_out_is_named_and_the_end_of_its_run_is_not_compared(self):
        old, new = _pair()
        problem = "Scenario 'E1' has 2 replies, and the code asked for one more."
        new["runs"][0]["used_up"] = [problem]

        comparison = compare_records(old, new)

        statuses = {item.behavior: (item.status, item.note) for item in comparison.scenarios}
        skipped = ("not compared", "the scenario ran out on the new side")
        assert comparison.used_up == [f"E1: on the new side, {problem}"]
        assert comparison.differs
        assert [statuses[behavior] for behavior in ("exit", "structured_output", "final_answer")] == [skipped] * 3
        assert statuses["messages"] == ("same", "")


class TestSummary:
    def test_summary_names_the_scenarios_that_differ_and_the_ones_that_were_not_compared(self):
        old, new = _pair(scenarios=("E1", "E2"))
        new["runs"][1]["final_answer"] = "It rains in Berlin."
        new["runs"][1]["model_calls"] = []

        summary = {item.behavior: item for item in compare_records(old, new).summary}

        assert summary["final_answer"] == Status(
            scenario="", behavior="final_answer", status="different", note="in 1 of 2 scenarios: E2"
        )
        assert summary["system_prompt"] == Status(
            scenario="", behavior="system_prompt", status="same", note="not compared in E2"
        )
        assert summary["structured_output"] == Status(
            scenario="", behavior="structured_output", status="not compared", note="neither run has a structured output"
        )

    def test_scenario_that_only_one_record_has_is_named_and_counts_as_a_difference(self):
        old, new = _record("old", scenarios=("E1", "E2")), _record("new", scenarios=("E1", "E3"))

        comparison = compare_records(old, new)

        assert (comparison.only_in_old, comparison.only_in_new) == (["E2"], ["E3"])
        assert {item.scenario for item in comparison.scenarios} == {"E1"}
        assert comparison.differs


class TestRecordsThatCannotBeUsed:
    def test_record_of_runs_on_a_model_is_compared_with_its_replay(self):
        old, new = _pair(kind="model")
        new["kind"] = "replay"

        assert not compare_records(old, new).differs

    def test_records_in_the_wrong_order_are_refused(self):
        old, new = _pair()
        with pytest.raises(
            RecordError, match="The first record is the record of the new side. Give the old one first."
        ):
            compare_records(new, old)

    @pytest.mark.parametrize("old_kind, new_kind", [("scripted", "replay"), ("replay", "replay"), ("model", "model")])
    def test_records_of_runs_that_do_not_belong_together_are_refused(self, old_kind, new_kind):
        old, new = _pair()
        old["kind"], new["kind"] = old_kind, new_kind
        with pytest.raises(RecordError, match=f"the old one is '{old_kind}' and the new one is '{new_kind}'"):
            compare_records(old, new)

    def test_record_that_does_not_fit_the_format_is_refused_with_every_problem(self):
        old, new = _pair()
        new["runs"][0]["exit"] = "done"
        new["runs"][0]["model_calls"][0]["messages"][1]["role"] = "human"
        new["not_recorded"] = {"tools": "not wrapped"}
        expected = (
            "The second record can't be used: 'not_recorded' names no behavior: tools; "
            "run 'E1': 'exit' is one of finished, limit, error; "
            "run 'E1', model call 1, message 2: a message has a 'role' (system, user, assistant, tool) and a 'text'"
        )
        with pytest.raises(RecordError) as error:
            compare_records(old, new)
        assert str(error.value) == expected


class TestCommandLine:
    @staticmethod
    def _write(tmp_path, old, new):
        paths = tmp_path / "old.json", tmp_path / "new.json"
        paths[0].write_text(json.dumps(old), encoding="utf-8")
        paths[1].write_text(json.dumps(new), encoding="utf-8")
        return [str(path) for path in paths]

    def test_exit_code_is_0_when_nothing_differs(self, tmp_path, capsys):
        old, new = _pair()
        old["stand_ins"] = new["stand_ins"] = ["get_weather"]
        paths = self._write(tmp_path, old, new)

        assert main(paths) == 0
        assert capsys.readouterr().out.splitlines() == [
            f"old: {paths[0]} (old framework 1.0, scripted)",
            f"new: {paths[1]} (new framework 1.0, scripted)",
            "stand-ins: old: get_weather; new: get_weather",
            "",
            "E1: structured output: not compared (neither run has a structured output)",
            "E1: same: system prompt, tool names, tool descriptions, tool parameters, messages of each model call, "
            "number of model calls, tool calls and their arguments, exit reason, final answer",
            "",
            "Summary",
            "system prompt: same",
            "tool names: same",
            "tool descriptions: same",
            "tool parameters: same",
            "messages of each model call: same",
            "number of model calls: same",
            "tool calls and their arguments: same",
            "exit reason: same",
            "structured output: not compared (neither run has a structured output)",
            "final answer: same",
            "1 scenario(s) compared: 9 behavior(s) the same, 0 different, 1 not compared",
        ]

    def test_exit_code_is_1_and_a_finding_is_printed_in_full_once(self, tmp_path, capsys):
        old, new = _pair(scenarios=("E1", "E2", "E3"))
        for run in new["runs"][:2]:
            run["final_answer"] = "It rains in Berlin."
        new["runs"].pop()
        new["stand_ins"] = ["get_weather"]

        assert main(self._write(tmp_path, old, new)) == 1
        printed = capsys.readouterr().out
        assert "\nstand-ins: old: none; new: get_weather (not the same tools on both sides)\n" in printed
        assert (
            "\nE1: structured output: not compared (neither run has a structured output)\n"
            "E1: final answer: different\n"
            '    old: "It is cloudy in Berlin."\n'
            '    new: "It rains in Berlin."\n'
        ) in printed
        assert (
            "\nE2: different as in E1: final answer\n"
            "E2: not compared as in E1: structured output\n"
            "E2: same: system prompt, tool names, tool descriptions, tool parameters, messages of each model call, "
            "number of model calls, tool calls and their arguments, exit reason\n"
        ) in printed
        assert "\nE3: not compared (only the old record has this scenario)\n" in printed
        assert "\nfinal answer: different (in all 2 scenarios)\n" in printed
        assert printed.endswith("2 scenario(s) compared: 8 behavior(s) the same, 1 different, 1 not compared\n")

    def test_long_text_is_printed_from_the_place_where_the_two_sides_differ(self, tmp_path, capsys):
        old, new = _pair()
        prompt = "You are a weather assistant. " + "Answer in at most two sentences. " * 20
        for record, ending in ((old, "Be brief.\n"), (new, "Be brief.")):
            for call in _each_call(record):
                call["messages"][0]["text"] = prompt + ending

        assert main(self._write(tmp_path, old, new)) == 1
        printed = capsys.readouterr().out
        shown = "n at most two sentences. Answer in at most two sentences. Answer in at most two sentences. Be brief."
        assert f'    old: (from character 599) "{shown}\\n" (shortened, --json prints all of it)\n' in printed
        assert f'    new: (from character 599) "{shown}" (shortened, --json prints all of it)\n' in printed

    def test_json_output_has_every_status_in_full(self, tmp_path, capsys):
        old, new = _pair()
        new["runs"][0]["final_answer"] = "It rains in Berlin."

        assert main(["--json", *self._write(tmp_path, old, new)]) == 1
        printed = json.loads(capsys.readouterr().out)
        assert sorted(printed) == [
            "only_in_new",
            "only_in_old",
            "scenarios",
            "stand_ins",
            "summary",
            "tool_results",
            "used_up",
        ]
        assert printed["scenarios"][-1] == {
            "scenario": "E1",
            "behavior": "final_answer",
            "status": "different",
            "where": "",
            "note": "",
            "old": "It is cloudy in Berlin.",
            "new": "It rains in Berlin.",
            "more": [],
            "as_in": "",
        }

    def test_result_of_a_tool_function_that_differs_is_printed_below_the_scenarios(self, tmp_path, capsys):
        old, new = _pair()
        _other_tool_result(old, new)

        assert main(self._write(tmp_path, old, new)) == 0
        printed = capsys.readouterr().out
        assert (
            "\nWhat the function of a tool gave back differs. This is listed and not counted as a difference: "
            'what the model read of it is compared under "messages of each model call".\n'
            "E1: after model call 1, `get_weather`\n"
            '    old: {"sky": "cloudy", "degrees": 12}\n'
            '    new: {"sky": "cloudy", "degrees": "12"}\n'
            "\nSummary\n"
        ) in printed
        assert "tool calls and their arguments: same\n" in printed

    def test_exit_code_is_2_when_the_records_do_not_belong_together(self, tmp_path, capsys):
        old, new = _pair()
        old["kind"] = new["kind"] = "replay"

        assert main(self._write(tmp_path, old, new)) == 2
        assert capsys.readouterr().err.startswith("The records don't belong together: the old one is 'replay'")

    def test_exit_code_is_2_when_a_record_cannot_be_read(self, tmp_path, capsys):
        paths = self._write(tmp_path, *_pair())
        Path(paths[1]).write_text("not json", encoding="utf-8")

        assert main(paths) == 2
        assert capsys.readouterr().err.startswith(f"{paths[1]}: can't read the record: ")

    def test_exit_code_is_2_when_a_record_is_missing(self, tmp_path, capsys):
        paths = self._write(tmp_path, *_pair())

        assert main([paths[0], str(tmp_path / "missing.json")]) == 2
        assert "can't read the record" in capsys.readouterr().err


def test_record_that_the_recorder_writes_is_one_that_the_comparison_reads(tmp_path):
    record = Record("old", "scripted", not_recorded={"tool_calls": "no tool was wrapped"})
    record.start({"name": "E1", "input": "Hello", "replies": []})
    record.write(tmp_path / "old.json")
    old = json.loads((tmp_path / "old.json").read_text(encoding="utf-8"))

    comparison = compare_records(old, {**old, "side": "new"})

    assert not comparison.differs
