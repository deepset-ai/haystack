# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Compare the record of the old code with the record of the new code, and report one status per behavior.

Usage: python compare_runs.py [--json] OLD.json NEW.json

The records are written with ``record_langchain.py`` and ``record_haystack.py``. A record of scripted runs is
compared with a record of scripted runs, and a record of runs on a real model with the record of their replay.

For every scenario that both records have, the script gives one status per behavior, and then a summary over all
scenarios::

    E1: tool descriptions: different (model calls 1 and 2, tool `get_weather`)
        old: "Return the weather in a city."
        new: "Return the weather."
    E1: same: system prompt, tool names, tool parameters
    E2: different as in E1: tool descriptions

A status is ``same``, ``different`` or ``not compared``. ``different`` names every place where the two sides
differ, with both values. ``not compared`` names the reason. A finding that an earlier scenario already has is
printed once: the later scenario only says ``as in``.

The script evens out only how things are written: the IDs of tool calls become their position in the run, and the
order of the keys of an object doesn't count. It never decides that a difference is fine. ``42`` and ``42.0`` are
different, and so are two texts that differ only in a space at the end.

The exit code is 1 if a behavior differs, a scenario is in only one of the records, or the code asked for more
replies or tool results than a scenario has. It is 2 if a record can't be used, and 0 otherwise. With ``--json``
the result is printed as JSON, with every value in full.

The script needs only the standard library and runs on Python 3.9 and later.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BEHAVIORS = {
    "system_prompt": "system prompt",
    "tool_names": "tool names",
    "tool_descriptions": "tool descriptions",
    "tool_parameters": "tool parameters",
    "messages": "messages of each model call",
    "model_calls": "number of model calls",
    "tool_calls": "tool calls and their arguments",
    "exit": "exit reason",
    "structured_output": "structured output",
    "final_answer": "final answer",
}
SAME = "same"
DIFFERENT = "different"
NOT_COMPARED = "not compared"

_FORMAT = 1
_SIDES = ("old", "new")
_KINDS = {"scripted": "scripted", "model": "replay"}
_ROLES = ("system", "user", "assistant", "tool")
_EXITS = ("finished", "limit", "error")
_NOT_THERE = "(not there)"
_ONLY_SPACES = "only spaces or line breaks at the start or the end differ"
_NO_TOOLS = "no model call has the tools of both sides"
_NO_TOOL = "neither side gives the model a tool"
# What a run shows only when it got every reply and every tool result that it asked for.
_AFTER_THE_LAST_REPLY = ("exit", "structured_output", "final_answer")
_SHOWN_LENGTH = 300
_SHOWN_DIFFERENCES = 8
# The model calls at the start of a place, as `_calls_text` writes them.
_CALLS_AT_THE_START = re.compile(r"^model calls? \d+(?:(?:, | and )\d+)*(?:, )?")


class RecordError(ValueError):
    """A record can't be used."""


@dataclass
class Status:
    """
    The status of one behavior, in one scenario or over all scenarios.

    ``where``, ``note``, ``old`` and ``new`` describe the first difference. ``more`` has the other differences of the
    same behavior in the same scenario. ``as_in`` names an earlier scenario with the same differences, or with the
    same reason for ``not compared``.
    """

    scenario: str
    behavior: str
    status: str
    where: str = ""
    note: str = ""
    old: Any = None
    new: Any = None
    more: list[dict[str, Any]] = field(default_factory=list)
    as_in: str = ""

    def __str__(self) -> str:
        line = f"{BEHAVIORS[self.behavior]}: {self.status}"
        if self.scenario:
            line = f"{self.scenario}: {line}"
        details = "; ".join(part for part in (self.where, self.note) if part)
        if details:
            line += f" ({details})"
        if self.status != DIFFERENT or (self.old is None and self.new is None):
            return line
        lines = [line, f"    old: {_shown(self.old, self.new)}", f"    new: {_shown(self.new, self.old)}"]
        for other in self.more[:_SHOWN_DIFFERENCES]:
            details = "; ".join(part for part in (other["where"], other["note"]) if part)
            old, new = other["old"], other["new"]
            lines += [f"  also: {details}", f"    old: {_shown(old, new)}", f"    new: {_shown(new, old)}"]
        if len(self.more) > _SHOWN_DIFFERENCES:
            lines.append(f"  and {len(self.more) - _SHOWN_DIFFERENCES} more (--json prints all of them)")
        return "\n".join(lines)


@dataclass
class Comparison:
    """The result of comparing two records."""

    scenarios: list[Status] = field(default_factory=list)
    summary: list[Status] = field(default_factory=list)
    only_in_old: list[str] = field(default_factory=list)
    only_in_new: list[str] = field(default_factory=list)
    used_up: list[str] = field(default_factory=list)
    stand_ins: dict[str, list[str]] = field(default_factory=dict)

    @property
    def differs(self) -> bool:
        """Whether a behavior differs, a scenario is in only one of the records, or a scenario ran out."""
        incomplete = bool(self.only_in_old or self.only_in_new or self.used_up)
        return incomplete or any(item.status == DIFFERENT for item in self.summary)


@dataclass
class _Found:
    """One place where the two sides differ. ``call`` is the number of the model call, if the place is in one."""

    place: str = ""
    note: str = ""
    old: Any = None
    new: Any = None
    call: int | None = None


@dataclass
class _Pair:
    """The two runs of one scenario, with what the records say about themselves."""

    scenario: str
    old: dict[str, Any]
    new: dict[str, Any]
    reasons: dict[str, str]
    left_out: dict[str, list[str]]

    def status(self, behavior: str, status: str, **details: Any) -> Status:
        return Status(scenario=self.scenario, behavior=behavior, status=status, **details)

    def result(self, behavior: str, found: list[_Found], note: str = "") -> Status:
        """
        Give the status of a behavior from the places where the two sides differ.

        The same difference in several model calls becomes one difference that names the calls. The history of a run
        is in every later model call again, and so is a difference in it.
        """
        if not found:
            return self.status(behavior, SAME, note=note)
        groups: dict[str, tuple[_Found, list[int]]] = {}
        for item in found:
            calls = groups.setdefault(_canonical([item.place, item.note, item.old, item.new]), (item, []))[1]
            if item.call is not None:
                calls.append(item.call)
        differences = [
            {
                "where": ", ".join(part for part in (_calls_text(calls), item.place) if part),
                "note": item.note,
                "old": item.old,
                "new": item.new,
            }
            for item, calls in groups.values()
        ]
        return self.status(behavior, DIFFERENT, more=differences[1:], **differences[0])

    def calls(self) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
        """The model calls that both sides made, with their number."""
        old_calls, new_calls = self.old["model_calls"], self.new["model_calls"]
        return [(index + 1, old_calls[index], new_calls[index]) for index in range(min(len(old_calls), len(new_calls)))]


def _calls_text(calls: list[int]) -> str:
    if len(calls) < 2:  # noqa: PLR2004
        return f"model call {calls[0]}" if calls else ""
    return f"model calls {', '.join(str(call) for call in calls[:-1])} and {calls[-1]}"


def _shown(value: Any, other: Any = None) -> str:
    """
    Write a value for the output, shortened if it is long.

    A long text is cut so that the place shows where it starts to differ from the text of the other side.
    """
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= _SHOWN_LENGTH:
        return text
    start = 0
    if isinstance(value, str) and isinstance(other, str):
        while start < min(len(value), len(other)) and value[start] == other[start]:
            start += 1
        start = max(0, start - _SHOWN_LENGTH // 3)
    if not start:
        return text[:_SHOWN_LENGTH] + "... (shortened, --json prints all of it)"
    part = json.dumps(value[start : start + _SHOWN_LENGTH], ensure_ascii=False)
    return f"(from character {start + 1}) {part} (shortened, --json prints all of it)"


def _canonical(value: Any) -> str:
    """Write a value so that two values are equal exactly when their texts are equal: ``1``, ``1.0`` and ``true``."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _differences(old: Any, new: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Find every place where two JSON values differ: its path, and the value of each side."""
    found: list[tuple[str, Any, Any]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            here = f"{path}.{key}" if path else str(key)
            if key not in old or key not in new:
                found.append((here, old.get(key, _NOT_THERE), new.get(key, _NOT_THERE)))
            else:
                found.extend(_differences(old[key], new[key], here))
    elif isinstance(old, list) and isinstance(new, list):
        for index in range(max(len(old), len(new))):
            here = f"{path}[{index}]"
            if index >= len(old) or index >= len(new):
                found.append(
                    (
                        here,
                        old[index] if index < len(old) else _NOT_THERE,
                        new[index] if index < len(new) else _NOT_THERE,
                    )
                )
            else:
                found.extend(_differences(old[index], new[index], here))
    elif _canonical(old) != _canonical(new):
        found.append((path, old, new))
    return found


def _text_note(old: Any, new: Any) -> str:
    if isinstance(old, str) and isinstance(new, str) and old != new and old.strip() == new.strip():
        return _ONLY_SPACES
    return ""


def _positions(run: dict[str, Any]) -> dict[str, str]:
    """Give every tool call ID of a run its position: the first ID that shows up is ``call 1``."""
    positions: dict[str, str] = {}

    def see(call_id: Any) -> None:
        if isinstance(call_id, str) and call_id not in positions:
            positions[call_id] = f"call {len(positions) + 1}"

    for call in run["model_calls"]:
        for message in call["messages"]:
            for asked in message.get("tool_calls") or []:
                see(asked.get("id"))
            see(message.get("tool_call_id"))
        for asked in (call.get("reply") or {}).get("tool_calls") or []:
            see(asked.get("id"))
    return positions


def _split(call: dict[str, Any], positions: dict[str, str]) -> tuple[str | None, list[dict[str, Any]]]:
    """Split the messages of a model call into the system prompt and the messages after it."""
    messages = call["messages"]
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system":
        lead += 1
    system = "\n\n".join(message["text"] for message in messages[:lead]) if lead else None
    rest = []
    for message in messages[lead:]:
        evened: dict[str, Any] = {"role": message["role"], "text": message["text"]}
        evened["tool_calls"] = [
            {"id": positions.get(asked.get("id")), "name": asked["name"], "arguments": asked["arguments"]}
            for asked in message.get("tool_calls") or []
        ]
        evened["tool_call_id"] = positions.get(message.get("tool_call_id"))
        evened["error"] = message.get("error")
        rest.append(evened)
    return system, rest


def _compare_system_prompt(pair: _Pair) -> Status:
    calls = pair.calls()
    if not calls:
        return pair.status("system_prompt", NOT_COMPARED, note="a side made no model call")
    found = []
    for number, old_call, new_call in calls:
        old_text, new_text = _split(old_call, {})[0], _split(new_call, {})[0]
        if old_text != new_text:
            found.append(_Found(note=_text_note(old_text, new_text), old=old_text, new=new_text, call=number))
    return pair.result("system_prompt", found)


def _tools_of(pair: _Pair) -> tuple[list[tuple[int, list[dict[str, Any]], list[dict[str, Any]]]], str]:
    """The tools of the model calls that both sides made and recorded tools for, and a note on tools left out."""
    compared = []
    left_out: dict[str, list[str]] = {}
    for number, old_call, new_call in pair.calls():
        if old_call.get("tools") is None or new_call.get("tools") is None:
            continue
        sides = []
        for side, call in (("old", old_call), ("new", new_call)):
            added = pair.left_out.get(side, [])
            sides.append([tool for tool in call["tools"] if tool["name"] not in added])
            for tool in call["tools"]:
                if tool["name"] in added and tool["name"] not in left_out.setdefault(side, []):
                    left_out[side].append(tool["name"])
        compared.append((number, sides[0], sides[1]))
    notes = [
        f"without {', '.join(f'`{name}`' for name in names)}, which the {side} side adds for its structured output"
        for side, names in sorted(left_out.items(), reverse=True)
        if names
    ]
    return compared, "; ".join(notes)


def _compare_tool_names(pair: _Pair) -> Status:
    compared, note = _tools_of(pair)
    if not compared:
        return pair.status("tool_names", NOT_COMPARED, note=_NO_TOOLS)
    if not any(old_tools or new_tools for _, old_tools, new_tools in compared):
        return pair.status("tool_names", NOT_COMPARED, note="; ".join(part for part in (_NO_TOOL, note) if part))
    found = []
    for number, old_tools, new_tools in compared:
        old_names = [tool["name"] for tool in old_tools]
        new_names = [tool["name"] for tool in new_tools]
        if old_names != new_names:
            order = "the same tools in another order" if sorted(old_names) == sorted(new_names) else ""
            notes = "; ".join(part for part in (order, note) if part)
            found.append(_Found(note=notes, old=old_names, new=new_names, call=number))
    return pair.result("tool_names", found, note=note)


def _compare_tool_field(pair: _Pair, behavior: str, key: str) -> Status:
    compared, _ = _tools_of(pair)
    if not compared:
        return pair.status(behavior, NOT_COMPARED, note=_NO_TOOLS)
    if not any(old_tools or new_tools for _, old_tools, new_tools in compared):
        return pair.status(behavior, NOT_COMPARED, note=_NO_TOOL)
    found = []
    shared = False
    for number, old_tools, new_tools in compared:
        new_by_name = {tool["name"]: tool for tool in new_tools}
        for old_tool in old_tools:
            new_tool = new_by_name.get(old_tool["name"])
            if new_tool is None:
                continue
            shared = True
            for path, old_value, new_value in _differences(old_tool.get(key), new_tool.get(key)):
                place = f"tool `{old_tool['name']}`, {path}" if path else f"tool `{old_tool['name']}`"
                note = _text_note(old_value, new_value)
                found.append(_Found(place=place, note=note, old=old_value, new=new_value, call=number))
    if not shared:
        return pair.status(behavior, NOT_COMPARED, note="the two sides have no tool with the same name")
    return pair.result(behavior, found)


def _message_differences(old: dict[str, Any], new: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """Say how two messages differ: a note for every difference, and the value of each side."""
    if old["role"] != new["role"]:
        return [("the role differs", old["role"], new["role"])]
    found = []
    if old["text"] != new["text"]:
        note = _text_note(old["text"], new["text"])
        found.append((f"the text differs: {note}" if note else "the text differs", old["text"], new["text"]))
    if _canonical(old["tool_calls"]) != _canonical(new["tool_calls"]):
        found.append(("the tool calls differ", old["tool_calls"], new["tool_calls"]))
    if old["tool_call_id"] != new["tool_call_id"]:
        found.append(("it answers another tool call", old["tool_call_id"], new["tool_call_id"]))
    if old["error"] is not None and new["error"] is not None and old["error"] != new["error"]:
        found.append(("only one side marks it as an error", old["error"], new["error"]))
    return found


def _compare_messages(pair: _Pair) -> Status:
    calls = pair.calls()
    if not calls:
        return pair.status("messages", NOT_COMPARED, note="a side made no model call")
    old_positions, new_positions = _positions(pair.old), _positions(pair.new)
    found = []
    for number, old_call, new_call in calls:
        old_messages, new_messages = _split(old_call, old_positions)[1], _split(new_call, new_positions)[1]
        for index in range(max(len(old_messages), len(new_messages))):
            place = f"message {index + 1} after the system prompt"
            if index >= len(old_messages) or index >= len(new_messages):
                side = "old" if index < len(old_messages) else "new"
                found.append(
                    _Found(
                        place=place,
                        note=f"only the {side} side has this message",
                        old=old_messages[index] if index < len(old_messages) else None,
                        new=new_messages[index] if index < len(new_messages) else None,
                        call=number,
                    )
                )
                break
            role = old_messages[index]["role"]
            for note, old_value, new_value in _message_differences(old_messages[index], new_messages[index]):
                found.append(_Found(place=f"{place} ({role})", note=note, old=old_value, new=new_value, call=number))
            if role != new_messages[index]["role"]:
                # After a message of another kind, the messages of the two sides no longer stand side by side.
                break
    old_count, new_count = len(pair.old["model_calls"]), len(pair.new["model_calls"])
    first = "the first model call" if len(calls) == 1 else f"the first {len(calls)} model calls"
    note = f"only {first}, which both sides made" if old_count != new_count else ""
    return pair.result("messages", found, note=note)


def _compare_model_calls(pair: _Pair) -> Status:
    old_calls, new_calls = pair.old["model_calls"], pair.new["model_calls"]
    notes = [
        f"{side}: {calls[-1]['error']}"
        for side, calls in (("old", old_calls), ("new", new_calls))
        if calls and calls[-1].get("error")
    ]
    if len(old_calls) != len(new_calls):
        return pair.result("model_calls", [_Found(note="; ".join(notes), old=len(old_calls), new=len(new_calls))])
    return pair.status("model_calls", SAME, note="; ".join([f"{len(old_calls)} on each side", *notes]))


def _in_order(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Put the calls of tool functions in an order that both sides share.

    The tool calls of one reply can run side by side, so their order says nothing. They are sorted within the
    model call that asked for them.
    """
    return sorted(calls, key=lambda call: (call.get("turn", 0), call["name"], _canonical(call["arguments"])))


def _calls_without_partner(calls: list[dict[str, Any]], others: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find the calls that the other side has no call for, with the same tool after the same model call."""
    left = Counter((call.get("turn", 0), call["name"]) for call in others)
    alone = []
    for call in calls:
        key = (call.get("turn", 0), call["name"])
        if left[key]:
            left[key] -= 1
        else:
            alone.append(call)
    return alone


def _tool_call_differences(old: dict[str, Any], new: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """Say how two calls of a tool function differ: a note for every difference, and the value of each side."""
    name = old["name"]
    found = [
        (f"`{name}`, argument {path}", old_value, new_value)
        for path, old_value, new_value in _differences(old["arguments"], new["arguments"])
    ]
    if ("error" in old) != ("error" in new):
        side = "old" if "error" in old else "new"
        note = f"`{name}`, only the {side} side failed"
        return [*found, (note, old.get("error", old.get("result")), new.get("error", new.get("result")))]
    key = "error" if "error" in old else "result"
    for path, old_value, new_value in _differences(old.get(key), new.get(key)):
        found.append((f"`{name}`, the {f'{key} {path}' if path else key} differs", old_value, new_value))
    return found


def _compare_tool_calls(pair: _Pair) -> Status:
    old_calls, new_calls = _in_order(pair.old["tool_calls"]), _in_order(pair.new["tool_calls"])
    found = []
    alone = []
    for side, calls, others in (("old", old_calls, new_calls), ("new", new_calls, old_calls)):
        for call in _calls_without_partner(calls, others):
            alone.append(id(call))
            found.append(
                _Found(
                    place=f"after model call {call.get('turn', 0)}",
                    note=f"only the {side} side called `{call['name']}`",
                    old=call if side == "old" else None,
                    new=call if side == "new" else None,
                )
            )
    # Without the calls that only one side made, every call stands next to the call of the other side.
    old_pairs = [call for call in old_calls if id(call) not in alone]
    new_pairs = [call for call in new_calls if id(call) not in alone]
    for index in range(len(old_pairs)):
        place = f"after model call {old_pairs[index].get('turn', 0)}"
        for note, old_value, new_value in _tool_call_differences(old_pairs[index], new_pairs[index]):
            found.append(_Found(place=place, note=note, old=old_value, new=new_value))
    return pair.result("tool_calls", found, note=f"{len(old_calls)} on each side")


def _compare_exit(pair: _Pair) -> Status:
    details = "; ".join(
        f"{side}: {run['exit_detail']}"
        for side, run in (("old", pair.old), ("new", pair.new))
        if run.get("exit_detail")
    )
    if pair.old["exit"] != pair.new["exit"]:
        return pair.result("exit", [_Found(note=details, old=pair.old["exit"], new=pair.new["exit"])])
    return pair.status("exit", SAME, note="; ".join(part for part in (pair.old["exit"], details) if part))


def _compare_structured_output(pair: _Pair) -> Status:
    in_old, in_new = "structured_output" in pair.old, "structured_output" in pair.new
    if not in_old and not in_new:
        return pair.status("structured_output", NOT_COMPARED, note="neither run has a structured output")
    if in_old != in_new:
        found = _Found(
            note=f"only the {'old' if in_old else 'new'} run has a structured output",
            old=pair.old.get("structured_output", _NOT_THERE),
            new=pair.new.get("structured_output", _NOT_THERE),
        )
        return pair.result("structured_output", [found])
    differences = _differences(pair.old["structured_output"], pair.new["structured_output"])
    return pair.result("structured_output", [_Found(place=path, old=old, new=new) for path, old, new in differences])


def _compare_final_answer(pair: _Pair) -> Status:
    old_answer, new_answer = pair.old.get("final_answer"), pair.new.get("final_answer")
    if old_answer is None and new_answer is None:
        return pair.status("final_answer", NOT_COMPARED, note="neither run has a final answer")
    if _canonical(old_answer) != _canonical(new_answer):
        return pair.result(
            "final_answer", [_Found(note=_text_note(old_answer, new_answer), old=old_answer, new=new_answer)]
        )
    return pair.status("final_answer", SAME)


_COMPARE = {
    "system_prompt": _compare_system_prompt,
    "tool_names": _compare_tool_names,
    "tool_descriptions": lambda pair: _compare_tool_field(pair, "tool_descriptions", "description"),
    "tool_parameters": lambda pair: _compare_tool_field(pair, "tool_parameters", "parameters"),
    "messages": _compare_messages,
    "model_calls": _compare_model_calls,
    "tool_calls": _compare_tool_calls,
    "exit": _compare_exit,
    "structured_output": _compare_structured_output,
    "final_answer": _compare_final_answer,
}


def _summary(behavior: str, statuses: list[Status]) -> Status:
    """Give the status of one behavior over all scenarios."""
    different = [item.scenario for item in statuses if item.status == DIFFERENT]
    same = [item.scenario for item in statuses if item.status == SAME]
    skipped = [item for item in statuses if item.status == NOT_COMPARED]
    if different:
        every = len(different) == len(statuses) > 1
        note = f"in {len(different)} of {len(statuses)} scenarios: {', '.join(different)}"
        note = f"in all {len(statuses)} scenarios" if every else note
        return Status(scenario="", behavior=behavior, status=DIFFERENT, note=note)
    if same:
        note = "not compared in " + ", ".join(item.scenario for item in skipped) if skipped else ""
        return Status(scenario="", behavior=behavior, status=SAME, note=note)
    reasons = sorted({item.note for item in skipped})
    note = reasons[0] if len(reasons) == 1 else "no scenario is in both records" if not skipped else "see the scenarios"
    return Status(scenario="", behavior=behavior, status=NOT_COMPARED, note=note)


def _signature(status: Status) -> str:
    """Write what a status says, without the model calls, so that the same finding in two scenarios is equal."""
    if status.status != DIFFERENT:
        return status.note
    first = {"where": status.where, "note": status.note, "old": status.old, "new": status.new}
    return _canonical(
        [
            [_CALLS_AT_THE_START.sub("", item["where"]), item["note"], item["old"], item["new"]]
            for item in (first, *status.more)
        ]
    )


def compare_records(old: dict[str, Any], new: dict[str, Any]) -> Comparison:
    """
    Compare the record of the old side with the record of the new side.

    :param old: The parsed JSON of the record of the old side.
    :param new: The parsed JSON of the record of the new side.
    :returns: One status per behavior and scenario, a summary per behavior, the scenarios that only one of the
        records has, and the scenarios that ran out of replies or tool results.
    :raises RecordError: If a record doesn't fit the format, or the two records don't belong together.
    """
    for name, record, side in (("first", old, "old"), ("second", new, "new")):
        problems = check_record(record)
        if problems:
            raise RecordError(f"The {name} record can't be used: " + "; ".join(problems))
        if record["side"] != side:
            raise RecordError(f"The {name} record is the record of the {record['side']} side. Give the old one first.")
    if _KINDS[old["kind"]] != new["kind"]:
        raise RecordError(
            f"The records don't belong together: the old one is '{old['kind']}' and the new one is '{new['kind']}'. "
            "Compare 'scripted' with 'scripted', and 'model' with 'replay'."
        )

    reasons = {
        behavior: f"the {side} record doesn't have it: {reason}"
        for side, record in (("new", new), ("old", old))
        for behavior, reason in (record.get("not_recorded") or {}).items()
    }
    left_out = {
        side: list(record["structured_output_tools"])
        for side, record in (("old", old), ("new", new))
        if record.get("structured_output_tools")
    }
    old_runs = {run["scenario"]: run for run in old["runs"]}
    new_runs = {run["scenario"]: run for run in new["runs"]}

    comparison = Comparison(
        only_in_old=[name for name in old_runs if name not in new_runs],
        only_in_new=[name for name in new_runs if name not in old_runs],
        used_up=[
            f"{run['scenario']}: on the {side} side, {problem}"
            for side, record in (("old", old), ("new", new))
            for run in record["runs"]
            for problem in run.get("used_up") or []
        ],
        stand_ins={side: sorted(record.get("stand_ins") or []) for side, record in (("old", old), ("new", new))},
    )
    for name, old_run in old_runs.items():
        if name not in new_runs:
            continue
        pair = _Pair(scenario=name, old=old_run, new=new_runs[name], reasons=reasons, left_out=left_out)
        ran_out = [side for side, run in (("old", old_run), ("new", new_runs[name])) if run.get("used_up")]
        for behavior, compare in _COMPARE.items():
            if behavior in reasons:
                comparison.scenarios.append(pair.status(behavior, NOT_COMPARED, note=reasons[behavior]))
            elif ran_out and behavior in _AFTER_THE_LAST_REPLY:
                note = f"the scenario ran out on the {' and the '.join(ran_out)} side"
                comparison.scenarios.append(pair.status(behavior, NOT_COMPARED, note=note))
            else:
                comparison.scenarios.append(compare(pair))
    first_with: dict[tuple[str, str], str] = {}
    for item in comparison.scenarios:
        if item.status != SAME:
            item.as_in = first_with.setdefault((item.behavior, _signature(item)), item.scenario)
            item.as_in = "" if item.as_in == item.scenario else item.as_in
    for behavior in BEHAVIORS:
        comparison.summary.append(
            _summary(behavior, [item for item in comparison.scenarios if item.behavior == behavior])
        )
    return comparison


def _message_problems(message: Any, where: str) -> list[str]:
    if not isinstance(message, dict) or message.get("role") not in _ROLES or not isinstance(message.get("text"), str):
        return [f"{where}: a message has a 'role' ({', '.join(_ROLES)}) and a 'text'"]
    return _call_problems(message.get("tool_calls") or [], where)


def _call_problems(calls: Any, where: str) -> list[str]:
    ok = isinstance(calls, list) and all(
        isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)
        for call in calls
    )
    return [] if ok else [f"{where}: a tool call has a 'name' and an 'arguments' object"]


def _run_problems(run: Any, where: str) -> list[str]:
    if not isinstance(run, dict) or not isinstance(run.get("scenario"), str) or not run.get("scenario"):
        return [f"{where}: a run is an object with the name of its 'scenario'"]
    where = f"run '{run['scenario']}'"
    problems = []
    if run.get("exit") not in _EXITS:
        problems.append(f"{where}: 'exit' is one of {', '.join(_EXITS)}")
    problems.extend(_call_problems(run.get("tool_calls"), f"{where}, 'tool_calls'"))
    model_calls = run.get("model_calls")
    if not isinstance(model_calls, list):
        return [*problems, f"{where}: 'model_calls' is a list"]
    for number, call in enumerate(model_calls, 1):
        here = f"{where}, model call {number}"
        if not isinstance(call, dict) or not isinstance(call.get("messages"), list):
            problems.append(f"{here}: a model call has a list of 'messages'")
            continue
        for index, message in enumerate(call["messages"], 1):
            problems.extend(_message_problems(message, f"{here}, message {index}"))
        tools = call.get("tools")
        if tools is not None and not (
            isinstance(tools, list)
            and all(isinstance(tool, dict) and isinstance(tool.get("name"), str) for tool in tools)
        ):
            problems.append(f"{here}: 'tools' is null or a list of tools with a 'name'")
        problems.extend(_call_problems((call.get("reply") or {}).get("tool_calls") or [], f"{here}, reply"))
    return problems


def check_record(data: Any) -> list[str]:
    """
    Check the content of a record.

    :param data: The parsed JSON of the record.
    :returns: One sentence per problem. The list is empty if the record can be used.
    """
    if not isinstance(data, dict):
        return ["a record is an object"]
    if data.get("format") != _FORMAT:
        return [f"'format' is {_FORMAT}"]
    problems = []
    if data.get("side") not in _SIDES:
        problems.append(f"'side' is one of {', '.join(_SIDES)}")
    if data.get("kind") not in (*_KINDS, *_KINDS.values()):
        problems.append("'kind' is one of scripted, model, replay")
    unknown = sorted(set(data.get("not_recorded") or {}) - set(BEHAVIORS))
    if unknown:
        problems.append(f"'not_recorded' names no behavior: {', '.join(unknown)}")
    for key in ("structured_output_tools", "stand_ins", "watched"):
        names_of_tools = data.get(key) or []
        if not isinstance(names_of_tools, list) or not all(isinstance(name, str) for name in names_of_tools):
            problems.append(f"'{key}' is a list of tool names")
    runs = data.get("runs")
    if not isinstance(runs, list):
        return [*problems, "'runs' is a list"]
    names: set[str] = set()
    for number, run in enumerate(runs, 1):
        problems.extend(_run_problems(run, f"run {number}"))
        name = run.get("scenario") if isinstance(run, dict) else None
        if isinstance(name, str) and name in names:
            problems.append(f"run '{name}': the scenario has two runs")
        if isinstance(name, str):
            names.add(name)
    return problems


def load_record(path: Path) -> dict[str, Any]:
    """
    Read a record.

    :param path: The record file.
    :returns: The parsed JSON of the record.
    :raises RecordError: If the file can't be read or is not JSON.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RecordError(f"{path}: can't read the record: {error}") from error
    if not isinstance(data, dict):
        raise RecordError(f"{path}: a record is an object")
    return data


def _print_scenario(name: str, statuses: list[Status]) -> None:
    """Print the statuses of one scenario: every new finding in full, and one line for the rest."""
    gathered: dict[tuple[str, str], list[str]] = {}
    for item in statuses:
        if item.status == SAME or item.as_in:
            gathered.setdefault((item.status, item.as_in), []).append(BEHAVIORS[item.behavior])
        else:
            print(item)
    for status in (DIFFERENT, NOT_COMPARED, SAME):
        for (found, as_in), labels in gathered.items():
            if found == status:
                print(f"{name}: {status}{f' as in {as_in}' if as_in else ''}: {', '.join(labels)}")


def _print_text(comparison: Comparison, old: dict[str, Any], new: dict[str, Any], paths: tuple[Path, Path]) -> None:
    for side, record, path in (("old", old, paths[0]), ("new", new, paths[1])):
        made_with = f"{record['made_with']}, " if record.get("made_with") else ""
        print(f"{side}: {path} ({made_with}{record['kind']})")
    if any(comparison.stand_ins.values()):
        sides = "; ".join(f"{side}: {', '.join(names) or 'none'}" for side, names in comparison.stand_ins.items())
        same = comparison.stand_ins["old"] == comparison.stand_ins["new"]
        print(f"stand-ins: {sides}{'' if same else ' (not the same tools on both sides)'}")
    names: list[str] = []
    for item in comparison.scenarios:
        if item.scenario not in names:
            names.append(item.scenario)
    for name in names:
        print()
        _print_scenario(name, [item for item in comparison.scenarios if item.scenario == name])
    for side, missing in (("old", comparison.only_in_old), ("new", comparison.only_in_new)):
        for name in missing:
            print(f"\n{name}: not compared (only the {side} record has this scenario)")
    if comparison.used_up:
        print("\nA scenario ran out. Give it more replies or results, or find out why this side asks for more:")
        for problem in comparison.used_up:
            print(problem)
    print("\nSummary")
    for item in comparison.summary:
        print(item)
    counts = {
        status: sum(item.status == status for item in comparison.summary) for status in (SAME, DIFFERENT, NOT_COMPARED)
    }
    compared = len(names)
    print(
        f"{compared} scenario(s) compared: {counts[SAME]} behavior(s) the same, {counts[DIFFERENT]} different, "
        f"{counts[NOT_COMPARED]} not compared"
    )


def main(argv: list[str] | None = None) -> int:
    """
    Run the comparison from the command line.

    :param argv: The arguments. Defaults to the arguments of the process.
    :returns: 1 if a behavior differs, a scenario is in only one of the records or a scenario ran out, 2 if a
        record can't be used, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Compare the records of the old and the new code.")
    parser.add_argument("old", type=Path, metavar="OLD.json", help="the record of the old code")
    parser.add_argument("new", type=Path, metavar="NEW.json", help="the record of the new code")
    parser.add_argument("--json", action="store_true", help="print the result as JSON, with every value in full")
    arguments = parser.parse_args(argv)
    try:
        old, new = load_record(arguments.old), load_record(arguments.new)
        comparison = compare_records(old, new)
    except RecordError as error:
        print(error, file=sys.stderr)
        return 2

    if arguments.json:
        print(json.dumps(asdict(comparison), indent=2, ensure_ascii=False))
    else:
        _print_text(comparison, old, new, (arguments.old, arguments.new))
    return 1 if comparison.differs else 0


if __name__ == "__main__":
    sys.exit(main())
