# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Scenario files and records for the behavior check of the migration skill.

A scenario is one run to try: an input, the replies of the model in order, and the results that stand-in tools give
back. The old and the new code run the same scenarios, and each side writes down what it did as a record.
``compare_runs.py`` then compares the record of the old side with the record of the new side.

This module is imported by ``record_langchain.py`` and ``record_haystack.py``, which add the model and the tools of
their framework to the ``Recorder`` of this module. It needs only the standard library and runs on Python 3.9 and
later, so it can be used in the environment of the old code.

Run as a script, it prints a record in a few lines, one per run: ``python behavior_record.py RECORD.json``.

A scenario file is JSON::

    {
      "format": 1,
      "scenarios": [
        {
          "name": "E1",
          "input": "What is the weather in Berlin?",
          "replies": [
            {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}]},
            {"text": "It is cloudy in Berlin."}
          ],
          "tool_results": {"get_weather": ["Cloudy, 12 degrees"]}
        }
      ]
    }

- ``input`` is handed to the code as it is. It can be a text, a list of messages or an object.
- A reply has a ``text``, a list of ``tool_calls``, or both. A reply with ``structured`` is the final answer of an
  agent with a structured output: each side gets it in the form that its framework expects. A reply
  ``{"raises": "..."}`` makes the model call fail with that message.
- ``tool_results`` has the results of stand-in tools, by tool name and in the order of the calls. An entry
  ``{"raises": "..."}`` makes the stand-in fail with that message. ``"type"`` next to it names a built-in
  exception, such as ``"ValueError"``.
- ``extra`` is free data for the script that runs the scenario, for example the answers to an approval.
"""

from __future__ import annotations

import argparse
import builtins
import dataclasses
import json
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

FORMAT = 1
SIDES = ("old", "new")
KINDS = ("scripted", "model", "replay")
EXITS = ("finished", "limit", "error")

_SCENARIO_KEYS = {"name", "input", "replies", "tool_results", "extra"}
_REPLY_KEYS = {"text", "tool_calls", "structured", "raises", "type"}
_ERROR_LENGTH = 300
_DIGEST_LENGTH = 80
NOT_GIVEN: Any = object()


class ScenarioError(ValueError):
    """A scenario file or a record can't be used."""


class ScriptUsedUpError(RuntimeError):
    """The code asked for one more reply, or one more result of a tool, than the scenario has."""


def _reply_problems(reply: Any, where: str) -> list[str]:
    if not isinstance(reply, dict) or not reply:
        return [f"{where}: a reply is an object with 'text', 'tool_calls' or 'structured'"]
    problems = [f"{where}: unknown key '{key}'" for key in sorted(set(reply) - _REPLY_KEYS)]
    if "raises" in reply or "type" in reply:
        if not is_scripted_failure(reply) or not isinstance(reply.get("raises"), str):
            problems.append(f"{where}: a reply that fails has 'raises' with the message, and no key but 'type'")
        return problems
    if "structured" in reply:
        if len(reply) > 1:
            problems.append(f"{where}: a reply with 'structured' has no other key")
        if not isinstance(reply["structured"], dict):
            problems.append(f"{where}: 'structured' is an object")
    if "text" in reply and not isinstance(reply["text"], str):
        problems.append(f"{where}: 'text' is a string")
    if "tool_calls" in reply:
        calls = reply["tool_calls"]
        if not isinstance(calls, list) or not calls:
            problems.append(f"{where}: 'tool_calls' is a list with at least one call")
            return problems
        for number, call in enumerate(calls, 1):
            ok = (
                isinstance(call, dict)
                and set(call) == {"name", "arguments"}
                and isinstance(call["name"], str)
                and bool(call["name"])
                and isinstance(call["arguments"], dict)
            )
            if not ok:
                problems.append(f"{where}, tool call {number}: a tool call has a 'name' and an 'arguments' object")
    return problems


def _scenario_problems(scenario: Any, where: str) -> list[str]:
    if not isinstance(scenario, dict):
        return [f"{where}: a scenario is an object"]
    problems = [f"{where}: unknown key '{key}'" for key in sorted(set(scenario) - _SCENARIO_KEYS)]
    if not isinstance(scenario.get("name"), str) or not scenario.get("name"):
        problems.append(f"{where}: 'name' is missing")
    if "input" not in scenario:
        problems.append(f"{where}: 'input' is missing")
    replies = scenario.get("replies")
    if not isinstance(replies, list) or not replies:
        problems.append(f"{where}: 'replies' is a list with at least one reply")
    else:
        for number, reply in enumerate(replies, 1):
            problems.extend(_reply_problems(reply, f"{where}, reply {number}"))
    results = scenario.get("tool_results", {})
    if not isinstance(results, dict) or not all(isinstance(values, list) for values in results.values()):
        problems.append(f"{where}: 'tool_results' maps the name of a tool to the list of its results")
    if not isinstance(scenario.get("extra", {}), dict):
        problems.append(f"{where}: 'extra' is an object")
    return problems


def check_scenarios(data: Any) -> list[str]:
    """
    Check the content of a scenario file.

    :param data: The parsed JSON of the file.
    :returns: One sentence per problem. The list is empty if the file can be used.
    """
    if not isinstance(data, dict):
        return ["the file holds an object with 'format' and 'scenarios'"]
    problems = []
    if data.get("format") != FORMAT:
        problems.append(f"'format' is {FORMAT}")
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return [*problems, "'scenarios' is a list with at least one scenario"]
    names: set[str] = set()
    for number, scenario in enumerate(scenarios, 1):
        name = scenario.get("name") if isinstance(scenario, dict) else None
        where = f"scenario '{name}'" if isinstance(name, str) and name else f"scenario {number}"
        problems.extend(_scenario_problems(scenario, where))
        if isinstance(name, str) and name in names:
            problems.append(f"{where}: the name is used twice")
        if isinstance(name, str):
            names.add(name)
    return problems


def load_scenarios(path: str | Path) -> list[dict[str, Any]]:
    """
    Read a scenario file.

    :param path: The scenario file.
    :returns: The scenarios, in the order of the file.
    :raises ScenarioError: If the file is not JSON or doesn't fit the format. The message names every problem.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ScenarioError(f"{path}: can't read the scenario file: {error}") from error
    problems = check_scenarios(data)
    if problems:
        raise ScenarioError(f"{path}: " + "; ".join(problems))
    return list(data["scenarios"])


def describe(error: BaseException, *, cause: bool = False) -> str:
    """
    Give an exception as the text that a record holds for it.

    :param error: The exception.
    :param cause: Also name the exception that this one was raised from. A framework often wraps the error of the
        code in an error of its own.
    :returns: The name of its class and its message on one line, shortened if it is long.
    """
    message = " ".join(str(error).split())
    if len(message) > _ERROR_LENGTH:
        message = message[:_ERROR_LENGTH] + "..."
    text = f"{type(error).__name__}: {message}" if message else type(error).__name__
    if cause and error.__cause__ is not None:
        text += f" (from {describe(error.__cause__)})"
    return text


def raise_scripted(entry: dict[str, Any]) -> None:
    """
    Raise the exception that a ``{"raises": ...}`` entry of a scenario asks for.

    :param entry: The entry, with the message under ``raises`` and, if given, a built-in exception under ``type``.
    :raises Exception: The built-in exception that ``type`` names, or a ``RuntimeError``.
    """
    raised = getattr(builtins, str(entry.get("type", "RuntimeError")), None)
    if not (isinstance(raised, type) and issubclass(raised, Exception)):
        raised = RuntimeError
    raise raised(entry["raises"])


def is_scripted_failure(entry: Any) -> bool:
    """
    Say whether a reply or a tool result of a scenario asks for an exception.

    :param entry: The reply or the result.
    :returns: ``True`` for an object with ``raises`` and nothing else but ``type``.
    """
    return isinstance(entry, dict) and "raises" in entry and set(entry) <= {"raises", "type"}


def _dumped(value: Any) -> Any:
    """Give the fields of a Pydantic model or of a dataclass. Any other value is given back as it is."""
    for method in ("model_dump", "dict"):
        dump = getattr(value, method, None)
        if callable(dump) and not isinstance(value, (dict, type)):
            return dump()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


def plain(value: Any) -> Any:
    """
    Turn a value into something that JSON can hold.

    :param value: An argument or a result of a tool, or any other value of a run.
    :returns: The value itself if it is JSON already. A tuple or a set becomes a list, a Pydantic model or a
        dataclass becomes an object with its fields, and any other object becomes the text that ``repr`` gives
        for it.
    """
    value = _dumped(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(item) for item in value), key=repr)
    return repr(value)


def _is_data(value: Any) -> bool:
    value = _dumped(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, dict):
        return all(_is_data(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(_is_data(item) for item in value)
    return False


def data_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """
    Keep the arguments of a tool function that are data.

    A framework can hand a tool function more than the model sent: its state, a configuration, a manager for
    callbacks. Such an argument is an object of the framework and is left out, so that a record only holds what can
    be compared.

    :param arguments: The arguments as the function got them, by name.
    :returns: The arguments that are text, numbers, lists and objects of these, a Pydantic model or a dataclass.
    """
    return {name: plain(value) for name, value in arguments.items() if _is_data(value)}


def message(
    role: str,
    text: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
    error: bool | None = None,
) -> dict[str, Any]:
    """
    Build one message of a model call in the form of the record.

    :param role: ``system``, ``user``, ``assistant`` or ``tool``.
    :param text: The text of the message.
    :param tool_calls: The tool calls of an assistant message, each made with ``tool_call``.
    :param tool_call_id: For a tool message, the ID of the call that it answers.
    :param error: For a tool message, whether the framework marks it as an error. ``None`` if it doesn't say.
    :returns: The message.
    """
    built: dict[str, Any] = {"role": role, "text": text}
    if tool_calls:
        built["tool_calls"] = tool_calls
    if role == "tool":
        built["tool_call_id"] = tool_call_id
        built["error"] = error
    return built


def tool_call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict[str, Any]:
    """
    Build one tool call of an assistant message or of a reply in the form of the record.

    :param name: The name of the tool.
    :param arguments: The arguments as the model sent them.
    :param call_id: The ID of the call, if the framework has one.
    :returns: The tool call.
    """
    return {"id": call_id, "name": name, "arguments": plain(arguments)}


def tool(name: str, description: str | None, parameters: dict[str, Any] | None) -> dict[str, Any]:
    """
    Build one tool in the form of the record, as the model gets it.

    :param name: The name of the tool.
    :param description: Its description.
    :param parameters: The JSON schema of its arguments.
    :returns: The tool.
    """
    return {"name": name, "description": description or "", "parameters": plain(parameters or {})}


class Run:
    """
    One run of one scenario: hands out the scripted replies and results, and collects what the code did.

    :param scenario: The scenario of the run.
    """

    def __init__(self, scenario: dict[str, Any]) -> None:
        self.scenario = scenario
        self.name: str = scenario["name"]
        self.model_calls: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self._replies: list[dict[str, Any]] = list(scenario.get("replies") or [])
        self._results: dict[str, list[Any]] = {
            name: list(values) for name, values in (scenario.get("tool_results") or {}).items()
        }
        self._replies_taken = 0
        self._results_taken: dict[str, int] = {}
        self._ending: dict[str, Any] = {}
        self._used_up: list[str] = []

    @property
    def finished(self) -> bool:
        """Whether the end of the run is written down."""
        return bool(self._ending)

    def _run_out(self, problem: str) -> ScriptUsedUpError:
        self._used_up.append(problem)
        return ScriptUsedUpError(problem)

    def next_reply(self) -> dict[str, Any]:
        """
        Hand out the next reply of the scenario.

        :returns: The reply, as it stands in the scenario.
        :raises ScriptUsedUpError: If the code asks for one more reply than the scenario has.
        """
        if self._replies_taken >= len(self._replies):
            raise self._run_out(
                f"Scenario '{self.name}' has {len(self._replies)} replies, and the code asked for one more."
            )
        self._replies_taken += 1
        return self._replies[self._replies_taken - 1]

    def has_results(self, tool_name: str) -> bool:
        """
        Say whether the scenario has results for a tool.

        :param tool_name: The name of the tool.
        :returns: ``True`` if ``tool_results`` of the scenario names the tool.
        """
        return tool_name in self._results

    def next_result(self, tool_name: str) -> Any:
        """
        Hand out the next result of a stand-in tool.

        :param tool_name: The name of the tool.
        :returns: The result, as it stands in the scenario.
        :raises ScriptUsedUpError: If the code calls the tool more often than the scenario has results for it.
        :raises Exception: If the entry is ``{"raises": ...}``: the built-in exception that ``"type"`` names, or a
            ``RuntimeError``, with the message of the entry.
        """
        results = self._results.get(tool_name, [])
        taken = self._results_taken.get(tool_name, 0)
        if taken >= len(results):
            raise self._run_out(
                f"Scenario '{self.name}' has {len(results)} results for the tool '{tool_name}', "
                "and the code called it once more."
            )
        self._results_taken[tool_name] = taken + 1
        result = results[taken]
        if is_scripted_failure(result):
            raise_scripted(result)
        return result

    def model_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        reply: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """
        Write down one model call.

        :param messages: The messages that the model got, each made with ``message``.
        :param tools: The tools that the model got, each made with ``tool``. ``None`` if the run can't tell.
        :param reply: What the model answered: ``{"text": ..., "tool_calls": [...]}``.
        :param error: What went wrong if the call gave no reply, for example a scenario that is used up.
        """
        call: dict[str, Any] = {"messages": messages, "tools": tools}
        if reply is not None:
            call["reply"] = reply
        if error is not None:
            call["error"] = error
        self.model_calls.append(call)

    def tool_call(self, name: str, arguments: dict[str, Any], *, result: Any = None, error: str | None = None) -> None:
        """
        Write down one call of a tool function.

        :param name: The name of the tool.
        :param arguments: The arguments as the function got them.
        :param result: What the function gave back.
        :param error: The class and the message of the exception, if the function failed.

        The call also gets its ``turn``: the number of model calls before it. The tool calls of one reply can run
        side by side, so the comparison sorts the calls of one turn.
        """
        call: dict[str, Any] = {"turn": len(self.model_calls), "name": name, "arguments": plain(arguments)}
        if error is None:
            call["result"] = plain(result)
        else:
            call["error"] = error
        self.tool_calls.append(call)

    def finish(
        self,
        exit: str,  # noqa: A002 - the key of the record has this name
        *,
        detail: str | None = None,
        final_answer: Any = None,
        structured_output: Any = NOT_GIVEN,
    ) -> None:
        """
        Write down how the run ended.

        :param exit: ``finished`` for a normal end, ``limit`` if the run stopped at its limit of steps, ``error`` if
            it raised.
        :param detail: What the framework itself says about the end, such as ``max_agent_steps`` or the class and
            the message of the exception.
        :param final_answer: What the caller gets: usually a text. It can be a list or an object, for example the
            answers of a conversation with several questions.
        :param structured_output: The structured output of the run. Pass it for every run of an agent that has one,
            also when it is ``None``. Leave it out for an agent that has none.
        :raises ValueError: If ``exit`` is not one of the three values.
        """
        if exit not in EXITS:
            raise ValueError(f"'exit' is one of {', '.join(EXITS)}, not '{exit}'.")
        self._ending = {"exit": exit, "exit_detail": detail, "final_answer": plain(final_answer)}
        if structured_output is not NOT_GIVEN:
            self._ending["structured_output"] = plain(structured_output)

    def to_dict(self) -> dict[str, Any]:
        """
        Give the run in the form of the record.

        :returns: The run. A run that was never finished counts as ended with an error. ``used_up`` is there if the
            code asked for more replies or more results of a tool than the scenario has.
        """
        ending = self._ending or {"exit": "error", "exit_detail": "the run was not finished", "final_answer": None}
        run = {"scenario": self.name, "model_calls": self.model_calls, "tool_calls": self.tool_calls, **ending}
        if self._used_up:
            run["used_up"] = list(self._used_up)
        return run


class Record:
    """
    What one side did in its runs.

    :param side: ``old`` for the code before the migration, ``new`` for the Haystack code.
    :param kind: ``scripted`` for runs on the replies of a scenario file, ``model`` for runs on a real model,
        ``replay`` for runs on the replies that a ``model`` record holds.
    :param made_with: The framework and its version, for the reader.
    :param not_recorded: What this record can't say, as a reason per behavior. The keys are the names of the
        behaviors in ``compare_runs.py``, such as ``tool_names`` or ``tool_calls``.
    :param structured_output_tools: The names of the tools that the framework itself adds to get a structured
        output. The comparison leaves them out of the tools.
    :raises ValueError: If ``side`` or ``kind`` is not one of its values.
    """

    def __init__(
        self,
        side: str,
        kind: str,
        *,
        made_with: str = "",
        not_recorded: dict[str, str] | None = None,
        structured_output_tools: list[str] | None = None,
    ) -> None:
        if side not in SIDES:
            raise ValueError(f"'side' is one of {', '.join(SIDES)}, not '{side}'.")
        if kind not in KINDS:
            raise ValueError(f"'kind' is one of {', '.join(KINDS)}, not '{kind}'.")
        self.side = side
        self.kind = kind
        self.made_with = made_with
        self.not_recorded: dict[str, str] = dict(not_recorded or {})
        self.structured_output_tools: list[str] = list(structured_output_tools or [])
        self.stand_ins: list[str] = []
        self.watched: list[str] = []
        self.runs: list[Run] = []

    def start(self, scenario: dict[str, Any]) -> Run:
        """
        Start the run of one scenario.

        :param scenario: The scenario.
        :returns: The run, which hands out the replies and collects what the code does.
        """
        run = Run(scenario)
        self.runs.append(run)
        return run

    def to_dict(self) -> dict[str, Any]:
        """
        Give the record as it is written to a file.

        :returns: The record.
        """
        return {
            "format": FORMAT,
            "side": self.side,
            "kind": self.kind,
            "made_with": self.made_with,
            "not_recorded": self.not_recorded,
            "structured_output_tools": self.structured_output_tools,
            "stand_ins": self.stand_ins,
            "watched": self.watched,
            "runs": [run.to_dict() for run in self.runs],
        }

    def write(self, path: str | Path, *, add: bool = False) -> None:
        """
        Write the record to a JSON file.

        :param path: The file. An existing file is replaced.
        :param add: Keep the runs that an existing file has for other scenarios. Use it when every scenario runs in
            a process of its own, as the runs on a real model do.
        :raises ScenarioError: If ``add`` is set and the existing file is not a record of the same side and kind.
        """
        record = self.to_dict()
        if add and Path(path).exists():
            try:
                kept = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ScenarioError(f"{path}: can't read the record to add to: {error}") from error
            same = isinstance(kept, dict) and all(kept.get(key) == record[key] for key in ("format", "side", "kind"))
            if not same:
                raise ScenarioError(f"{path}: is not a record of the {self.side} side and of the kind '{self.kind}'.")
            names = {run["scenario"] for run in record["runs"]}
            record["runs"] = [run for run in kept["runs"] if run["scenario"] not in names] + record["runs"]
        Path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Recorder:
    """
    Collects the record of one side while its code runs.

    ``record_langchain.py`` and ``record_haystack.py`` build on this class and add the model and the tools of their
    framework.

    :param side: ``old`` or ``new``.
    :param kind: ``scripted``, ``model`` or ``replay``.
    :param made_with: The framework and its version, for the reader.
    :param not_recorded: What this record can't say, as a reason per behavior.
    :param structured_output_tools: The names of the tools that the framework itself adds to get a structured
        output.
    :param limit_errors: The exception classes that the code raises when it stops at its limit of steps. A run that
        ends with one of them counts as ``limit``, not as ``error``.
    """

    def __init__(
        self,
        side: str,
        kind: str,
        *,
        made_with: str = "",
        not_recorded: dict[str, str] | None = None,
        structured_output_tools: list[str] | None = None,
        limit_errors: tuple[type[BaseException], ...] = (),
    ) -> None:
        self.limit_errors = tuple(limit_errors)
        self.record = Record(
            side, kind, made_with=made_with, not_recorded=not_recorded, structured_output_tools=structured_output_tools
        )
        self.current: Run | None = None
        self._tools_wrapped = False

    def exit_of(self, error: BaseException) -> str:
        """
        Say how a run ended that raised an exception.

        :param error: The exception.
        :returns: ``limit`` if the exception is one of ``limit_errors``, otherwise ``error``.
        """
        return "limit" if isinstance(error, self.limit_errors) else "error"

    def wrapped(self, name: str, *, real: bool) -> None:
        """
        Note that a tool was wrapped, so that the record names its stand-ins and its watched tools.

        :param name: The name of the tool.
        :param real: ``True`` for a tool that runs as it is, ``False`` for a stand-in.
        """
        self._tools_wrapped = True
        names = self.record.watched if real else self.record.stand_ins
        if name not in names:
            names.append(name)

    def answers_from_scenario(self, name: str, *, real: bool) -> bool:
        """
        Say whether a call of a wrapped tool takes its result from the scenario.

        :param name: The name of the tool.
        :param real: ``True`` for a watched tool, ``False`` for a stand-in.
        :returns: ``True`` for a stand-in, and for a watched tool in a scenario that has ``tool_results`` for it.
            So one scenario can make a tool fail that runs as it is in the others.
        """
        return not real or (self.current is not None and self.current.has_results(name))

    @contextmanager
    def run(self, scenario: dict[str, Any]) -> Iterator[Run]:
        """
        Run one scenario: everything that the code does inside the ``with`` block goes into the record.

        An exception inside the block ends the run as ``error`` or ``limit`` and is not passed on, so that the next
        scenario can run.

        :param scenario: The scenario.
        :returns: The run.
        """
        current = self.record.start(scenario)
        self.current = current
        try:
            yield current
        except Exception as error:
            if not current.finished:
                current.finish(self.exit_of(error), detail=describe(error, cause=True))
        finally:
            self.current = None

    def active_run(self) -> Run:
        """
        Give the run of the ``with`` block that the code is in.

        :returns: The run.
        :raises RuntimeError: If no run is active.
        """
        if self.current is None:
            raise RuntimeError("No run is active. Call the code inside 'with recorder.run(scenario):'.")
        return self.current

    def finish(
        self,
        final_answer: Any = None,
        *,
        exit: str = "finished",  # noqa: A002 - the key of the record has this name
        detail: str | None = None,
        structured_output: Any = NOT_GIVEN,
    ) -> None:
        """
        Write down how the active run ended. Call it as the last line of the ``with`` block.

        :param final_answer: What the caller gets: usually a text, or a list or an object.
        :param exit: ``finished``, ``limit`` or ``error``.
        :param detail: What the framework itself says about the end.
        :param structured_output: The structured output of the run. Pass it for every run of an agent that has one,
            also when it is ``None``. Leave it out for an agent that has none.
        """
        self.active_run().finish(exit, detail=detail, final_answer=final_answer, structured_output=structured_output)

    def call_tool(self, name: str, arguments: dict[str, Any], function: Callable[[], Any]) -> Any:
        """
        Run a tool function and write the call down.

        :param name: The name of the tool.
        :param arguments: The arguments as the function got them.
        :param function: Runs the tool function with these arguments.
        :returns: What the function gave back. Its exception is passed on.
        """
        if self.current is None:
            return function()
        try:
            result = function()
        except Exception as error:
            self.current.tool_call(name, data_arguments(arguments), error=describe(error))
            raise
        self.current.tool_call(name, data_arguments(arguments), result=result)
        return result

    async def call_tool_async(
        self, name: str, arguments: dict[str, Any], function: Callable[[], Awaitable[Any]]
    ) -> Any:
        """
        Run an async tool function and write the call down.

        :param name: The name of the tool.
        :param arguments: The arguments as the function got them.
        :param function: Runs the tool function with these arguments.
        :returns: What the function gave back. Its exception is passed on.
        """
        if self.current is None:
            return await function()
        try:
            result = await function()
        except Exception as error:
            self.current.tool_call(name, data_arguments(arguments), error=describe(error))
            raise
        self.current.tool_call(name, data_arguments(arguments), result=result)
        return result

    def stand_in_result(self, name: str, arguments: dict[str, Any]) -> Any:
        """
        Give the next result that the scenario has for a stand-in tool, and write the call down.

        :param name: The name of the tool.
        :param arguments: The arguments as the stand-in got them.
        :returns: The result of the scenario. A ``{"raises": ...}`` entry is raised as an exception.
        """
        run = self.active_run()
        return self.call_tool(name, arguments, lambda: run.next_result(name))

    def write(self, path: str | Path, *, add: bool = False) -> None:
        """
        Write the record to a JSON file.

        :param path: The file. An existing file is replaced.
        :param add: Keep the runs that an existing file has for other scenarios. Use it when every scenario runs in
            a process of its own, as the runs on a real model do.
        :raises ScenarioError: If ``add`` is set and the existing file is not a record of the same side and kind.
        """
        if not self._tools_wrapped:
            self.record.not_recorded.setdefault("tool_calls", "no tool was wrapped with 'stand_in' or 'watch'")
        self.record.write(path, add=add)


def _results_of_functions(run: dict[str, Any]) -> dict[str, list[Any]]:
    """Collect what each tool function gave back in a recorded run, by tool name and in the order of the calls."""
    results: dict[str, list[Any]] = {}
    for call in run["tool_calls"]:
        if "error" in call:
            kind, _, text = call["error"].partition(": ")
            entry: Any = {"raises": text, "type": kind}
        else:
            entry = call["result"]
        results.setdefault(call["name"], []).append(entry)
    return results


def _results_in_messages(run: dict[str, Any]) -> dict[str, list[Any]]:
    """Collect what the model read as the result of each tool call, by tool name and in the order of the calls."""
    answers: dict[str, dict[str, Any]] = {}
    for call in run["model_calls"]:
        for item in call["messages"]:
            if item["role"] == "tool" and item.get("tool_call_id") and item["tool_call_id"] not in answers:
                answers[item["tool_call_id"]] = item
    results: dict[str, list[Any]] = {}
    for call in run["model_calls"]:
        for asked in (call.get("reply") or {}).get("tool_calls") or []:
            answer = answers.get(asked.get("id"))
            if answer is None:
                continue
            entry: Any = {"raises": answer["text"]} if answer.get("error") else answer["text"]
            results.setdefault(asked["name"], []).append(entry)
    return results


def _replayed_reply(reply: dict[str, Any], structured_output_tools: list[str]) -> dict[str, Any]:
    """Give a recorded reply as a reply of a scenario."""
    calls = reply.get("tool_calls") or []
    if len(calls) == 1 and calls[0]["name"] in structured_output_tools:
        return {"structured": calls[0]["arguments"]}
    return reply


def replay_scenarios(scenarios: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Turn the runs of a record into scenarios, so that other code can run on the replies of that record.

    Use it for the record of the old code on a real model: the new code then runs on the replies that the model
    gave to the old code, and its stand-in tools give back what the tools of the old code gave back.

    If the tools of the old code were wrapped with ``watch``, the results are what the tool functions gave back,
    and a failed call becomes a ``{"raises": ...}`` entry with the class and the message of its exception. If they
    were not, the record only has what the model read as the result of a tool call. The stand-ins then give back
    that text, so the replay can't show whether the new code turns the result of a tool into the same text. A run
    that a failing tool stopped has no result for that call at all.

    :param scenarios: The scenarios that the record was made with. The inputs are taken from them.
    :param record: The parsed JSON of the record.
    :returns: One scenario per run of the record, with the replies and the tool results of that run. A reply that
        calls a tool which the old framework adds for a structured output becomes a ``structured`` reply.
    :raises ScenarioError: If the record is not in the format of this module, or has a run for a scenario that
        ``scenarios`` doesn't have.
    """
    if not isinstance(record, dict) or record.get("format") != FORMAT or not isinstance(record.get("runs"), list):
        raise ScenarioError(f"The record is not in format {FORMAT}.")
    by_name = {scenario["name"]: scenario for scenario in scenarios}
    structured_output_tools = record.get("structured_output_tools") or []
    watched = "tool_calls" not in (record.get("not_recorded") or {})
    replayed = []
    for run in record["runs"]:
        source = by_name.get(run["scenario"])
        if source is None:
            raise ScenarioError(f"The record has a run for the scenario '{run['scenario']}', which is not given.")
        scenario = {
            "name": source["name"],
            "input": source["input"],
            "replies": [
                _replayed_reply(call["reply"], structured_output_tools)
                for call in run["model_calls"]
                if call.get("reply")
            ],
            "tool_results": _results_of_functions(run) if watched else _results_in_messages(run),
        }
        if "extra" in source:
            scenario["extra"] = source["extra"]
        replayed.append(scenario)
    return replayed


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= _DIGEST_LENGTH else text[:_DIGEST_LENGTH] + "..."


def digest(record: dict[str, Any]) -> list[str]:
    """
    Give a record in a few lines: one per run, with how it ended.

    Read it after every run of a side, before you compare: a run that ended as ``error`` because of a mistake in a
    script, or a scenario that ran out, shows here.

    :param record: The parsed JSON of the record.
    :returns: The lines.
    """
    lines = [f"{record.get('side')} side, {record.get('kind')} runs, {record.get('made_with') or 'unknown framework'}"]
    for key, label in (("stand_ins", "stand-ins"), ("watched", "watched tools")):
        if record.get(key):
            lines.append(f"{label}: {', '.join(record[key])}")
    for behavior, reason in (record.get("not_recorded") or {}).items():
        lines.append(f"not recorded: {behavior} ({reason})")
    for run in record.get("runs") or []:
        line = f"{run['scenario']}: {len(run['model_calls'])} model call(s), {len(run['tool_calls'])} tool call(s)"
        line += f", {run['exit']}"
        if run.get("exit_detail"):
            line += f" ({run['exit_detail']})"
        if run.get("final_answer") is not None:
            line += f", answer {_short(run['final_answer'])}"
        if "structured_output" in run:
            line += f", structured output {_short(run['structured_output'])}"
        lines.append(line)
        lines.extend(f"  ran out: {problem}" for problem in run.get("used_up") or [])
    return lines


def main(argv: list[str] | None = None) -> int:
    """
    Print the digest of one or more records.

    :param argv: The arguments. Defaults to the arguments of the process.
    :returns: 2 if a record can't be read, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Print a record of the behavior check in a few lines.")
    parser.add_argument("records", nargs="+", type=Path, metavar="RECORD.json", help="a record")
    arguments = parser.parse_args(argv)
    for number, path in enumerate(arguments.records):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            lines = digest(record)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"{path}: can't read the record: {describe(error)}", file=sys.stderr)
            return 2
        print("\n".join([*([""] if number else []), str(path), *lines]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
