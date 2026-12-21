# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Record what Haystack code does in the runs of the behavior check.

Use it in a small script that builds the new agent or pipeline and runs the scenarios::

    import sys

    sys.path.insert(0, "<skill directory>/scripts")
    from behavior_record import load_scenarios
    from haystack.dataclasses import ChatMessage
    from record_haystack import HaystackRecorder

    recorder = HaystackRecorder("scripted")
    agent = build_agent(recorder.generator(), tools=[recorder.stand_in(get_weather)])
    for scenario in load_scenarios("scenarios.json"):
        with recorder.run(scenario):
            result = agent.run(messages=[ChatMessage.from_user(scenario["input"])])
            recorder.finish_agent(result)
    recorder.write("new-scripted.json")

- ``recorder.generator()`` is a ``MockChatGenerator`` that answers with the replies of the scenario and writes down
  the messages and the tools of every call. It calls no real model.
- ``recorder.stand_in(tool)`` gives a tool that the model reads the same about and that answers from the
  ``tool_results`` of the scenario. It runs no code of the tool. ``recorder.watch(tool)`` runs the real tool. Both
  write the call down, with the arguments that the model can send.
- To run on the replies that the old code got from a real model, use ``HaystackRecorder("replay")`` with the
  scenarios that ``behavior_record.replay_scenarios`` makes from the record of the old code. A stand-in then hands
  the model the text that the model of the old code read as the result of the tool.

The module needs ``haystack-ai`` 3.4.1 or later and ``behavior_record.py`` next to it.
"""

import copy
import functools
import inspect
import json
from typing import Any

from behavior_record import NOT_GIVEN, Recorder, describe, is_scripted_failure, message, raise_scripted, tool, tool_call

import haystack
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.tools import Tool, flatten_tools_or_toolsets

# What `Agent.run` gives as `exit_reason`, in the words of the record. Any other reason counts as `finished`.
_EXITS = {"text": "finished", "max_agent_steps": "limit"}


def _result_text(result: Any) -> str:
    """Give the result of a tool as the model reads it. A part that is not text becomes a placeholder."""
    if isinstance(result, str):
        return result
    parts = []
    for part in result if isinstance(result, list) else [result]:
        text = getattr(part, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            kind = type(part).__name__.lower()
            parts.append("[image]" if "image" in kind else "[file]" if "file" in kind else f"[{kind}]")
    return "".join(parts)


def _messages(items: list[ChatMessage]) -> list[dict[str, Any]]:
    """Give the messages of a model call in the form of the record."""
    heard = []
    for item in items:
        if item.tool_call_results:
            for result in item.tool_call_results:
                heard.append(
                    message("tool", _result_text(result.result), tool_call_id=result.origin.id, error=result.error)
                )
            continue
        text = "".join(item.texts) + "[image]" * len(item.images) + "[file]" * len(item.files)
        asked = [tool_call(call.tool_name, call.arguments, call.id) for call in item.tool_calls]
        heard.append(message(item.role.value, text, tool_calls=asked))
    return heard


class HaystackRecorder(Recorder):
    """
    Collects the record of the new code.

    :param kind: ``scripted`` for runs on the replies of a scenario file, ``replay`` for runs on the replies that
        the old code got from a real model.
    :param not_recorded: What this record can't say, as a reason per behavior.
    :param limit_errors: The exception classes that the new code raises when it stops at its limit of steps, for
        example the error that its entry point raises for the exit reason ``max_agent_steps``. A run that ends with
        one of them counts as ``limit``, as a run of the old code does that ends with its limit error.
    :param error_classes: Exception classes that are not built in, by the name that a ``{"raises": ...}`` entry of
        a scenario uses for them under ``type``. Without it, such an entry raises a ``RuntimeError``.
    :raises ValueError: If ``kind`` is not one of the two values.
    """

    def __init__(
        self,
        kind: str = "scripted",
        *,
        not_recorded: dict[str, str] | None = None,
        limit_errors: tuple[type[BaseException], ...] = (),
        error_classes: dict[str, type[Exception]] | None = None,
    ) -> None:
        if kind not in ("scripted", "replay"):
            raise ValueError(
                f"The new code runs on a scenario file ('scripted') or on the replies of a record ('replay'), "
                f"not '{kind}'."
            )
        super().__init__(
            "new",
            kind,
            made_with=f"haystack-ai {haystack.__version__}",
            not_recorded=not_recorded,
            limit_errors=limit_errors,
            error_classes=error_classes,
        )

    def generator(self) -> MockChatGenerator:
        """
        Give the ChatGenerator that stands in for the real one.

        :returns: A ``MockChatGenerator`` that answers with the replies of the active scenario. One recorder can
            give several: they share the replies, in the order in which the code calls them.
        """
        return MockChatGenerator(response_fn=self._reply)

    def _reply(self, messages: list[ChatMessage], tools: Any) -> ChatMessage:
        """Answer one call of the scripted generator and write the call down."""
        run = self.active_run()
        heard = _messages(messages)
        given = [tool(**item.tool_spec) for item in flatten_tools_or_toolsets(tools)]
        try:
            reply = run.next_reply()
            if is_scripted_failure(reply):
                raise_scripted(reply, self.error_classes)
        except Exception as error:
            # The scenario ran out, or it says that this model call fails.
            run.model_call(heard, given, error=describe(error))
            raise
        if "structured" in reply:
            text, calls = json.dumps(reply["structured"]), []
        else:
            number = len(run.model_calls) + 1
            text = reply.get("text") or ""
            calls = [
                ToolCall(
                    tool_name=call["name"], arguments=call["arguments"], id=call.get("id") or f"call_{number}_{index}"
                )
                for index, call in enumerate(reply.get("tool_calls") or [])
            ]
        said = [tool_call(call.tool_name, call.arguments, call.id) for call in calls]
        run.model_call(heard, given, reply={"text": text, "tool_calls": said})
        return ChatMessage.from_assistant(text=text if text or not calls else None, tool_calls=calls)

    def finish_agent(self, result: dict[str, Any], *, structured_output_key: str | None = None) -> None:
        """
        Write down how a run of an ``Agent`` ended. Call it as the last line of the ``with`` block.

        :param result: What ``Agent.run`` gave back.
        :param structured_output_key: The key of the structured output in the result, usually
            ``"structured_output"``. Pass it for an agent that has one. A run that has no such key in its result,
            as at the limit of steps, then counts as a run with the structured output ``None``.
        """
        reason = result.get("exit_reason")
        last = result.get("last_message")
        self.finish(
            last.text if last is not None else None,
            exit=_EXITS.get(reason, "finished"),
            detail=reason,
            structured_output=result.get(structured_output_key) if structured_output_key else NOT_GIVEN,
        )

    def stand_in(self, new_tool: Tool, *, as_text: bool | None = None) -> Tool:
        """
        Give a stand-in for a tool: the model reads the same about it, and it answers from the scenario.

        The stand-in runs no code of the tool: not its function, and not what a ``ComponentTool`` or another
        subclass does to warm up. Every call takes the next entry that ``tool_results`` of the active scenario has
        under the name of the tool, and goes into the record.

        :param new_tool: The tool.
        :param as_text: Whether an entry of the scenario is the text that the model reads. The stand-in then hands
            it to the model as it is, without the ``outputs_to_string`` of the tool, and writes nothing into the
            state for ``outputs_to_state``. If ``False``, an entry is what the function of the tool gives back, and
            the tool turns it into text and into state as it always does. Defaults to ``True`` in a replay, whose
            entries are what the model of the old code read, and to ``False`` in scripted runs.
        :returns: The stand-in, to pass to the new code in the place of the tool.
        """
        return self._wrapped(new_tool, real=False, as_text=self.record.kind == "replay" if as_text is None else as_text)

    def watch(self, new_tool: Tool) -> Tool:
        """
        Give a tool that runs as it is and writes every call down.

        In a scripted run, a scenario that has ``tool_results`` for the tool makes it answer from them like a
        stand-in. So one scenario can make a tool fail that runs as it is in the others. In a replay, a watched
        tool always runs.

        :param new_tool: The tool.
        :returns: The watched tool, to pass to the new code in the place of the tool.
        """
        return self._wrapped(new_tool, real=True)

    def _wrapped(self, new_tool: Tool, *, real: bool, as_text: bool = False) -> Tool:
        name, function, async_function = new_tool.name, new_tool.function, new_tool.async_function
        self.wrapped(name, real=real)
        target = function if function is not None else async_function
        # What the model can send. Haystack adds the state and the values of `inputs_from_state` to a call.
        sent = set(new_tool.parameters.get("properties") or {})
        try:
            # The signature of the function itself: a decorator can take arguments that the function below it
            # doesn't take.
            shape = inspect.signature(target, follow_wrapped=False)
        except (TypeError, ValueError):
            shape = None

        def refused(arguments: dict[str, Any]) -> TypeError | None:
            """
            Say whether Python refuses arguments that the function of the tool doesn't take.

            Haystack doesn't check the arguments of the model, so a missing or an extra one only fails when the
            function is called. No code of the tool runs then, and the record shows no call.
            """
            try:
                if shape is not None:
                    shape.bind(**arguments)
            except TypeError as error:
                return error
            return None

        def call(**arguments: Any) -> Any:
            from_scenario = function is None or self.answers_from_scenario(name, real=real)
            error = refused(arguments)
            if error is not None and from_scenario:
                # A stand-in doesn't call the function, not even to get the error of Python itself.
                raise error
            if error is not None:
                return function(**arguments)
            recorded = {key: value for key, value in arguments.items() if key in sent}
            if from_scenario:
                return self.stand_in_result(name, recorded)
            return self.call_tool(name, recorded, lambda: function(**arguments))

        async def call_async(**arguments: Any) -> Any:
            from_scenario = async_function is None or self.answers_from_scenario(name, real=real)
            error = refused(arguments)
            if error is not None and from_scenario:
                raise error
            if error is not None:
                return await async_function(**arguments)
            recorded = {key: value for key, value in arguments.items() if key in sent}
            if from_scenario:
                return self.stand_in_result(name, recorded)
            return await self.call_tool_async(name, recorded, lambda: async_function(**arguments))

        # `functools.wraps` gives a wrapper the parameters of the function: Haystack reads them to hand the `State`
        # to a parameter of that type.
        if not real:
            # A plain `Tool` and not a copy of the tool: a subclass such as `ComponentTool` warms up its component
            # before a call, which is code of the tool.
            stand_in = Tool(
                name=name,
                description=new_tool.description,
                parameters=new_tool.parameters,
                function=functools.wraps(target)(call),
            )
            # Set after the checks of `Tool`, which the tool itself has passed: they read the parameters of the
            # function, and the function of a `ComponentTool` has none of its own.
            stand_in.inputs_from_state = new_tool.inputs_from_state
            if not as_text:
                stand_in.outputs_to_string = new_tool.outputs_to_string
                stand_in.outputs_to_state = new_tool.outputs_to_state
            return stand_in
        # A copy and not `dataclasses.replace`: a subclass such as `ComponentTool` has another `__init__`.
        watched = copy.copy(new_tool)
        watched.function = functools.wraps(function)(call) if function is not None else None
        watched.async_function = functools.wraps(async_function)(call_async) if async_function is not None else None
        return watched
