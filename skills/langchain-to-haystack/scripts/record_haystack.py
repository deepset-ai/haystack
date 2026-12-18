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
  ``tool_results`` of the scenario. ``recorder.watch(tool)`` runs the real tool. Both write the call down.
- To run on the replies that the old code got from a real model, use ``HaystackRecorder("replay")`` with the
  scenarios that ``behavior_record.replay_scenarios`` makes from the record of the old code.

The module needs ``haystack-ai`` 3.4.1 or later and ``behavior_record.py`` next to it.
"""

import copy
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
    :raises ValueError: If ``kind`` is not one of the two values.
    """

    def __init__(
        self,
        kind: str = "scripted",
        *,
        not_recorded: dict[str, str] | None = None,
        limit_errors: tuple[type[BaseException], ...] = (),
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
                raise_scripted(reply)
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

    def stand_in(self, new_tool: Tool) -> Tool:
        """
        Give a stand-in for a tool: the model reads the same about it, and it answers from the scenario.

        The stand-in doesn't run the code of the tool. Every call takes the next entry that ``tool_results`` of the
        active scenario has under the name of the tool, and goes into the record.

        :param new_tool: The tool.
        :returns: The stand-in, to pass to the new code in the place of the tool.
        """
        return self._wrapped(new_tool, real=False)

    def watch(self, new_tool: Tool) -> Tool:
        """
        Give a tool that runs as it is and writes every call down.

        In a scenario that has ``tool_results`` for the tool, it answers from them like a stand-in. So one scenario
        can make a tool fail that runs as it is in the others.

        :param new_tool: The tool.
        :returns: The watched tool, to pass to the new code in the place of the tool.
        """
        return self._wrapped(new_tool, real=True)

    def _wrapped(self, new_tool: Tool, *, real: bool) -> Tool:
        name, function, async_function = new_tool.name, new_tool.function, new_tool.async_function
        self.wrapped(name, real=real)
        shape = inspect.signature(function or async_function)

        def refuse(arguments: dict[str, Any]) -> None:
            """
            Let Python refuse arguments that the function of the tool doesn't take, before anything is written down.

            Haystack doesn't check the arguments of the model, so a missing or an extra one only fails when the
            function is called. No code of the tool runs then, and the record should not show a call.
            """
            try:
                shape.bind(**arguments)
            except TypeError:
                if function is not None:
                    function(**arguments)
                raise

        def call(**arguments: Any) -> Any:
            refuse(arguments)
            if function is None or self.answers_from_scenario(name, real=real):
                return self.stand_in_result(name, arguments)
            return self.call_tool(name, arguments, lambda: function(**arguments))

        async def call_async(**arguments: Any) -> Any:
            refuse(arguments)
            if async_function is None or self.answers_from_scenario(name, real=real):
                return self.stand_in_result(name, arguments)
            return await self.call_tool_async(name, arguments, lambda: async_function(**arguments))

        # A copy and not `dataclasses.replace`: a subclass such as `ComponentTool` has another `__init__`.
        wrapped = copy.copy(new_tool)
        wrapped.function = call if function is not None or not real else None
        wrapped.async_function = call_async if real and async_function is not None else None
        return wrapped
