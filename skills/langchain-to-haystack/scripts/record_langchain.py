# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Record what LangChain or LangGraph code does in the runs of the behavior check.

Use it in a small script that builds the old agent, workflow or chain and runs the scenarios::

    import sys

    sys.path.insert(0, "<skill directory>/scripts")
    from behavior_record import load_scenarios
    from record_langchain import LangChainRecorder

    recorder = LangChainRecorder("scripted")
    agent = create_agent(recorder.model(), tools=[recorder.stand_in(get_weather)], system_prompt=SYSTEM_PROMPT)
    for scenario in load_scenarios("scenarios.json"):
        with recorder.run(scenario):
            result = agent.invoke({"messages": [("user", scenario["input"])]})
            recorder.finish(result["messages"][-1])
    recorder.write("old-scripted.json")

- ``recorder.model()`` is a chat model that answers with the replies of the scenario and writes down the messages
  and the tools of every call. It calls no real model.
- ``recorder.stand_in(tool)`` gives a tool that the model reads the same about and that answers from the
  ``tool_results`` of the scenario. ``recorder.watch(tool)`` runs the real tool. Both write the call down, with the
  arguments that the model can send.
- For runs on a real model, use ``LangChainRecorder("model")``, leave the model of the code as it is and pass
  ``recorder.listener()`` as a callback: ``agent.invoke(..., config={"callbacks": [recorder.listener()]})``.

The module needs the LangChain of the project and ``behavior_record.py`` next to it. It runs on Python 3.9 and
later.
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
from collections.abc import Callable
from importlib import metadata
from typing import Any, NamedTuple

from behavior_record import (
    NOT_GIVEN,
    Recorder,
    data_arguments,
    describe,
    inner_error,
    is_scripted_failure,
    message,
    raise_scripted,
    tool,
    tool_call,
)

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import BaseTool
except ImportError:
    # LangChain 0.0.x from before langchain-core
    from langchain.callbacks.base import BaseCallbackHandler
    from langchain.chat_models.base import BaseChatModel
    from langchain.schema import AIMessage, ChatGeneration, ChatResult
    from langchain.tools.base import BaseTool

try:
    from langchain_core.tools import tool as as_langchain_tool
    from langchain_core.utils.function_calling import convert_to_openai_tool
except ImportError:
    as_langchain_tool = convert_to_openai_tool = None

# What LangChain and LangGraph give back as the answer when an agent stops at its limit of steps.
_LIMIT_TEXTS = (
    "Agent stopped due to max iterations.",
    "Agent stopped due to iteration limit or time limit.",
    "Sorry, need more steps to process this request.",
)
_ROLES = {
    "system": "system",
    "human": "user",
    "user": "user",
    "ai": "assistant",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}
# Parts of a message that are not text and have their own place in the record, or none.
_LEFT_OUT_BLOCKS = ("tool_use", "tool_call", "thinking", "redacted_thinking", "reasoning")
# Arguments that LangChain itself hands to a tool function under these names. They are only looked at when the
# installed LangChain can't say what the model can send to a tool.
_FRAMEWORK_ARGUMENTS = ("run_manager", "callbacks")
# The one argument that LangChain shows the model for a tool without a schema.
_ONE_TEXT = {"__arg1"}
_AI_HAS_TOOL_CALLS = "tool_calls" in (getattr(AIMessage, "model_fields", None) or getattr(AIMessage, "__fields__", {}))
_MODEL_TOOLS = "a real model class can send the tools in another form, so they are compared on scripted runs"


def made_with() -> str:
    """
    Name the installed LangChain packages.

    :returns: The names and versions of ``langchain``, ``langchain-core`` and ``langgraph``, as far as installed.
    """
    found = []
    for name in ("langchain", "langchain-core", "langgraph"):
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    return ", ".join(found)


class _Ids:
    """Gives an ID to every function call of an old agent, which has none, so that a result can name its call."""

    def __init__(self) -> None:
        self._count = 0
        self._open: list[str] = []

    def new(self) -> str:
        self._count += 1
        self._open.append(f"function_call_{self._count}")
        return self._open[-1]

    def answered(self) -> str | None:
        return self._open.pop(0) if self._open else None


def _text(content: Any) -> str:
    """Give the text of a message. A part that is not text becomes a placeholder such as ``[image]``."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
            continue
        kind = str(block.get("type", "")) if isinstance(block, dict) else type(block).__name__
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif "image" in kind:
            parts.append("[image]")
        elif "file" in kind or "document" in kind:
            parts.append("[file]")
        elif kind not in _LEFT_OUT_BLOCKS:
            parts.append(f"[{kind}]")
    return "".join(parts)


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = None
    return parsed if isinstance(parsed, dict) else {"(not JSON)": raw}


def _asked(item: Any, ids: _Ids) -> list[dict[str, Any]]:
    """Give the tool calls of a message of the model, in each of the three forms that LangChain has had."""
    calls = getattr(item, "tool_calls", None) or []
    if calls:
        return [tool_call(call["name"], call.get("args") or {}, call.get("id")) for call in calls]
    extra = getattr(item, "additional_kwargs", None) or {}
    if extra.get("tool_calls"):
        return [
            tool_call(call["function"]["name"], _arguments(call["function"].get("arguments")), call.get("id"))
            for call in extra["tool_calls"]
        ]
    if extra.get("function_call"):
        call = extra["function_call"]
        return [tool_call(call["name"], _arguments(call.get("arguments")), ids.new())]
    return []


def _role(item: Any) -> str:
    kind = str(getattr(item, "type", "")).lower().replace("messagechunk", "")
    if kind == "chat":
        kind = str(getattr(item, "role", "")).lower()
    return _ROLES.get(kind, "user")


def _messages(items: Any, ids: _Ids) -> list[dict[str, Any]]:
    """Give the messages of a model call in the form of the record."""
    heard = []
    for item in items:
        role = _role(item)
        if role == "tool":
            status = getattr(item, "status", None)
            heard.append(
                message(
                    "tool",
                    _text(item.content),
                    tool_call_id=getattr(item, "tool_call_id", None) or ids.answered(),
                    error=None if status is None else status == "error",
                )
            )
        elif role == "assistant":
            heard.append(message("assistant", _text(item.content), tool_calls=_asked(item, ids)))
        else:
            heard.append(message(role, _text(item.content)))
    return heard


def _tools(bound: Any) -> list[dict[str, Any]]:
    """Give the tools that a model call got, from the ``tools`` or the ``functions`` that were bound to the model."""
    given = []
    for item in bound or []:
        if not isinstance(item, dict):
            if convert_to_openai_tool is None:
                continue
            item = convert_to_openai_tool(item)
        spec = item.get("function", item)
        given.append(tool(spec.get("name", ""), spec.get("description"), spec.get("parameters")))
    return given


class _Wrapping(NamedTuple):
    """What the wrapper of a tool function knows about its tool."""

    name: str
    # `True` for a tool that runs as it is, `False` for a stand-in.
    real: bool
    # The arguments that the model can send. `None` if the installed LangChain can't say.
    sent: set[str] | None
    # Whether the function gives back a pair of content and artifact.
    pair: bool


def _sent_names(old_tool: Any, function: Any) -> set[str] | None:
    """
    Name the arguments that the model can send to a tool: the ones that LangChain shows the model.

    LangChain can hand a tool function more: the ID of the tool call, the state of the graph, a ``ToolRuntime``, a
    configuration. It leaves these out of what the model reads, so they are left out of the record too.
    """
    if convert_to_openai_tool is None:
        return None
    try:
        # An agent makes a tool of a function before it shows it to the model.
        shown = convert_to_openai_tool(as_langchain_tool(old_tool) if inspect.isroutine(old_tool) else old_tool)
        names = set((shown.get("function", shown).get("parameters") or {}).get("properties") or {})
        if names == _ONE_TEXT:
            # LangChain hands that one text to the function as its first argument.
            names = set(list(inspect.signature(function).parameters)[:1])
    except Exception:
        return None
    return names


def _bound(function: Any, args: tuple[Any, ...], kwargs: dict[str, Any], sent: set[str] | None) -> dict[str, Any]:
    """
    Give the arguments of a call by name, and of them the ones that the model can send.

    Where the names of these are known, an argument is kept whatever its type is: LangChain turns the text of the
    model into the type that the tool names, such as a ``date``. Where they are not known, an argument that is no
    data is taken for an object of LangChain and left out.
    """
    try:
        signature = inspect.signature(function)
        arguments = dict(signature.bind(*args, **kwargs).arguments)
    except (TypeError, ValueError):
        return data_arguments({**{f"argument_{index}": value for index, value in enumerate(args, 1)}, **kwargs})
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD and isinstance(arguments.get(parameter.name), dict):
            arguments.update(arguments.pop(parameter.name))
    if sent is None:
        return data_arguments({name: value for name, value in arguments.items() if name not in _FRAMEWORK_ARGUMENTS})
    return {name: value for name, value in arguments.items() if name in sent}


def _as_pair(result: Any) -> tuple[Any, Any]:
    """
    Give an entry of a scenario as the pair that a tool with ``response_format="content_and_artifact"`` gives back.

    The model reads the content only. So an entry is the content, and the artifact is ``None``, unless the entry
    names both as ``{"content": ..., "artifact": ...}``.
    """
    if isinstance(result, dict) and set(result) == {"content", "artifact"}:
        return result["content"], result["artifact"]
    return result, None


def _copied(old_tool: Any, update: dict[str, Any]) -> Any:
    """
    Give a copy of a LangChain tool with some of its attributes replaced.

    The tool is a Pydantic model. Its own ``copy`` drops fields such as ``callbacks`` with Pydantic 1, and a plain
    ``copy.copy`` leaves the copy and the tool with the same attributes there. So the copy gets its own.
    """
    copied = copy.copy(old_tool)
    object.__setattr__(copied, "__dict__", {**old_tool.__dict__, **update})
    return copied


class ScriptedChatModel(BaseChatModel):
    """
    A chat model that answers with the replies of the active scenario and writes down what it gets.

    Get it from ``LangChainRecorder.model()``. It has one field only, so that it behaves the same with Pydantic 1
    and 2. It has no ``_stream``: a caller that streams gets the whole reply at once, with its tool calls.
    """

    recorder: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """
        Bind tools to the model, the way the chat model of a provider does.

        :param tools: The tools: functions, LangChain tools, Pydantic models or tools in the form of OpenAI.
        :param kwargs: Other settings of the binding, such as ``tool_choice``. They are kept and not used.
        :returns: The model with the tools bound. Every call then gets them, and the record holds them.
        :raises NotImplementedError: If the installed LangChain has no tool calling.
        """
        if convert_to_openai_tool is None:
            raise NotImplementedError("This LangChain has no tool calling. Script the actions of the agent as text.")
        return self.bind(tools=[convert_to_openai_tool(item) for item in tools], **kwargs)

    # `stop` and `run_manager` belong to the signature of the base class.
    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=self.recorder.scripted_reply(messages, kwargs))])

    # LangChain 0.0.x has no default for the async call.
    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _Listener(BaseCallbackHandler):
    """Only listens: writes down the messages and the reply of every call of a real model."""

    raise_error = True
    run_inline = True

    def __init__(self, recorder: LangChainRecorder) -> None:
        self._recorder = recorder
        self._open: dict[Any, tuple[list[dict[str, Any]], _Ids]] = {}

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Keep the messages of a call of a chat model."""
        ids = _Ids()
        self._open[kwargs.get("run_id")] = (_messages(messages[0], ids), ids)

    def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Keep the prompt of a call of a model that takes a text."""
        self._open[kwargs.get("run_id")] = ([message("user", prompts[0])], _Ids())

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """Write the call down with its reply."""
        heard, ids = self._open.pop(kwargs.get("run_id"), (None, None))
        run = self._recorder.current
        if heard is None or ids is None or run is None:
            return
        generation = response.generations[0][0]
        answer = getattr(generation, "message", None)
        if answer is None:
            said = {"text": generation.text, "tool_calls": []}
        else:
            said = {"text": _text(answer.content), "tool_calls": _asked(answer, ids)}
        run.model_call(heard, None, reply=said)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Write the call down with what went wrong."""
        heard, _ = self._open.pop(kwargs.get("run_id"), (None, None))
        run = self._recorder.current
        if heard is not None and run is not None:
            run.model_call(heard, None, error=describe(error))


class LangChainRecorder(Recorder):
    """
    Collects the record of the old code.

    :param kind: ``scripted`` for runs on the replies of a scenario file, ``model`` for runs on the real model.
    :param form: How the scripted model writes a tool call. ``tool_calls`` is what current agents read.
        ``function_call`` is for agents made for the function calling of OpenAI, such as
        ``AgentType.OPENAI_FUNCTIONS`` and ``create_openai_functions_agent``. For an agent that reads its actions
        from the text of the model, pass a function: it gets every reply as ``{"text": ..., "tool_calls": [...]}``
        and returns the text that the model would write.
    :param structured_output_tools: The names of the formats that the old code asks the model for, with
        ``response_format=...`` or ``with_structured_output(...)``. LangChain hands such a format to the model as
        one more tool. A ``structured`` reply of a scenario becomes a call to it, and the comparison leaves it out
        of the tools.
    :param not_recorded: What this record can't say, as a reason per behavior.
    :param limit_errors: Exception classes of the project that mean "stopped at the limit of steps". The
        ``GraphRecursionError`` of LangGraph always counts as that.
    :param error_classes: Exception classes that are not built in, by the name that a ``{"raises": ...}`` entry of
        a scenario uses for them under ``type``, for example ``{"ToolException": ToolException}``. Without it,
        such an entry raises a ``RuntimeError``.
    :raises ValueError: If ``kind`` or ``form`` is not one of its values.
    """

    def __init__(
        self,
        kind: str = "scripted",
        *,
        form: str | Callable[[dict[str, Any]], str] = "tool_calls",
        structured_output_tools: list[str] | None = None,
        not_recorded: dict[str, str] | None = None,
        limit_errors: tuple[type[BaseException], ...] = (),
        error_classes: dict[str, type[Exception]] | None = None,
    ) -> None:
        if kind not in ("scripted", "model"):
            raise ValueError(
                f"The old code runs on a scenario file ('scripted') or on the real model ('model'), not '{kind}'."
            )
        if form not in ("tool_calls", "function_call") and not callable(form):
            raise ValueError("'form' is 'tool_calls', 'function_call' or a function that returns the text of a reply.")
        super().__init__(
            "old",
            kind,
            made_with=made_with(),
            not_recorded=not_recorded,
            structured_output_tools=structured_output_tools,
            limit_errors=limit_errors,
            error_classes=error_classes,
        )
        self.form = form
        self._listener = _Listener(self)
        if kind == "model":
            for behavior in ("tool_names", "tool_descriptions", "tool_parameters"):
                self.record.not_recorded.setdefault(behavior, _MODEL_TOOLS)

    def model(self) -> ScriptedChatModel:
        """
        Give the chat model that stands in for the real one in scripted runs.

        :returns: A model that answers with the replies of the active scenario.
        :raises ValueError: If the record is of runs on the real model.
        """
        if self.record.kind != "scripted":
            raise ValueError("A record of kind 'model' runs on the real model. Pass 'listener()' as a callback.")
        return ScriptedChatModel(recorder=self)

    def listener(self) -> BaseCallbackHandler:
        """
        Give the callback handler that writes down every call of the real model.

        :returns: The handler. Pass it where the code is called, for example as
            ``config={"callbacks": [recorder.listener()]}``.
        :raises ValueError: If the record is of scripted runs, where the scripted model writes the calls down.
        """
        if self.record.kind != "model":
            raise ValueError("In a scripted run the model from 'model()' writes the calls down. Use no listener.")
        return self._listener

    def exit_of(self, error: BaseException) -> str:
        """
        Say how a run ended that raised an exception.

        :param error: The exception.
        :returns: ``limit`` for the ``GraphRecursionError`` of LangGraph and for one of ``limit_errors``, also
            inside an exception group, otherwise ``error``.
        """
        for raised in (error, inner_error(error)):
            if any(cls.__name__ == "GraphRecursionError" for cls in type(raised).__mro__):
                return "limit"
        return super().exit_of(error)

    def pauses_run(self, error: BaseException) -> bool:
        """
        Say whether an exception of a tool function pauses the run, so that it is no failure of the tool.

        :param error: The exception.
        :returns: ``True`` for the ``GraphInterrupt`` of LangGraph, which ``interrupt()`` raises inside a tool.
            After the resume, LangGraph runs the tool again from its start, and that call is written down.
        """
        return any(cls.__name__ == "GraphInterrupt" for cls in type(error).__mro__)

    def finish(
        self,
        final_answer: Any = None,
        *,
        exit: str | None = None,  # noqa: A002 - the key of the record has this name
        detail: str | None = None,
        structured_output: Any = NOT_GIVEN,
    ) -> None:
        """
        Write down how the active run ended. Call it as the last line of the ``with`` block.

        :param final_answer: The text that the caller gets, or the message that holds it.
        :param exit: ``finished``, ``limit`` or ``error``. If left out, the run counts as ``limit`` when the answer
            is one of the texts that LangChain gives at its limit of steps, and as ``finished`` otherwise.
        :param detail: What the framework itself says about the end.
        :param structured_output: The structured output of the run. Pass it for every run of an agent that has one,
            also when it is ``None``. Leave it out for an agent that has none.
        """
        answer = _text(final_answer.content) if hasattr(final_answer, "content") else final_answer
        if exit is None:
            exit = "limit" if answer in _LIMIT_TEXTS else "finished"  # noqa: A001
            detail = answer if exit == "limit" and detail is None else detail
        super().finish(answer, exit=exit, detail=detail, structured_output=structured_output)

    def scripted_reply(self, messages: Any, options: dict[str, Any]) -> Any:
        """
        Answer one call of the scripted model and write the call down.

        :param messages: The messages that the model got.
        :param options: What was bound to the model, with the tools under ``tools`` or ``functions``.
        :returns: The next reply of the active scenario, as a message of the model.
        :raises ScriptUsedUpError: If the code asks for one more reply than the scenario has.
        :raises Exception: If the reply of the scenario is ``{"raises": ...}``.
        """
        run = self.active_run()
        ids = _Ids()
        heard = _messages(messages, ids)
        given = _tools(options.get("tools") or options.get("functions"))
        try:
            reply = run.next_reply()
            if is_scripted_failure(reply):
                raise_scripted(reply, self.error_classes)
        except Exception as error:
            # The scenario ran out, or it says that this model call fails.
            run.model_call(heard, given, error=describe(error))
            raise
        text, calls = self._spoken(reply, [item["name"] for item in given], len(run.model_calls) + 1)
        answer, said = self._answer(text, calls, ids)
        run.model_call(heard, given, reply=said)
        return answer

    def _spoken(self, reply: dict[str, Any], bound: list[str], number: int) -> tuple[str, list[dict[str, Any]]]:
        """Give the text and the tool calls of a reply of a scenario, with an ID for every call."""
        if "structured" in reply:
            formats = [name for name in bound if name in self.record.structured_output_tools]
            if len(formats) != 1:
                return json.dumps(reply["structured"]), []
            return "", [{"name": formats[0], "arguments": reply["structured"], "id": f"call_{number}_0"}]
        calls = [
            {"name": call["name"], "arguments": call["arguments"], "id": call.get("id") or f"call_{number}_{index}"}
            for index, call in enumerate(reply.get("tool_calls") or [])
        ]
        return reply.get("text") or "", calls

    def _answer(self, text: str, calls: list[dict[str, Any]], ids: _Ids) -> tuple[Any, dict[str, Any]]:
        """Give a reply as a message of the model in the form of this recorder, and as it goes into the record."""
        if callable(self.form):
            asked = [{"name": call["name"], "arguments": call["arguments"]} for call in calls]
            written = self.form({"text": text, "tool_calls": asked})
            return AIMessage(content=written), {"text": written, "tool_calls": []}
        if not calls:
            return AIMessage(content=text), {"text": text, "tool_calls": []}
        if self.form == "function_call":
            if len(calls) > 1:
                raise ValueError("With form='function_call' a reply has one tool call.")
            raw = {"name": calls[0]["name"], "arguments": json.dumps(calls[0]["arguments"])}
            said = [tool_call(calls[0]["name"], calls[0]["arguments"], ids.new())]
            return AIMessage(content=text, additional_kwargs={"function_call": raw}), {"text": text, "tool_calls": said}
        said = [tool_call(call["name"], call["arguments"], call["id"]) for call in calls]
        if _AI_HAS_TOOL_CALLS:
            asked = [{"name": call["name"], "args": call["arguments"], "id": call["id"]} for call in calls]
            return AIMessage(content=text, tool_calls=asked), {"text": text, "tool_calls": said}
        raw_calls = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            for call in calls
        ]
        return AIMessage(content=text, additional_kwargs={"tool_calls": raw_calls}), {"text": text, "tool_calls": said}

    def stand_in(self, old_tool: Any) -> Any:
        """
        Give a stand-in for a tool: the model reads the same about it, and it answers from the scenario.

        The stand-in doesn't run the code of the tool. Every call takes the next entry that ``tool_results`` of the
        active scenario has under the name of the tool, and goes into the record. For a tool with
        ``response_format="content_and_artifact"``, an entry is the content that the model reads, and the artifact
        is ``None``. An entry ``{"content": ..., "artifact": ...}`` sets both.

        :param old_tool: A function that the old code passes as a tool, a tool made with ``@tool``,
            ``StructuredTool`` or ``Tool(...)``, or an instance of a tool class with a ``_run`` method.
        :returns: The stand-in, to pass to the old code in the place of the tool.
        :raises TypeError: If the tool is of another kind.
        """
        return self._wrapped(old_tool, real=False)

    def watch(self, old_tool: Any) -> Any:
        """
        Give a tool that runs as it is and writes every call down.

        In a scripted run, a scenario that has ``tool_results`` for the tool makes it answer from them like a
        stand-in. So one scenario can make a tool fail that runs as it is in the others. In a run on the real
        model, a watched tool always runs.

        :param old_tool: A function that the old code passes as a tool, a tool made with ``@tool``,
            ``StructuredTool`` or ``Tool(...)``, or an instance of a tool class with a ``_run`` method.
        :returns: The watched tool, to pass to the old code in the place of the tool.
        :raises TypeError: If the tool is of another kind.
        """
        return self._wrapped(old_tool, real=True)

    def _wrapped(self, old_tool: Any, *, real: bool) -> Any:
        if inspect.isroutine(old_tool):
            self.wrapped(old_tool.__name__, real=real)
            about = _Wrapping(old_tool.__name__, real, _sent_names(old_tool, old_tool), pair=False)
            wrap = self._async if inspect.iscoroutinefunction(old_tool) and real else self._sync
            return wrap(old_tool, old_tool, about)
        name = getattr(old_tool, "name", None)
        if name:
            self.wrapped(name, real=real)
        pair = getattr(old_tool, "response_format", None) == "content_and_artifact"
        function, coroutine = getattr(old_tool, "func", None), getattr(old_tool, "coroutine", None)
        if name and (function is not None or coroutine is not None):
            about = _Wrapping(name, real, _sent_names(old_tool, function or coroutine), pair)
            if not real:
                return _copied(old_tool, {"func": self._sync(None, function or coroutine, about), "coroutine": None})
            update = {
                "func": self._sync(function, function, about) if function is not None else None,
                "coroutine": self._async(coroutine, coroutine, about) if coroutine is not None else None,
            }
            return _copied(old_tool, update)
        if name and hasattr(old_tool, "_run"):
            about = _Wrapping(name, real, _sent_names(old_tool, old_tool._run), pair)
            return self._wrapped_class(old_tool, about)
        raise TypeError(
            f"Can't wrap {type(old_tool).__name__}. Write the stand-in yourself and call "
            "'recorder.stand_in_result(name, arguments)' in it."
        )

    def _wrapped_class(self, old_tool: Any, about: _Wrapping) -> Any:
        """Wrap a tool that is an instance of a class with a ``_run`` method, as the tools of LangChain's library."""
        run = old_tool._run
        # The methods go on the copy itself, where they come before the ones of its class.
        update = {"_run": self._sync(run, run, about)}
        if not about.real:
            # Without this, an async run would still reach the real `_arun` of the class.
            update["_arun"] = self._async(None, run, about)
        elif getattr(type(old_tool), "_arun", None) is not getattr(BaseTool, "_arun", None):
            update["_arun"] = self._async(old_tool._arun, old_tool._arun, about)
        return _copied(old_tool, update)

    def _sync(self, function: Any, shape: Any, about: _Wrapping) -> Any:
        """Give a function with the signature and the docstring of ``shape`` that writes every call down."""

        def call(*args: Any, **kwargs: Any) -> Any:
            arguments = _bound(shape, args, kwargs, about.sent)
            if self.answers_from_scenario(about.name, real=about.real):
                result = self.stand_in_result(about.name, arguments)
                return _as_pair(result) if about.pair else result
            return self.call_tool(about.name, arguments, lambda: function(*args, **kwargs))

        return functools.wraps(shape)(call)

    def _async(self, function: Any, shape: Any, about: _Wrapping) -> Any:
        """Give an async function with the signature and the docstring of ``shape`` that writes every call down."""

        async def call(*args: Any, **kwargs: Any) -> Any:
            arguments = _bound(shape, args, kwargs, about.sent)
            if self.answers_from_scenario(about.name, real=about.real):
                result = self.stand_in_result(about.name, arguments)
                return _as_pair(result) if about.pair else result
            return await self.call_tool_async(about.name, arguments, lambda: function(*args, **kwargs))

        return functools.wraps(shape)(call)
