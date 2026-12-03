# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import base64
from pathlib import Path
from typing import Annotated
from unittest.mock import AsyncMock, MagicMock

import pytest

from haystack.components.agents import Agent
from haystack.components.agents.state.state import State
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ImageContent, ToolCall
from haystack.hooks.tool_result_offloading import (
    RESULT_STORE_CONTEXT_KEY,
    AlwaysOffload,
    FileSystemToolResultStore,
    NeverOffload,
    OffloadOverChars,
    ToolResultOffloadHook,
    ToolResultStore,
)
from haystack.tools import tool


@tool
def big_tool(query: Annotated[str, "the query"]) -> str:
    """Return a large result."""
    return "R" * 500


def _state_with_messages(messages: list[ChatMessage]) -> State:
    return State(schema={"messages": {"type": list[ChatMessage]}}, data={"messages": messages, "step_count": 1})


def _tool_message(tool_name: str, result: str, *, error: bool = False, call_id: str = "c1") -> ChatMessage:
    return ChatMessage.from_tool(
        tool_result=result, origin=ToolCall(tool_name=tool_name, arguments={}, id=call_id), error=error
    )


# A 1x1 PNG.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class TextOnlyToolResultStore(ToolResultStore):
    """A store that only holds text, leaving `supports_binary_content` at its False default."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def write(self, *, key: str, content: str | bytes) -> str:
        if isinstance(content, bytes):
            raise TypeError("Binary content not supported")
        self.data[key] = content
        return key

    def read(self, reference: str) -> str:
        return self.data[reference]


def _image_block() -> ImageContent:
    return ImageContent(base64_image=base64.b64encode(PNG_BYTES).decode("utf-8"), mime_type="image/png")


class TestToolResultOffloadHookRouting:
    def test_exact_tuple_and_wildcard_keys(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path),
            offload_strategies={
                "a": AlwaysOffload(),
                ("b", "c"): AlwaysOffload(),
                "d": NeverOffload(),
                "*": AlwaysOffload(),
            },
        )
        state = _state_with_messages(
            [
                _tool_message("a", "A" * 50, call_id="1"),  # exact -> offload
                _tool_message("b", "B" * 50, call_id="2"),  # tuple -> offload
                _tool_message("d", "D" * 50, call_id="3"),  # exact NeverOffload -> keep
                _tool_message("z", "Z" * 50, call_id="4"),  # wildcard -> offload
            ]
        )
        hook.run(state)
        results = [m.tool_call_result.result for m in state.data["messages"]]
        assert results[0].startswith("Tool result offloaded")
        assert results[1].startswith("Tool result offloaded")
        assert results[2] == "D" * 50
        assert results[3].startswith("Tool result offloaded")

    def test_tool_without_matching_key_is_not_offloaded(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path), offload_strategies={"a": AlwaysOffload()}
        )
        state = _state_with_messages([_tool_message("b", "B" * 50)])
        hook.run(state)
        assert state.data["messages"][0].tool_call_result.result == "B" * 50

    def test_over_chars_threshold(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path), offload_strategies={"*": OffloadOverChars(10)}
        )
        state = _state_with_messages(
            [_tool_message("a", "x" * 10, call_id="1"), _tool_message("a", "x" * 11, call_id="2")]
        )
        hook.run(state)
        results = [m.tool_call_result.result for m in state.data["messages"]]
        assert results[0] == "x" * 10
        assert results[1].startswith("Tool result offloaded")


class TestToolResultOffloadHookBehavior:
    def test_error_results_are_never_offloaded(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path), offload_strategies={"*": AlwaysOffload()}
        )
        state = _state_with_messages([_tool_message("a", "boom", error=True)])
        hook.run(state)
        assert state.data["messages"][0].tool_call_result.result == "boom"

    def test_policy_sizes_result_by_its_base64_payload(self, tmp_path):
        # The base64 payload is what occupies the context window, so a threshold below it must trigger an offload
        # while one above it must not.
        image = _image_block()
        payload_length = len(image.base64_image)
        message = ChatMessage.from_tool(tool_result=[image], origin=ToolCall(tool_name="a", arguments={}, id="1"))
        offloading_hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path / "over"),
            offload_strategies={"*": OffloadOverChars(payload_length - 1)},
        )
        keeping_hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path / "under"),
            offload_strategies={"*": OffloadOverChars(payload_length)},
        )
        over_state = _state_with_messages([message])
        offloading_hook.run(over_state)
        under_state = _state_with_messages([message])
        keeping_hook.run(under_state)
        assert over_state.data["messages"][0].tool_call_result.result.startswith("Tool result offloaded")
        assert under_state.data["messages"][0].tool_call_result.result == [image]

    def test_id_less_parallel_calls_do_not_collide(self, tmp_path):
        store = FileSystemToolResultStore(root=tmp_path)
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        first = ChatMessage.from_tool(tool_result="FIRST" * 20, origin=ToolCall(tool_name="a", arguments={}, id=None))
        second = ChatMessage.from_tool(tool_result="SECOND" * 20, origin=ToolCall(tool_name="a", arguments={}, id=None))
        state = _state_with_messages([first, second])
        hook.run(state)
        refs = [m.meta["tool_result_offloaded"][0] for m in state.data["messages"]]
        assert refs[0] != refs[1]
        assert store.read(refs[0]) == "FIRST" * 20
        assert store.read(refs[1]) == "SECOND" * 20
        assert len(list(Path(tmp_path).iterdir())) == 2

    @pytest.mark.parametrize("call_id", [None, "functions.search:0"])
    def test_later_run_does_not_overwrite_earlier_run_results(self, tmp_path, call_id):
        # Each Agent run restarts the step count, and some providers omit or repeat call ids, so the next turn of the
        # same conversation reaches the same step, tool and id as the turn before it.
        store = FileSystemToolResultStore(root=tmp_path)
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        first_turn = _state_with_messages([_tool_message("search", "PARIS" * 20, call_id=call_id)])
        hook.run(first_turn)
        second_turn = _state_with_messages([_tool_message("search", "TOKYO" * 20, call_id=call_id)])
        hook.run(second_turn)
        first_ref = first_turn.data["messages"][0].meta["tool_result_offloaded"][0]
        second_ref = second_turn.data["messages"][0].meta["tool_result_offloaded"][0]
        assert first_ref != second_ref
        assert store.read(first_ref) == "PARIS" * 20
        assert store.read(second_ref) == "TOKYO" * 20
        entries = list(Path(tmp_path).iterdir())
        assert len(entries) == 2
        assert all(entry.is_file() and entry.suffix == ".txt" and entry.stat().st_size > 0 for entry in entries)

    @pytest.mark.parametrize(
        ("tool_name", "call_id"),
        [
            pytest.param("search", "functions.search:0", id="provider_colon_id"),
            pytest.param("search", "call:a:b", id="multi_colon_id"),
            pytest.param("search", "call/sub", id="slash_in_id"),
            pytest.param("mcp/read", "c1", id="slash_in_tool_name"),
            pytest.param("server:tool", "../../../escape", id="colon_tool_and_traversal_id"),
        ],
    )
    def test_sanitizes_tool_name_and_call_id_for_store_keys(self, tmp_path, tool_name, call_id):
        store = FileSystemToolResultStore(root=tmp_path)
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        payload = "RESULT" * 20
        state = _state_with_messages([_tool_message(tool_name, payload, call_id=call_id)])
        hook.run(state)
        offloaded = state.data["messages"][0]
        assert offloaded.tool_call_result.result.startswith("Tool result offloaded")
        ref = Path(offloaded.meta["tool_result_offloaded"][0])
        assert ref.parent == tmp_path.resolve()
        assert ref.is_file()
        assert ref.suffix == ".txt"
        assert ref.stat().st_size == len(payload)
        assert store.read(str(ref)) == payload
        assert list(tmp_path.iterdir()) == [ref]

    def test_only_trailing_tool_results_are_offloaded(self, tmp_path):
        store = FileSystemToolResultStore(root=tmp_path)
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        # A tool result from a prior turn, then an assistant message, then this step's fresh tool result.
        history = _tool_message("old", "H" * 50, call_id="old1")
        assistant = ChatMessage.from_assistant(tool_calls=[ToolCall("a", {}, id="c1")])
        fresh = _tool_message("a", "F" * 50, call_id="c1")
        state = _state_with_messages([history, assistant, fresh])
        hook.run(state)
        out = state.data["messages"]
        assert out[0].tool_call_result.result == "H" * 50
        assert out[2].tool_call_result.result.startswith("Tool result offloaded")
        assert len(list(Path(tmp_path).iterdir())) == 1

    def test_second_offload_hook_does_not_reoffload_pointer(self, tmp_path):
        # Two offload hooks under `after_tool` run in sequence on the same state. The first offloads the result and
        # marks it; the `_OFFLOADED_META_KEY` marker stops the second from offloading the pointer text again.
        store = FileSystemToolResultStore(root=tmp_path)
        first_hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        second_hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        state = _state_with_messages([_tool_message("a", "A" * 50)])
        first_hook.run(state)
        pointer = state.data["messages"][0].tool_call_result.result
        second_hook.run(state)
        assert state.data["messages"][0].tool_call_result.result == pointer
        assert len(list(Path(tmp_path).iterdir())) == 1

    def test_concurrent_runs_are_isolated_by_per_run_store(self, tmp_path):
        # One shared hook instance, two runs each supplying its own store via hook_context. Even with identical store
        # keys (same tool, id and step), each run writes to and reads from its own store — no cross-run collision.
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path / "shared"), offload_strategies={"*": AlwaysOffload()}
        )
        store_a = FileSystemToolResultStore(root=tmp_path / "a")
        store_b = FileSystemToolResultStore(root=tmp_path / "b")
        state_a = _state_with_messages([_tool_message("t", "AAA" * 20, call_id="x")])
        state_a.data["hook_context"] = {RESULT_STORE_CONTEXT_KEY: store_a}
        state_b = _state_with_messages([_tool_message("t", "BBB" * 20, call_id="x")])
        state_b.data["hook_context"] = {RESULT_STORE_CONTEXT_KEY: store_b}
        hook.run(state_a)
        hook.run(state_b)
        ref_a = state_a.data["messages"][0].meta["tool_result_offloaded"][0]
        ref_b = state_b.data["messages"][0].meta["tool_result_offloaded"][0]
        assert store_a.read(ref_a) == "AAA" * 20
        assert store_b.read(ref_b) == "BBB" * 20
        assert not (tmp_path / "shared").exists()

    def test_hook_context_store_overrides_constructor_store(self, tmp_path):
        default_store = FileSystemToolResultStore(root=tmp_path / "default")
        request_store = FileSystemToolResultStore(root=tmp_path / "request")
        hook = ToolResultOffloadHook(store=default_store, offload_strategies={"*": AlwaysOffload()})
        state = _state_with_messages([_tool_message("a", "A" * 50)])
        state.data["hook_context"] = {RESULT_STORE_CONTEXT_KEY: request_store}
        hook.run(state)
        assert (tmp_path / "request").exists()
        assert not (tmp_path / "default").exists()

    def test_failed_write_leaves_result_in_context_and_offloads_the_rest(self, tmp_path, caplog, monkeypatch):
        store = FileSystemToolResultStore(root=tmp_path)
        real_write = store.write

        def fail_first_tool(*, key: str, content: str | bytes) -> str:
            if "_a_" in key:
                raise OSError("disk full")
            return real_write(key=key, content=content)

        monkeypatch.setattr(store, "write", fail_first_tool)
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        failing = _tool_message("a", "E" * 50, call_id="c1")
        valid = _tool_message("b", "V" * 50, call_id="c2")
        state = _state_with_messages([failing, valid])
        hook.run(state)
        out = state.data["messages"]
        assert out[0] == failing
        assert out[1].tool_call_result.result.startswith("Tool result offloaded")
        assert store.read(out[1].meta["tool_result_offloaded"][0]) == "V" * 50
        assert "Failed to offload the result of tool 'a' to FileSystemToolResultStore" in caplog.text


class TestToolResultOffloadHookWithTextOnlyStore:
    def test_text_results_are_offloaded(self, caplog):
        store = TextOnlyToolResultStore()
        hook = ToolResultOffloadHook(store=store, offload_strategies={"*": AlwaysOffload()})
        state = _state_with_messages([_tool_message("a", "A" * 50)])
        hook.run(state)
        offloaded = state.data["messages"][0]
        assert offloaded.tool_call_result.result.startswith("Tool result offloaded")
        assert store.read(offloaded.meta["tool_result_offloaded"][0]) == "A" * 50
        assert not caplog.records


class TestToolResultOffloadHookSerde:
    def test_to_dict_from_dict_roundtrip(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path),
            offload_strategies={"a": AlwaysOffload(), ("b", "c"): OffloadOverChars(100), "*": NeverOffload()},
            preview_chars=42,
        )
        restored = ToolResultOffloadHook.from_dict(hook.to_dict())
        assert restored.preview_chars == 42
        assert isinstance(restored.store, FileSystemToolResultStore)
        assert set(restored.offload_strategies) == {"a", ("b", "c"), "*"}
        assert isinstance(restored.offload_strategies[("b", "c")], OffloadOverChars)
        assert restored.offload_strategies[("b", "c")].threshold == 100


class TestToolResultOffloadHookInAgent:
    def test_offloads_tool_result_seen_by_next_llm_call(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path), offload_strategies={"*": AlwaysOffload()}
        )
        agent = Agent(chat_generator=MockChatGenerator("done"), tools=[big_tool], hooks={"after_tool": [hook]})
        agent.warm_up()
        agent.chat_generator.run = MagicMock(  # type: ignore[method-assign]
            side_effect=[
                {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall("big_tool", {"query": "x"})])]},
                {"replies": [ChatMessage.from_assistant("done")]},
            ]
        )
        agent.run(messages=[ChatMessage.from_user("hi")])
        second_call_messages = agent.chat_generator.run.call_args_list[1].kwargs["messages"]
        offloaded = [m for m in second_call_messages if m.tool_call_result is not None]
        assert offloaded[0].tool_call_result.result.startswith("Tool result offloaded")
        assert len(list(Path(tmp_path).iterdir())) == 1


class TestToolResultOffloadHookInAgentAsync:
    @pytest.mark.asyncio
    async def test_offloads_tool_result_async(self, tmp_path):
        hook = ToolResultOffloadHook(
            store=FileSystemToolResultStore(root=tmp_path), offload_strategies={"*": AlwaysOffload()}
        )
        agent = Agent(chat_generator=MockChatGenerator("done"), tools=[big_tool], hooks={"after_tool": [hook]})
        agent.warm_up()
        agent.chat_generator.run_async = AsyncMock(  # type: ignore[attr-defined]
            side_effect=[
                {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall("big_tool", {"query": "x"})])]},
                {"replies": [ChatMessage.from_assistant("done")]},
            ]
        )
        result = await agent.run_async(messages=[ChatMessage.from_user("hi")])
        offloaded = [m for m in result["messages"] if m.tool_call_result is not None]
        assert offloaded[0].tool_call_result.result.startswith("Tool result offloaded")
