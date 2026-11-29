# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest

from haystack import Document, Pipeline, SuperComponent, component
from haystack.components.joiners import BranchJoiner, DocumentJoiner, StringJoiner
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.core.component.sockets import Sockets
from haystack.core.component.types import InputSocket, Variadic
from haystack.core.errors import BreakpointException, PipelineConnectError, PipelineRuntimeError
from haystack.dataclasses.breakpoints import Breakpoint, PipelineSnapshot
from haystack.document_stores.in_memory import InMemoryDocumentStore


@component
class _DocSource:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs

    @component.output_types(documents=list[Document])
    def run(self) -> dict[str, list[Document]]:
        return {"documents": self.docs}


@component
class _StrSource:
    def __init__(self, text: str | None) -> None:
        self.text = text

    @component.output_types(text=str)
    def run(self) -> dict[str, str]:
        if self.text is None:
            return {}
        return {"text": self.text}


@component
class _ListDocAcceptor:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        return {"documents": documents}


@component
class _TextEcho:
    @component.output_types(echo=str)
    def run(self, text: str) -> dict[str, str]:
        return {"echo": text.upper()}


@component
class _OptionalVariadicReceiver:
    @component.output_types(items=list[str])
    def run(self, items: Variadic[str] = "fallback") -> dict[str, list[str]]:
        return {"items": list(items)}


@component
class _ToggleFailDocs:
    def __init__(self, should_fail: bool = True) -> None:
        self.should_fail = should_fail

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        if self.should_fail:
            raise RuntimeError("transient downstream failure")
        return {"documents": documents}


@component
class _ToggleFailStrings:
    def __init__(self, should_fail: bool = True) -> None:
        self.should_fail = should_fail

    @component.output_types(strings=list[str])
    def run(self, strings: Variadic[str]) -> dict[str, list[str]]:
        if self.should_fail:
            raise RuntimeError("transient string failure")
        return {"strings": list(strings)}


def _input_socket(sc: SuperComponent, name: str) -> InputSocket:
    sockets = getattr(sc, "__haystack_input__", None)
    assert isinstance(sockets, Sockets)
    sock = sockets.get(name)
    assert isinstance(sock, InputSocket)
    return sock


def _build_two_doc_sender_pipeline(
    docs_a: list[Document], docs_b: list[Document], consumer: Any, name: str = "sc"
) -> Pipeline:
    outer = Pipeline()
    outer.add_component("r1", _DocSource(docs_a))
    outer.add_component("r2", _DocSource(docs_b))
    outer.add_component(name, consumer)
    outer.connect("r1.documents", f"{name}.documents")
    outer.connect("r2.documents", f"{name}.documents")
    return outer


def _build_two_str_sender_pipeline(text_a: str | None, text_b: str | None, consumer: Any, socket_name: str) -> Pipeline:
    outer = Pipeline()
    outer.add_component("s1", _StrSource(text_a))
    outer.add_component("s2", _StrSource(text_b))
    outer.add_component("sc", consumer)
    outer.connect("s1.text", f"sc.{socket_name}")
    outer.connect("s2.text", f"sc.{socket_name}")
    return outer


class TestSuperComponentVariadicPreservation:
    def test_preserves_variadic_socket(self):
        doc_pipe = Pipeline()
        doc_pipe.add_component("joiner", DocumentJoiner())
        sc_doc = SuperComponent(pipeline=doc_pipe)
        doc_socket = _input_socket(sc_doc, "documents")
        assert doc_socket.is_lazy_variadic is True
        assert doc_socket.is_greedy is False
        assert doc_socket.wrap_input_in_list is True
        assert doc_socket.type == list[Document]

    def test_preserves_greedy_variadic_socket(self):
        branch_pipe = Pipeline()
        branch_pipe.add_component("joiner", BranchJoiner(str))
        sc_branch = SuperComponent(pipeline=branch_pipe)
        branch_socket = _input_socket(sc_branch, "value")
        assert branch_socket.is_greedy is True
        assert branch_socket.is_lazy_variadic is False
        assert branch_socket.type is str

    def test_document_joiner_direct_run(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        sc = SuperComponent(pipeline=inner)

        direct_res = sc.run(documents=[[d_a], [d_b]])
        assert direct_res["documents"][0].score == pytest.approx(0.75)

    def test_document_joiner_merge_in_outer_pipeline(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        outer = _build_two_doc_sender_pipeline([d_a], [d_b], SuperComponent(pipeline=inner))
        assert outer.run({})["sc"]["documents"][0].score == pytest.approx(0.75)

    def test_document_joiner_rrf_matches_direct_pipeline(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        direct_rrf = _build_two_doc_sender_pipeline(
            [d_a], [d_b], DocumentJoiner(join_mode="reciprocal_rank_fusion"), name="joiner"
        )
        expected_rrf_score = direct_rrf.run({})["joiner"]["documents"][0].score

        inner_rrf = Pipeline()
        inner_rrf.add_component("joiner", DocumentJoiner(join_mode="reciprocal_rank_fusion"))
        outer_rrf = _build_two_doc_sender_pipeline([d_a], [d_b], SuperComponent(pipeline=inner_rrf))
        assert outer_rrf.run({})["sc"]["documents"][0].score == pytest.approx(expected_rrf_score)

    @pytest.mark.asyncio
    async def test_document_joiner_in_outer_pipeline_async(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        inner_merge = Pipeline()
        inner_merge.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        outer_merge = _build_two_doc_sender_pipeline([d_a], [d_b], SuperComponent(pipeline=inner_merge))

        result = await outer_merge.run_async({})
        assert result["sc"]["documents"][0].score == pytest.approx(0.75)

    @pytest.mark.asyncio
    async def test_document_joiner_serialization_roundtrip_in_outer_pipeline(self):
        store1 = InMemoryDocumentStore()
        store1.write_documents([Document(id="s1", content="Paris France capital")])
        store2 = InMemoryDocumentStore()
        store2.write_documents([Document(id="s1", content="Paris Paris France Europe city")])

        direct = Pipeline()
        direct.add_component("r1", InMemoryBM25Retriever(document_store=store1))
        direct.add_component("r2", InMemoryBM25Retriever(document_store=store2))
        direct.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        direct.connect("r1.documents", "joiner.documents")
        direct.connect("r2.documents", "joiner.documents")
        expected_score = direct.run({"r1": {"query": "Paris"}, "r2": {"query": "Paris"}})["joiner"]["documents"][
            0
        ].score

        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        outer = Pipeline()
        outer.add_component("r1", InMemoryBM25Retriever(document_store=store1))
        outer.add_component("r2", InMemoryBM25Retriever(document_store=store2))
        outer.add_component("sc", SuperComponent(pipeline=inner))
        outer.connect("r1.documents", "sc.documents")
        outer.connect("r2.documents", "sc.documents")

        restored = Pipeline.from_dict(outer.to_dict())
        res_sync = restored.run({"r1": {"query": "Paris"}, "r2": {"query": "Paris"}})
        res_async = await restored.run_async({"r1": {"query": "Paris"}, "r2": {"query": "Paris"}})
        assert len(res_sync["sc"]["documents"]) == 1
        assert res_sync["sc"]["documents"][0].score == pytest.approx(expected_score)
        assert res_async["sc"]["documents"][0].score == pytest.approx(expected_score)

    @pytest.mark.asyncio
    async def test_string_joiner_multiple_senders_sync_and_async(self):
        str_inner = Pipeline()
        str_inner.add_component("joiner", StringJoiner())
        str_outer = _build_two_str_sender_pipeline("hello", "world", SuperComponent(pipeline=str_inner), "strings")

        assert str_outer.run({}) == {"sc": {"strings": ["hello", "world"]}}
        async_str = await str_outer.run_async({})
        assert set(async_str["sc"]["strings"]) == {"hello", "world"}

    def test_string_joiner_empty_and_invalid_inputs(self):
        str_inner = Pipeline()
        str_inner.add_component("joiner", StringJoiner())
        sc_str = SuperComponent(pipeline=str_inner)

        assert sc_str.run(strings=[]) == {"strings": []}
        with pytest.raises(TypeError, match="expects an iterable of values"):
            sc_str.run(strings="hello")
        with pytest.raises(TypeError, match="expects an iterable of values"):
            sc_str.run(strings=123)

    @pytest.mark.asyncio
    async def test_branch_joiner_multiple_senders_sync_and_async(self):
        branch_inner = Pipeline()
        branch_inner.add_component("joiner", BranchJoiner(str))
        branch_outer = _build_two_str_sender_pipeline(None, "selected", SuperComponent(pipeline=branch_inner), "value")

        assert branch_outer.run({}) == {"sc": {"value": "selected"}}
        assert await branch_outer.run_async({}) == {"sc": {"value": "selected"}}

    def test_branch_joiner_rejects_wrong_arity(self):
        branch_inner = Pipeline()
        branch_inner.add_component("joiner", BranchJoiner(str))
        sc_branch = SuperComponent(pipeline=branch_inner)

        with pytest.raises(ValueError, match="expects a single-element iterable"):
            sc_branch.run(value=["a", "b"])
        with pytest.raises(ValueError, match="expects a single-element iterable"):
            sc_branch.run(value=[])

    def test_mixed_variadic_and_non_variadic_unwraps_socket(self):
        mixed = Pipeline()
        mixed.add_component("sj", StringJoiner())
        mixed.add_component("echo", _TextEcho())
        sc_mixed = SuperComponent(
            pipeline=mixed,
            input_mapping={"text": ["sj.strings", "echo.text"]},
            output_mapping={"sj.strings": "strings", "echo.echo": "echo"},
        )
        text_socket = _input_socket(sc_mixed, "text")
        assert text_socket.type is str
        assert text_socket.is_variadic is False
        assert sc_mixed.run(text="hi") == {"strings": ["hi"], "echo": "HI"}

        outer = Pipeline()
        outer.add_component("s1", _StrSource("a"))
        outer.add_component("s2", _StrSource("b"))
        outer.add_component("sc", sc_mixed)
        outer.connect("s1.text", "sc.text")
        with pytest.raises(PipelineConnectError):
            outer.connect("s2.text", "sc.text")

    def test_mixed_variadic_and_greedy_unwraps_socket(self):
        mixed = Pipeline()
        mixed.add_component("sj", StringJoiner())
        mixed.add_component("bj", BranchJoiner(str))
        sc_mixed = SuperComponent(
            pipeline=mixed,
            input_mapping={"text": ["sj.strings", "bj.value"]},
            output_mapping={"sj.strings": "strings", "bj.value": "value"},
        )
        text_socket = _input_socket(sc_mixed, "text")
        assert text_socket.type is str
        assert text_socket.is_variadic is False
        assert sc_mixed.run(text="hi") == {"strings": ["hi"], "value": "hi"}

    def test_auto_variadic_inner_list_socket_not_promoted_to_declared_variadic(self):
        d1 = Document(id="1", content="one")
        d2 = Document(id="2", content="two")
        d3 = Document(id="3", content="three")

        inner = _build_two_doc_sender_pipeline([d1], [d2], _ListDocAcceptor(), name="acc")
        sc = SuperComponent(pipeline=inner)
        sock = _input_socket(sc, "documents")
        assert sock.type == list[Document]
        assert sock.is_variadic is False
        assert sock.is_mandatory is False
        assert sc.run() == {"documents": [d1, d2]}
        assert sc.run(documents=[d3]) == {"documents": [d3, d1, d2]}

        outer = _build_two_doc_sender_pipeline([Document(id="e1", content="e1")], [Document(id="e2", content="e2")], sc)
        assert len(outer.run({})["sc"]["documents"]) == 4

    def test_connected_variadic_socket_in_outer_pipeline_delegates_default(self):
        store = InMemoryDocumentStore()
        store.write_documents([Document(content="Paris is the capital of France.")])

        inner = Pipeline()
        inner.add_component("retriever", InMemoryBM25Retriever(document_store=store))
        inner.add_component("joiner", DocumentJoiner())
        inner.connect("retriever.documents", "joiner.documents")

        outer = Pipeline()
        outer.add_component("rag", SuperComponent(pipeline=inner, output_mapping={"joiner.documents": "docs"}))
        res = outer.run({"rag": {"query": "France"}})
        assert len(res["rag"]["docs"]) == 1

    def test_optional_variadic_default_preserved_in_outer_pipeline(self):
        opt_inner = Pipeline()
        opt_inner.add_component("opt", _OptionalVariadicReceiver())
        outer_opt = Pipeline()
        outer_opt.add_component("sc", SuperComponent(pipeline=opt_inner))
        assert outer_opt.run({}) == {"sc": {"items": ["fallback"]}}

    def test_multiple_variadic_targets_materialize_generator_once(self):
        inner = Pipeline()
        inner.add_component("sj1", StringJoiner())
        inner.add_component("sj2", StringJoiner())
        sc = SuperComponent(
            pipeline=inner,
            input_mapping={"strings": ["sj1.strings", "sj2.strings"]},
            output_mapping={"sj1.strings": "first", "sj2.strings": "second"},
        )
        sock = _input_socket(sc, "strings")
        assert sock.is_lazy_variadic is True

        gen = (item for item in ["a", "b"])
        assert sc.run(strings=gen) == {"first": ["a", "b"], "second": ["a", "b"]}

    def test_nested_super_component_preserves_variadic_socket(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        mid = Pipeline()
        mid.add_component("inner_sc", SuperComponent(pipeline=inner))
        nested_sc = SuperComponent(pipeline=mid)

        assert _input_socket(nested_sc, "documents").is_lazy_variadic is True
        assert nested_sc.run(documents=[[d_a], [d_b]])["documents"][0].score == pytest.approx(0.75)

    def test_merge_super_component_pipelines_rewires_variadic_edges(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        outer = _build_two_doc_sender_pipeline([d_a], [d_b], SuperComponent(pipeline=inner))
        merged_graph, mapping = outer._merge_super_component_pipelines()
        assert mapping == {"joiner": "sc"}
        assert sorted(merged_graph.edges()) == [("r1", "joiner"), ("r2", "joiner")]

    def test_variadic_snapshot_roundtrip_and_resume(self):
        d_a = Document(id="shared", content="doc", score=0.9)
        d_b = Document(id="shared", content="doc", score=0.4)

        step = _ToggleFailDocs(should_fail=True)
        inner = Pipeline()
        inner.add_component("joiner", DocumentJoiner(join_mode="merge", weights=[0.7, 0.3]))
        inner.add_component("step", step)
        inner.connect("joiner.documents", "step.documents")
        sc = SuperComponent(pipeline=inner)

        with pytest.raises(PipelineRuntimeError, match="transient downstream failure") as exc_info:
            sc.run(documents=[[d_a], [d_b]])
        snapshot = exc_info.value.pipeline_snapshot
        assert snapshot is not None

        restored_snapshot = PipelineSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))
        step.should_fail = False
        resumed = sc.pipeline.run(data={}, pipeline_snapshot=restored_snapshot)
        assert resumed["step"]["documents"][0].score == pytest.approx(0.75)

    def test_empty_variadic_snapshot_roundtrip_and_resume(self):
        step = _ToggleFailStrings(should_fail=True)
        inner = Pipeline()
        inner.add_component("step", step)
        sc = SuperComponent(pipeline=inner)

        with pytest.raises(PipelineRuntimeError, match="transient string failure") as exc_info:
            sc.run(strings=[])
        snapshot = exc_info.value.pipeline_snapshot
        assert snapshot is not None

        restored_snapshot = PipelineSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))
        step.should_fail = False
        assert sc.pipeline.run(data={}, pipeline_snapshot=restored_snapshot) == {"step": {"strings": []}}

    def test_optional_variadic_snapshot_roundtrip_and_resume(self):
        opt_inner = Pipeline()
        opt_inner.add_component("opt", _OptionalVariadicReceiver())
        outer_opt = Pipeline()
        outer_opt.add_component("sc", SuperComponent(pipeline=opt_inner))

        with pytest.raises(BreakpointException) as opt_bp:
            outer_opt.run(data={}, break_point=Breakpoint(component_name="sc", visit_count=0, snapshot_file_path=None))
        opt_snapshot = opt_bp.value.pipeline_snapshot
        assert opt_snapshot is not None

        restored_opt = PipelineSnapshot.from_dict(json.loads(json.dumps(opt_snapshot.to_dict())))
        assert outer_opt.run(data={}, pipeline_snapshot=restored_opt) == {"sc": {"items": ["fallback"]}}
