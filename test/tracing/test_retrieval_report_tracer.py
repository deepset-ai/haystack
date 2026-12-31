# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
#

import asyncio
import contextlib
import json
import threading

import pytest

from haystack import Document, Pipeline
from haystack.components.retrievers import FilterRetriever
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.tracing import disable_tracing, enable_tracing
from haystack.tracing.retrieval_report_tracer import RetrievalReportTracer


@pytest.fixture
def tracer():
    tracer = RetrievalReportTracer()
    enable_tracing(tracer)
    yield tracer
    disable_tracing()


@pytest.fixture
def store():
    store = InMemoryDocumentStore()
    store.write_documents(
        [
            Document(id="doc-python-loops", content="Python loops repeat code with for and while."),
            Document(id="doc-python-intro", content="Python is a popular programming language."),
            Document(id="doc-cooking", content="Pasta is cooked in boiling salted water."),
        ]
    )
    return store


def _bm25_pipeline(store, top_k=2):
    pipe = Pipeline()
    pipe.add_component("retriever", InMemoryBM25Retriever(store, top_k=top_k))
    return pipe


def test_good_retrieval_report(tracer, store):
    pipe = _bm25_pipeline(store)
    result = pipe.run({"retriever": {"query": "python loops"}})

    assert result["retriever"]["documents"][0].id == "doc-python-loops"
    assert len(tracer.reports) == 1
    report = tracer.reports[0]
    assert report["query"] == "python loops"
    assert report["retriever_name"] == "retriever"
    assert report["retriever_type"] == "InMemoryBM25Retriever"
    assert report["documents"][0]["id"] == "doc-python-loops"
    assert report["documents"][0]["rank"] == 1
    assert report["documents"][0]["score"] is not None
    assert report["correlation_id"] is not None
    assert report["latency_ms"] >= 0


def test_weak_retrieval_is_visible_in_report(tracer, store):
    # A query matching only the cooking document, at top_k=2, is the
    # weak-retrieval case: the report must show what was actually
    # retrieved, not claim the expected Python document was found.
    pipe = _bm25_pipeline(store)
    pipe.run({"retriever": {"query": "boiling salted water pasta"}})

    assert len(tracer.reports) == 1
    ids = [doc["id"] for doc in tracer.reports[0]["documents"]]
    assert "doc-python-loops" not in ids


def test_empty_retrieval_report(tracer):
    # BM25 rejects top_k=0 at construction, so empty retrieval is
    # demonstrated with an empty document store instead.
    pipe = _bm25_pipeline(InMemoryDocumentStore())
    result = pipe.run({"retriever": {"query": "python loops"}})

    assert result["retriever"]["documents"] == []
    assert len(tracer.reports) == 1
    assert tracer.reports[0]["documents"] == []


def test_no_match_retrieval_report(tracer, store):
    pipe = _bm25_pipeline(store)
    pipe.run({"retriever": {"query": "zzzzqqqq unseen terms"}})

    assert len(tracer.reports) == 1
    # BM25 may return no documents for unseen terms; the report must
    # still exist and must not invent a document.
    assert all(doc["id"] is not None for doc in tracer.reports[0]["documents"])


def test_no_query_and_none_score_report(tracer, store):
    pipe = Pipeline()
    pipe.add_component("retriever", FilterRetriever(store))
    pipe.run({"retriever": {"filters": {}}})

    assert len(tracer.reports) == 1
    report = tracer.reports[0]
    assert report["query"] is None
    assert report["retriever_type"] == "FilterRetriever"
    assert all(doc["score"] is None for doc in report["documents"])


def test_multiple_retrievers_share_one_correlation_id(tracer, store):
    pipe = Pipeline()
    pipe.add_component("first", InMemoryBM25Retriever(store, top_k=1))
    pipe.add_component("second", InMemoryBM25Retriever(store, top_k=1))
    pipe.run({"first": {"query": "python loops"}, "second": {"query": "python loops"}})

    assert len(tracer.reports) == 2
    assert tracer.reports[0]["correlation_id"] is not None
    assert tracer.reports[0]["correlation_id"] == tracer.reports[1]["correlation_id"]

    # A separate pipeline run gets a different correlation id.
    _bm25_pipeline(store).run({"retriever": {"query": "python loops"}})
    assert len(tracer.reports) == 3
    assert tracer.reports[2]["correlation_id"] != tracer.reports[0]["correlation_id"]


def test_content_not_retained_in_report(tracer, store):
    pipe = _bm25_pipeline(store)
    pipe.run({"retriever": {"query": "python loops"}})

    rendered = tracer.to_json()
    assert "Python loops repeat code" not in rendered
    assert "Python is a popular programming language" not in rendered
    parsed = json.loads(rendered)
    assert parsed[0]["documents"][0]["id"] == "doc-python-loops"
    # The report dict itself must not carry content or meta keys.
    assert "content" not in parsed[0]
    assert "meta" not in parsed[0]
    assert all("content" not in doc for doc in parsed[0]["documents"])


def test_default_output_unchanged_with_tracer(tracer, store):
    pipe = _bm25_pipeline(store)
    with_tracer = pipe.run({"retriever": {"query": "python loops"}})
    disable_tracing()
    without_tracer = pipe.run({"retriever": {"query": "python loops"}})

    assert [doc.id for doc in with_tracer["retriever"]["documents"]] == [
        doc.id for doc in without_tracer["retriever"]["documents"]
    ]


def test_top_k_is_null_when_not_passed_at_runtime(tracer, store):
    # Pipeline inputs pass only query; the retriever init default is
    # applied inside run, so the span input has top_k=None.
    pipe = _bm25_pipeline(store)
    pipe.run({"retriever": {"query": "python loops"}})

    assert tracer.reports[0]["top_k"] is None


@pytest.mark.asyncio
async def test_async_pipeline_report(tracer, store):
    pipe = _bm25_pipeline(store)
    result = await pipe.run_async({"retriever": {"query": "python loops"}})

    assert result["retriever"]["documents"][0].id == "doc-python-loops"
    assert len(tracer.reports) == 1
    assert tracer.reports[0]["documents"][0]["id"] == "doc-python-loops"


def test_non_retriever_components_produce_no_report(tracer, store):
    # A pipeline with no retriever at all must not produce a report,
    # even though pipeline-run and component spans still occur.
    from haystack.components.builders import PromptBuilder

    pipe = Pipeline()
    pipe.add_component("builder", PromptBuilder(template="Hello {{name}}"))
    pipe.run({"builder": {"name": "world"}})

    assert tracer.reports == []


def test_no_reports_when_tracing_disabled(store):
    tracer = RetrievalReportTracer()
    disable_tracing()
    _bm25_pipeline(store).run({"retriever": {"query": "python loops"}})

    assert tracer.reports == []


def test_caller_supplied_correlation_id_is_used(tracer, store):
    pipe = _bm25_pipeline(store)
    with tracer.use_correlation_id("request-123"):
        pipe.run({"retriever": {"query": "python loops"}})

    assert tracer.reports[0]["correlation_id"] == "request-123"


def test_correlation_id_does_not_leak_into_next_run(tracer, store):
    pipe = _bm25_pipeline(store)
    with tracer.use_correlation_id("request-123"):
        pipe.run({"retriever": {"query": "python loops"}})
    pipe.run({"retriever": {"query": "python loops"}})

    assert tracer.reports[0]["correlation_id"] == "request-123"
    assert tracer.reports[1]["correlation_id"] not in (None, "request-123")


def test_correlation_id_reset_after_error(tracer, store):
    pipe = _bm25_pipeline(store)
    with pytest.raises(RuntimeError, match="boom"), tracer.use_correlation_id("request-123"):
        raise RuntimeError("boom")
    pipe.run({"retriever": {"query": "python loops"}})

    assert tracer.reports[0]["correlation_id"] != "request-123"


def test_invalid_correlation_id_rejected(tracer):
    with pytest.raises(ValueError, match="non-empty string"), tracer.use_correlation_id(""):
        pass


def test_concurrent_runs_keep_correlation_ids_isolated(tracer, store):
    pipe = _bm25_pipeline(store)
    errors = []

    def run_with_id(correlation_id):
        try:
            with tracer.use_correlation_id(correlation_id):
                for _ in range(10):
                    pipe.run({"retriever": {"query": "python loops"}})
        except Exception as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=run_with_id, args=(f"request-{index}",)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(tracer.reports) == 40
    assert {report["correlation_id"] for report in tracer.reports} == {f"request-{index}" for index in range(4)}


def test_retention_is_bounded_oldest_first_out(store):
    tracer = RetrievalReportTracer(max_reports=3)
    enable_tracing(tracer)
    try:
        pipe = _bm25_pipeline(store)
        for index in range(5):
            with tracer.use_correlation_id(f"request-{index}"):
                pipe.run({"retriever": {"query": "python loops"}})
    finally:
        disable_tracing()

    assert [report["correlation_id"] for report in tracer.reports] == ["request-2", "request-3", "request-4"]


def test_invalid_max_reports_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalReportTracer(max_reports=0)


def test_clear_drops_reports(tracer, store):
    _bm25_pipeline(store).run({"retriever": {"query": "python loops"}})
    assert len(tracer.reports) == 1

    tracer.clear()

    assert tracer.reports == []


def test_failed_run_leaves_no_stale_state(tracer, store):
    from haystack import component

    @component
    class FailingComponent:
        @component.output_types(documents=list)
        def run(self, query: str):
            raise RuntimeError("retriever exploded")

    pipe = Pipeline()
    pipe.add_component("retriever", FailingComponent())
    from haystack.core.errors import PipelineRuntimeError

    with pytest.raises(PipelineRuntimeError, match="retriever exploded"), tracer.use_correlation_id("request-123"):
        pipe.run({"retriever": {"query": "python loops"}})

    # No report for the failed span, and the next run is unaffected.
    assert tracer.reports == []
    _bm25_pipeline(store).run({"retriever": {"query": "python loops"}})
    assert len(tracer.reports) == 1
    assert tracer.reports[0]["correlation_id"] != "request-123"


@pytest.mark.asyncio
async def test_concurrent_async_runs_keep_correlation_ids_isolated(tracer, store):
    pipe = _bm25_pipeline(store)

    async def run_with_id(correlation_id):
        with tracer.use_correlation_id(correlation_id):
            for _ in range(5):
                await pipe.run_async({"retriever": {"query": "python loops"}})

    await asyncio.gather(*(run_with_id(f"async-{index}") for index in range(4)))

    assert len(tracer.reports) == 20
    assert {report["correlation_id"] for report in tracer.reports} == {f"async-{index}" for index in range(4)}
    # Context cleaned up after all tasks finish: next run gets a fresh uuid.
    pipe.run({"retriever": {"query": "python loops"}})
    assert not tracer.reports[-1]["correlation_id"].startswith("async-")


@pytest.mark.asyncio
async def test_correlation_id_propagates_across_thread_boundary(tracer, store):
    pipe = _bm25_pipeline(store)
    with tracer.use_correlation_id("request-thread"):
        # Pipeline.run_async falls back to asyncio.to_thread for sync components;
        # contextvars must propagate into that worker thread.
        await pipe.run_async({"retriever": {"query": "python loops"}})
        await asyncio.to_thread(pipe.run, {"retriever": {"query": "python loops"}})

    assert [report["correlation_id"] for report in tracer.reports] == ["request-thread", "request-thread"]


def test_nested_correlation_id_restores_outer(tracer, store):
    pipe = _bm25_pipeline(store)
    with tracer.use_correlation_id("outer"):
        pipe.run({"retriever": {"query": "python loops"}})
        with tracer.use_correlation_id("inner"):
            pipe.run({"retriever": {"query": "python loops"}})
        pipe.run({"retriever": {"query": "python loops"}})

    assert [report["correlation_id"] for report in tracer.reports] == ["outer", "inner", "outer"]


@pytest.mark.asyncio
async def test_async_failure_cleans_up_correlation_id(tracer, store):
    pipe = _bm25_pipeline(store)
    with pytest.raises(RuntimeError, match="boom"), tracer.use_correlation_id("request-123"):
        await pipe.run_async({"retriever": {"query": "python loops"}})
        raise RuntimeError("boom")
    await pipe.run_async({"retriever": {"query": "python loops"}})

    assert tracer.reports[0]["correlation_id"] == "request-123"
    assert tracer.reports[1]["correlation_id"] != "request-123"
    assert tracer.current_span() is None


def test_standalone_component_span_gets_correlation_id(tracer, store):
    # A retriever span outside any pipeline run still gets a non-null id:
    # caller-supplied when set, generated uuid otherwise.
    from haystack.dataclasses import Document as Doc

    for supplied in ("request-standalone", None):
        context = tracer.use_correlation_id(supplied) if supplied else contextlib.nullcontext()
        with context, tracer.trace("haystack.component.run") as span:
            span.set_tag("haystack.component.name", "retriever")
            span.set_tag("haystack.component.type", "InMemoryBM25Retriever")
            span.set_content_tag("haystack.component.input", {"query": "python"})
            span.set_content_tag("haystack.component.output", {"documents": [Doc(id="d1", content="x")]})

    assert tracer.reports[0]["correlation_id"] == "request-standalone"
    assert tracer.reports[1]["correlation_id"] not in (None, "request-standalone")
