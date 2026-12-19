# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import contextvars
import json
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from typing import Any

from haystack.tracing.tracer import Span, Tracer

_COMPONENT_INPUT = "haystack.component.input"
_COMPONENT_OUTPUT = "haystack.component.output"
_COMPONENT_NAME = "haystack.component.name"
_COMPONENT_TYPE = "haystack.component.type"
_PIPELINE_RUN = "haystack.pipeline.run"
_COMPONENT_RUN = "haystack.component.run"

_DEFAULT_MAX_REPORTS = 1000


class RetrievalReportSpan(Span):
    """
    A span that captures component input/output tags for projection.

    The captured input/output are held only for the life of the span. On close, the tracer projects them to a
    retrieval report (or drops them, for non-retriever components) and clears the references, so document content
    is not retained in the span afterwards.
    """

    def __init__(
        self, operation_name: str, tags: dict[str, Any] | None = None, parent_span: Span | None = None
    ) -> None:
        self.operation_name = operation_name
        self.tags: dict[str, Any] = dict(tags or {})
        self.parent_span = parent_span
        self._input: Any = None
        self._output: Any = None

    def set_tag(self, key: str, value: Any) -> None:
        """Record a span tag."""
        self.tags[key] = value

    def set_content_tag(self, key: str, value: Any) -> None:
        """
        Capture component input/output tags for later projection.

        Overriding ``set_content_tag`` is the extension point documented on :class:`Span` for custom tracers that
        need content tags without an external tracing backend. Only document ids, scores, and ranks are projected
        into the report; content, ``meta``, and embeddings are discarded when the span closes.
        """
        if key == _COMPONENT_INPUT:
            self._input = value
        elif key == _COMPONENT_OUTPUT:
            self._output = value
        else:
            self.set_tag(key, value)


class RetrievalReportTracer(Tracer):
    """
    Opt-in tracer that produces structured, in-process retrieval reports.

    Enable it with ``haystack.tracing.enable_tracing(tracer)`` and disable it with
    ``haystack.tracing.disable_tracing()``; when tracing is disabled, no reports are produced and pipeline output
    is unchanged. For every retriever component span (a ``haystack.component.run`` span whose output contains a
    ``documents`` list), the tracer records the query, the retriever name and type, the runtime ``top_k`` (``None``
    when it was not passed at runtime), the retrieved documents projected to ``id``/``score``/``rank`` only, and
    the span latency timed by the tracer itself. Document content, ``meta``, and embeddings are never retained.

    Reports from one pipeline run share a ``correlation_id``. Callers can supply their own opaque id (for example,
    a request id) with :meth:`use_correlation_id` so a report can be joined to their own logs after a poor answer
    is noticed; otherwise the tracer generates a uuid per pipeline-run span. The id is retrieval-internal only: it
    never appears in ``Pipeline.run`` output, and this tracer creates no pipeline-run record.

    Retention is bounded: at most ``max_reports`` reports are kept, oldest first out. The collector is in-process
    only and is not a database, so retrieve reports promptly with :attr:`reports` or :meth:`to_json`.

    :param max_reports:
        Maximum number of reports retained. Must be a positive integer.
    """

    def __init__(self, max_reports: int = _DEFAULT_MAX_REPORTS) -> None:
        if not isinstance(max_reports, int) or isinstance(max_reports, bool) or max_reports < 1:
            raise ValueError(f"max_reports must be a positive integer, got {max_reports!r}.")
        self.max_reports = max_reports
        self._lock = threading.Lock()
        self._reports: deque[dict[str, Any]] = deque(maxlen=max_reports)
        self._correlation_ids: dict[int, str] = {}
        # Tracer-owned contextvar: each execution context (thread or asyncio task) sees its own caller-supplied id,
        # which is what isolates concurrent pipeline runs from each other.
        self._correlation_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "haystack_retrieval_report_correlation_id", default=None
        )
        self._span_stack_var: contextvars.ContextVar[tuple[RetrievalReportSpan, ...]] = contextvars.ContextVar(
            "haystack_retrieval_report_span_stack", default=()
        )

    @property
    def reports(self) -> list[dict[str, Any]]:
        """Return a copy of the retrieval reports collected so far, oldest first."""
        with self._lock:
            return list(self._reports)

    def to_json(self) -> str:
        """Render the collected reports as JSON."""
        return json.dumps(self.reports, indent=2)

    def clear(self) -> None:
        """Drop all collected reports."""
        with self._lock:
            self._reports.clear()

    @contextlib.contextmanager
    def use_correlation_id(self, correlation_id: str) -> Iterator[None]:
        """
        Supply the correlation id for pipeline runs started inside this context.

        The id is treated as opaque; use an opaque request id, not a user identifier. The previous value is
        restored when the context exits, including on error, so the id cannot leak into a later run.

        :param correlation_id:
            A non-empty string identifying the run in the caller's own logs.
        """
        if not isinstance(correlation_id, str) or not correlation_id:
            raise ValueError(f"correlation_id must be a non-empty string, got {correlation_id!r}.")
        token = self._correlation_id_var.set(correlation_id)
        try:
            yield
        finally:
            self._correlation_id_var.reset(token)

    def current_span(self) -> Span | None:
        """Return the innermost open span in this context, or None."""
        stack = self._span_stack_var.get()
        return stack[-1] if stack else None

    def _correlation_id_for(self, span: Span | None) -> str | None:
        """Walk up the parent chain to the enclosing pipeline run span."""
        seen: set[int] = set()
        current: Span | None = span
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            with self._lock:
                correlation_id = self._correlation_ids.get(id(current))
            if correlation_id is not None:
                return correlation_id
            current = getattr(current, "parent_span", None)
        return None

    def _project_report(self, span: RetrievalReportSpan, latency_ms: float) -> dict[str, Any] | None:
        """Project a closed component span to a retrieval report, or None for non-retriever spans."""
        if span.operation_name != _COMPONENT_RUN or not isinstance(span._output, dict):
            return None
        documents = span._output.get("documents")
        if not isinstance(documents, list):
            return None
        input_data = span._input if isinstance(span._input, dict) else {}
        return {
            # Pipeline-run id if nested in one; otherwise caller-supplied id, else a generated uuid, so a report
            # never carries a null correlation id.
            "correlation_id": self._correlation_id_for(span.parent_span)
            or self._correlation_id_var.get()
            or str(uuid.uuid4()),
            "query": input_data.get("query"),
            "retriever_name": span.tags.get(_COMPONENT_NAME),
            "retriever_type": span.tags.get(_COMPONENT_TYPE),
            "top_k": input_data.get("top_k"),
            "documents": [
                {"id": getattr(doc, "id", None), "score": getattr(doc, "score", None), "rank": index + 1}
                for index, doc in enumerate(documents)
            ],
            "latency_ms": latency_ms,
        }

    @contextlib.contextmanager
    def trace(
        self, operation_name: str, tags: dict[str, Any] | None = None, parent_span: Span | None = None
    ) -> Iterator[Span]:
        """Create a span, time it, and project retriever spans to reports on close."""
        span = RetrievalReportSpan(operation_name, tags, parent_span)
        started = time.perf_counter()
        is_pipeline_run = operation_name == _PIPELINE_RUN
        if is_pipeline_run:
            # Explicit caller-supplied id first; generated uuid only as the fallback.
            correlation_id = self._correlation_id_var.get() or str(uuid.uuid4())
            with self._lock:
                self._correlation_ids[id(span)] = correlation_id
        token = self._span_stack_var.set((*self._span_stack_var.get(), span))
        try:
            yield span
        finally:
            latency_ms = (time.perf_counter() - started) * 1000.0
            try:
                report = self._project_report(span, latency_ms)
            finally:
                # Discard captured content, even for retriever spans and even when the traced block raised: only the
                # projected report (ids/scores/ranks) is retained, and no per-run state survives the span.
                span._input = None
                span._output = None
                self._span_stack_var.reset(token)
                if is_pipeline_run:
                    with self._lock:
                        self._correlation_ids.pop(id(span), None)
            if report is not None:
                with self._lock:
                    self._reports.append(report)
