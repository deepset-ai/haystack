# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import math
from datetime import UTC, datetime, timedelta
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.document_stores.types import DocumentStore
from haystack.errors import FilterError
from haystack.utils.async_utils import _call_with_async_fallback


@component
class CacheChecker:
    """
    Checks for the presence of documents in a Document Store based on a specified field in each document's metadata.

    If matching fresh documents are found, they are returned as "hits".
    If no matching documents are found, or all matching documents have expired,
    the items are returned as "misses".

    ### Usage example

    ```python
    from haystack import Document
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    from haystack.components.caching.cache_checker import CacheChecker

    docstore = InMemoryDocumentStore()
    documents = [
        Document(content="doc1", meta={"url": "https://example.com/1"}),
        Document(content="doc2", meta={"url": "https://example.com/2"}),
        Document(content="doc3", meta={"url": "https://example.com/1"}),
        Document(content="doc4", meta={"url": "https://example.com/2"}),
    ]
    docstore.write_documents(documents)
    checker = CacheChecker(docstore, cache_field="meta.url")
    results = checker.run(items=["https://example.com/1", "https://example.com/5"])
    assert results == {"hits": [documents[0], documents[2]], "misses": ["https://example.com/5"]}
    ```
    """

    def __init__(
        self,
        document_store: DocumentStore,
        cache_field: str,
        *,
        ttl: float | timedelta | None = None,
        time_field: str = "cached_at",
    ) -> None:
        """
        Creates a CacheChecker component.

        :param document_store:
            Document Store to check for the presence of specific documents.
        :param cache_field:
            Name of the document's metadata field
            to check for cache hits.
        :param ttl:
            Time-to-live for cache entries, as a `timedelta` or a number of seconds. Must be positive,
            otherwise a `ValueError` is raised.
            If set, a matching document only counts as a hit if the timestamp in `time_field` is not older than `ttl`.
            Documents with a missing, expired or future timestamp are returned as misses.
            If `None`, cache entries never expire.
        :param time_field:
            Name of the document's metadata field holding the cache timestamp (a `meta.` prefix is ignored).
            Must contain a `datetime` or an ISO 8601 string when `ttl` is set.
            Timezone-aware values are recommended. Naive timestamps are interpreted in the local timezone.
            Malformed values raise a `FilterError` and stop the whole `run()` / `run_async()` call.
        """
        if ttl is not None:
            if isinstance(ttl, bool):
                raise ValueError("ttl must be None, a positive number of seconds, or a positive timedelta.")

            if isinstance(ttl, (int, float)):
                if not math.isfinite(ttl) or ttl <= 0:
                    raise ValueError("ttl must be a positive number of seconds.")

                ttl = timedelta(seconds=ttl)

            elif isinstance(ttl, timedelta):
                if ttl <= timedelta(0):
                    raise ValueError("ttl must be a positive timedelta.")

            else:
                raise ValueError("ttl must be None, a positive number of seconds, or a positive timedelta.")

        self.document_store = document_store
        self.cache_field = cache_field
        self.ttl = ttl
        self.time_field = time_field.removeprefix("meta.")

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            document_store=self.document_store,
            cache_field=self.cache_field,
            ttl=self.ttl.total_seconds() if self.ttl is not None else None,
            time_field=self.time_field,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheChecker":
        """
        Deserialize the component from a dictionary.

        :param data:
            Dictionary containing the component type and initialization parameters.
        :returns:
            A CacheChecker instance reconstructed from the dictionary.
        """

        return default_from_dict(cls, data)

    def _build_filters(self, item: Any) -> dict[str, Any]:
        return {"field": self.cache_field, "operator": "==", "value": item}

    def _parse_cache_timestamp(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            timestamp = value
        elif isinstance(value, str):
            try:
                timestamp = datetime.fromisoformat(value)
            except ValueError as exc:
                raise FilterError(f"Invalid cache timestamp: {value!r}") from exc
        else:
            raise FilterError(f"Cache timestamp must be a datetime or ISO 8601 string, got {type(value).__name__}.")

        # Naive values are local wall-clock times. Attaching UTC would make a just-written
        # datetime.now() look like a future timestamp in timezones ahead of UTC.
        if timestamp.tzinfo is None:
            timestamp = timestamp.astimezone()
        return timestamp.astimezone(UTC)

    def _fresh_documents(self, documents: list[Document], now: datetime | None) -> list[Document]:
        if self.ttl is None:
            return documents
        if now is None:
            now = datetime.now(UTC)

        cutoff = now - self.ttl
        fresh: list[Document] = []
        for document in documents:
            value = document.meta.get(self.time_field)
            if value is None:
                continue
            timestamp = self._parse_cache_timestamp(value)
            if cutoff <= timestamp <= now:
                fresh.append(document)
        return fresh

    @component.output_types(hits=list[Document], misses=list)
    def run(self, items: list[Any]) -> dict[str, Any]:
        """
        Checks if any document associated with the specified cache field is already present in the store.

        :param items:
            Values to be checked against the cache field.
        :return:
            A dictionary with two keys:
            - `hits` - Documents matching the requested items and satisfying the TTL filter, if configured.
            - `misses` - Items with no matching documents or whose matching documents are all expired.
            A malformed cache timestamp raises a `FilterError` and no hits or misses are returned.
        """
        found_documents = []
        misses = []
        now = datetime.now(UTC) if self.ttl is not None else None
        for item in items:
            found = self._fresh_documents(self.document_store.filter_documents(filters=self._build_filters(item)), now)
            if found:
                found_documents.extend(found)
            else:
                misses.append(item)

        return {"hits": found_documents, "misses": misses}

    @component.output_types(hits=list[Document], misses=list)
    async def run_async(self, items: list[Any]) -> dict[str, Any]:
        """
        Asynchronously checks if any document associated with the specified cache field is already present in the store.

        :param items:
            Values to be checked against the cache field.
        :return:
            A dictionary with two keys:
            - `hits` - Documents matching the requested items and satisfying the TTL filter, if configured.
            - `misses` - Items with no matching documents or whose matching documents are all expired.
            A malformed cache timestamp raises a `FilterError` and no hits or misses are returned.
        """
        found_documents = []
        misses = []
        now = datetime.now(UTC) if self.ttl is not None else None

        for item in items:
            found = self._fresh_documents(
                await _call_with_async_fallback(
                    self.document_store, "filter_documents", filters=self._build_filters(item)
                ),
                now,
            )
            if found:
                found_documents.extend(found)
            else:
                misses.append(item)

        return {"hits": found_documents, "misses": misses}

    def close(self) -> None:
        """
        Release the synchronous resources of the underlying Document Store.
        """
        if hasattr(self.document_store, "close"):
            self.document_store.close()

    async def close_async(self) -> None:
        """
        Release the asynchronous resources of the underlying Document Store.
        """
        if hasattr(self.document_store, "close_async"):
            await self.document_store.close_async()
