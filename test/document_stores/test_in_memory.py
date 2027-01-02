# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import json
import logging
import math
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event
from typing import Literal, cast
from unittest.mock import patch

import pytest

from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.in_memory import document_store as in_memory_module
from haystack.document_stores.in_memory.document_store import _DEFAULT_BM25_TOKENIZATION_REGEX
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.document_store import (
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    DocumentStoreBaseExtendedTests,
    DocumentStoreBaseTests,
    FilterableDocsFixtureMixin,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldUniqueValuesTest,
)
from haystack.testing.document_store_async import (
    CountDocumentsAsyncTest,
    CountDocumentsByFilterAsyncTest,
    CountUniqueMetadataByFilterAsyncTest,
    DeleteAllAsyncTest,
    DeleteByFilterAsyncTest,
    DeleteDocumentsAsyncTest,
    FilterDocumentsAsyncTest,
    GetMetadataFieldMinMaxAsyncTest,
    GetMetadataFieldsInfoAsyncTest,
    GetMetadataFieldUniqueValuesAsyncTest,
    UpdateByFilterAsyncTest,
    WriteDocumentsAsyncTest,
)


@pytest.fixture
def paused_text() -> tuple[str, Event, Event]:
    # Pause a real write during content normalization without replacing any document-store methods.
    tokenizing, resume = Event(), Event()

    class PausedText(str):
        __slots__ = ()

        def lower(self) -> str:
            tokenizing.set()
            assert resume.wait(timeout=5)
            return super().lower()

    return PausedText("alpha"), tokenizing, resume


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("operation", ["overwrite", "delete", "clear"])
def test_concurrent_mutations_keep_bm25_consistent(
    shared: bool, operation: Literal["overwrite", "delete", "clear"], paused_text: tuple[str, Event, Event]
) -> None:
    content, tokenizing, resume = paused_text
    first_store = InMemoryDocumentStore(shared=shared)
    second_store = InMemoryDocumentStore(index=first_store.index) if shared else first_store
    fresh_store = InMemoryDocumentStore(shared=False)

    def mutate() -> None:
        if operation == "overwrite":
            second_store.write_documents([Document(id="same", content="beta")], policy=DuplicatePolicy.OVERWRITE)
        elif operation == "delete":
            second_store.delete_documents(["same"])
        else:
            second_store.delete_all_documents()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                first_store.write_documents, [Document(id="same", content=content)], DuplicatePolicy.OVERWRITE
            )
            try:
                assert tokenizing.wait(timeout=5)
                second = executor.submit(mutate)
                wait([second], timeout=0.2)
            finally:
                resume.set()
            assert first.result(timeout=5) == 1
            second.result(timeout=5)

        if operation != "overwrite":
            assert first_store.filter_documents() == []
            first_store.write_documents([Document(id="replacement", content="beta")])

        current = first_store.filter_documents()
        fresh_store.write_documents(current)
        expected_scores = {doc.id: doc.score for doc in fresh_store.bm25_retrieval(query="beta")}

        for store in (first_store, second_store):
            assert [doc.content for doc in store.filter_documents()] == ["beta"]
            assert {doc.id: doc.score for doc in store.bm25_retrieval(query="beta")} == pytest.approx(expected_scores)
    finally:
        first_store.shutdown()
        second_store.shutdown()
        fresh_store.shutdown()


@pytest.mark.parametrize("shared", [False, True])
def test_bm25_read_waits_for_complete_document_write(shared: bool, paused_text: tuple[str, Event, Event]) -> None:
    content, tokenizing, resume = paused_text
    writer = InMemoryDocumentStore(shared=shared)
    reader = InMemoryDocumentStore(index=writer.index) if shared else writer
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            write = executor.submit(writer.write_documents, [Document(id="same", content=content)])
            try:
                assert tokenizing.wait(timeout=5)
                read = executor.submit(reader.bm25_retrieval, "alpha")
                wait([read], timeout=0.2)
            finally:
                resume.set()
            assert write.result(timeout=5) == 1
            assert [(doc.id, doc.content) for doc in read.result(timeout=5)] == [("same", "alpha")]
    finally:
        writer.shutdown()
        reader.shutdown()


def test_reads_wait_for_complete_document_write(paused_text: tuple[str, Event, Event], tmp_path: Path) -> None:
    content, tokenizing, resume = paused_text
    store = InMemoryDocumentStore(shared=False)
    store.write_documents([Document(id="old", content="beta", meta={"kind": "a", "n": 1}, embedding=[0.1, 0.2])])
    filters = {"field": "meta.kind", "operator": "==", "value": "a"}
    readers = {
        "count_documents": store.count_documents,
        "filter_documents": lambda: store.filter_documents(filters=filters),
        "embedding_retrieval": lambda: store.embedding_retrieval(query_embedding=[0.1, 0.2], filters=filters),
        "count_documents_by_filter": lambda: store.count_documents_by_filter(filters=filters),
        "count_unique_metadata_by_filter": lambda: store.count_unique_metadata_by_filter(
            filters=filters, metadata_fields=["kind"]
        ),
        "get_metadata_fields_info": store.get_metadata_fields_info,
        "get_metadata_field_min_max": lambda: store.get_metadata_field_min_max(metadata_field="n"),
        "get_metadata_field_unique_values": lambda: store.get_metadata_field_unique_values(metadata_field="kind"),
        "save_to_disk": lambda: store.save_to_disk(str(tmp_path / "store.json")),
    }
    try:
        with ThreadPoolExecutor(max_workers=len(readers) + 1) as executor:
            write = executor.submit(
                store.write_documents,
                [Document(id="new", content=content, meta={"kind": "a", "n": 2}, embedding=[0.1, 0.2])],
            )
            try:
                assert tokenizing.wait(timeout=5)
                reads = {name: executor.submit(reader) for name, reader in readers.items()}
                wait(reads.values(), timeout=0.2)
                finished_during_write = [name for name, read in reads.items() if read.done()]
            finally:
                resume.set()
            assert write.result(timeout=5) == 1
            assert finished_during_write == []
            for read in reads.values():
                read.result(timeout=5)
            assert reads["count_documents"].result() == 2
            assert reads["count_documents_by_filter"].result() == 2
    finally:
        store.shutdown()


@pytest.mark.asyncio
async def test_count_documents_async_waits_for_complete_document_write(paused_text: tuple[str, Event, Event]) -> None:
    content, tokenizing, resume = paused_text
    with ThreadPoolExecutor(max_workers=2) as executor:
        store = InMemoryDocumentStore(shared=False, async_executor=executor)
        store.write_documents([Document(id="old", content="beta")])
        try:
            write = executor.submit(store.write_documents, [Document(id="new", content=content)])
            try:
                assert await asyncio.to_thread(tokenizing.wait, 5)
                read = asyncio.create_task(store.count_documents_async())
                await asyncio.wait([read], timeout=0.2)
                finished_during_write = read.done()
            finally:
                resume.set()
            assert write.result(timeout=5) == 1
            assert finished_during_write is False
            assert await read == 2
        finally:
            store.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True])
async def test_concurrent_async_overwrites_keep_bm25_consistent(
    shared: bool, paused_text: tuple[str, Event, Event]
) -> None:
    content, tokenizing, resume = paused_text
    with ThreadPoolExecutor(max_workers=2) as executor:
        first_store = InMemoryDocumentStore(shared=shared, async_executor=executor)
        second_store = InMemoryDocumentStore(index=first_store.index) if shared else first_store
        try:
            first = asyncio.create_task(
                first_store.write_documents_async(
                    [Document(id="same", content=content)], policy=DuplicatePolicy.OVERWRITE
                )
            )
            try:
                assert await asyncio.to_thread(tokenizing.wait, 5)
                second = asyncio.create_task(
                    second_store.write_documents_async(
                        [Document(id="same", content="beta")], policy=DuplicatePolicy.OVERWRITE
                    )
                )
                await asyncio.wait([second], timeout=0.2)
            finally:
                resume.set()
            assert await asyncio.gather(first, second) == [1, 1]
            result = await first_store.bm25_retrieval_async(query="beta")
            assert [(doc.id, doc.content) for doc in result] == [("same", "beta")]
        finally:
            first_store.shutdown()
            second_store.shutdown()


@pytest.mark.parametrize("shared", [False, True])
def test_independent_indexes_do_not_block_each_other(shared: bool, paused_text: tuple[str, Event, Event]) -> None:
    content, tokenizing, resume = paused_text
    first_store = InMemoryDocumentStore(shared=shared)
    second_store = InMemoryDocumentStore() if shared else InMemoryDocumentStore(index=first_store.index, shared=False)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(first_store.write_documents, [Document(id="same", content=content)])
            try:
                assert tokenizing.wait(timeout=5)
                second = executor.submit(second_store.write_documents, [Document(id="same", content="beta")])
                assert second.result(timeout=2) == 1
                assert [doc.content for doc in second_store.bm25_retrieval(query="beta")] == ["beta"]
            finally:
                resume.set()
            assert first.result(timeout=5) == 1
    finally:
        first_store.shutdown()
        second_store.shutdown()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("operation", ["delete", "update"])
def test_filter_mutation_does_not_clobber_a_concurrent_overwrite(
    shared: bool, operation: Literal["delete", "update"]
) -> None:
    store = InMemoryDocumentStore(shared=shared)
    other = InMemoryDocumentStore(index=store.index) if shared else store
    store.write_documents([Document(id="same", content="alpha", meta={"kind": "old"})])
    matching, resume = Event(), Event()
    original_matches = in_memory_module.document_matches_filter

    def paused_matches(**kwargs):
        matching.set()
        assert resume.wait(timeout=5)
        return original_matches(**kwargs)

    def mutate() -> int:
        filters = {"field": "meta.kind", "operator": "==", "value": "old"}
        if operation == "delete":
            return store.delete_by_filter(filters=filters)
        return store.update_by_filter(filters=filters, meta={"updated": True})

    try:
        with patch.object(in_memory_module, "document_matches_filter", paused_matches):
            with ThreadPoolExecutor(max_workers=2) as executor:
                mutation = executor.submit(mutate)
                try:
                    assert matching.wait(timeout=5)
                    overwrite = executor.submit(
                        other.write_documents,
                        [Document(id="same", content="beta", meta={"kind": "new"})],
                        DuplicatePolicy.OVERWRITE,
                    )
                    wait([overwrite], timeout=0.2)
                finally:
                    resume.set()
                assert mutation.result(timeout=5) == 1
                assert overwrite.result(timeout=5) == 1

        assert [(doc.content, doc.meta) for doc in store.filter_documents()] == [("beta", {"kind": "new"})]
        assert [doc.content for doc in store.bm25_retrieval(query="beta")] == ["beta"]
    finally:
        store.shutdown()
        other.shutdown()


def test_update_by_filter_does_not_mutate_original_documents_or_other_stores() -> None:
    doc = Document(content="hello", meta={"status": "draft", "source": "test"})
    docs = [doc]

    store_a = InMemoryDocumentStore()
    store_b = InMemoryDocumentStore()

    try:
        store_a.write_documents(docs)
        store_b.write_documents(docs)

        updated_count = store_a.update_by_filter(
            filters={"field": "meta.status", "operator": "==", "value": "draft"}, meta={"status": "published"}
        )

        assert updated_count == 1
        assert store_a.filter_documents()[0].meta == {"status": "published", "source": "test"}
        assert doc.meta == {"status": "draft", "source": "test"}
        assert store_b.filter_documents()[0].meta == {"status": "draft", "source": "test"}
    finally:
        store_a.shutdown()
        store_b.shutdown()


@pytest.mark.parametrize("empty_snapshot", [False, True])
def test_load_from_disk_restores_snapshot(tmp_path: Path, empty_snapshot: bool) -> None:
    store = InMemoryDocumentStore(shared=True)
    saved_documents = (
        [] if empty_snapshot else [Document(id="first", content="alpha beta"), Document(id="second", content="gamma")]
    )
    store.write_documents(saved_documents)
    path = str(tmp_path / "snapshot.json")
    store.save_to_disk(path)

    store.write_documents(
        [Document(id="first", content="changed"), Document(id="later", content="beta beta delta")],
        policy=DuplicatePolicy.OVERWRITE,
    )
    store.delete_documents(["second"])
    loaded = InMemoryDocumentStore.load_from_disk(path)

    assert loaded.filter_documents() == saved_documents
    reference = InMemoryDocumentStore(shared=False)
    reference.write_documents(saved_documents)
    for query in ("alpha", "beta", "gamma", "delta"):
        assert loaded.bm25_retrieval(query) == reference.bm25_retrieval(query)
    assert store.filter_documents() == saved_documents
    assert store.bm25_retrieval("beta") == reference.bm25_retrieval("beta")


def test_load_from_disk_rejects_invalid_documents_before_replacing_shared_index(tmp_path: Path) -> None:
    store = InMemoryDocumentStore(shared=True)
    documents = [Document(id="current", content="keep this document")]
    store.write_documents(documents)
    path = tmp_path / "snapshot.json"
    store.save_to_disk(str(path))
    data = json.loads(path.read_text())
    data["documents"] = [{"id": "valid", "content": "snapshot"}, {"id": "invalid", "content": 1}]
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="The `content` field must be a string or None\\."):
        InMemoryDocumentStore.load_from_disk(str(path))

    assert store.filter_documents() == documents
    assert [doc.id for doc in store.bm25_retrieval("keep")] == ["current"]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("operation", ["delete", "overwrite"])
def test_bm25_okapi_removing_all_tokens_keeps_empty_documents_searchable(
    shared: bool, operation: Literal["delete", "overwrite"]
) -> None:
    writer = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", shared=shared)
    reader = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", index=writer.index) if shared else writer
    reference = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", shared=False)
    documents = [Document(id=str(i), content="word " * length) for i, length in enumerate([5, 4, 5, 5, 5, 5])]
    expected_ids = {"empty"}

    try:
        writer.write_documents(documents=[*documents, Document(id="empty", content="")])
        if operation == "delete":
            writer.delete_documents(document_ids=[doc.id for doc in documents])
        else:
            writer.write_documents(
                documents=[Document(id=doc.id, content="") for doc in documents], policy=DuplicatePolicy.OVERWRITE
            )
            expected_ids.update(doc.id for doc in documents)

        results = reader.bm25_retrieval(query="word")
        assert {doc.id: doc.score for doc in results} == dict.fromkeys(expected_ids, 0.0)

        writer.write_documents(
            documents=[Document(id="new", content="word word extra"), Document(id="other", content="extra")]
        )
        reference.write_documents(documents=writer.filter_documents())
        expected_scores = {doc.id: doc.score for doc in reference.bm25_retrieval(query="word")}
        assert {doc.id: doc.score for doc in reader.bm25_retrieval(query="word")} == pytest.approx(expected_scores)
    finally:
        writer.shutdown()
        reader.shutdown()
        reference.shutdown()


class TestMemoryDocumentStore(
    DocumentStoreBaseExtendedTests,
    UpdateByFilterAsyncTest,
    CountDocumentsByFilterAsyncTest,
    CountDocumentsAsyncTest,
    WriteDocumentsAsyncTest,
    DeleteAllAsyncTest,
    DeleteByFilterAsyncTest,
    DeleteDocumentsAsyncTest,
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterAsyncTest,
    CountUniqueMetadataByFilterTest,
    FilterDocumentsAsyncTest,
    FilterableDocsFixtureMixin,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldsInfoAsyncTest,
    GetMetadataFieldMinMaxAsyncTest,
    GetMetadataFieldUniqueValuesAsyncTest,
):
    """
    Test InMemoryDocumentStore's specific features
    """

    @pytest.fixture
    def tmp_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield tmp_dir

    @pytest.fixture
    def document_store(self):
        store = InMemoryDocumentStore(bm25_algorithm="BM25L")
        yield store
        store.shutdown()

    @pytest.fixture
    def cosine_document_store(self):
        store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        yield store
        store.shutdown()

    @pytest.fixture
    def documents_with_composite_metadata(self) -> list[Document]:
        return [
            Document(
                id="1",
                content="Document 1",
                meta={"tags": ["news", "ai"], "source": {"section": {"id": 1}, "type": "docs"}},
            ),
            Document(
                id="2",
                content="Document 2",
                meta={"tags": ["news", "ai"], "source": {"type": "docs", "section": {"id": 1}}},
            ),
            Document(
                id="3",
                content="Document 3",
                meta={"tags": ["ai", "news"], "source": {"section": {"id": 1}, "type": "docs"}},
            ),
            Document(
                id="4", content="Document 4", meta={"tags": ["news"], "source": {"section": {"id": 2}, "type": "docs"}}
            ),
        ]

    def test_filter_documents_date_equality_with_equivalent_iso_formats(
        self, document_store: InMemoryDocumentStore
    ) -> None:
        # Deliberately kept here rather than in the shared FilterDocumentsTest suite: normalizing ISO dates
        # for '==' is specific to document_matches_filter, while the integrations hand equality straight to
        # their backend. Promoting this to the shared suite would break every document store integration.
        docs = [Document(id="1", content="doc", meta={"date": "2025-02-03T12:45:46Z"})]
        document_store.write_documents(docs)

        equal_result = document_store.filter_documents(
            filters={"field": "meta.date", "operator": "==", "value": "2025-02-03T12:45:46+00:00"}
        )
        in_result = document_store.filter_documents(
            filters={"field": "meta.date", "operator": "in", "value": ["2025-02-03T12:45:46+00:00"]}
        )

        self.assert_documents_are_equal(equal_result, docs)
        self.assert_documents_are_equal(in_result, docs)

    def test_filter_documents_with_strict_datetime_comparison(self) -> None:
        store = InMemoryDocumentStore(strict_datetime_comparison=True)
        document = Document(content="doc", meta={"date": "2025-02-03T12:45:46Z"})
        store.write_documents([document])

        result = store.filter_documents(filters={"field": "meta.date", "operator": ">=", "value": "2025-02-01"})

        assert result == []
        store.shutdown()

    def test_to_dict(self, in_memory_doc_store):
        data = in_memory_doc_store.to_dict()
        assert data == {
            "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
            "init_parameters": {
                "bm25_tokenization_regex": _DEFAULT_BM25_TOKENIZATION_REGEX,
                "bm25_algorithm": "BM25L",
                "bm25_parameters": {},
                "embedding_similarity_function": "dot_product",
                "index": in_memory_doc_store.index,
                "shared": True,
                "return_embedding": True,
                "strict_datetime_comparison": False,
            },
        }

    def test_to_dict_with_custom_init_parameters(self):
        store = InMemoryDocumentStore(
            bm25_tokenization_regex="custom_regex",
            bm25_algorithm="BM25Plus",
            bm25_parameters={"key": "value"},
            embedding_similarity_function="cosine",
            index="my_cool_index",
            return_embedding=True,
            strict_datetime_comparison=True,
        )
        data = store.to_dict()
        assert data == {
            "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
            "init_parameters": {
                "bm25_tokenization_regex": "custom_regex",
                "bm25_algorithm": "BM25Plus",
                "bm25_parameters": {"key": "value"},
                "embedding_similarity_function": "cosine",
                "index": "my_cool_index",
                "shared": True,
                "return_embedding": True,
                "strict_datetime_comparison": True,
            },
        }

    @patch("haystack.document_stores.in_memory.document_store.re")
    def test_from_dict(self, mock_regex):
        data = {
            "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
            "init_parameters": {
                "bm25_tokenization_regex": "custom_regex",
                "bm25_algorithm": "BM25Plus",
                "bm25_parameters": {"key": "value"},
                "index": "my_cool_index",
            },
        }
        store = InMemoryDocumentStore.from_dict(data)
        mock_regex.compile.assert_called_with("custom_regex")
        assert store.tokenizer is not None
        assert store.bm25_algorithm == "BM25Plus"
        assert store.bm25_parameters == {"key": "value"}
        assert store.index == "my_cool_index"

    def test_save_to_disk_and_load_from_disk(self, in_memory_doc_store: InMemoryDocumentStore, tmp_dir: str) -> None:
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        in_memory_doc_store.write_documents(docs)
        tmp_dir = tmp_dir + "/in_memory_doc_store.json"
        in_memory_doc_store.save_to_disk(tmp_dir)
        document_store_loaded = InMemoryDocumentStore.load_from_disk(tmp_dir)

        assert document_store_loaded.count_documents() == 2
        assert list(document_store_loaded.storage.values()) == docs
        assert document_store_loaded.to_dict() == in_memory_doc_store.to_dict()

    def test_save_to_disk_keeps_previous_snapshot_when_serialization_fails(
        self, in_memory_doc_store: InMemoryDocumentStore, tmp_dir: str
    ) -> None:
        path = Path(tmp_dir) / "store.json"
        in_memory_doc_store.write_documents([Document(content="saved")])
        in_memory_doc_store.save_to_disk(str(path))
        before = path.read_bytes()

        in_memory_doc_store.write_documents([Document(content="unserializable", meta={"value": object()})])
        with pytest.raises(TypeError, match="is not JSON serializable"):
            in_memory_doc_store.save_to_disk(str(path))

        assert path.read_bytes() == before

    def test_save_to_disk_and_load_from_disk_with_blob_and_sparse_embedding(
        self, in_memory_doc_store: InMemoryDocumentStore, tmp_dir: str
    ) -> None:
        doc = Document(
            content="document with binary data",
            blob=ByteStream(data=b"binary data", mime_type="image/png"),
            sparse_embedding=SparseEmbedding(indices=[0, 5], values=[0.1, 0.9]),
        )
        in_memory_doc_store.write_documents([doc])
        save_path = tmp_dir + "/in_memory_doc_store.json"
        in_memory_doc_store.save_to_disk(save_path)
        document_store_loaded = InMemoryDocumentStore.load_from_disk(save_path)

        loaded_doc = document_store_loaded.filter_documents()[0]
        assert isinstance(loaded_doc.blob, ByteStream)
        assert isinstance(loaded_doc.sparse_embedding, SparseEmbedding)
        assert loaded_doc == doc
        # The loaded store must be savable again
        document_store_loaded.save_to_disk(save_path)

    def test_invalid_bm25_algorithm(self):
        with pytest.raises(ValueError, match="BM25 algorithm 'invalid' is not supported"):
            InMemoryDocumentStore(bm25_algorithm="invalid")  # type: ignore[arg-type]

    def test_invalid_embedding_similarity_function(self):
        with pytest.raises(ValueError, match="Embedding similarity function 'Cosine' is not supported"):
            InMemoryDocumentStore(embedding_similarity_function="Cosine")  # type: ignore[arg-type]

    def test_write_documents(self, document_store):
        docs = [Document(id="1")]
        assert document_store.write_documents(docs) == 1
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents(docs)

    def test_bm25_retrieval(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method returns the correct document based on the input query.
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        document_store.write_documents(docs)
        results = document_store.bm25_retrieval(query="What languages?", top_k=1)
        assert len(results) == 1
        assert results[0].content == "Haystack supports multiple languages"

    def test_bm25_retrieval_with_empty_document_store(
        self, document_store: InMemoryDocumentStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        # Tests if the bm25_retrieval method correctly returns an empty list when there are no documents in the
        # DocumentStore.
        results = document_store.bm25_retrieval(query="How to test this?", top_k=2)
        assert len(results) == 0
        assert "No documents found for BM25 retrieval. Returning empty list." in caplog.text

    @pytest.mark.parametrize("bm25_algorithm", ["BM25Okapi", "BM25L", "BM25Plus"])
    def test_bm25_retrieval_with_tokenless_corpus(
        self, bm25_algorithm: Literal["BM25Okapi", "BM25L", "BM25Plus"]
    ) -> None:
        # Regression test for #11598: a corpus where every document has empty (but not None)
        # content must not raise ZeroDivisionError at query time.
        store = InMemoryDocumentStore(bm25_algorithm=bm25_algorithm)
        store.write_documents([Document(content="", meta={"i": 1}), Document(content="", meta={"i": 2})])
        results = store.bm25_retrieval(query="anything")
        if bm25_algorithm == "BM25Okapi":
            # Unscaled BM25Okapi keeps non-positive scores, so documents are returned with score 0.0.
            assert len(results) == 2
            assert all(doc.score == 0.0 for doc in results)
        else:
            # BM25L / BM25Plus filter out non-positive scores.
            assert results == []

    def test_bm25_okapi_retrieval_with_b_one_and_empty_document(self) -> None:
        # With b=1.0, an empty (tokenless) document in a non-empty corpus has doc_len=0 and freq_term=0,
        # so freq_norm collapses to 0 and must not raise ZeroDivisionError.
        store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", bm25_parameters={"b": 1.0}, shared=False)
        store.write_documents(
            [
                Document(id="1", content="Hello world"),
                Document(id="2", content="Goodbye moon"),
                Document(id="3", content=""),
            ]
        )
        results = store.bm25_retrieval(query="world")
        assert results[0].id == "1"
        assert results[0].score is not None and results[0].score > 0.0
        scores_by_id = {doc.id: doc.score for doc in results}
        assert scores_by_id["2"] == 0.0
        assert scores_by_id["3"] == 0.0
        store.shutdown()

    def test_bm25_okapi_retrieval_with_zero_k1(self) -> None:
        # With k1=0 (binary term-presence weighting), a non-matching document has freq_term=0 and freq_norm=0,
        # which must not raise ZeroDivisionError.
        store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", bm25_parameters={"k1": 0}, shared=False)
        store.write_documents(
            [
                Document(id="1", content="Hello world"),
                Document(id="2", content="Goodbye moon"),
                Document(id="3", content="Another document"),
            ]
        )
        results = store.bm25_retrieval(query="world")
        assert results[0].id == "1"
        assert results[0].score is not None and results[0].score > 0.0
        scores_by_id = {doc.id: doc.score for doc in results}
        assert scores_by_id["2"] == 0.0
        assert scores_by_id["3"] == 0.0
        store.shutdown()

    def test_bm25_retrieval_empty_query(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method returns a document when the query is an empty string.
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        document_store.write_documents(docs)
        with pytest.raises(ValueError, match="Query should be a non-empty string"):
            document_store.bm25_retrieval(query="", top_k=1)

    @pytest.mark.parametrize("top_k", [-1, -5])
    def test_bm25_retrieval_with_negative_top_k_raises(self, document_store: InMemoryDocumentStore, top_k: int) -> None:
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        document_store.write_documents(docs)
        with pytest.raises(ValueError, match="top_k must be greater than or equal to 0"):
            document_store.bm25_retrieval(query="world languages", top_k=top_k)

    def test_bm25_retrieval_with_different_top_k(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method correctly changes the number of returned documents
        # based on the top_k parameter.
        docs = [
            Document(content="Hello world"),
            Document(content="Haystack supports multiple languages"),
            Document(content="Python is a popular programming language"),
        ]
        document_store.write_documents(docs)

        # top_k = 2 (three documents match the query)
        results = document_store.bm25_retrieval(query="world languages Python", top_k=2)
        assert len(results) == 2

        # top_k = 3
        results = document_store.bm25_retrieval(query="world languages Python", top_k=3)
        assert len(results) == 3

    def test_bm25_plus_retrieval(self):
        doc_store = InMemoryDocumentStore(bm25_algorithm="BM25Plus")
        docs = [
            Document(content="Hello world"),
            Document(content="Haystack supports multiple languages"),
            Document(content="Python is a popular programming language"),
        ]
        doc_store.write_documents(docs)

        results = doc_store.bm25_retrieval(query="language", top_k=1)
        assert len(results) == 1
        assert results[0].content == "Python is a popular programming language"

    @pytest.mark.parametrize("bm25_algorithm", ["BM25L", "BM25Plus"])
    @pytest.mark.parametrize("scale_score", [False, True])
    def test_bm25_retrieval_skips_documents_without_query_terms(
        self, bm25_algorithm: Literal["BM25L", "BM25Plus"], scale_score: bool
    ) -> None:
        doc_store = InMemoryDocumentStore(bm25_algorithm=bm25_algorithm)
        doc_store.write_documents(
            [
                Document(id="apple", content="apple pie recipe"),
                Document(id="banana", content="banana bread recipe"),
                Document(id="cherry", content="cherry tart"),
            ]
        )

        results = doc_store.bm25_retrieval(query="apple", top_k=3, scale_score=scale_score)

        assert [doc.id for doc in results] == ["apple"]

    @pytest.mark.parametrize("bm25_algorithm", ["BM25L", "BM25Plus"])
    def test_bm25_missing_query_term_adds_no_score(self, bm25_algorithm: Literal["BM25L", "BM25Plus"]) -> None:
        doc_store = InMemoryDocumentStore(bm25_algorithm=bm25_algorithm)
        doc_store.write_documents(
            [
                Document(id="apple", content="apple pie recipe"),
                Document(id="banana", content="banana bread recipe"),
                Document(id="cherry", content="cherry tart"),
            ]
        )

        single_term = {doc.id: doc.score for doc in doc_store.bm25_retrieval(query="apple", top_k=3)}
        # "cherry" does not occur in the "apple" document, so it must not change that document's score
        two_terms = {doc.id: doc.score for doc in doc_store.bm25_retrieval(query="apple cherry", top_k=3)}

        assert two_terms["apple"] == pytest.approx(single_term["apple"])
        assert "banana" not in two_terms

    def test_bm25_retrieval_with_two_queries(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method returns different documents for different queries.
        docs = [
            Document(content="Javascript is a popular programming language"),
            Document(content="Java is a popular programming language"),
            Document(content="Python is a popular programming language"),
            Document(content="Ruby is a popular programming language"),
            Document(content="PHP is a popular programming language"),
        ]
        document_store.write_documents(docs)

        results = document_store.bm25_retrieval(query="Java", top_k=1)
        assert results[0].content == "Java is a popular programming language"

        results = document_store.bm25_retrieval(query="Python", top_k=1)
        assert results[0].content == "Python is a popular programming language"

    # Test a query, add a new document and make sure results are appropriately updated

    def test_bm25_retrieval_with_updated_docs(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method correctly updates the retrieved documents when new
        # documents are added to the DocumentStore.
        docs = [Document(content="Hello world")]
        document_store.write_documents(docs)

        results = document_store.bm25_retrieval(query="Python", top_k=1)
        assert len(results) == 0

        document_store.write_documents([Document(content="Python is a popular programming language")])
        results = document_store.bm25_retrieval(query="Python", top_k=1)
        assert len(results) == 1
        assert results[0].content == "Python is a popular programming language"

        document_store.write_documents([Document(content="Java is a popular programming language")])
        results = document_store.bm25_retrieval(query="Python", top_k=1)
        assert len(results) == 1
        assert results[0].content == "Python is a popular programming language"

    def test_bm25_retrieval_with_scale_score(self, document_store: InMemoryDocumentStore) -> None:
        docs = [Document(content="Python programming"), Document(content="Java programming")]
        document_store.write_documents(docs)

        results1 = document_store.bm25_retrieval(query="Python", top_k=1, scale_score=True)
        # Confirm that score is scaled between 0 and 1
        assert results1[0].score is not None
        assert 0.0 <= results1[0].score <= 1.0

        # Same query, different scale, scores differ when not scaled
        results = document_store.bm25_retrieval(query="Python", top_k=1, scale_score=False)
        assert results[0].score != results1[0].score

    def test_bm25_retrieval_with_non_scaled_BM25Okapi(self):
        # Highly repetitive documents make BM25Okapi return negative scores, which should not be filtered if the
        # scores are not scaled
        docs = [
            Document(
                content="""Use pip to install a basic version of Haystack's latest release: pip install
                farm-haystack. All the core Haystack components live in the haystack repo. But there's also the
                haystack-extras repo which contains components that are not as widely used, and you need to
                install them separately."""
            ),
            Document(
                content="""Use pip to install a basic version of Haystack's latest release: pip install
                farm-haystack[inference]. All the core Haystack components live in the haystack repo. But there's
                also the haystack-extras repo which contains components that are not as widely used, and you need
                to install them separately."""
            ),
            Document(
                content="""Use pip to install only the Haystack 2.0 code: pip install haystack-ai. The haystack-ai
                package is built on the main branch which is an unstable beta version, but it's useful if you want
                to try the new features as soon as they are merged."""
            ),
        ]
        document_store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi")
        document_store.write_documents(docs)

        results1 = document_store.bm25_retrieval(query="Haystack installation", top_k=10, scale_score=False)
        assert len(results1) == 3
        assert all(res.score < 0.0 for res in results1 if res.score)

        results2 = document_store.bm25_retrieval(query="Haystack installation", top_k=10, scale_score=True)
        assert len(results2) == 3
        assert all(0.0 <= res.score <= 1.0 for res in results2 if res.score)

    def test_bm25_retrieval_default_filter(self, document_store: InMemoryDocumentStore) -> None:
        docs = [Document(), Document(content="Gardening"), Document(content="Bird watching")]
        document_store.write_documents(docs)
        results = document_store.bm25_retrieval(query="doesn't matter, top_k is 10", top_k=10)
        assert len(results) == 0

    def test_embedding_retrieval_return_embedding_false_on_store(self):
        # Initialize InMemoryDocumentStore with return_embedding=False
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine", return_embedding=False)
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        docstore.write_documents(docs)

        # embedding_retrieval should not return embeddings in the documents
        results = docstore.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=2)
        assert all(doc.embedding is None for doc in results)

        # bm25_retrieval should also not return embeddings
        bm25_results = docstore.bm25_retrieval(query="languages", top_k=2)
        assert all(doc.embedding is None for doc in bm25_results)

        # filter_documents should not return embeddings
        filtered_docs = docstore.filter_documents()
        assert all(doc.embedding is None for doc in filtered_docs)

    def test_embedding_retrieval_override_return_embedding(self):
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine", return_embedding=False)
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        docstore.write_documents(docs)

        # Overriding return_embedding to True should return embeddings
        # Query for the embedding that matches both documents by cosine similarity
        results_with_embedding = docstore.embedding_retrieval(
            query_embedding=[0.1, 0.2, 0.3, 0.4], top_k=2, return_embedding=True
        )

        # Assert that the retrieved documents have the expected embeddings
        assert len(results_with_embedding) == 2

        assert results_with_embedding[0].embedding in ([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, 0.3, 0.4])
        assert results_with_embedding[1].embedding in ([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, 0.3, 0.4])

    def test_embedding_retrieval(self):
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine")
        # Tests if the embedding retrieval method returns the correct document based on the input query embedding.
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        docstore.write_documents(docs)
        results = docstore.embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, filters={}, scale_score=False
        )
        assert len(results) == 1
        assert results[0].content == "Haystack supports multiple languages"

    def test_embedding_retrieval_with_zero_vector_does_not_produce_nan(self):
        # A zero embedding has no direction; normalizing it must not divide by zero and
        # produce NaN cosine scores, which would silently corrupt ranking.
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine")
        docstore.write_documents(
            [Document(content="zero", embedding=[0.0, 0.0, 0.0]), Document(content="normal", embedding=[1.0, 0.0, 0.0])]
        )
        results = docstore.embedding_retrieval(query_embedding=[1.0, 0.0, 0.0], scale_score=False)
        scores = {doc.content: doc.score for doc in results}
        assert all(score is not None and not math.isnan(score) for score in scores.values())
        assert scores["zero"] == 0.0

    def test_embedding_retrieval_invalid_query(self, in_memory_doc_store):
        with pytest.raises(ValueError, match="query_embedding should be a non-empty list of floats"):
            in_memory_doc_store.embedding_retrieval(query_embedding=[])
        with pytest.raises(ValueError, match="query_embedding should be a non-empty list of floats"):
            in_memory_doc_store.embedding_retrieval(query_embedding=["invalid", "list", "of", "strings"])

    @pytest.mark.parametrize("top_k", [-1, -5])
    def test_embedding_retrieval_with_negative_top_k_raises(
        self, in_memory_doc_store: InMemoryDocumentStore, top_k: int
    ) -> None:
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Python is a popular programming language", embedding=[0.5, 0.5, 0.5, 0.5]),
        ]
        in_memory_doc_store.write_documents(docs)
        with pytest.raises(ValueError, match="top_k must be greater than or equal to 0"):
            in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=top_k)

    def test_embedding_retrieval_no_embeddings(self, in_memory_doc_store, caplog):
        caplog.set_level(logging.WARNING)
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        in_memory_doc_store.write_documents(docs)
        results = in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1])
        assert len(results) == 0
        assert "No Documents found with embeddings. Returning empty list." in caplog.text

    def test_embedding_retrieval_some_documents_wo_embeddings(self, in_memory_doc_store, caplog):
        caplog.set_level(logging.INFO)
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages"),
        ]
        in_memory_doc_store.write_documents(docs)
        in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1])
        assert "Skipping some Documents that don't have an embedding." in caplog.text

    def test_embedding_retrieval_documents_different_embedding_sizes(self, in_memory_doc_store):
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0]),
        ]
        in_memory_doc_store.write_documents(docs)

        with pytest.raises(DocumentStoreError, match="The embedding size of all Documents should be the same."):
            in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1])

    def test_embedding_retrieval_query_documents_different_embedding_sizes(self, in_memory_doc_store):
        docs = [Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4])]
        in_memory_doc_store.write_documents(docs)

        with pytest.raises(
            DocumentStoreError,
            match="The embedding size of the query should be the same as the embedding size of the Documents.",
        ):
            in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1])

    def test_embedding_retrieval_with_different_top_k(self, in_memory_doc_store):
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Python is a popular programming language", embedding=[0.5, 0.5, 0.5, 0.5]),
        ]
        in_memory_doc_store.write_documents(docs)

        results = in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=2)
        assert len(results) == 2

        results = in_memory_doc_store.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=3)
        assert len(results) == 3

    def test_embedding_retrieval_with_scale_score(self, in_memory_doc_store):
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Python is a popular programming language", embedding=[0.5, 0.5, 0.5, 0.5]),
        ]
        in_memory_doc_store.write_documents(docs)

        results1 = in_memory_doc_store.embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, scale_score=True
        )
        # Confirm that score is scaled between 0 and 1
        assert results1[0].score is not None
        assert 0.0 <= results1[0].score <= 1.0

        # Same query, different scale, scores differ when not scaled
        results = in_memory_doc_store.embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, scale_score=False
        )
        assert results[0].score != results1[0].score

    def test_embedding_retrieval_return_embedding(self):
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine")
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        docstore.write_documents(docs)

        results = docstore.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, return_embedding=False)
        assert results[0].embedding is None

        results = docstore.embedding_retrieval(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, return_embedding=True)
        assert results[0].embedding == [1.0, 1.0, 1.0, 1.0]

    def test_compute_cosine_similarity_scores(self):
        docstore = InMemoryDocumentStore(embedding_similarity_function="cosine")
        docs = [
            Document(content="Document 1", embedding=[1.0, 0.0, 0.0, 0.0]),
            Document(content="Document 2", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]

        scores = docstore._compute_query_embedding_similarity_scores(
            embedding=[0.1, 0.1, 0.1, 0.1], documents=docs, scale_score=False
        )
        assert scores == [0.5, 1.0]

    def test_compute_dot_product_similarity_scores(self):
        docstore = InMemoryDocumentStore(embedding_similarity_function="dot_product")
        docs = [
            Document(content="Document 1", embedding=[1.0, 0.0, 0.0, 0.0]),
            Document(content="Document 2", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]

        scores = docstore._compute_query_embedding_similarity_scores(
            embedding=[0.1, 0.1, 0.1, 0.1], documents=docs, scale_score=False
        )
        assert scores == [0.1, 0.4]

    def test_multiple_document_stores_using_same_index(self):
        index = "test_multiple_document_stores_using_same_index"
        document_store_1 = InMemoryDocumentStore(index=index)
        document_store_2 = InMemoryDocumentStore(index=index)

        assert document_store_1.count_documents() == document_store_2.count_documents() == 0

        doc_1 = Document(content="Hello world")
        document_store_1.write_documents([doc_1])
        assert document_store_1.count_documents() == document_store_2.count_documents() == 1

        assert document_store_1.filter_documents() == document_store_2.filter_documents() == [doc_1]

        doc_2 = Document(content="Hello another world")
        document_store_2.write_documents([doc_2])
        assert document_store_1.count_documents() == document_store_2.count_documents() == 2

        assert document_store_1.filter_documents() == document_store_2.filter_documents() == [doc_1, doc_2]

        document_store_1.delete_documents([doc_2.id])
        assert document_store_1.count_documents() == document_store_2.count_documents() == 1

        document_store_2.delete_documents([doc_1.id])
        assert document_store_1.count_documents() == document_store_2.count_documents() == 0

    # Test async/await methods and concurrency

    @pytest.mark.asyncio
    async def test_write_documents_async(self, document_store: InMemoryDocumentStore) -> None:
        docs = [Document(id="1")]
        assert await document_store.write_documents_async(docs) == 1
        with pytest.raises(DuplicateDocumentError):
            await document_store.write_documents_async(docs)

    @pytest.mark.asyncio
    async def test_filter_documents(self, document_store: InMemoryDocumentStore) -> None:
        filterable_docs = [Document(content="1", meta={"number": -10}), Document(content="2", meta={"number": 100})]
        await document_store.write_documents_async(filterable_docs)
        result = await document_store.filter_documents_async(
            filters={"field": "meta.number", "operator": "==", "value": 100}
        )
        DocumentStoreBaseTests().assert_documents_are_equal(
            result, [d for d in filterable_docs if d.meta.get("number") == 100]
        )

    def test_count_unique_metadata_by_filter_with_unhashable_values(
        self, document_store: InMemoryDocumentStore, documents_with_composite_metadata: list[Document]
    ) -> None:
        document_store.write_documents(documents_with_composite_metadata)

        counts = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["tags", "source"])

        assert counts == {"tags": 3, "source": 2}

    def test_count_unique_metadata_by_filter_keeps_int_float_bool_distinct(
        self, document_store: InMemoryDocumentStore
    ) -> None:
        """Count int 1, float 1.0, bool True, and str '1' as distinct unique metadata values."""
        document_store.write_documents(
            [
                Document(content="a", meta={"page": 1}),
                Document(content="b", meta={"page": 1.0}),
                Document(content="c", meta={"page": True}),
                Document(content="d", meta={"page": "1"}),
                Document(content="e", meta={"page": 1}),
            ]
        )

        counts = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["page"])
        assert counts == {"page": 4}

        values, total = document_store.get_metadata_field_unique_values(metadata_field="page", size=100)
        assert total == counts["page"]
        assert len(values) == 4

    def test_get_metadata_field_unique_values_with_composite_metadata(
        self, document_store: InMemoryDocumentStore, documents_with_composite_metadata: list[Document]
    ) -> None:
        document_store.write_documents(documents_with_composite_metadata)

        values, total_count = document_store.get_metadata_field_unique_values(metadata_field="source", size=10)
        counts = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["source"])

        assert total_count == counts["source"] == 2
        assert {value["section"]["id"] for value in values} == {1, 2}

    @pytest.mark.asyncio
    async def test_count_unique_metadata_by_filter_async_with_unhashable_values(
        self, document_store: InMemoryDocumentStore, documents_with_composite_metadata: list[Document]
    ) -> None:
        await document_store.write_documents_async(documents_with_composite_metadata)

        counts = await document_store.count_unique_metadata_by_filter_async(
            filters={}, metadata_fields=["tags", "source"]
        )

        assert counts == {"tags": 3, "source": 2}

    @pytest.mark.asyncio
    async def test_get_metadata_field_unique_values_async_with_composite_metadata(
        self, document_store: InMemoryDocumentStore, documents_with_composite_metadata: list[Document]
    ) -> None:
        await document_store.write_documents_async(documents_with_composite_metadata)

        values, total_count = await document_store.get_metadata_field_unique_values_async(
            metadata_field="source", size=10
        )
        counts = await document_store.count_unique_metadata_by_filter_async(filters={}, metadata_fields=["source"])

        assert total_count == counts["source"] == 2
        assert {value["section"]["id"] for value in values} == {1, 2}

    @pytest.mark.asyncio
    async def test_bm25_retrieval_async(self, document_store: InMemoryDocumentStore) -> None:
        # Tests if the bm25_retrieval method returns the correct document based on the input query.
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        await document_store.write_documents_async(docs)
        results = await document_store.bm25_retrieval_async(query="What languages?", top_k=1)
        assert len(results) == 1
        assert results[0].content == "Haystack supports multiple languages"

    @pytest.mark.asyncio
    async def test_embedding_retrieval_async(self, cosine_document_store):
        # Tests if the embedding retrieval method returns the correct document based on the input query embedding.
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        await cosine_document_store.write_documents_async(docs)
        results = await cosine_document_store.embedding_retrieval_async(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, filters={}, scale_score=False
        )
        assert len(results) == 1
        assert results[0].content == "Haystack supports multiple languages"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("top_k", [-1, -5])
    async def test_bm25_retrieval_async_with_negative_top_k_raises(
        self, document_store: InMemoryDocumentStore, top_k: int
    ) -> None:
        docs = [Document(content="Hello world"), Document(content="Haystack supports multiple languages")]
        await document_store.write_documents_async(docs)
        with pytest.raises(ValueError, match="top_k must be greater than or equal to 0"):
            await document_store.bm25_retrieval_async(query="world languages", top_k=top_k)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("top_k", [-1, -5])
    async def test_embedding_retrieval_async_with_negative_top_k_raises(
        self, cosine_document_store: InMemoryDocumentStore, top_k: int
    ) -> None:
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Haystack supports multiple languages", embedding=[1.0, 1.0, 1.0, 1.0]),
        ]
        await cosine_document_store.write_documents_async(docs)
        with pytest.raises(ValueError, match="top_k must be greater than or equal to 0"):
            await cosine_document_store.embedding_retrieval_async(query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=top_k)

    @pytest.mark.asyncio
    async def test_concurrent_bm25_retrievals(self, document_store: InMemoryDocumentStore) -> None:
        # Test multiple concurrent BM25 retrievals
        docs = [
            Document(content="Python is a popular programming language"),
            Document(content="Java is a popular programming language"),
            Document(content="JavaScript is a popular programming language"),
            Document(content="Ruby is a popular programming language"),
        ]
        await document_store.write_documents_async(docs)

        # Create multiple concurrent retrievals
        queries = ["Python", "Java", "JavaScript", "Ruby"]
        tasks = [document_store.bm25_retrieval_async(query=query, top_k=1) for query in queries]
        results = await asyncio.gather(*tasks)

        # Verify each result matches the expected content
        for query, result in zip(queries, results, strict=True):
            assert len(result) == 1
            assert result[0].content == f"{query} is a popular programming language"

    @pytest.mark.asyncio
    async def test_concurrent_embedding_retrievals(self, cosine_document_store):
        # Test multiple concurrent embedding retrievals
        docs = [
            Document(content="Python programming", embedding=[1.0, 0.0, 0.0, 0.0]),
            Document(content="Java programming", embedding=[0.0, 1.0, 0.0, 0.0]),
            Document(content="JavaScript programming", embedding=[0.0, 0.0, 1.0, 0.0]),
            Document(content="Ruby programming", embedding=[0.0, 0.0, 0.0, 1.0]),
        ]
        await cosine_document_store.write_documents_async(docs)

        # Create multiple concurrent retrievals with different query embeddings
        query_embeddings = [
            [1.0, 0.0, 0.0, 0.0],  # Should match Python
            [0.0, 1.0, 0.0, 0.0],  # Should match Java
            [0.0, 0.0, 1.0, 0.0],  # Should match JavaScript
            [0.0, 0.0, 0.0, 1.0],  # Should match Ruby
        ]
        tasks = [
            cosine_document_store.embedding_retrieval_async(query_embedding=emb, top_k=1) for emb in query_embeddings
        ]
        results = await asyncio.gather(*tasks)

        # Verify each result matches the expected content
        expected_contents = ["Python programming", "Java programming", "JavaScript programming", "Ruby programming"]
        for result, expected in zip(results, expected_contents, strict=True):
            assert len(result) == 1
            assert result[0].content == expected

    @pytest.mark.asyncio
    async def test_mixed_concurrent_operations(self, document_store: InMemoryDocumentStore) -> None:
        # Test a mix of concurrent operations including writes and retrievals
        docs = [
            Document(content="First document"),
            Document(content="Second document"),
            Document(content="Third document"),
        ]
        await document_store.write_documents_async(docs)

        # Create a mix of concurrent operations
        tasks = [
            document_store.bm25_retrieval_async(query="First", top_k=1),
            document_store.write_documents_async([Document(content="Fourth document")]),
            document_store.bm25_retrieval_async(query="Fourth", top_k=1),
            document_store.filter_documents_async(),
        ]
        results = cast(tuple[list[Document], int, list[Document], list[Document]], await asyncio.gather(*tasks))

        # Verify results
        assert len(results[0]) == 1  # First retrieval
        assert results[1] == 1  # Write operation
        assert len(results[2]) == 1  # Fourth retrieval
        assert len(results[3]) == 4  # Filter operation

    @pytest.mark.asyncio
    async def test_concurrent_operations_with_errors(self, document_store: InMemoryDocumentStore) -> None:
        # Test concurrent operations where some might fail
        docs = [Document(content="Test document")]
        await document_store.write_documents_async(docs)

        # Create tasks including some that should fail
        tasks = [
            document_store.bm25_retrieval_async(query="Test", top_k=1),  # Should succeed
            document_store.bm25_retrieval_async(query="", top_k=1),  # Should fail
            document_store.embedding_retrieval_async(query_embedding=[], top_k=1),  # Should fail
        ]

        # Gather results and expect some to raise exceptions
        with pytest.raises(ValueError):
            await asyncio.gather(*tasks)

    @pytest.mark.asyncio
    async def test_concurrent_operations_with_large_dataset(self, document_store: InMemoryDocumentStore) -> None:
        # Test concurrent operations with a larger dataset
        # Create 100 documents with different content
        docs = [Document(content=f"Document {i} content") for i in range(100)]
        await document_store.write_documents_async(docs)

        # Create multiple concurrent retrievals
        queries = [f"Document {i}" for i in range(0, 100, 10)]  # Query every 10th document
        tasks = [document_store.bm25_retrieval_async(query=query, top_k=1) for query in queries]
        results = await asyncio.gather(*tasks)

        # Verify results
        for i, result in enumerate(results):
            assert len(result) == 1
            assert result[0].content == f"Document {i * 10} content"

    def test_executor_shutdown(self):
        doc_store = InMemoryDocumentStore()
        executor = doc_store.executor
        with patch.object(executor, "shutdown", wraps=executor.shutdown) as mock_shutdown:
            del doc_store
            gc.collect()
            mock_shutdown.assert_called_once_with(wait=True)

    def test_bm25_tokenization_includes_single_char_tokens(self, in_memory_doc_store):
        tokens = in_memory_doc_store._tokenize_bm25("Luna is a dog")
        assert tokens == ["luna", "is", "a", "dog"]

    def test_bm25_tokenization_splits_cjk_characters(self, in_memory_doc_store):
        # A Hangul noun keeps its attached particle in the default tokenizer,
        # which makes a bare-noun query have zero overlap with the document
        # (e.g. query "서울" vs document containing only "서울은"). Each CJK
        # character (Hangul syllables, CJK unified ideographs, kana) should be
        # tokenized on its own so BM25 can match the bare form.
        tokens = in_memory_doc_store._tokenize_bm25("서울은 대한민국의 수도")
        assert tokens == ["서", "울", "은", "대", "한", "민", "국", "의", "수", "도"]

        # Mixed script: Latin words and digits keep their previous behaviour.
        tokens = in_memory_doc_store._tokenize_bm25("Seoul 2026 시티")
        assert tokens == ["seoul", "2026", "시", "티"]

    def test_bm25_tokenization_handles_cjk_details(self, in_memory_doc_store):
        tokenize = in_memory_doc_store._tokenize_bm25

        # Kana punctuation such as the katakana middle dot (\u30fb) must not become a token of its own,
        # so a name like john (katakana) splits only on the letters.
        tokens = tokenize("\u30b8\u30e7\u30f3\u30fb\u30b9\u30df\u30b9")
        assert "\u30fb" not in tokens
        assert tokens == ["\u30b8", "\u30e7", "\u30f3", "\u30b9", "\u30df", "\u30b9"]

        # Halfwidth katakana (U+FF66-U+FF9F) and CJK Extension A ideographs split per character too.
        assert tokenize("\uff71\uff72\uff73") == ["\uff71", "\uff72", "\uff73"]
        assert tokenize("\u3400\u3401\u3402") == ["\u3400", "\u3401", "\u3402"]
        # CJK Compatibility Ideographs and the two Hangul Jamo Extended blocks split per character too.
        assert tokenize("\ufa0e\ufa0f\ufa11") == ["\ufa0e", "\ufa0f", "\ufa11"]
        assert tokenize("\ua960\ud7b0") == ["\ua960", "\ud7b0"]
        # Halfwidth Hangul Jamo (U+FFA0-U+FFDC), the Korean counterpart of halfwidth katakana, too.
        assert tokenize("\uffb1\uffb2\uffb3") == ["\uffb1", "\uffb2", "\uffb3"]

        # NFC-normalized Hangul and its decomposed NFD spelling tokenize identically, so a query in one
        # form matches a document written in the other.
        nfc = "\uc11c\uc6b8\uc740"
        nfd = unicodedata.normalize("NFD", nfc)
        assert nfd != nfc
        assert tokenize(nfd) == tokenize(nfc) == ["\uc11c", "\uc6b8", "\uc740"]

    def test_bm25_tokenization_keeps_combining_marks(self, in_memory_doc_store):
        tokenize = in_memory_doc_store._tokenize_bm25

        # Vowel signs are combining marks, which `\w` does not match, so words in these scripts used to be cut
        # into fragments (Sinhala "ජනාධිපතිවරයා" became "ජන", "ධ", "පත", "වරය").
        sinhala = "ජනාධිපතිවරයා පාර්ලිමේන්තුවට ගියේය."
        assert tokenize(sinhala) == ["ජනාධිපතිවරයා", "පාර්ලිමේන්තුවට", "ගියේය"]
        assert tokenize("தமிழ் மொழி") == ["தமிழ்", "மொழி"]
        assert tokenize("বাংলা ভাষা") == ["বাংলা", "ভাষা"]
        assert tokenize("كَتَبَ الطَّالِبُ") == ["كَتَبَ", "الطَّالِبُ"]

        # The danda (।, ॥) is punctuation, so it still separates words.
        hindi = "भारत की राजधानी नई दिल्ली है। ठीक है॥"
        assert tokenize(hindi) == ["भारत", "की", "राजधानी", "नई", "दिल्ली", "है", "ठीक", "है"]

        # A zero-width joiner inside a word (Sinhala "ශ්‍රී") keeps the word whole, and is not a token alone.
        assert tokenize("ශ්\u200dරී ලංකාව") == ["ශ්\u200dරී", "ලංකාව"]
        assert tokenize("a \u200d b") == ["a", "b"]

        # Decomposed Latin letters stay whole too.
        assert tokenize("cafe\u0301") == ["café"]
        # A combining mark with no base character is not a token on its own.
        assert tokenize("a \u0301 b") == ["a", "b"]

    def test_bm25_retrieval_with_combining_mark_script_query(self, in_memory_doc_store):
        # With words cut into fragments, the Tamil query "தமிழ்" (Tamil) also matched "தம்பி" (younger brother)
        # and "மகிழ்ச்சியாக" (happily), which only share fragments with it. Only the document with the word
        # itself should match.
        tamil = "தமிழ் மொழி இலங்கையில் பேசப்படுகிறது."
        docs = [
            Document(content=tamil),
            Document(content="தம்பி மழையில் நனைந்தான்."),
            Document(content="அவன் மிகவும் மகிழ்ச்சியாக இருந்தான்."),
        ]
        in_memory_doc_store.write_documents(docs)

        results = in_memory_doc_store.bm25_retrieval(query="தமிழ்", top_k=3)
        assert [doc.content for doc in results] == [tamil]

    def test_bm25_retrieval_with_single_char_query(self, in_memory_doc_store):
        docs = [
            Document(content="C programming language"),
            Document(content="Java programming language"),
            Document(content="Python programming language"),
        ]
        in_memory_doc_store.write_documents(docs)

        results = in_memory_doc_store.bm25_retrieval(query="C", top_k=1)
        assert len(results) == 1
        assert results[0].content == "C programming language"

    def test_bm25_retrieval_with_cjk_bare_term_query(self, in_memory_doc_store):
        # The bug this PR fixes: a document holds the noun with its attached
        # particle ("서울은"), so the default tokenizer had zero overlap with the
        # bare query "서울" and retrieval silently returned nothing.
        docs = [
            Document(content="서울은 대한민국의 수도이며 인구가 가장 많다."),
            Document(content="부산은 대한민국 제2의 도시이자 최대 항구이다."),
        ]
        in_memory_doc_store.write_documents(docs)

        results = in_memory_doc_store.bm25_retrieval(query="서울", top_k=1)
        assert len(results) == 1
        assert results[0].content == "서울은 대한민국의 수도이며 인구가 가장 많다."

    def test_bm25_retrieval_single_char_content_token(self, in_memory_doc_store):
        docs = [Document(content="I like R"), Document(content="I like Python")]
        in_memory_doc_store.write_documents(docs)

        results = in_memory_doc_store.bm25_retrieval(query="R programming", top_k=1)
        assert len(results) == 1
        assert results[0].content == "I like R"

    def test_bm25_avg_doc_len_correctness(self, in_memory_doc_store):
        """Average document length should be computed correctly after writes."""
        # Write documents with known token counts.
        # "hello world" -> 2 tokens, "foo bar baz" -> 3 tokens, "go" -> 1 token
        in_memory_doc_store.write_documents(
            [
                Document(content="hello world", id="d1"),
                Document(content="foo bar baz", id="d2"),
                Document(content="go", id="d3"),
            ]
        )
        # Average should be (2 + 3 + 1) / 3 = 2.0
        assert in_memory_doc_store._avg_doc_len == 2.0

    def test_bm25_avg_doc_len_after_delete(self, in_memory_doc_store):
        """Average document length should remain correct after deletion."""
        in_memory_doc_store.write_documents(
            [
                Document(content="hello world", id="d1"),  # 2 tokens
                Document(content="foo bar baz", id="d2"),  # 3 tokens
            ]
        )
        assert in_memory_doc_store._avg_doc_len == 2.5
        in_memory_doc_store.delete_documents(["d1"])
        # After removing "hello world" (2 tokens), only "foo bar baz" (3 tokens) remains
        assert in_memory_doc_store._avg_doc_len == 3.0

    def test_bm25_okapi_scores_do_not_depend_on_deleted_documents(self):
        active_documents = [
            Document(id="d1", content="common alpha"),
            Document(id="d2", content="common beta"),
            Document(id="d3", content="common gamma"),
        ]
        fresh_store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", shared=False)
        reused_store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", shared=False)
        deleted_document = Document(content="one two three four five six seven eight nine ten")

        reused_store.write_documents([deleted_document])
        reused_store.delete_documents([deleted_document.id])
        fresh_store.write_documents(active_documents)
        reused_store.write_documents(active_documents)

        fresh_scores = {doc.id: doc.score for doc in fresh_store.bm25_retrieval(query="common", top_k=3)}
        reused_scores = {doc.id: doc.score for doc in reused_store.bm25_retrieval(query="common", top_k=3)}

        assert reused_scores == pytest.approx(fresh_scores)

    @pytest.mark.parametrize("bm25_algorithm", ["BM25Okapi", "BM25L", "BM25Plus"])
    def test_bm25_scores_do_not_depend_on_documents_without_content(self, bm25_algorithm):
        text_documents = [
            Document(id="short", content="python tips for beginners"),
            Document(id="long", content="python python guide covering advanced topics in depth today"),
            Document(id="other", content="cooking pasta at home"),
        ]
        text_store = InMemoryDocumentStore(bm25_algorithm=bm25_algorithm, shared=False)
        mixed_store = InMemoryDocumentStore(bm25_algorithm=bm25_algorithm, shared=False)

        text_store.write_documents(text_documents)
        mixed_store.write_documents(text_documents)
        mixed_store.write_documents([Document(id=f"image_{i}", embedding=[0.1, 0.2]) for i in range(20)])

        text_scores = {doc.id: doc.score for doc in text_store.bm25_retrieval(query="python", top_k=3)}
        mixed_scores = {doc.id: doc.score for doc in mixed_store.bm25_retrieval(query="python", top_k=3)}

        assert mixed_scores == pytest.approx(text_scores)
        assert mixed_store._avg_doc_len == text_store._avg_doc_len

    def test_bm25_avg_doc_len_with_documents_without_content(self):
        store = InMemoryDocumentStore(shared=False)
        store.write_documents(
            [
                Document(id="d1", content="hello world"),  # 2 tokens
                Document(id="d2", content="foo bar baz"),  # 3 tokens
                Document(id="image", embedding=[0.1, 0.2]),
            ]
        )
        assert store._avg_doc_len == 2.5

        store.delete_documents(["image"])
        assert store._avg_doc_len == 2.5

        # Overwriting a text document with one without content removes it from the statistics
        store.write_documents([Document(id="d1", embedding=[0.1, 0.2])], policy=DuplicatePolicy.OVERWRITE)
        assert store._avg_doc_len == 3.0


class TestMemoryDocumentStoreNotShared(TestMemoryDocumentStore):
    """
    Runs the full DocumentStore conformance suite against a non-shared (instance-local) store.

    A store created with shared=False keeps its data on the instance instead of in the process-global storage,
    so this re-runs every protocol test to confirm all operations behave identically through the instance-local
    code path. It also holds the tests specific to the shared/non-shared storage behavior.
    """

    @pytest.fixture
    def document_store(self):
        store = InMemoryDocumentStore(bm25_algorithm="BM25L", shared=False)
        yield store
        store.shutdown()

    @pytest.fixture
    def cosine_document_store(self):
        store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
        yield store
        store.shutdown()

    def test_default_store_is_shared_and_registers_global_storage(self):
        index = "test_default_store_is_shared_and_registers_global_storage"
        store = InMemoryDocumentStore(index=index)
        try:
            assert store._shared is True
            assert index in in_memory_module._STORAGES
        finally:
            store.shutdown()
            for storage in (
                in_memory_module._STORAGES,
                in_memory_module._BM25_STATS_STORAGES,
                in_memory_module._TOTAL_DOC_LEN_STORAGES,
                in_memory_module._FREQ_VOCAB_FOR_IDF_STORAGES,
            ):
                storage.pop(index, None)

    def test_shared_false_keeps_storage_instance_local(self):
        index = "test_shared_false_keeps_storage_instance_local"
        store = InMemoryDocumentStore(index=index, shared=False)
        assert store._shared is False

        store.write_documents([Document(content="Hello world")])
        assert store.count_documents() == 1
        # Nothing is registered in the process-global storage.
        assert index not in in_memory_module._STORAGES

        # A second store with the same index does not see the first one's documents (no sharing).
        other = InMemoryDocumentStore(index=index, shared=False)
        assert other.count_documents() == 0
