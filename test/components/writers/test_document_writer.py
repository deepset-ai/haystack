# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from haystack import Document
from haystack.components.writers.document_writer import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.factory import document_store_class


class TestDocumentWriter:
    def test_to_dict(self):
        mocked_docstore_class = document_store_class("MockedDocumentStore")
        component = DocumentWriter(document_store=mocked_docstore_class())
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {"type": "haystack.testing.factory.MockedDocumentStore", "init_parameters": {}},
                "policy": "NONE",
            },
        }

    def test_to_dict_with_custom_init_parameters(self):
        mocked_docstore_class = document_store_class("MockedDocumentStore")
        component = DocumentWriter(document_store=mocked_docstore_class(), policy=DuplicatePolicy.SKIP)
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {"type": "haystack.testing.factory.MockedDocumentStore", "init_parameters": {}},
                "policy": "SKIP",
            },
        }

    def test_from_dict(self):
        data = {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {
                    "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
                    "init_parameters": {},
                },
                "policy": "SKIP",
            },
        }
        component = DocumentWriter.from_dict(data)
        assert isinstance(component.document_store, InMemoryDocumentStore)
        assert component.policy == DuplicatePolicy.SKIP

    def test_from_dict_without_policy(self):
        data = {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {
                    "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
                    "init_parameters": {},
                }
            },
        }
        component = DocumentWriter.from_dict(data)
        assert isinstance(component.document_store, InMemoryDocumentStore)
        assert component.policy == DuplicatePolicy.NONE

    def test_from_dict_without_docstore(self):
        data = {"type": "haystack.components.writers.document_writer.DocumentWriter", "init_parameters": {}}
        with pytest.raises(TypeError, match="missing 1 required positional argument: 'document_store'"):
            DocumentWriter.from_dict(data)

    def test_from_dict_nonexisting_docstore(self):
        # Use a type whose module passes the deserialization allowlist (haystack.*) but cannot be
        # resolved, so we still exercise the "import failed" code path rather than the allowlist gate.
        data = {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {"type": "haystack.does.not.exist.DocumentStore", "init_parameters": {}}
            },
        }
        with pytest.raises(
            ImportError, match=r"Failed to deserialize 'document_store':.*haystack\.does\.not\.exist\.DocumentStore"
        ):
            DocumentWriter.from_dict(data)

    def test_run(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store)
        documents = [
            Document(content="This is the text of a document."),
            Document(content="This is the text of another document."),
        ]

        result = writer.run(documents=documents)
        assert result["documents_written"] == 2

    def test_run_skip_policy(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store, policy=DuplicatePolicy.SKIP)
        documents = [
            Document(content="This is the text of a document."),
            Document(content="This is the text of another document."),
        ]

        result = writer.run(documents=documents)
        assert result["documents_written"] == 2

        result = writer.run(documents=documents)
        assert result["documents_written"] == 0

    def test_string_policy_is_coerced(self, in_memory_doc_store):
        # A string policy must not silently overwrite duplicates or crash to_dict().
        writer = DocumentWriter(in_memory_doc_store, policy=" Skip\n")
        assert writer.policy == DuplicatePolicy.SKIP
        assert writer.to_dict()["init_parameters"]["policy"] == "SKIP"
        assert DocumentWriter.from_dict(writer.to_dict()).policy == DuplicatePolicy.SKIP

        documents = [Document(content="This is the text of a document.")]
        assert writer.run(documents=documents)["documents_written"] == 1
        assert writer.run(documents=documents)["documents_written"] == 0

    def test_from_dict_with_lowercase_policy(self):
        # Pipeline YAML carries the lowercase enum value; from_dict must coerce it
        # through __init__ instead of looking up enum member names, and must not
        # mutate the caller's data.
        data: dict[str, Any] = {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {
                    "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
                    "init_parameters": {},
                },
                "policy": "skip",
            },
        }
        component = DocumentWriter.from_dict(data)
        assert component.policy == DuplicatePolicy.SKIP
        assert data["init_parameters"]["policy"] == "skip"

        data["init_parameters"]["policy"] = "bogus"
        with pytest.raises(ValueError, match="Invalid duplicate policy"):
            DocumentWriter.from_dict(data)

    def test_run_string_policy_override_is_coerced(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store)
        documents = [Document(content="This is the text of a document.")]
        assert writer.run(documents=documents)["documents_written"] == 1
        assert writer.run(documents=documents, policy="skip")["documents_written"] == 0

    @pytest.mark.asyncio
    async def test_run_async_string_policy_override_is_coerced(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store)
        documents = [Document(content="This is the text of a document.")]
        assert (await writer.run_async(documents=documents))["documents_written"] == 1
        assert (await writer.run_async(documents=documents, policy="skip"))["documents_written"] == 0

    def test_invalid_policy_raises(self, in_memory_doc_store):
        with pytest.raises(ValueError, match="Invalid duplicate policy"):
            DocumentWriter(in_memory_doc_store, policy="bogus")
        data = {
            "type": "haystack.components.writers.document_writer.DocumentWriter",
            "init_parameters": {
                "document_store": {
                    "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
                    "init_parameters": {},
                },
                "policy": 42,
            },
        }
        with pytest.raises(TypeError, match="Invalid duplicate policy"):
            DocumentWriter.from_dict(data)
        writer = DocumentWriter(in_memory_doc_store)
        with pytest.raises(ValueError, match="Invalid duplicate policy"):
            writer.run(documents=[Document(content="text")], policy="bogus")

    def test_close(self):
        closable_document_store = Mock(spec=["close"])
        writer = DocumentWriter(document_store=closable_document_store)
        writer.close()
        closable_document_store.close.assert_called_once_with()

        nonclosable_document_store = Mock(spec=[])
        writer = DocumentWriter(document_store=nonclosable_document_store)
        writer.close()
        assert nonclosable_document_store.mock_calls == []

    @pytest.mark.asyncio
    async def test_run_async_sync_only_docstore(self):
        written_documents = []

        def write_documents(self, documents, policy=None):
            written_documents.extend(documents)
            return len(documents)

        mocked_docstore_class = document_store_class(
            "MockedDocumentStore", extra_fields={"write_documents": write_documents}
        )

        writer = DocumentWriter(mocked_docstore_class())
        documents = [
            Document(content="This is the text of a document."),
            Document(content="This is the text of another document."),
        ]

        result = await writer.run_async(documents=documents)

        assert result["documents_written"] == 2
        assert written_documents == documents

    @pytest.mark.asyncio
    async def test_run_async(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store)
        documents = [
            Document(content="This is the text of a document."),
            Document(content="This is the text of another document."),
        ]

        result = await writer.run_async(documents=documents)
        assert result["documents_written"] == 2

    @pytest.mark.asyncio
    async def test_run_async_skip_policy(self, in_memory_doc_store):
        writer = DocumentWriter(in_memory_doc_store, policy=DuplicatePolicy.SKIP)
        documents = [
            Document(content="This is the text of a document."),
            Document(content="This is the text of another document."),
        ]

        result = await writer.run_async(documents=documents)
        assert result["documents_written"] == 2

        result = await writer.run_async(documents=documents)
        assert result["documents_written"] == 0

    @pytest.mark.asyncio
    async def test_close_async(self):
        closable_document_store = Mock(spec=["close_async"])
        closable_document_store.close_async = AsyncMock()
        writer = DocumentWriter(document_store=closable_document_store)
        await writer.close_async()
        closable_document_store.close_async.assert_awaited_once_with()

        nonclosable_document_store = Mock(spec=[])
        writer = DocumentWriter(document_store=nonclosable_document_store)
        await writer.close_async()
        assert nonclosable_document_store.mock_calls == []
