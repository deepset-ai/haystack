# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import os
import re
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from openai import APIError
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

import haystack.components.embedders.openai_document_embedder as openai_document_embedder_module
from haystack import Document
from haystack.components.embedders.openai_document_embedder import OpenAIDocumentEmbedder
from haystack.utils.auth import Secret


class TestOpenAIDocumentEmbedder:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        embedder = OpenAIDocumentEmbedder()
        assert embedder.api_key.resolve_value() == "fake-api-key"
        assert embedder.model == "text-embedding-3-small"
        assert embedder.organization is None
        assert embedder.prefix == ""
        assert embedder.suffix == ""
        assert embedder.batch_size == 32
        assert embedder.progress_bar is True
        assert embedder.meta_fields_to_embed == []
        assert embedder.embedding_separator == "\n"
        assert embedder.timeout is None
        assert embedder.max_retries is None
        assert embedder.client is None
        assert embedder.async_client is None

    def test_init_with_parameters(self, monkeypatch):
        monkeypatch.setenv("OPENAI_TIMEOUT", "100")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "10")
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake-api-key-2"),
            model="model",
            organization="my-org",
            prefix="prefix",
            suffix="suffix",
            batch_size=64,
            progress_bar=False,
            meta_fields_to_embed=["test_field"],
            embedding_separator=" | ",
            timeout=40.0,
            max_retries=1,
        )
        assert embedder.api_key.resolve_value() == "fake-api-key-2"
        assert embedder.organization == "my-org"
        assert embedder.model == "model"
        assert embedder.prefix == "prefix"
        assert embedder.suffix == "suffix"
        assert embedder.batch_size == 64
        assert embedder.progress_bar is False
        assert embedder.meta_fields_to_embed == ["test_field"]
        assert embedder.embedding_separator == " | "
        assert embedder.timeout == 40.0
        assert embedder.max_retries == 1
        assert embedder.client is None
        assert embedder.async_client is None

    @pytest.mark.parametrize("batch_size", [0, -1, 0.5, 32.0, "32", None])
    def test_init_invalid_batch_size(self, batch_size):
        with pytest.raises(
            ValueError, match=re.escape(f"batch_size must be a positive integer, but got {batch_size!r}")
        ):
            OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"), batch_size=batch_size)

    def test_from_dict_invalid_batch_size(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        data = OpenAIDocumentEmbedder().to_dict()
        data["init_parameters"]["batch_size"] = 0
        with pytest.raises(ValueError, match="batch_size must be a positive integer, but got 0"):
            OpenAIDocumentEmbedder.from_dict(data)

    @pytest.mark.parametrize("concurrency_limit", [0, -1, 2.0, None])
    def test_init_invalid_concurrency_limit(self, concurrency_limit):
        with pytest.raises(
            ValueError, match=re.escape(f"concurrency_limit must be a positive integer, but got {concurrency_limit!r}")
        ):
            OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"), concurrency_limit=concurrency_limit)

    def test_from_dict_without_concurrency_limit_defaults_to_sequential(self, monkeypatch):
        # pipelines serialized before concurrency_limit existed keep the sequential behavior
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        data = OpenAIDocumentEmbedder(concurrency_limit=4).to_dict()
        assert OpenAIDocumentEmbedder.from_dict(data).concurrency_limit == 4
        del data["init_parameters"]["concurrency_limit"]
        assert OpenAIDocumentEmbedder.from_dict(data).concurrency_limit == 1

    def test_init_with_parameters_and_env_vars(self, monkeypatch):
        monkeypatch.setenv("OPENAI_TIMEOUT", "100")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "10")
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake-api-key-2"),
            model="model",
            organization="my-org",
            prefix="prefix",
            suffix="suffix",
            batch_size=64,
            progress_bar=False,
            meta_fields_to_embed=["test_field"],
            embedding_separator=" | ",
        )
        assert embedder.api_key.resolve_value() == "fake-api-key-2"
        assert embedder.organization == "my-org"
        assert embedder.model == "model"
        assert embedder.prefix == "prefix"
        assert embedder.suffix == "suffix"
        assert embedder.batch_size == 64
        assert embedder.progress_bar is False
        assert embedder.meta_fields_to_embed == ["test_field"]
        assert embedder.embedding_separator == " | "
        assert embedder.timeout is None
        assert embedder.max_retries is None
        assert embedder.client is None
        assert embedder.async_client is None

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        component = OpenAIDocumentEmbedder()
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.embedders.openai_document_embedder.OpenAIDocumentEmbedder",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "api_base_url": None,
                "model": "text-embedding-3-small",
                "dimensions": None,
                "organization": None,
                "http_client_kwargs": None,
                "prefix": "",
                "suffix": "",
                "batch_size": 32,
                "progress_bar": True,
                "meta_fields_to_embed": [],
                "embedding_separator": "\n",
                "timeout": None,
                "max_retries": None,
                "raise_on_failure": False,
                "concurrency_limit": 1,
            },
        }

    def test_to_dict_with_custom_init_parameters(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "fake-api-key")
        component = OpenAIDocumentEmbedder(
            api_key=Secret.from_env_var("ENV_VAR", strict=False),
            model="model",
            organization="my-org",
            http_client_kwargs={"proxy": "http://localhost:8080"},
            prefix="prefix",
            suffix="suffix",
            batch_size=64,
            progress_bar=False,
            meta_fields_to_embed=["test_field"],
            embedding_separator=" | ",
            timeout=10.0,
            max_retries=2,
            raise_on_failure=True,
            concurrency_limit=4,
        )
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.embedders.openai_document_embedder.OpenAIDocumentEmbedder",
            "init_parameters": {
                "api_key": {"env_vars": ["ENV_VAR"], "strict": False, "type": "env_var"},
                "api_base_url": None,
                "model": "model",
                "dimensions": None,
                "organization": "my-org",
                "http_client_kwargs": {"proxy": "http://localhost:8080"},
                "prefix": "prefix",
                "suffix": "suffix",
                "batch_size": 64,
                "progress_bar": False,
                "meta_fields_to_embed": ["test_field"],
                "embedding_separator": " | ",
                "timeout": 10.0,
                "max_retries": 2,
                "raise_on_failure": True,
                "concurrency_limit": 4,
            },
        }

    def test_prepare_texts_to_embed_w_metadata(self):
        documents = [
            Document(id=f"{i}", content=f"document number {i}:\ncontent", meta={"meta_field": f"meta_value {i}"})
            for i in range(5)
        ]

        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake-api-key"), meta_fields_to_embed=["meta_field"], embedding_separator=" | "
        )

        prepared_texts = embedder._prepare_texts_to_embed(documents)

        assert prepared_texts == {
            "0": "meta_value 0 | document number 0:\ncontent",
            "1": "meta_value 1 | document number 1:\ncontent",
            "2": "meta_value 2 | document number 2:\ncontent",
            "3": "meta_value 3 | document number 3:\ncontent",
            "4": "meta_value 4 | document number 4:\ncontent",
        }

    def test_prepare_texts_to_embed_w_suffix(self):
        documents = [Document(id=f"{i}", content=f"document number {i}") for i in range(5)]

        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake-api-key"), prefix="my_prefix ", suffix=" my_suffix"
        )

        prepared_texts = embedder._prepare_texts_to_embed(documents)

        assert prepared_texts == {
            "0": "my_prefix document number 0 my_suffix",
            "1": "my_prefix document number 1 my_suffix",
            "2": "my_prefix document number 2 my_suffix",
            "3": "my_prefix document number 3 my_suffix",
            "4": "my_prefix document number 4 my_suffix",
        }

    def test_run_wrong_input_format(self):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"))

        # wrong formats
        string_input = "text"
        list_integers_input = [1, 2, 3]

        with pytest.raises(TypeError, match="OpenAIDocumentEmbedder expects a list of Documents as input"):
            embedder.run(documents=string_input)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="OpenAIDocumentEmbedder expects a list of Documents as input"):
            embedder.run(documents=list_integers_input)  # type: ignore[arg-type]

    def test_run_on_empty_list(self):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"))

        empty_list_input: list[Document] = []
        result = embedder.run(documents=empty_list_input)

        assert result["documents"] is not None
        assert not result["documents"]  # empty list

    def test_embed_batch_handles_exceptions_gracefully(self, caplog):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake_api_key"))
        embedder.warm_up()
        assert embedder.client is not None
        fake_texts_to_embed = {"1": "text1", "2": "text2"}
        with patch.object(
            embedder.client.embeddings,
            "create",
            side_effect=APIError(message="Mocked error", request=Mock(headers={}), body=None),
        ):
            embedder._embed_batch(texts_to_embed=fake_texts_to_embed, batch_size=2)

        assert len(caplog.records) == 1
        assert "Failed embedding of documents 1, 2 caused by Mocked error" in caplog.records[0].msg

    def test_run_handles_exceptions_gracefully(self, caplog):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake_api_key"), batch_size=1)
        embedder.warm_up()
        assert embedder.client is not None
        docs = [
            Document(content="I love cheese", meta={"topic": "Cuisine"}),
            Document(content="A transformer is a deep learning architecture", meta={"topic": "ML"}),
        ]

        # Create a successful response for the second call
        successful_response = Mock()
        successful_response.data = [
            Mock(embedding=[0.4, 0.5, 0.6])  # Mock embedding for second doc
        ]
        successful_response.model = "text-embedding-ada-002"
        successful_response.usage = {"prompt_tokens": 10, "total_tokens": 10}

        with patch.object(
            embedder.client.embeddings,
            "create",
            side_effect=[
                APIError(message="Mocked error", request=Mock(headers={}), body=None),  # First call fails
                successful_response,  # Second call succeeds
            ],
        ):
            result = embedder.run(documents=docs)
        assert len(result["documents"]) == 2
        assert result["documents"][0].embedding is None
        assert result["documents"][1].embedding == [0.4, 0.5, 0.6]

    def test_embed_batch_raises_exception_on_failure(self):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake_api_key"), raise_on_failure=True)
        embedder.warm_up()
        assert embedder.client is not None
        fake_texts_to_embed = {"1": "text1", "2": "text2"}
        with patch.object(
            embedder.client.embeddings,
            "create",
            side_effect=APIError(message="Mocked error", request=Mock(headers={}), body=None),
        ):
            with pytest.raises(APIError, match="Mocked error"):
                embedder._embed_batch(texts_to_embed=fake_texts_to_embed, batch_size=2)

    def test_embed_batch_requests_float_encoding_format(self):
        # Must pin encoding_format="float"; the OpenAI SDK otherwise negotiates base64,
        # which some OpenAI-compatible endpoints do not support (see #9655).
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake_api_key"))
        embedder.warm_up()
        assert embedder.client is not None

        response = Mock()
        response.data = [Mock(embedding=[0.1, 0.2, 0.3]), Mock(embedding=[0.4, 0.5, 0.6])]
        response.model = "text-embedding-ada-002"
        response.usage = {"prompt_tokens": 4, "total_tokens": 4}
        texts = {"1": "text1", "2": "text2"}

        with patch.object(embedder.client.embeddings, "create", return_value=response) as mock_create:
            embedder._embed_batch(texts_to_embed=texts, batch_size=10)

        assert mock_create.call_count == 1
        assert mock_create.call_args.kwargs["encoding_format"] == "float"

    @pytest.mark.asyncio
    async def test_embed_batch_requests_float_encoding_format_async(self):
        # Same requirement as the sync path above, but this one was missing it (see #12663).
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake_api_key"))
        await embedder.warm_up_async()
        assert embedder.async_client is not None

        response = Mock()
        response.data = [Mock(embedding=[0.1, 0.2, 0.3]), Mock(embedding=[0.4, 0.5, 0.6])]
        response.model = "text-embedding-ada-002"
        response.usage = {"prompt_tokens": 4, "total_tokens": 4}
        texts = {"1": "text1", "2": "text2"}

        with patch.object(
            embedder.async_client.embeddings, "create", new=AsyncMock(return_value=response)
        ) as mock_create:
            await embedder._embed_batch_async(texts_to_embed=texts, batch_size=10)

        assert mock_create.call_count == 1
        assert mock_create.call_args.kwargs["encoding_format"] == "float"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("concurrency_limit", [1, 3])
    async def test_run_async_bounds_concurrent_requests_and_keeps_order(self, concurrency_limit):
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake_api_key"),
            batch_size=2,
            progress_bar=False,
            concurrency_limit=concurrency_limit,
        )
        await embedder.warm_up_async()
        assert embedder.async_client is not None
        docs = [Document(content=f"doc {i}") for i in range(12)]
        state = {"in_flight": 0, "peak": 0, "calls": 0}

        async def fake_create(**kwargs):
            call_index = state["calls"]
            state["calls"] += 1
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
            # later requests finish first, so results arrive out of order when running concurrently
            await asyncio.sleep(0.01 * (6 - call_index))
            state["in_flight"] -= 1
            return _embedding_response([[float(text.split()[-1])] for text in kwargs["input"]])

        with patch.object(embedder.async_client.embeddings, "create", new=fake_create):
            result = await embedder.run_async(documents=docs)

        assert state["calls"] == 6
        assert state["peak"] == concurrency_limit
        assert [doc.embedding for doc in result["documents"]] == [[float(i)] for i in range(12)]
        assert result["meta"] == {"model": "text-embedding-3-small", "usage": {"prompt_tokens": 12, "total_tokens": 12}}

    @pytest.mark.asyncio
    async def test_run_async_concurrent_failure_leaves_other_batches_embedded(self, caplog):
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake_api_key"), batch_size=1, progress_bar=False, concurrency_limit=3
        )
        await embedder.warm_up_async()
        assert embedder.async_client is not None
        docs = [Document(content=f"doc {i}") for i in range(3)]

        async def fake_create(**kwargs):
            if kwargs["input"] == ["doc 1"]:
                raise APIError(message="Mocked error", request=Mock(headers={}), body=None)
            return _embedding_response([[1.0]])

        with patch.object(embedder.async_client.embeddings, "create", new=fake_create):
            result = await embedder.run_async(documents=docs)

        assert [doc.embedding for doc in result["documents"]] == [[1.0], None, [1.0]]
        assert result["meta"]["usage"] == {"prompt_tokens": 2, "total_tokens": 2}
        assert "Failed embedding of documents" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("concurrency_limit", [1, 2])
    async def test_run_async_raise_on_failure_stops_queued_batches(self, concurrency_limit):
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token("fake_api_key"),
            batch_size=1,
            progress_bar=False,
            raise_on_failure=True,
            concurrency_limit=concurrency_limit,
        )
        await embedder.warm_up_async()
        assert embedder.async_client is not None
        docs = [Document(content=f"doc {i}") for i in range(4)]
        mock_create = AsyncMock(side_effect=APIError(message="Mocked error", request=Mock(headers={}), body=None))

        with patch.object(embedder.async_client.embeddings, "create", new=mock_create):
            with pytest.raises(APIError, match="Mocked error"):
                await embedder.run_async(documents=docs)

        # the batches queued behind the failing one are never sent
        assert mock_create.call_count == 1

    @pytest.mark.skipif(os.environ.get("OPENAI_API_KEY", "") == "", reason="OPENAI_API_KEY is not set")
    @pytest.mark.integration
    def test_run(self):
        docs = [
            Document(content="I love cheese", meta={"topic": "Cuisine"}),
            Document(content="A transformer is a deep learning architecture", meta={"topic": "ML"}),
        ]

        model = "text-embedding-ada-002"

        embedder = OpenAIDocumentEmbedder(model=model, meta_fields_to_embed=["topic"], embedding_separator=" | ")

        result = embedder.run(documents=docs)
        assert embedder.client is not None
        documents_with_embeddings = result["documents"]

        assert isinstance(documents_with_embeddings, list)
        assert len(documents_with_embeddings) == len(docs)
        for doc, new_doc in zip(docs, documents_with_embeddings, strict=True):
            assert doc.embedding is None
            assert new_doc is not doc
            assert isinstance(new_doc, Document)
            assert isinstance(new_doc.embedding, list)
            assert len(new_doc.embedding) == 1536
            assert all(isinstance(x, float) for x in new_doc.embedding)

        assert "text" in result["meta"]["model"] and "ada" in result["meta"]["model"], (
            "The model name does not contain 'text' and 'ada'"
        )

        assert result["meta"]["usage"] == {"prompt_tokens": 15, "total_tokens": 15}, "Usage information does not match"

    @pytest.mark.skipif(os.environ.get("OPENAI_API_KEY", "") == "", reason="OPENAI_API_KEY is not set")
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_run_async(self):
        embedder = OpenAIDocumentEmbedder(
            model="text-embedding-ada-002", meta_fields_to_embed=["topic"], embedding_separator=" | "
        )
        docs = [
            Document(content="I love cheese", meta={"topic": "Cuisine"}),
            Document(content="A transformer is a deep learning architecture", meta={"topic": "ML"}),
        ]

        result = await embedder.run_async(documents=docs)
        assert embedder.async_client is not None
        documents_with_embeddings = result["documents"]

        assert isinstance(documents_with_embeddings, list)
        assert len(documents_with_embeddings) == len(docs)
        for doc, new_doc in zip(docs, documents_with_embeddings, strict=True):
            assert doc.embedding is None
            assert new_doc is not doc
            assert isinstance(new_doc, Document)
            assert isinstance(new_doc.embedding, list)
            assert len(new_doc.embedding) == 1536
            assert all(isinstance(x, float) for x in new_doc.embedding)

        assert "text" in result["meta"]["model"] and "ada" in result["meta"]["model"], (
            "The model name does not contain 'text' and 'ada'"
        )

        assert result["meta"]["usage"] == {"prompt_tokens": 15, "total_tokens": 15}, "Usage information does not match"

        # Close async client; suppress RuntimeError if the event loop is already closed
        with contextlib.suppress(RuntimeError):
            await embedder.close_async()


@pytest.fixture
def mock_openai_clients(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    sync_cls = MagicMock(name="OpenAI")
    async_cls = MagicMock(name="AsyncOpenAI")
    async_cls.return_value.close = AsyncMock()
    monkeypatch.setattr(openai_document_embedder_module, "OpenAI", sync_cls)
    monkeypatch.setattr(openai_document_embedder_module, "AsyncOpenAI", async_cls)
    return sync_cls, async_cls


class TestComponentLifecycle:
    def test_warm_up_uses_default_timeout_and_max_retries(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
        embedder = OpenAIDocumentEmbedder()
        embedder.warm_up()
        assert embedder.client is not None
        assert embedder.client.max_retries == 5
        assert embedder.client.timeout == 30.0

    def test_warm_up_uses_timeout_and_max_retries_from_parameters(self):
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"), timeout=40.0, max_retries=1)
        embedder.warm_up()
        assert embedder.client is not None
        assert embedder.client.max_retries == 1
        assert embedder.client.timeout == 40.0

    def test_warm_up_uses_timeout_and_max_retries_from_env_vars(self, monkeypatch):
        monkeypatch.setenv("OPENAI_TIMEOUT", "100")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "10")
        embedder = OpenAIDocumentEmbedder(api_key=Secret.from_token("fake-api-key"))
        embedder.warm_up()
        assert embedder.client is not None
        assert embedder.client.max_retries == 10
        assert embedder.client.timeout == 100.0

    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        embedder = OpenAIDocumentEmbedder()
        with pytest.raises(ValueError, match="None of the .* environment variables are set"):
            embedder.warm_up()

    def test_sync_lifecycle(self, mock_openai_clients):
        sync_cls, _ = mock_openai_clients
        sync_client = sync_cls.return_value
        embedder = OpenAIDocumentEmbedder()
        assert embedder.client is None
        assert embedder.async_client is None

        embedder.warm_up()
        assert embedder.client is sync_cls.return_value
        assert embedder.async_client is None

        embedder.close()
        sync_client.close.assert_called_once()
        assert embedder.client is None

    async def test_async_lifecycle(self, mock_openai_clients):
        _, async_cls = mock_openai_clients
        async_client = async_cls.return_value
        embedder = OpenAIDocumentEmbedder()

        await embedder.warm_up_async()
        assert embedder.async_client is async_cls.return_value
        assert embedder.client is None

        await embedder.close_async()
        async_client.close.assert_awaited_once()
        assert embedder.async_client is None

    async def test_close_is_safe_without_warm_up(self, mock_openai_clients):
        embedder = OpenAIDocumentEmbedder()
        embedder.close()
        await embedder.close_async()
        assert embedder.client is None
        assert embedder.async_client is None

    async def test_close_and_close_async_are_independent(self, mock_openai_clients):
        embedder = OpenAIDocumentEmbedder()
        embedder.warm_up()
        await embedder.warm_up_async()

        embedder.close()
        assert embedder.client is None
        assert embedder.async_client is not None

        await embedder.close_async()
        assert embedder.async_client is None


def _embedding_response(embeddings: list[list[float]]) -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        data=[Embedding(embedding=e, index=i, object="embedding") for i, e in enumerate(embeddings)],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=len(embeddings), total_tokens=len(embeddings)),
    )
