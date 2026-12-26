# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from haystack import Document, Pipeline
from haystack.components.extractors import LLMMetadataExtractor
from haystack.components.generators.chat import MockChatGenerator, OpenAIChatGenerator
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore


class ErrorKeyChatGenerator:
    """Wrapper-style generator whose output dict always includes an "error" field."""

    def __init__(self, response: str) -> None:
        self._response = response

    def run(self, messages: list[ChatMessage], **kwargs: Any) -> dict[str, Any]:
        return {"replies": [ChatMessage.from_assistant(self._response)], "error": None}

    async def run_async(self, messages: list[ChatMessage], **kwargs: Any) -> dict[str, Any]:
        return self.run(messages, **kwargs)


@pytest.fixture
def ner_prompt() -> str:
    return """-Goal-
Given text and a list of entity types, identify all entities of those types from the text.

-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: Name of the entity, capitalized
- entity_type: One of the following types: [organization, product, service, industry]
Format each entity as {"entity": <entity_name>, "entity_type": <entity_type>}

2. Return output in a single list with all the entities identified in steps 1.

-Examples-
######################
Example 1:
entity_types: [organization, person, partnership, financial metric, product, service, industry, investment strategy, market trend]
text: Another area of strength is our co-brand issuance. Visa is the primary network partner for eight of the top
10 co-brand partnerships in the US today and we are pleased that Visa has finalized a multi-year extension of
our successful credit co-branded partnership with Alaska Airlines, a portfolio that benefits from a loyal customer
base and high cross-border usage.
We have also had significant co-brand momentum in CEMEA. First, we launched a new co-brand card in partnership
with Qatar Airways, British Airways and the National Bank of Kuwait. Second, we expanded our strong global
Marriott relationship to launch Qatar's first hospitality co-branded card with Qatar Islamic Bank. Across the
United Arab Emirates, we now have exclusive agreements with all the leading airlines marked by a recent
agreement with Emirates Skywards.
And we also signed an inaugural Airline co-brand agreement in Morocco with Royal Air Maroc. Now newer digital
issuers are equally
------------------------
output:
{"entities": [{"entity": "Visa", "entity_type": "company"}, {"entity": "Alaska Airlines", "entity_type": "company"}, {"entity": "Qatar Airways", "entity_type": "company"}, {"entity": "British Airways", "entity_type": "company"}, {"entity": "National Bank of Kuwait", "entity_type": "company"}, {"entity": "Marriott", "entity_type": "company"}, {"entity": "Qatar Islamic Bank", "entity_type": "company"}, {"entity": "Emirates Skywards", "entity_type": "company"}, {"entity": "Royal Air Maroc", "entity_type": "company"}]}
#############################
-Real Data-
######################
entity_types: [company, organization, person, country, product, service]
text: {{ document.content }}
######################
output:
"""  # noqa: E501


class TestLLMMetadataExtractor:
    def test_init(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"temperature": 0.5})

        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}", expected_keys=["key1", "key2"], chat_generator=chat_generator
        )
        assert isinstance(extractor._chat_generator, OpenAIChatGenerator)
        # Not testing specific model name, just that it's set (truthy)
        assert extractor._chat_generator.model
        assert extractor._chat_generator.generation_kwargs == {"temperature": 0.5}
        assert extractor.expected_keys == ["key1", "key2"]

    def test_init_missing_prompt_variable(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator()

        with pytest.raises(ValueError):
            _ = LLMMetadataExtractor(
                prompt="prompt {{ wrong_variable }}", expected_keys=["key1", "key2"], chat_generator=chat_generator
            )

    def test_init_no_prompt_variable(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator()

        with pytest.raises(ValueError, match="exactly one variable called 'document'.*no variables"):
            _ = LLMMetadataExtractor(prompt="prompt without variables", chat_generator=chat_generator)

    def test_init_too_many_prompt_variables(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator()

        with pytest.raises(ValueError, match="exactly one variable called 'document'"):
            _ = LLMMetadataExtractor(prompt="prompt {{ document.content }} {{ extra }}", chat_generator=chat_generator)

    @pytest.mark.parametrize("max_workers", [-1, 0])
    def test_init_with_invalid_max_workers_raises(self, monkeypatch, max_workers):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator()

        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _ = LLMMetadataExtractor(
                prompt="prompt {{ document.content }}", chat_generator=chat_generator, max_workers=max_workers
            )

    def test_init_fails_without_chat_generator(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        with pytest.raises(TypeError):
            _ = LLMMetadataExtractor(  # type: ignore[call-arg]
                prompt="prompt {{document.content}}", expected_keys=["key1", "key2"]
            )

    def test_to_dict_openai(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"temperature": 0.5})
        extractor = LLMMetadataExtractor(
            prompt="some prompt that was used with the LLM {{document.content}}",
            expected_keys=["key1", "key2"],
            chat_generator=chat_generator,
            raise_on_failure=True,
        )
        extractor_dict = extractor.to_dict()

        assert extractor_dict == {
            "type": "haystack.components.extractors.llm_metadata_extractor.LLMMetadataExtractor",
            "init_parameters": {
                "prompt": "some prompt that was used with the LLM {{document.content}}",
                "expected_keys": ["key1", "key2"],
                "raise_on_failure": True,
                "chat_generator": chat_generator.to_dict(),
                "page_range": None,
                "max_workers": 3,
            },
        }

    def test_from_dict_openai(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"temperature": 0.5})

        extractor_dict = {
            "type": "haystack.components.extractors.llm_metadata_extractor.LLMMetadataExtractor",
            "init_parameters": {
                "prompt": "some prompt that was used with the LLM {{document.content}}",
                "expected_keys": ["key1", "key2"],
                "chat_generator": chat_generator.to_dict(),
                "raise_on_failure": True,
            },
        }
        extractor = LLMMetadataExtractor.from_dict(extractor_dict)
        assert extractor.raise_on_failure is True
        assert extractor.expected_keys == ["key1", "key2"]
        assert extractor.prompt == "some prompt that was used with the LLM {{document.content}}"
        assert isinstance(extractor._chat_generator, OpenAIChatGenerator)
        assert extractor._chat_generator.to_dict() == chat_generator.to_dict()

    def test_prepare_prompts(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        extractor = LLMMetadataExtractor(
            prompt="some_user_definer_prompt {{document.content}}", chat_generator=OpenAIChatGenerator()
        )
        docs = [
            Document(content="deepset was founded in 2018 in Berlin, and is known for its Haystack framework"),
            Document(
                content="Hugging Face is a company founded in Paris, France and is known for its Transformers library"
            ),
        ]
        prompts = extractor._prepare_prompts(docs)

        assert prompts == [
            ChatMessage.from_dict(
                {
                    "_role": "user",
                    "_meta": {},
                    "_name": None,
                    "_content": [
                        {
                            "text": "some_user_definer_prompt deepset was founded in 2018 in Berlin, and is known for "
                            "its Haystack framework"
                        }
                    ],
                }
            ),
            ChatMessage.from_dict(
                {
                    "_role": "user",
                    "_meta": {},
                    "_name": None,
                    "_content": [
                        {
                            "text": "some_user_definer_prompt Hugging Face is a company founded in Paris, France and "
                            "is known for its Transformers library"
                        }
                    ],
                }
            ),
        ]

    def test_prepare_prompts_empty_document(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        extractor = LLMMetadataExtractor(
            prompt="some_user_definer_prompt {{document.content}}", chat_generator=OpenAIChatGenerator()
        )
        docs = [
            Document(content=""),
            Document(
                content="Hugging Face is a company founded in Paris, France and is known for its Transformers library"
            ),
        ]
        prompts = extractor._prepare_prompts(docs)
        assert prompts == [
            None,
            ChatMessage.from_dict(
                {
                    "_role": "user",
                    "_meta": {},
                    "_name": None,
                    "_content": [
                        {
                            "text": "some_user_definer_prompt Hugging Face is a company founded in Paris, "
                            "France and is known for its Transformers library"
                        }
                    ],
                }
            ),
        ]

    def test_prepare_prompts_expanded_range(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        extractor = LLMMetadataExtractor(
            prompt="some_user_definer_prompt {{document.content}}",
            chat_generator=OpenAIChatGenerator(),
            page_range=["1-2"],
        )
        docs = [
            Document(
                content="Hugging Face is a company founded in Paris, France and is known for its Transformers "
                "library\fPage 2\fPage 3"
            )
        ]
        prompts = extractor._prepare_prompts(docs, expanded_range=[1, 2])

        assert prompts == [
            ChatMessage.from_dict(
                {
                    "_role": "user",
                    "_meta": {},
                    "_name": None,
                    "_content": [
                        {
                            "text": "some_user_definer_prompt Hugging Face is a company founded in Paris, France and "
                            "is known for its Transformers library\x0cPage 2\x0c"
                        }
                    ],
                }
            )
        ]

    @pytest.mark.parametrize(
        ("content", "page_range"),
        [
            pytest.param("\f\f", None, id="scanned_pdf_without_text"),
            pytest.param("\fPage 2", ["1"], id="selected_page_is_blank"),
            pytest.param("Page 1", ["2"], id="selected_page_does_not_exist"),
        ],
    )
    def test_run_skips_llm_call_when_there_is_no_text(self, content: str, page_range: list[str | int] | None) -> None:
        chat_generator = Mock()
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=chat_generator)

        result = extractor.run(documents=[Document(content=content)], page_range=page_range)

        chat_generator.run.assert_not_called()
        assert result["documents"] == []
        assert len(result["failed_documents"]) == 1
        assert result["failed_documents"][0].content == content
        assert result["failed_documents"][0].meta == {
            "metadata_extraction_error": "Document has no content, skipping LLM call.",
            "metadata_extraction_response": None,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content,page_range", [("\f\f", None), ("\fPage 2", ["1"]), ("Page 1", ["2"])])
    async def test_run_async_skips_llm_call_when_there_is_no_text(self, content, page_range):
        chat_generator = Mock(spec=["run", "run_async"])
        chat_generator.run_async = AsyncMock()
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=chat_generator)
        document = Document(content=content)

        result = await extractor.run_async(documents=[document], page_range=page_range)

        chat_generator.run.assert_not_called()
        chat_generator.run_async.assert_not_awaited()
        assert result["documents"] == []
        assert len(result["failed_documents"]) == 1
        failed_document = result["failed_documents"][0]
        assert failed_document.id == document.id
        assert failed_document.content == content
        assert failed_document.meta["metadata_extraction_error"] == "Document has no content, skipping LLM call."
        assert document.meta == {}

    def test_run_no_documents(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=OpenAIChatGenerator())
        result = extractor.run(documents=[])
        assert result["documents"] == []
        assert result["failed_documents"] == []

    @pytest.mark.asyncio
    async def test_run_no_documents_async(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=OpenAIChatGenerator())
        result = await extractor.run_async(documents=[])
        assert result["documents"] == []
        assert result["failed_documents"] == []

    def test_run_clears_failure_metadata_after_successful_empty_json_retry(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}", chat_generator=MockChatGenerator(responses=["not json", "{}"])
        )

        first_result = extractor.run(documents=[Document(content="content", meta={"source": "retry"})])
        failed_document = first_result["failed_documents"][0]
        assert "metadata_extraction_error" in failed_document.meta
        assert "metadata_extraction_response" in failed_document.meta

        retry_result = extractor.run(documents=first_result["failed_documents"])

        assert retry_result["failed_documents"] == []
        assert retry_result["documents"][0].meta == {"source": "retry"}

    def test_run_extracted_error_key_is_not_treated_as_failure(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="Extract the error type and severity from this log: {{document.content}}",
            expected_keys=["error", "severity"],
            chat_generator=MockChatGenerator(responses=['{"error": "timeout", "severity": "high"}']),
        )

        result = extractor.run(documents=[Document(content="2026-09-10 ERROR timeout after 30s")])

        assert result["failed_documents"] == []
        assert result["documents"][0].meta == {"error": "timeout", "severity": "high"}

    def test_run_generator_output_with_error_key_is_not_treated_as_failure(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}",
            expected_keys=["topic"],
            chat_generator=ErrorKeyChatGenerator(response='{"topic": "physics"}'),
        )

        result = extractor.run(documents=[Document(content="content"), Document(content="")])

        assert len(result["documents"]) == 1
        assert result["documents"][0].meta == {"topic": "physics"}
        assert len(result["failed_documents"]) == 1
        assert result["failed_documents"][0].meta == {
            "metadata_extraction_error": "Document has no content, skipping LLM call.",
            "metadata_extraction_response": None,
        }

    def test_run_raises_parse_error_when_raise_on_failure_is_true(self, caplog: pytest.LogCaptureFixture) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}",
            expected_keys=["key1"],
            chat_generator=MockChatGenerator(responses=['{"output": "valid json"}']),
            raise_on_failure=True,
        )

        with pytest.raises(ValueError, match="Missing expected keys"):
            extractor.run(documents=[Document(content="content")])
        assert "Response from the LLM is not valid JSON or missing expected keys" in caplog.text

    @pytest.mark.asyncio
    async def test_run_async_extracted_error_key_is_not_treated_as_failure(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="Extract the error type and severity from this log: {{document.content}}",
            expected_keys=["error", "severity"],
            chat_generator=MockChatGenerator(responses=['{"error": "timeout", "severity": "high"}']),
        )

        result = await extractor.run_async(documents=[Document(content="2026-09-10 ERROR timeout after 30s")])

        assert result["failed_documents"] == []
        assert result["documents"][0].meta == {"error": "timeout", "severity": "high"}

    @pytest.mark.asyncio
    async def test_run_async_generator_output_with_error_key_is_not_treated_as_failure(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}",
            expected_keys=["topic"],
            chat_generator=ErrorKeyChatGenerator(response='{"topic": "physics"}'),
        )

        result = await extractor.run_async(documents=[Document(content="content"), Document(content="")])

        assert len(result["documents"]) == 1
        assert result["documents"][0].meta == {"topic": "physics"}
        assert len(result["failed_documents"]) == 1
        assert result["failed_documents"][0].meta == {
            "metadata_extraction_error": "Document has no content, skipping LLM call.",
            "metadata_extraction_response": None,
        }

    @pytest.mark.asyncio
    async def test_run_async_raises_parse_error_when_raise_on_failure_is_true(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}",
            expected_keys=["key1"],
            chat_generator=MockChatGenerator(responses=['{"output": "valid json"}']),
            raise_on_failure=True,
        )

        with pytest.raises(ValueError, match="Missing expected keys"):
            await extractor.run_async(documents=[Document(content="content")])

    @pytest.mark.asyncio
    async def test_run_async_clears_failure_metadata_after_successful_empty_json_retry(self) -> None:
        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}", chat_generator=MockChatGenerator(responses=["not json", "{}"])
        )

        first_result = await extractor.run_async(documents=[Document(content="content", meta={"source": "retry"})])
        failed_document = first_result["failed_documents"][0]
        assert "metadata_extraction_error" in failed_document.meta
        assert "metadata_extraction_response" in failed_document.meta

        retry_result = await extractor.run_async(documents=first_result["failed_documents"])

        assert retry_result["failed_documents"] == []
        assert retry_result["documents"][0].meta == {"source": "retry"}

    def test_run_with_document_content_none(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        # Mock the chat generator to prevent actual LLM calls
        mock_chat_generator = Mock(spec=OpenAIChatGenerator)

        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}", chat_generator=mock_chat_generator, expected_keys=["some_key"]
        )

        # Document with None content
        doc_with_none_content = Document(content=None)
        # also test with empty string content
        doc_with_empty_content = Document(content="")
        docs = [doc_with_none_content, doc_with_empty_content]

        result = extractor.run(documents=docs)

        # Assert that the documents are in failed_documents
        assert len(result["documents"]) == 0
        assert len(result["failed_documents"]) == 2

        failed_doc_none = result["failed_documents"][0]
        assert failed_doc_none.id == doc_with_none_content.id
        assert "metadata_extraction_error" in failed_doc_none.meta
        assert failed_doc_none.meta["metadata_extraction_error"] == "Document has no content, skipping LLM call."
        assert "metadata_extraction_error" not in doc_with_none_content.meta

        failed_doc_empty = result["failed_documents"][1]
        assert failed_doc_empty.id == doc_with_empty_content.id
        assert "metadata_extraction_error" in failed_doc_empty.meta
        assert failed_doc_empty.meta["metadata_extraction_error"] == "Document has no content, skipping LLM call."
        assert "metadata_extraction_error" not in doc_with_empty_content.meta

        # Ensure no attempt was made to call the LLM
        mock_chat_generator.run.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_with_document_content_none_async(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        # Mock the chat generator to prevent actual LLM calls
        mock_chat_generator = Mock(spec=OpenAIChatGenerator)

        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}", chat_generator=mock_chat_generator, expected_keys=["some_key"]
        )

        # Document with None content
        doc_with_none_content = Document(content=None)
        # also test with empty string content
        doc_with_empty_content = Document(content="")
        docs = [doc_with_none_content, doc_with_empty_content]

        result = await extractor.run_async(documents=docs)

        # Assert that the documents are in failed_documents
        assert len(result["documents"]) == 0
        assert len(result["failed_documents"]) == 2

        failed_doc_none = result["failed_documents"][0]
        assert failed_doc_none.id == doc_with_none_content.id
        assert "metadata_extraction_error" in failed_doc_none.meta
        assert failed_doc_none.meta["metadata_extraction_error"] == "Document has no content, skipping LLM call."
        assert "metadata_extraction_error" not in doc_with_none_content.meta

        failed_doc_empty = result["failed_documents"][1]
        assert failed_doc_empty.id == doc_with_empty_content.id
        assert "metadata_extraction_error" in failed_doc_empty.meta
        assert failed_doc_empty.meta["metadata_extraction_error"] == "Document has no content, skipping LLM call."
        assert "metadata_extraction_error" not in doc_with_empty_content.meta

        # Ensure no attempt was made to call the LLM
        mock_chat_generator.run_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_async_respects_max_workers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

        max_workers = 2
        in_flight = 0
        peak_in_flight = 0

        mock_chat_generator = Mock(spec=OpenAIChatGenerator)

        async def fake_run_async(messages, **kwargs):
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                return {"replies": [ChatMessage.from_assistant('{"entities": []}')]}
            finally:
                in_flight -= 1

        mock_chat_generator.run_async = fake_run_async

        extractor = LLMMetadataExtractor(
            prompt="prompt {{document.content}}",
            chat_generator=mock_chat_generator,
            expected_keys=["entities"],
            max_workers=max_workers,
        )

        docs = [Document(content=f"doc {i}") for i in range(10)]
        result = await extractor.run_async(documents=docs)

        assert len(result["documents"]) == 10
        assert peak_in_flight <= max_workers

    @pytest.mark.integration
    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    def test_live_run(self, in_memory_doc_store: InMemoryDocumentStore, ner_prompt: str) -> None:
        docs = [
            Document(content="deepset was founded in 2018 in Berlin, and is known for its Haystack framework"),
            Document(
                content="Hugging Face is a company founded in Paris, France and is known for its Transformers library"
            ),
        ]

        extractor = LLMMetadataExtractor(
            prompt=ner_prompt,
            expected_keys=["entities"],
            chat_generator=OpenAIChatGenerator(
                model="gpt-5.6-luna",
                generation_kwargs={
                    "reasoning_effort": "none",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "entity_extraction",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "entities": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "entity": {"type": "string"},
                                                "entity_type": {"type": "string"},
                                            },
                                            "required": ["entity", "entity_type"],
                                            "additionalProperties": False,
                                        },
                                    }
                                },
                                "required": ["entities"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            ),
        )
        writer = DocumentWriter(document_store=in_memory_doc_store)
        pipeline = Pipeline()
        pipeline.add_component("extractor", extractor)
        pipeline.add_component("doc_writer", writer)
        pipeline.connect("extractor.documents", "doc_writer.documents")
        pipeline.run(data={"documents": docs})

        doc_store_docs = in_memory_doc_store.filter_documents()
        assert len(doc_store_docs) == 2
        assert "entities" in doc_store_docs[0].meta
        assert "entities" in doc_store_docs[1].meta

    @pytest.mark.asyncio
    @pytest.mark.integration
    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY", None),
        reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
    )
    async def test_live_run_async(self, in_memory_doc_store: InMemoryDocumentStore, ner_prompt: str) -> None:
        docs = [
            Document(content="deepset was founded in 2018 in Berlin, and is known for its Haystack framework"),
            Document(
                content="Hugging Face is a company founded in Paris, France and is known for its Transformers library"
            ),
        ]

        extractor = LLMMetadataExtractor(
            prompt=ner_prompt,
            expected_keys=["entities"],
            chat_generator=OpenAIChatGenerator(
                model="gpt-5.6-luna",
                generation_kwargs={
                    "reasoning_effort": "none",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "entity_extraction",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "entities": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "entity": {"type": "string"},
                                                "entity_type": {"type": "string"},
                                            },
                                            "required": ["entity", "entity_type"],
                                            "additionalProperties": False,
                                        },
                                    }
                                },
                                "required": ["entities"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            ),
        )
        writer = DocumentWriter(document_store=in_memory_doc_store)
        pipeline = Pipeline()
        pipeline.add_component("extractor", extractor)
        pipeline.add_component("doc_writer", writer)
        pipeline.connect("extractor.documents", "doc_writer.documents")
        await pipeline.run_async(data={"documents": docs})

        doc_store_docs = await in_memory_doc_store.filter_documents_async()
        assert len(doc_store_docs) == 2
        assert "entities" in doc_store_docs[0].meta
        assert "entities" in doc_store_docs[1].meta


class TestComponentLifecycle:
    def test_warm_up_delegates_to_inner_components(self):
        mock_chat_generator = Mock(spec=["run", "warm_up"])
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "warm_up"])
        extractor.warm_up()
        mock_chat_generator.warm_up.assert_called_once()
        extractor.splitter.warm_up.assert_called_once()

    async def test_warm_up_async_delegates_to_inner_components(self):
        mock_chat_generator = Mock(spec=["run", "warm_up", "warm_up_async"])
        mock_chat_generator.warm_up_async = AsyncMock()
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "warm_up_async"])
        extractor.splitter.warm_up_async = AsyncMock()
        await extractor.warm_up_async()
        mock_chat_generator.warm_up_async.assert_awaited_once()
        extractor.splitter.warm_up_async.assert_awaited_once()

    async def test_warm_up_async_falls_back_to_sync_warm_up(self):
        mock_chat_generator = Mock(spec=["run", "warm_up"])
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "warm_up"])
        await extractor.warm_up_async()
        mock_chat_generator.warm_up.assert_called_once()
        extractor.splitter.warm_up.assert_called_once()

    def test_close_delegates_to_inner_components(self):
        mock_chat_generator = Mock(spec=["run", "close"])
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "close"])
        extractor.close()
        mock_chat_generator.close.assert_called_once()
        extractor.splitter.close.assert_called_once()

    async def test_close_async_delegates_to_inner_components(self):
        mock_chat_generator = Mock(spec=["run", "close_async"])
        mock_chat_generator.close_async = AsyncMock()
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "close_async"])
        extractor.splitter.close_async = AsyncMock()
        await extractor.close_async()
        mock_chat_generator.close_async.assert_awaited_once()
        extractor.splitter.close_async.assert_awaited_once()

    async def test_close_async_falls_back_to_sync_close(self):
        mock_chat_generator = Mock(spec=["run", "close"])
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run", "close"])
        await extractor.close_async()
        mock_chat_generator.close.assert_called_once()
        extractor.splitter.close.assert_called_once()

    async def test_lifecycle_is_safe_when_inner_lacks_methods(self):
        mock_chat_generator = Mock(spec=["run"])
        extractor = LLMMetadataExtractor(prompt="prompt {{document.content}}", chat_generator=mock_chat_generator)
        extractor.splitter = Mock(spec=["run"])
        extractor.warm_up()
        await extractor.warm_up_async()
        extractor.close()
        await extractor.close_async()


class TestLLMMetadataExtractorTracing:
    def test_run_traces_token_usage_and_nests_per_document_spans(self, spying_tracer):
        # Two documents are processed on worker threads. Each generator span must expose the reply's token usage and
        # nest under the span active when run() was called, not under another document's generator span.
        extractor = LLMMetadataExtractor(
            prompt="Extract entities from: {{ document.content }}", chat_generator=MockChatGenerator('{"entities": []}')
        )

        documents = [Document(content="deepset is in Berlin."), Document(content="Paris is in France.")]
        with spying_tracer.trace("parent") as parent_span:
            extractor.run(documents=documents)

        gen_spans = [s for s in spying_tracer.spans if s.operation_name == "haystack.chat_generator.run"]
        assert len(gen_spans) == 2
        assert all(span.parent_span is parent_span for span in gen_spans)
        assert all(
            span.tags["haystack.component.output"]["replies"][0].meta["usage"]["total_tokens"] > 0 for span in gen_spans
        )


class TestLLMMetadataExtractorTracingAsync:
    @pytest.mark.asyncio
    async def test_run_async_traces_token_usage_and_nests_per_document_spans(self, spying_tracer):
        # Two documents are processed concurrently. Each generator span must expose the reply's token usage and nest
        # under the span active when run_async() was called, not under another document's generator span.
        extractor = LLMMetadataExtractor(
            prompt="Extract entities from: {{ document.content }}", chat_generator=MockChatGenerator('{"entities": []}')
        )

        documents = [Document(content="deepset is in Berlin."), Document(content="Paris is in France.")]
        with spying_tracer.trace("parent") as parent_span:
            await extractor.run_async(documents=documents)

        gen_spans = [s for s in spying_tracer.spans if s.operation_name == "haystack.chat_generator.run"]
        assert len(gen_spans) == 2
        assert all(span.parent_span is parent_span for span in gen_spans)
        assert all(
            span.tags["haystack.component.output"]["replies"][0].meta["usage"]["total_tokens"] > 0 for span in gen_spans
        )
