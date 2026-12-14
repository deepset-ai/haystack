# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Literal

from jinja2 import meta
from jinja2.sandbox import SandboxedEnvironment

from haystack import Document, component, default_from_dict, default_to_dict, logging, tracing
from haystack.components.converters.image.document_to_image import DocumentToImageContent
from haystack.components.generators.chat.types import ChatGenerator
from haystack.components.generators.utils import _trace_chat_generator_run
from haystack.core.serialization import component_to_dict, copy_for_deserialization
from haystack.dataclasses import ImageContent, TextContent
from haystack.dataclasses.chat_message import ChatMessage
from haystack.utils import deserialize_chatgenerator_inplace
from haystack.utils.async_utils import _execute_component_async
from haystack.utils.misc import _parse_dict_from_json

logger = logging.getLogger(__name__)


# Reserved key in the LLM JSON response that holds the main document text.
DOCUMENT_CONTENT_KEY = "document_content"


DEFAULT_PROMPT_TEMPLATE = """
You are part of an information extraction pipeline that extracts the content of image-based documents.

Extract the content from the provided image.
You need to extract the content exactly.
Format everything as markdown.
Make sure to retain the reading order of the document.

**Visual Elements**
Do not extract figures, drawings, maps, graphs or any other visual elements.
Instead, add a caption that describes briefly what you see in the visual element.
You must describe each visual element.
If you only see a visual element without other content, you must describe this visual element.
Enclose each image caption with [img-caption][/img-caption]

**Tables**
Make sure to format the table in markdown.
Add a short caption below the table that describes the table's content.
Enclose each table caption with [table-caption][/table-caption].
The caption must be placed below the extracted table.

**Forms**
Reproduce checkbox selections with markdown.

Return a single JSON object. It must contain the key "document_content" with the extracted text as value.

No markdown, no code fence, only raw JSON.

Document:"""


@component
class LLMDocumentContentExtractor:
    """
    Extracts textual content and optionally metadata from image-based documents using a vision-enabled LLM.

    One prompt and one LLM call per document. The component converts each document to an image via
    DocumentToImageContent and sends it to the ChatGenerator. The prompt must not contain Jinja variables.

    Response handling:
    - If the LLM returns a **plain string** (non-JSON or not a JSON object), it is written to the document's content.
    - If the LLM returns a **JSON object with only the key** `document_content`, that value is written to content.
    - If the LLM returns a **JSON object with multiple keys**, the value of `document_content` (if present) is
      written to content and all other keys are merged into the document's metadata.

    The ChatGenerator can be configured to return JSON. For example, with the OpenAIResponsesChatGenerator, pass
    `{"text": {"format": {"type": "json_schema", ...}}}` in `generation_kwargs` as shown in the usage example below.

    Documents that fail extraction are returned in `failed_documents` with the error in their `extraction_error`
    metadata field.

    ### Usage example

    ```python
    from haystack import Document
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.components.extractors.image import LLMDocumentContentExtractor

    prompt = \"\"\"
    Extract the content from the provided image.
    Format everything as markdown. Return only the extracted content as a JSON object with the key 'document_content'.
    No markdown, no code fence, only raw JSON.

    Extract metadata about the image like source of the image, date of creation, etc. if you can.
    Return this metadata as additional key-value pairs in the same JSON object.
    \"\"\"

    chat_generator = OpenAIResponsesChatGenerator(
            generation_kwargs={
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "entity_extraction",
                            "strict": False,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "document_content": {"type": "string"},
                                    "author": {"type": "string"},
                                    "date": {"type": "string"},
                                    "document_type": {"type": "string"},
                                    "title": {"type": "string"},
                                },
                                "additionalProperties": False,
                            },
                        },
                    }
                }
            )

    extractor = LLMDocumentContentExtractor(
        chat_generator=chat_generator,
        file_path_meta_field="file_path",
        raise_on_failure=False
    )

    documents = [
        Document(content="", meta={"file_path": "test/test_files/images/image_metadata.png"}),
        Document(content="", meta={"file_path": "test/test_files/images/apple.jpg", "page_number": 1})
    ]
    result = extractor.run(documents=documents)
    updated_documents = result["documents"]
    ```
    """

    def __init__(
        self,
        *,
        chat_generator: ChatGenerator,
        prompt: str = DEFAULT_PROMPT_TEMPLATE,
        file_path_meta_field: str = "file_path",
        root_path: str | None = None,
        detail: Literal["auto", "high", "low"] | None = None,
        size: tuple[int, int] | None = None,
        raise_on_failure: bool = False,
        max_workers: int = 3,
    ) -> None:
        """
        Initialize the LLMDocumentContentExtractor component.

        :param chat_generator: A ChatGenerator that supports vision input. Optionally configured for JSON
            (e.g. `{"text": {"format": {"type": "json_schema", ...}}}` in `generation_kwargs` when using the
            OpenAIResponsesChatGenerator).
        :param prompt: Prompt for extraction. Must not contain Jinja variables.
        :param file_path_meta_field: The metadata field in the Document that contains the file path to the image or PDF.
        :param root_path: The root directory path where document files are located. If provided, file paths in
            document metadata will be resolved relative to this path and are guaranteed to stay within it. If None,
            file paths are treated as absolute paths with no containment check.
            Security: this component reads the file referenced by `file_path_meta_field` from the host filesystem. If
            document metadata may be influenced by untrusted input, set `root_path` to a dedicated data directory so
            that path-traversal payloads (e.g. absolute paths or `../`) are rejected instead of read.
        :param detail: Optional detail level of the image (only supported by OpenAI). Can be "auto", "high", or "low".
        :param size: If provided, resizes the image to fit within (width, height) while keeping aspect ratio.
        :param raise_on_failure: If True, exceptions from the LLM are raised. If False, documents that fail extraction
            are returned in `failed_documents` with the error in their `extraction_error` metadata field.
        :param max_workers: Maximum number of threads for parallel LLM calls.
        :raises ValueError: If `max_workers` is not greater than 0.
        """
        if max_workers <= 0:
            raise ValueError(f"max_workers must be greater than 0, but got {max_workers}")
        self._chat_generator = chat_generator
        self.prompt = prompt
        self.file_path_meta_field = file_path_meta_field
        self.root_path = root_path or ""
        self.detail = detail
        self.size = size
        LLMDocumentContentExtractor._validate_prompt_no_variables(prompt)
        self.raise_on_failure = raise_on_failure
        self.max_workers = max_workers
        self._document_to_image_content = DocumentToImageContent(
            file_path_meta_field=file_path_meta_field, root_path=root_path, detail=detail, size=size
        )

    def warm_up(self) -> None:
        """
        Warm up the underlying chat generator.
        """
        if hasattr(self._chat_generator, "warm_up"):
            self._chat_generator.warm_up()

    async def warm_up_async(self) -> None:
        """
        Warm up the underlying chat generator on the serving event loop.
        """
        if hasattr(self._chat_generator, "warm_up_async"):
            await self._chat_generator.warm_up_async()
        elif hasattr(self._chat_generator, "warm_up"):
            self._chat_generator.warm_up()

    def close(self) -> None:
        """
        Release the underlying chat generator's resources.
        """
        if hasattr(self._chat_generator, "close"):
            self._chat_generator.close()

    async def close_async(self) -> None:
        """
        Release the underlying chat generator's async resources.
        """
        if hasattr(self._chat_generator, "close_async"):
            await self._chat_generator.close_async()
        elif hasattr(self._chat_generator, "close"):
            self._chat_generator.close()

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            chat_generator=component_to_dict(obj=self._chat_generator, name="chat_generator"),
            prompt=self.prompt,
            file_path_meta_field=self.file_path_meta_field,
            root_path=self.root_path,
            detail=self.detail,
            size=self.size,
            raise_on_failure=self.raise_on_failure,
            max_workers=self.max_workers,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LLMDocumentContentExtractor":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary with serialized data.
        :returns:
            An instance of the component.
        """
        data = copy_for_deserialization(data)
        init_params = data.get("init_parameters", {})
        deserialize_chatgenerator_inplace(init_params, key="chat_generator")

        return default_from_dict(cls, data)

    @staticmethod
    def _validate_prompt_no_variables(prompt: str) -> None:
        ast = SandboxedEnvironment().parse(prompt)
        template_variables = meta.find_undeclared_variables(ast)
        variables = list(template_variables)
        if variables:
            raise ValueError(
                f"The prompt must not have any variables, only instructions on how to extract the content of the "
                f"the image-based document. Found {','.join(variables)} in the prompt."
            )

    @staticmethod
    def _process_response(response_text: str) -> tuple[str | None, dict[str, Any], str | None]:
        """
        Parse LLM response. Returns (content, meta_updates, error).

        - Plain string (non-JSON): use entire response as document content;
        - Valid JSON object: use key `document_content` for Document.content and all other keys for Document.metadata;
        - Valid JSON but not an object (e.g. array or primitive), report an error;
        """
        try:
            parsed = _parse_dict_from_json(response_text, raise_on_failure=True)
        except json.JSONDecodeError:
            return response_text, {}, None
        except ValueError:
            return None, {}, "Response must be a JSON object, not an array or primitive."

        content = parsed.get(DOCUMENT_CONTENT_KEY)
        meta_updates = {k: v for k, v in parsed.items() if k != DOCUMENT_CONTENT_KEY}
        return content, meta_updates, None

    @staticmethod
    def _fail(document: Document, error: str) -> tuple[Document, bool]:
        """Return a copy of `document` with `extraction_error` set, flagged as failed."""
        return replace(document, meta={**document.meta, "extraction_error": error}), False

    def _run_on_thread(
        self, document: Document, image_content: ImageContent | None, parent_span: tracing.Span | None = None
    ) -> tuple[Document, bool]:
        """
        Execute the LLM inference in a separate thread for each document.

        :param document: The document to extract content for.
        :param image_content: The image content for the document, or None if conversion failed.
        :param parent_span: Span to nest the generator span under, captured on the calling thread.
        :returns:
            The updated document and True on success, or the document with failure metadata and False.
        """
        if image_content is None:
            return self._fail(document, "Document could not be converted to an image, skipping LLM call.")

        # the prompt is the same for all documents, so we can set it up once here for each document/thread
        message = ChatMessage.from_user(content_parts=[TextContent(text=self.prompt), image_content])

        try:
            with _trace_chat_generator_run(
                self._chat_generator, {"messages": [message]}, parent_span=parent_span
            ) as span:
                result = self._chat_generator.run(messages=[message])
                span.set_content_tag("haystack.component.output", result)
        except Exception as e:
            if self.raise_on_failure:
                raise e
            logger.exception(
                "LLMDocumentContentExtractor failed during chat generation. Returning the document in "
                "failed_documents. Error: {error}",
                error=e,
            )
            return self._fail(document, "LLM failed with exception: " + str(e))

        return self._process_llm_results(document, result["replies"][0])

    async def _run_async(
        self, document: Document, image_content: ImageContent | None, parent_span: tracing.Span | None = None
    ) -> tuple[Document, bool]:
        """
        Execute the LLM inference asynchronously for each document.

        :param document: The document to extract content for.
        :param image_content: The image content for the document, or None if conversion failed.
        :param parent_span: Span to nest the generator span under, captured on the calling task.
        :returns:
            The updated document and True on success, or the document with failure metadata and False.
        """
        if image_content is None:
            return self._fail(document, "Document could not be converted to an image, skipping LLM call.")

        # the prompt is the same for all documents, so we can set it up once here for each document
        message = ChatMessage.from_user(content_parts=[TextContent(text=self.prompt), image_content])

        try:
            with _trace_chat_generator_run(
                self._chat_generator, {"messages": [message]}, parent_span=parent_span
            ) as span:
                result = await _execute_component_async(self._chat_generator, messages=[message])
                span.set_content_tag("haystack.component.output", result)
        except Exception as e:
            if self.raise_on_failure:
                raise e
            logger.exception(
                "LLMDocumentContentExtractor failed during chat generation. Returning the document in "
                "failed_documents. Error: {error}",
                error=e,
            )
            return self._fail(document, "LLM failed with exception: " + str(e))

        return self._process_llm_results(document, result["replies"][0])

    @staticmethod
    def _process_llm_results(document: Document, reply: ChatMessage) -> tuple[Document, bool]:
        """
        Process one document's LLM reply using the unified response logic.

        Returns (updated_document, True if success else False).
        """
        # remove potentially existing error metadata from previous runs
        new_meta = {**document.meta}
        new_meta.pop("extraction_error", None)

        # process the LLM response considering the possible response formats
        content, meta_updates, error = LLMDocumentContentExtractor._process_response(reply.text or "")

        if error:
            logger.warning(
                "LLMDocumentContentExtractor couldn't use the ChatGenerator response for document {document_id}. "
                "Returning the document in failed_documents. Error: {error}",
                document_id=document.id,
                error=error,
            )
            new_meta["extraction_error"] = error
            return replace(document, meta=new_meta), False

        new_meta.update(meta_updates)
        final_content = document.content if content is None else content
        return replace(document, content=final_content, meta=new_meta), True

    @component.output_types(documents=list[Document], failed_documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Run extraction on image-based documents. One LLM call per document.

        :param documents: A list of image-based documents to process. Each must have a valid file path in its metadata.
        :returns:
            A dictionary with "documents" (successfully processed) and "failed_documents" (with failure metadata).
        """
        if not documents:
            return {"documents": [], "failed_documents": []}

        self.warm_up()

        image_contents = self._document_to_image_content.run(documents=documents)["image_contents"]

        # Capture the current span here so worker threads nest their generator spans under the component span.
        parent_span = tracing.tracer.current_span()

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = executor.map(
                lambda document, image_content: self._run_on_thread(document, image_content, parent_span=parent_span),
                documents,
                image_contents,
            )

        successful_documents = []
        failed_documents = []
        for doc, success in results:
            if success:
                successful_documents.append(doc)
            else:
                failed_documents.append(doc)

        return {"documents": successful_documents, "failed_documents": failed_documents}

    @component.output_types(documents=list[Document], failed_documents=list[Document])
    async def run_async(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Asynchronously run extraction on image-based documents. One LLM call per document.

        This is the asynchronous version of the `run` method. It has the same parameters and return values
        but can be used with `await` in an async code. LLM calls are made concurrently, bounded by `max_workers`.
        If the chat generator only implements a synchronous `run` method, it is executed in a thread to avoid
        blocking the event loop.

        :param documents: A list of image-based documents to process. Each must have a valid file path in its metadata.
        :returns:
            A dictionary with "documents" (successfully processed) and "failed_documents" (with failure metadata).
        """
        if not documents:
            return {"documents": [], "failed_documents": []}

        await self.warm_up_async()

        # Reading the files and rendering PDF pages is blocking work and `DocumentToImageContent` has no
        # `run_async`, so it runs in a thread instead of on the event loop.
        conversion_result = await _execute_component_async(self._document_to_image_content, documents=documents)
        image_contents = conversion_result["image_contents"]

        # Capture the current span here so concurrent tasks nest their generator spans under the component span.
        parent_span = tracing.tracer.current_span()

        # Run the LLM on each image content, bounding concurrency per task so max_workers is enforced.
        sem = asyncio.Semaphore(self.max_workers)

        async def _bounded_run(document: Document, image_content: ImageContent | None) -> tuple[Document, bool]:
            async with sem:
                return await self._run_async(document, image_content, parent_span=parent_span)

        results = await asyncio.gather(
            *[
                _bounded_run(document, image_content)
                for document, image_content in zip(documents, image_contents, strict=True)
            ]
        )

        successful_documents = []
        failed_documents = []
        for doc, success in results:
            if success:
                successful_documents.append(doc)
            else:
                failed_documents.append(doc)

        return {"documents": successful_documents, "failed_documents": failed_documents}
