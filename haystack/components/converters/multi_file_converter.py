# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from enum import StrEnum
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from haystack import Document, Pipeline, component, default_from_dict, default_to_dict, super_component
from haystack.components.converters import (
    CSVToDocument,
    DOCXToDocument,
    HTMLToDocument,
    JSONConverter,
    PPTXToDocument,
    PyPDFToDocument,
    TextFileToDocument,
    XLSXToDocument,
)
from haystack.components.joiners import DocumentJoiner
from haystack.components.routers import FileTypeRouter
from haystack.core.component import Component
from haystack.core.component.types import Variadic
from haystack.core.serialization import component_to_dict
from haystack.dataclasses import ByteStream
from haystack.utils.deserialization import deserialize_component_inplace


class ConverterMimeType(StrEnum):
    CSV = "text/csv"
    DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    HTML = "text/html"
    JSON = "application/json"
    MD = "text/markdown"
    TEXT = "text/plain"
    PDF = "application/pdf"
    PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@component
class _FailureReportingConverter:
    """
    Runs a converter on one source at a time and reports the sources it returns no documents for.

    Converters log and skip the sources they can't convert, and documents can't be traced back to their source in
    every case (`file_path` holds only the file name by default, and byte streams may have none), so each source is
    converted on its own.
    """

    def __init__(self, converter: Component) -> None:
        self.converter = converter

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, converter=component_to_dict(obj=self.converter, name="converter"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_FailureReportingConverter":
        init_parameters = {**data["init_parameters"]}
        deserialize_component_inplace(data=init_parameters, key="converter")
        return default_from_dict(cls, {**data, "init_parameters": init_parameters})

    @component.output_types(documents=list[Document], failed=list[str | Path | ByteStream])
    def run(self, sources: list[str | Path | ByteStream]) -> dict[str, Any]:
        documents: list[Document] = []
        failed: list[str | Path | ByteStream] = []
        for source in sources:
            converted = self.converter.run(sources=[source])["documents"]
            if converted:
                documents.extend(converted)
            else:
                failed.append(source)

        # Like FileTypeRouter, only output `failed` when a source failed, so MultiFileConverter keeps returning
        # `failed` only when it isn't empty.
        if failed:
            return {"documents": documents, "failed": failed}
        return {"documents": documents}


@component
class _FailedSourcesJoiner:
    """
    Joins the sources that the router or a converter couldn't convert.
    """

    @component.output_types(failed=list[str | Path | ByteStream])
    def run(self, failed: Variadic[list[str | Path | ByteStream]]) -> dict[str, list[str | Path | ByteStream]]:
        return {"failed": list(chain.from_iterable(failed))}


@super_component
class MultiFileConverter:
    """
    A file converter that handles conversion of multiple file types.

    The MultiFileConverter handles the following file types:
    - CSV
    - DOCX
    - HTML
    - JSON
    - MD
    - TEXT
    - PDF (no OCR)
    - PPTX
    - XLSX

    Sources that can't be read, or that their converter returns no documents for (for example, malformed JSON), are
    returned in `failed`. Sources of any other file type are returned in `unclassified`.

    Usage example:
    ```
    from haystack.components.converters import MultiFileConverter

    converter = MultiFileConverter()
    converter.run(sources=["test/test_files/txt/doc_1.txt", "test/test_files/pdf/sample_pdf_1.pdf"], meta={})
    ```
    """

    def __init__(self, encoding: str = "utf-8-sig", json_content_key: str = "content") -> None:
        """
        Initialize the MultiFileConverter.

        :param encoding: The encoding to use when reading files.
        :param json_content_key: The key to use in a content field in a document when converting JSON files.
        """
        self.encoding = encoding
        self.json_content_key = json_content_key

        # initialize components
        router = FileTypeRouter(
            mime_types=[mime_type.value for mime_type in ConverterMimeType],
            # Ensure common extensions are registered. Tests on Windows fail otherwise.
            additional_mimetypes={
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
            },
        )

        # Create pipeline and add components
        pp = Pipeline()

        pp.add_component("router", router)
        pp.add_component("docx", _FailureReportingConverter(DOCXToDocument(link_format="markdown")))
        pp.add_component(
            "html",
            _FailureReportingConverter(
                HTMLToDocument(
                    extraction_kwargs={"output_format": "markdown", "include_tables": True, "include_links": True}
                )
            ),
        )
        pp.add_component(
            "json", _FailureReportingConverter(JSONConverter(content_key=self.json_content_key, encoding=self.encoding))
        )
        pp.add_component("md", _FailureReportingConverter(TextFileToDocument(encoding=self.encoding)))
        pp.add_component("text", _FailureReportingConverter(TextFileToDocument(encoding=self.encoding)))
        pp.add_component("pdf", _FailureReportingConverter(PyPDFToDocument()))
        pp.add_component("pptx", _FailureReportingConverter(PPTXToDocument()))
        pp.add_component("xlsx", _FailureReportingConverter(XLSXToDocument()))
        pp.add_component("joiner", DocumentJoiner())
        pp.add_component("csv", _FailureReportingConverter(CSVToDocument(encoding=self.encoding)))
        pp.add_component("failed_joiner", _FailedSourcesJoiner())

        for mime_type in ConverterMimeType:
            pp.connect(f"router.{mime_type.value}", mime_type.name.lower())

        pp.connect("docx.documents", "joiner.documents")
        pp.connect("html.documents", "joiner.documents")
        pp.connect("json.documents", "joiner.documents")
        pp.connect("md.documents", "joiner.documents")
        pp.connect("text.documents", "joiner.documents")
        pp.connect("pdf.documents", "joiner.documents")
        pp.connect("pptx.documents", "joiner.documents")

        pp.connect("csv.documents", "joiner.documents")
        pp.connect("xlsx.documents", "joiner.documents")

        pp.connect("router.failed", "failed_joiner")
        pp.connect("docx.failed", "failed_joiner")
        pp.connect("html.failed", "failed_joiner")
        pp.connect("json.failed", "failed_joiner")
        pp.connect("md.failed", "failed_joiner")
        pp.connect("text.failed", "failed_joiner")
        pp.connect("pdf.failed", "failed_joiner")
        pp.connect("pptx.failed", "failed_joiner")
        pp.connect("csv.failed", "failed_joiner")
        pp.connect("xlsx.failed", "failed_joiner")

        self.pipeline = pp
        self.output_mapping = {
            "joiner.documents": "documents",
            "router.unclassified": "unclassified",
            "failed_joiner.failed": "failed",
        }
        self.input_mapping = {"sources": ["router.sources"], "meta": ["router.meta"]}

    if TYPE_CHECKING:
        # fake method, never executed, but static analyzers will not complain about missing method
        def run(  # noqa: D102
            self, *, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
        ) -> dict[str, Any]:  # noqa: D102
            ...

        def warm_up(self) -> None:  # noqa: D102
            ...
