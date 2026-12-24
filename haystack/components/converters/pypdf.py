# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import io
import os
from enum import Enum
from pathlib import Path
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.components.converters.utils import LinkFormat, get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream
from haystack.lazy_imports import LazyImport

with LazyImport("Run 'pip install pypdf'") as pypdf_import:
    from pypdf import PdfReader


logger = logging.getLogger(__name__)


class PyPDFExtractionMode(Enum):
    """
    The mode to use for extracting text from a PDF.
    """

    PLAIN = "plain"
    LAYOUT = "layout"

    def __str__(self) -> str:
        """
        Convert a PyPDFExtractionMode enum to a string.
        """
        return self.value

    @staticmethod
    def from_str(string: str) -> "PyPDFExtractionMode":
        """
        Convert a string to a PyPDFExtractionMode enum.
        """
        enum_map = {e.value: e for e in PyPDFExtractionMode}
        mode = enum_map.get(string)
        if mode is None:
            msg = f"Unknown extraction mode '{string}'. Supported modes are: {list(enum_map.keys())}"
            raise ValueError(msg)
        return mode


@component
class PyPDFToDocument:
    """
    Converts PDF files to documents your pipeline can query.

    This component uses the PyPDF library.
    You can attach metadata to the resulting documents.

    ### Usage example

    ```python
    from haystack.components.converters.pypdf import PyPDFToDocument
    from datetime import datetime

    converter = PyPDFToDocument()
    results = converter.run(
        sources=["test/test_files/pdf/sample_pdf_1.pdf"], meta={"date_added": datetime.now().isoformat()}
    )
    documents = results["documents"]

    print(documents[0].content)
    # >> 'This is a text from the PDF file.'
    ```
    """

    def __init__(
        self,
        *,
        extraction_mode: str | PyPDFExtractionMode = PyPDFExtractionMode.PLAIN,
        plain_mode_orientations: tuple = (0, 90, 180, 270),
        plain_mode_space_width: float = 200.0,
        layout_mode_space_vertically: bool = True,
        layout_mode_scale_weight: float = 1.25,
        layout_mode_strip_rotated: bool = True,
        layout_mode_font_height_weight: float = 1.0,
        store_full_path: bool = False,
        link_format: str | LinkFormat = LinkFormat.NONE,
        extract_metadata: bool = False,
    ) -> None:
        """
        Create an PyPDFToDocument component.

        :param extraction_mode:
            The mode to use for extracting text from a PDF.
            Layout mode is an experimental mode that adheres to the rendered layout of the PDF.
        :param plain_mode_orientations:
            Tuple of orientations to look for when extracting text from a PDF in plain mode.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.LAYOUT`.
        :param plain_mode_space_width:
            Forces default space width if not extracted from font.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.LAYOUT`.
        :param layout_mode_space_vertically:
            Whether to include blank lines inferred from y distance + font height.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.PLAIN`.
        :param layout_mode_scale_weight:
            Multiplier for string length when calculating weighted average character width.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.PLAIN`.
        :param layout_mode_strip_rotated:
            Layout mode does not support rotated text. Set to `False` to include rotated text anyway.
            If rotated text is discovered, layout will be degraded and a warning will be logged.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.PLAIN`.
        :param layout_mode_font_height_weight:
            Multiplier for font height when calculating blank line height.
            Ignored if `extraction_mode` is `PyPDFExtractionMode.PLAIN`.
        :param store_full_path:
            If True, the full path of the file is stored in the metadata of the document.
            If False, only the file name is stored.
        :param link_format:
            The format used for the hyperlinks found in the PDF link annotations.
            The links of a page are appended at the end of that page's text, one per line. PDF link annotations
            carry no anchor text, so the address is used as the link text as well. Can be either:
            `LinkFormat.MARKDOWN` or `"markdown"` to get `[address](address)`,
            `LinkFormat.PLAIN` or `"plain"` to get `address (address)`,
            `LinkFormat.NONE` or `"none"` to get text without links.
        :param extract_metadata:
            If True, add the PDF document information to `Document.meta` under `pdf_title`, `pdf_author`,
            `pdf_subject`, `pdf_keywords`, `pdf_creator`, `pdf_producer`, `pdf_created` and `pdf_modified`.
            Dates become ISO 8601 strings. For these keys, values passed to `run(meta=...)` take precedence over
            `ByteStream.meta`, and both take precedence over values read from the PDF.
        """
        pypdf_import.check()

        self.store_full_path = store_full_path

        if isinstance(extraction_mode, str):
            extraction_mode = PyPDFExtractionMode.from_str(extraction_mode)
        self.extraction_mode = extraction_mode
        self.plain_mode_orientations = plain_mode_orientations
        self.plain_mode_space_width = plain_mode_space_width
        self.layout_mode_space_vertically = layout_mode_space_vertically
        self.layout_mode_scale_weight = layout_mode_scale_weight
        self.layout_mode_strip_rotated = layout_mode_strip_rotated
        self.layout_mode_font_height_weight = layout_mode_font_height_weight
        self.link_format = LinkFormat.from_str(link_format) if isinstance(link_format, str) else link_format
        self.extract_metadata = extract_metadata

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            extraction_mode=str(self.extraction_mode),
            plain_mode_orientations=self.plain_mode_orientations,
            plain_mode_space_width=self.plain_mode_space_width,
            layout_mode_space_vertically=self.layout_mode_space_vertically,
            layout_mode_scale_weight=self.layout_mode_scale_weight,
            layout_mode_strip_rotated=self.layout_mode_strip_rotated,
            layout_mode_font_height_weight=self.layout_mode_font_height_weight,
            store_full_path=self.store_full_path,
            link_format=str(self.link_format),
            extract_metadata=self.extract_metadata,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PyPDFToDocument":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary with serialized data.

        :returns:
            Deserialized component.
        """
        if "link_format" in data.get("init_parameters", {}):
            data["init_parameters"]["link_format"] = LinkFormat.from_str(data["init_parameters"]["link_format"])
        return default_from_dict(cls, data)

    def _extract_pdf_metadata(self, reader: "PdfReader") -> dict[str, Any]:
        """
        Reads the document information of a PDF for `Document.meta`.

        Fields that are missing, blank or not parseable (for example a malformed date) are skipped, so a
        single bad entry never fails the conversion.

        :param reader:
            The PDF reader whose document information is read.

        :returns:
            The metadata values found, keyed with a `pdf_` prefix.
        """
        info = reader.metadata
        if info is None:
            return {}

        fields = (
            ("title", "pdf_title"),
            ("author", "pdf_author"),
            ("subject", "pdf_subject"),
            ("keywords", "pdf_keywords"),
            ("creator", "pdf_creator"),
            ("producer", "pdf_producer"),
            ("creation_date", "pdf_created"),
            ("modification_date", "pdf_modified"),
        )
        metadata: dict[str, Any] = {}
        for attribute, key in fields:
            try:
                value = getattr(info, attribute, None)
            except Exception:
                logger.debug("Could not read the PDF metadata field {field}; skipping it.", field=attribute)
                continue
            if value is None:
                continue
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            if isinstance(value, str) and not value.strip():
                continue
            metadata[key] = value
        return metadata

    def _extract_links(self, page: Any, page_number: int) -> list[str]:
        """
        Extracts the hyperlinks from the link annotations of a single page.

        Annotations that cannot be read are skipped, so that a single malformed annotation does not
        prevent the page - and with it the whole document - from being converted.

        :param page:
            The page to extract the links from.
        :param page_number:
            The 1-based number of the page, only used for logging.

        :returns:
            The formatted links found on the page.
        """
        page_links: list[str] = []
        try:
            if "/Annots" not in page:
                return page_links
            # Indexing the page resolves indirect references to the annotation array, `get` would not.
            for annot in page["/Annots"] or []:
                try:
                    annot_obj = annot.get_object()
                    if annot_obj.get("/Subtype") == "/Link":
                        a = annot_obj.get("/A")
                        if a and a.get("/S") == "/URI":
                            uri = a.get("/URI")
                            if uri:
                                uri_str = uri.decode("utf-8") if isinstance(uri, bytes) else str(uri)
                                if self.link_format == LinkFormat.MARKDOWN:
                                    page_links.append(f"[{uri_str}]({uri_str})")
                                else:  # PLAIN
                                    page_links.append(f"{uri_str} ({uri_str})")
                except Exception:
                    logger.debug("Skipping malformed annotation in page {page}", page=page_number)
        except Exception:
            # For example when /Annots is an unresolvable reference: keep the page text instead of losing it.
            logger.debug("Could not read the annotations of page {page}. Skipping its links.", page=page_number)
        return page_links

    def _default_convert(self, reader: "PdfReader") -> str:
        texts = []
        for page_number, page in enumerate(reader.pages, start=1):
            extracted_text = page.extract_text(
                orientations=self.plain_mode_orientations,
                extraction_mode=self.extraction_mode.value,
                space_width=self.plain_mode_space_width,
                layout_mode_space_vertically=self.layout_mode_space_vertically,
                layout_mode_scale_weight=self.layout_mode_scale_weight,
                layout_mode_strip_rotated=self.layout_mode_strip_rotated,
                layout_mode_font_height_weight=self.layout_mode_font_height_weight,
            )

            if self.link_format != LinkFormat.NONE:
                page_links = self._extract_links(page, page_number)
                if page_links:
                    extracted_text += "\n\n" + "\n".join(page_links)

            # Replace stray form feeds within pages to avoid introducing extra page breaks.
            texts.append(extracted_text.replace("\f", " "))
        return "\f".join(texts)

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, list[Document]]:
        """
        Converts PDF files to documents.

        :param sources:
            List of file paths or ByteStream objects to convert.
        :param meta:
            Optional metadata to attach to the documents.
            This value can be a list of dictionaries or a single dictionary.
            If it's a single dictionary, its content is added to the metadata of all produced documents.
            If it's a list, its length must match the number of sources, as they are zipped together.
            For ByteStream objects, their `meta` is added to the output documents.

        :returns:
            A dictionary with the following keys:
            - `documents`: A list of converted documents.
        """
        documents = []
        meta_list = normalize_metadata(meta, sources_count=len(sources))

        for source, metadata in zip(sources, meta_list, strict=True):
            try:
                bytestream = get_bytestream_from_source(source)
            except Exception as e:
                logger.warning("Could not read {source}. Skipping it. Error: {error}", source=source, error=e)
                continue
            try:
                pdf_reader = PdfReader(io.BytesIO(bytestream.data))
                text = self._default_convert(pdf_reader)
            except Exception as e:
                logger.warning(
                    "Could not read {source} and convert it to Document, skipping. {error}", source=source, error=e
                )
                continue

            if text is None or text.strip() == "":
                logger.warning(
                    "PyPDFToDocument could not extract text from the file {source}. Returning an empty document.",
                    source=source,
                )

            pdf_metadata = self._extract_pdf_metadata(pdf_reader) if self.extract_metadata else {}
            merged_metadata = {**pdf_metadata, **bytestream.meta, **metadata}

            if not self.store_full_path and (file_path := bytestream.meta.get("file_path")):
                merged_metadata["file_path"] = os.path.basename(file_path)
            document = Document(content=text, meta=merged_metadata)
            documents.append(document)

        return {"documents": documents}
