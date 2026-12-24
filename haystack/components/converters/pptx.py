# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import csv
import io
import re
from collections.abc import Iterable, Iterator
from enum import Enum
from io import StringIO
from pathlib import Path
from typing import Any, Literal

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.components.converters.utils import _shorten_file_path, get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream
from haystack.lazy_imports import LazyImport

with LazyImport("Run 'pip install python-pptx'") as pptx_import:
    from pptx import Presentation
    from pptx.oxml.text import CT_RegularTextRun, CT_TextField, CT_TextLineBreak
    from pptx.shapes.autoshape import Shape
    from pptx.shapes.base import BaseShape
    from pptx.shapes.graphfrm import GraphicFrame
    from pptx.shapes.group import GroupShape
    from pptx.slide import Slide
    from pptx.table import Table, _Cell
    from pptx.text.text import _Paragraph, _Run


logger = logging.getLogger(__name__)

# A Markdown table row ends at a line break and its columns are separated by pipes, so
# neither can survive inside a cell.
_MARKDOWN_CELL_BREAK_PATTERN = re.compile(r"\s*(?:\r\n|\r|\n|\v)\s*")
_MARKDOWN_CELL_PIPE_PATTERN = re.compile(r"(?<!\\)(\\*)\|")


def _iter_shapes(shapes: Iterable["BaseShape"]) -> Iterator["BaseShape"]:
    """Iterate over all shapes, unpacking any groups, including nested ones."""
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


class PPTXTableFormat(Enum):
    """
    Supported formats for storing PPTX tabular data in a Document.
    """

    MARKDOWN = "markdown"
    CSV = "csv"

    def __str__(self) -> str:
        return self.value

    @staticmethod
    def from_str(string: str) -> "PPTXTableFormat":
        """
        Convert a string to a PPTXTableFormat enum.
        """
        enum_map = {e.value: e for e in PPTXTableFormat}
        table_format = enum_map.get(string.lower())
        if table_format is None:
            msg = f"Unknown table format '{string}'. Supported formats are: {list(enum_map.keys())}"
            raise ValueError(msg)
        return table_format


@component
class PPTXToDocument:
    """
    Converts PPTX files to Documents.

    Usage example:

    ```python
    from haystack.components.converters.pptx import PPTXToDocument
    from datetime import datetime

    converter = PPTXToDocument()
    results = converter.run(
        sources=["test/test_files/pptx/sample_pptx.pptx"], meta={"date_added": datetime.now().isoformat()}
    )
    documents = results["documents"]

    print(documents[0].content)
    # >> 'This is the text from the PPTX file.'
    ```
    """

    def __init__(
        self,
        store_full_path: bool = False,
        link_format: Literal["markdown", "plain", "none"] = "none",
        *,
        include_speaker_notes: bool = False,
        table_format: str | PPTXTableFormat = PPTXTableFormat.CSV,
    ) -> None:
        """
        Create a PPTXToDocument component.

        :param store_full_path:
            If True, the full path of the file is stored in the metadata of the document.
            If False, only the file name is stored.
        :param link_format: The format for link output. Possible options:
            - `"markdown"`: `[text](url)`
            - `"plain"`: `text (url)`
            - `"none"`: Only the text is extracted, link addresses are ignored.
        :param include_speaker_notes:
            If True, the speaker notes of each slide are added after the text of that slide, on the same page.
            Links in the notes are formatted according to `link_format`. Slides without notes are not affected.
            If False, speaker notes are ignored.
        :param table_format: The format for table output. Possible options:
            - `"csv"`: The table is written as CSV, the default.
            - `"markdown"`: The table is written as a Markdown table. Like `DOCXToDocument`, the first row becomes
              the header row, no matter whether the table has a header row style applied in PowerPoint.
        """
        pptx_import.check()
        if link_format not in ("markdown", "plain", "none"):
            msg = f"Unknown link format '{link_format}'. Supported formats are: 'markdown', 'plain', 'none'"
            raise ValueError(msg)
        self.link_format = link_format
        self.store_full_path = store_full_path
        self.include_speaker_notes = include_speaker_notes
        self.table_format = PPTXTableFormat.from_str(table_format) if isinstance(table_format, str) else table_format

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            link_format=self.link_format,
            store_full_path=self.store_full_path,
            include_speaker_notes=self.include_speaker_notes,
            table_format=str(self.table_format),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPTXToDocument":
        """
        Deserializes the component from a dictionary.

        :param data:
            The dictionary to deserialize from.
        :returns:
            The deserialized component.
        """
        # The table format is serialized as a plain string, but stored as an enum.
        # Pipelines serialized before the option existed keep the CSV default.
        # Copy the init parameters first so the caller's dictionary keeps the plain string.
        if "table_format" in data.get("init_parameters", {}):
            init_parameters = dict(data["init_parameters"])
            init_parameters["table_format"] = PPTXTableFormat.from_str(init_parameters["table_format"])
            data = {**data, "init_parameters": init_parameters}
        return default_from_dict(cls, data)

    def _convert(self, file_content: io.BytesIO) -> str:
        """
        Converts the PPTX file to text.
        """
        pptx_presentation = Presentation(file_content)
        text_all_slides = []
        for slide in pptx_presentation.slides:
            text_on_slide = []
            for shape in _iter_shapes(slide.shapes):
                if isinstance(shape, GraphicFrame) and shape.has_table:
                    table_str = (
                        self._table_to_markdown(shape.table)
                        if self.table_format == PPTXTableFormat.MARKDOWN
                        else self._table_to_csv(shape.table)
                    )
                    text_on_slide.append(table_str)
                elif isinstance(shape, Shape):
                    text_on_slide.append("\n".join(self._process_paragraph(p) for p in shape.text_frame.paragraphs))
                elif hasattr(shape, "text"):
                    text_on_slide.append(shape.text)
            if self.include_speaker_notes and (notes := self._extract_speaker_notes(slide)):
                text_on_slide.append(notes)
            text_all_slides.append("\n".join(text_on_slide))
        return "\f".join(text_all_slides)

    def _extract_speaker_notes(self, slide: "Slide") -> str:
        """
        Extracts the speaker notes of a slide.

        :param slide: The PPTX slide to read the notes from.
        :returns: The text of the speaker notes, or an empty string if the slide has no notes.
        """
        # Accessing `slide.notes_slide` creates an empty notes slide if there is none, so check first.
        if not slide.has_notes_slide:
            return ""
        notes_text_frame = slide.notes_slide.notes_text_frame
        if notes_text_frame is None:
            return ""
        return "\n".join(self._process_paragraph(p) for p in notes_text_frame.paragraphs).strip()

    def _table_to_csv(self, table: "Table") -> str:
        """
        Converts a PPTX table to a CSV string.

        :param table: The PPTX table to convert.
        :returns: A CSV string representation of the table.
        """
        csv_output = StringIO()
        csv_writer = csv.writer(csv_output, quoting=csv.QUOTE_MINIMAL)
        for row in table.rows:
            csv_writer.writerow([self._cell_text(cell).strip() for cell in row.cells])
        csv_string = csv_output.getvalue().strip()
        csv_output.close()
        return csv_string

    def _table_to_markdown(self, table: "Table") -> str:
        """
        Converts a PPTX table to a Markdown string.

        Like `DOCXToDocument`, the first row becomes the Markdown header row.

        :param table: The PPTX table to convert.
        :returns: A Markdown string representation of the table.
        """
        rows = [[self._escape_markdown_cell(self._cell_text(cell).strip()) for cell in row.cells] for row in table.rows]
        if not rows:
            return ""
        # Pad each column to the widest cell so the source stays readable. A column can be
        # empty in every row, but the separator row still needs a dash to stay a table.
        widths = []
        for column in range(len(rows[0])):
            widest_cell = max(len(row[column]) for row in rows)
            widths.append(max(1, widest_cell))
        markdown = []
        for index, row in enumerate(rows):
            markdown.append("| " + " | ".join(text.ljust(widths[i]) for i, text in enumerate(row)) + " |")
            if index == 0:
                markdown.append("| " + " | ".join("-" * width for width in widths) + " |")
        return "\n".join(markdown)

    @staticmethod
    def _escape_markdown_cell(text: str) -> str:
        """
        Makes a cell's text safe to put between the pipes of a Markdown table row.

        A cell spanning several paragraphs arrives with newlines in it, which would end
        the row in the middle, and a pipe in a cell would be read as a column separator.

        :param text: The cell text.
        :returns: The text with line breaks collapsed and pipes escaped.
        """
        text = _MARKDOWN_CELL_BREAK_PATTERN.sub(" ", text)
        # The backslash run in front of the pipe is doubled first, so a backslash the
        # cell already contains cannot consume the escape.
        return _MARKDOWN_CELL_PIPE_PATTERN.sub(lambda match: match.group(1) * 2 + r"\|", text)

    def _cell_text(self, cell: "_Cell") -> str:
        """
        Returns a table cell's text with links formatted according to the link format.

        :param cell: The PPTX table cell.
        :returns: The cell's paragraphs joined by newlines.
        """
        return "\n".join(self._process_paragraph(paragraph) for paragraph in cell.text_frame.paragraphs)

    def _process_paragraph(self, paragraph: "_Paragraph") -> str:
        """
        Processes a paragraph and formats hyperlinks according to the specified link format.

        :param paragraph: The PPTX paragraph to process.
        :returns: A string with links formatted according to the specified format.
        """
        if self.link_format == "none":
            return paragraph.text
        parts = []
        for child in paragraph._p:
            # Fields have text but are not included in paragraph.runs.
            if isinstance(child, CT_TextField):
                parts.append(child.text)
            elif isinstance(child, CT_RegularTextRun):
                run = _Run(r=child, parent=paragraph)
                address = self._hyperlink_address(run)
                if address:
                    if self.link_format == "markdown":
                        parts.append(f"[{run.text}]({address})")
                    else:
                        parts.append(f"{run.text} ({address})")
                else:
                    parts.append(run.text)
            elif isinstance(child, CT_TextLineBreak):
                # Same character python-pptx uses for soft line breaks in paragraph.text.
                parts.append("\v")
        return "".join(parts)

    @staticmethod
    def _hyperlink_address(run: "_Run") -> str | None:
        """
        Returns the hyperlink address of a run, or None if it has no URL.

        A run has no URL when it has no hyperlink, or when its hyperlink points to
        a slide-show action (for example "Next Slide") and carries no relationship
        id, in which case python-pptx raises KeyError when resolving the address.
        Those runs keep their visible text, unlinked.
        """
        try:
            return run.hyperlink.address
        except KeyError:
            return None

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """
        Converts PPTX files to Documents.

        :param sources:
            List of file paths or ByteStream objects.
        :param meta:
            Optional metadata to attach to the Documents.
            This value can be either a list of dictionaries or a single dictionary.
            If it's a single dictionary, its content is added to the metadata of all produced Documents.
            If it's a list, the length of the list must match the number of sources, because the two lists will
            be zipped.
            If `sources` contains ByteStream objects, their `meta` will be added to the output Documents.

        :returns:
            A dictionary with the following keys:
            - `documents`: Created Documents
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
                text = self._convert(io.BytesIO(bytestream.data))
            except Exception as e:
                logger.warning(
                    "Could not read {source} and convert it to Document, skipping. {error}", source=source, error=e
                )
                continue

            merged_metadata = {**bytestream.meta, **metadata}

            if not self.store_full_path and (file_path := merged_metadata.get("file_path")):
                merged_metadata["file_path"] = _shorten_file_path(file_path)
            documents.append(Document(content=text, meta=merged_metadata))

        return {"documents": documents}
