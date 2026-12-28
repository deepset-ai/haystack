# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from haystack import Document, component, logging
from haystack.components.converters.utils import get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream
from haystack.lazy_imports import LazyImport
from haystack.utils.progress import _get_progress_bar_setting

with LazyImport("Run 'pip install markdown-it-py mdit_plain'") as markdown_conversion_imports:
    from markdown_it import MarkdownIt
    from mdit_plain.renderer import RendererPlain


logger = logging.getLogger(__name__)

_FRONTMATTER_PATTERN = re.compile(
    r"\A---[ \t]*\r?\n(?P<frontmatter>.*?)^---[ \t]*(?:\r?\n|$)", re.DOTALL | re.MULTILINE
)
_LINE_BREAK_TAG_PATTERN = re.compile(r"</?br[\s/>]", re.IGNORECASE)
# HTML tags that visually separate the text before and after them
_SEPARATING_TAGS = frozenset(
    {"br", "caption", "dd", "div", "dt", "h1", "h2", "h3", "h4", "h5", "h6", "li", "p", "summary", "td", "th", "tr"}
)


class _HTMLBlockTextExtractor(HTMLParser):
    """Collects the text of an HTML block, with a space where a separating tag would otherwise join two words."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._after_separating_tag = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        self._after_separating_tag |= tag in _SEPARATING_TAGS

    def handle_endtag(self, tag: str) -> None:
        self._after_separating_tag |= tag in _SEPARATING_TAGS

    def handle_data(self, data: str) -> None:
        if self._after_separating_tag and self._parts and not self._parts[-1][-1].isspace() and not data[0].isspace():
            self._parts.append(" ")
        self._parts.append(data)
        self._after_separating_tag = False

    @property
    def text(self) -> str:
        return "".join(self._parts)


def _render_html_block(tokens: list[Any], idx: int, _options: Any, _env: Any) -> str:
    """Drop the tags of an HTML block and keep its text."""
    extractor = _HTMLBlockTextExtractor()
    extractor.feed(tokens[idx].content)
    return extractor.text


def _render_html_inline(tokens: list[Any], idx: int, _options: Any, _env: Any) -> str:
    """Replace line break tags with a space to keep words apart and drop other inline HTML tags."""
    # A newline would split the row when tables are not parsed
    return " " if _LINE_BREAK_TAG_PATTERN.match(tokens[idx].content) else ""


def _render_table_cell_open(tokens: list[Any], idx: int, _options: Any, _env: Any) -> str:
    """Insert a space before every table cell except the first."""
    is_first_table_cell = tokens[idx - 1].type == "tr_open" and tokens[idx - 2].type == "thead_open"
    return "" if is_first_table_cell else " "


def _render_table_boundary(_tokens: list[Any], _idx: int, _options: Any, _env: Any) -> str:
    """Separate the table from surrounding content with a newline."""
    return "\n"


@component
class MarkdownToDocument:
    """
    Converts a Markdown file into a text Document.

    Usage example:

    ```python
    from haystack.components.converters import MarkdownToDocument
    from datetime import datetime

    converter = MarkdownToDocument()
    results = converter.run(
        sources=["test/test_files/markdown/sample.md"], meta={"date_added": datetime.now().isoformat()}
    )
    documents = results["documents"]
    print(documents[0].content)
    # 'This is a text from the markdown file.'
    ```
    """

    def __init__(
        self,
        table_to_single_line: bool = False,
        progress_bar: bool = True,
        store_full_path: bool = False,
        encoding: str = "utf-8-sig",
        *,
        extract_frontmatter: bool = False,
    ) -> None:
        """
        Create a MarkdownToDocument component.

        :param table_to_single_line:
            If True converts table contents into a single line.
        :param progress_bar:
            If True shows a progress bar when running.
            The `HAYSTACK_PROGRESS_BARS` environment variable can override this setting at run time.
        :param store_full_path:
            If True, the full path of the file is stored in the metadata of the document.
            If False, only the file name is stored.
        :param encoding:
            The default encoding to use when converting Markdown files. If the encoding is specified in the metadata
            of a source ByteStream, it overrides this value.
        :param extract_frontmatter:
            If True, YAML frontmatter at the beginning of the Markdown file is
            removed from the document content and added to the document metadata.
        """
        markdown_conversion_imports.check()

        self.table_to_single_line = table_to_single_line
        self.progress_bar = progress_bar
        self.store_full_path = store_full_path
        self.encoding = encoding
        self.extract_frontmatter = extract_frontmatter

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """
        Converts a list of Markdown files to Documents.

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
            - `documents`: List of created Documents
        """
        parser = MarkdownIt(renderer_cls=RendererPlain)
        renderer: RendererPlain = parser.renderer
        renderer.rules["html_inline"] = _render_html_inline
        renderer.rules["html_block"] = _render_html_block
        if self.table_to_single_line:
            parser.enable("table")
            renderer.rules["table_open"] = _render_table_boundary
            renderer.rules["table_close"] = _render_table_boundary
            renderer.rules["th_open"] = _render_table_cell_open
            renderer.rules["td_open"] = _render_table_cell_open

        documents = []
        meta_list = normalize_metadata(meta=meta, sources_count=len(sources))

        for source, metadata in tqdm(
            zip(sources, meta_list, strict=True),
            total=len(sources),
            desc="Converting markdown files to Documents",
            disable=not _get_progress_bar_setting(self.progress_bar),
        ):
            try:
                bytestream = get_bytestream_from_source(source)
            except Exception as e:
                logger.warning("Could not read {source}. Skipping it. Error: {error}", source=source, error=e)
                continue
            try:
                encoding = bytestream.meta.get("encoding", self.encoding)
                file_content = bytestream.data.decode(encoding)
                file_content, frontmatter = self._extract_frontmatter(file_content, source)
                text = parser.render(file_content)
            except Exception as conversion_e:
                logger.warning(
                    "Failed to extract text from {source}. Skipping it. Error: {error}",
                    source=source,
                    error=conversion_e,
                )
                continue

            merged_metadata = {**bytestream.meta, **frontmatter, **metadata}

            if not self.store_full_path and (file_path := bytestream.meta.get("file_path")):
                merged_metadata["file_path"] = os.path.basename(file_path)

            document = Document(content=text, meta=merged_metadata)
            documents.append(document)

        return {"documents": documents}

    def _extract_frontmatter(self, file_content: str, source: str | Path | ByteStream) -> tuple[str, dict[str, Any]]:
        if not self.extract_frontmatter:
            return file_content, {}

        match = _FRONTMATTER_PATTERN.match(file_content)
        if not match:
            return file_content, {}

        frontmatter_text = match.group("frontmatter")
        try:
            frontmatter = json.loads(json.dumps(yaml.safe_load(frontmatter_text), default=str)) or {}
        except yaml.YAMLError as error:
            logger.warning(
                "Could not parse YAML frontmatter in {source}. Keeping it as content. Error: {error}",
                source=source,
                error=error,
            )
            return file_content, {}
        except (TypeError, ValueError) as error:
            logger.warning(
                "Could not convert YAML frontmatter in {source}. Keeping it as content. Error: {error}",
                source=source,
                error=error,
            )
            return file_content, {}

        if not isinstance(frontmatter, dict):
            logger.warning(
                "Ignoring YAML frontmatter in {source}: expected a mapping, got {kind}.",
                source=source,
                kind=type(frontmatter).__name__,
            )
            return file_content, {}

        return file_content[match.end() :], frontmatter
