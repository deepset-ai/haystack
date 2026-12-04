# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from bisect import bisect_right
from copy import deepcopy
from typing import Literal

from haystack import Document, component, logging
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.preprocessors._page_numbers import _leading_page_breaks

logger = logging.getLogger(__name__)


@component
class MarkdownHeaderSplitter:
    """
    Split documents at ATX-style Markdown headers (#), with optional secondary splitting.

    Headers may be indented by up to three spaces, following CommonMark; lines indented further are content.
    Header prefixes may be followed by spaces or tabs before the header text.
    Heading-like lines in CommonMark type 6 and 7 raw HTML blocks stay in the current section until a blank line or EOF.

    This component processes text documents by:
    - Splitting them into chunks at Markdown headers (e.g., '#', '##', etc.), preserving header hierarchy as metadata.
    - Optionally applying a secondary split (by word, passage, period, line or token) to each chunk
      (using haystack's DocumentSplitter).
    - Preserving and propagating metadata such as parent headers, page numbers, and split IDs.
    """

    def __init__(
        self,
        *,
        page_break_character: str = "\f",
        keep_headers: bool = True,
        header_split_levels: list[int] | None = None,
        secondary_split: Literal["word", "passage", "period", "line", "token"] | None = None,
        split_length: int = 200,
        split_overlap: int = 0,
        split_threshold: int = 0,
        skip_empty_documents: bool = True,
        tokenizer_encoding: str = "o200k_base",
    ) -> None:
        """
        Initialize the MarkdownHeaderSplitter.

        :param page_break_character: Character used to identify page breaks. Defaults to form feed ("\f").
        :param keep_headers: If True, headers are kept in the content. If False, headers are moved to metadata.
            Defaults to True.
        :param header_split_levels: List of header levels (1–6) to split on. For example, `[1, 2]` splits only
            on `#` and `##` headers, merging content under deeper headers into the preceding chunk. Defaults to
            all levels `[1, 2, 3, 4, 5, 6]`.
        :param secondary_split: Optional secondary split condition after header splitting.
            Options are None, "word", "passage", "period", "line", "token". Defaults to None.
            `token` splits by token count using tiktoken (requires `pip install tiktoken`), so that each chunk fits
            the token limit of an embedding model or LLM.
        :param split_length: The maximum number of units in each split when using secondary splitting. Defaults to 200.
        :param split_overlap: The number of overlapping units for each split when using secondary splitting.
            Defaults to 0.
        :param split_threshold: The minimum number of units per split when using secondary splitting. Defaults to 0.
        :param skip_empty_documents: Choose whether to skip documents with empty content. Default is True.
            Set to False when downstream components in the Pipeline (like LLMDocumentContentExtractor) can extract text
            from non-textual documents.
        :param tokenizer_encoding: The tiktoken encoding to use when `secondary_split="token"`. Defaults to
            `"o200k_base"` (current OpenAI models). Only used when `secondary_split="token"`.
        """
        if header_split_levels is None:
            header_split_levels = [1, 2, 3, 4, 5, 6]

        if not isinstance(header_split_levels, list) or len(header_split_levels) == 0:
            raise ValueError("header_split_levels must be a non-empty list.")
        invalid = [lvl for lvl in header_split_levels if not isinstance(lvl, int) or lvl < 1 or lvl > 6]
        if invalid:
            raise ValueError(
                f"header_split_levels contains invalid values: {invalid}. All levels must be integers between 1 and 6."
            )
        if len(header_split_levels) != len(set(header_split_levels)):
            raise ValueError("header_split_levels must not contain duplicate values.")

        self.page_break_character = page_break_character
        self.secondary_split = secondary_split
        self.split_length = split_length
        self.split_overlap = split_overlap
        self.split_threshold = split_threshold
        self.skip_empty_documents = skip_empty_documents
        self.tokenizer_encoding = tokenizer_encoding
        self.keep_headers = keep_headers
        self.header_split_levels = header_split_levels
        self._header_split_levels_set = set(header_split_levels)
        self._header_pattern = re.compile(r"(?m)^ {0,3}(#{1,6})[ \t](.+)$")  # ATX-style .md-headers
        # Optional closing sequence of an ATX header, e.g. the trailing "##" in "## Install ##". It is not part of
        # the header text. Only spaces/tabs may surround it, with an optional carriage return for Windows line endings.
        self._closing_sequence_pattern = re.compile(r"(?:^|[ \t])#+[ \t]*\r?$")

        # Matches fenced code blocks, following the CommonMark rules for fences
        # (https://spec.commonmark.org/0.31.2/#fenced-code-blocks). Broken down:
        #   ^[ ]{0,3}         - a fence starts a line, indented by at most three spaces (four or more
        #                       make it an indented code block, which this splitter does not track)
        #   (?P<backticks>`{3,})(?![^\n]*`)
        #                     - three or more backticks; the rest of the opening line may not contain a
        #                       backtick, so a line starting with inline code (```foo```) opens nothing
        #   |(?P<tildes>~{3,}) - or three or more tildes
        #   [^\n]*(?:\n|\Z)   - optional info string (e.g. "python") up to the end of the opening line
        #   .*?               - the code block body, matched lazily (DOTALL so . matches newlines)
        #   (?:^[ ]{0,3}(?(backticks)(?P=backticks)`*|(?P=tildes)~*)[ \t]*\r?$|\Z)
        #                     - closing fence: the same character, at least as many times as the
        #                       opening fence, indented by at most three spaces and followed only by
        #                       spaces or tabs. A block that is never closed runs to the end of the text.
        self._code_block_pattern = re.compile(
            r"^[ ]{0,3}(?:(?P<backticks>`{3,})(?![^\n]*`)|(?P<tildes>~{3,}))[^\n]*(?:\n|\Z)"
            r".*?"
            r"(?:^[ ]{0,3}(?(backticks)(?P=backticks)`*|(?P=tildes)~*)[ \t]*\r?$|\Z)",
            re.MULTILINE | re.DOTALL,
        )

        # CommonMark HTML blocks of type 1 (<pre>, <script>, <style>, <textarea>) end at the line holding their
        # closing tag, which may be the opening line, and can contain blank lines.
        self._html_block_type_1_pattern = re.compile(
            r"^ {0,3}<(?:pre|script|style|textarea)(?=[ \t>]|\r?$)", re.MULTILINE | re.IGNORECASE | re.ASCII
        )
        self._html_block_type_1_end_pattern = re.compile(r"</(?:pre|script|style|textarea)>", re.IGNORECASE | re.ASCII)

        # CommonMark HTML blocks of types 6 and 7 end at a blank line, even after a closing tag.
        # https://spec.commonmark.org/0.31.2/#html-blocks
        block_tags = (
            "address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|dialog|dir|"
            "div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|html|iframe|"
            "legend|li|link|main|menu|menuitem|nav|noframes|ol|optgroup|option|p|param|search|section|summary|"
            "table|tbody|td|tfoot|th|thead|title|tr|track|ul"
        )
        self._html_block_type_6_pattern = re.compile(
            rf"^ {{0,3}}</?(?:{block_tags})(?=[ \t]|/?>|\r?$)", re.MULTILINE | re.IGNORECASE | re.ASCII
        )
        tag_name = r"[a-z][a-z0-9-]*"
        attribute_value = r"""(?:[^ \t\r\n"'=<>`]+|'[^'\r\n]*'|"[^"\r\n]*")"""
        attribute = rf"[ \t]+[a-z_:][a-z0-9_.:-]*(?:[ \t]*=[ \t]*{attribute_value})?"
        opening_tag = rf"(?!(?:pre|script|style|textarea)(?=[ \t/>])){tag_name}(?:{attribute})*[ \t]*/?"
        self._html_block_type_7_pattern = re.compile(
            rf"^ {{0,3}}<(?:{opening_tag}|/{tag_name}[ \t]*)>[ \t]*\r?$", re.MULTILINE | re.IGNORECASE | re.ASCII
        )
        self._blank_line_pattern = re.compile(r"^[ \t]*\r?$", re.MULTILINE)
        self._paragraph_break_pattern = re.compile(
            r"^ {0,3}(?:#{1,6}[ \t]*|(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})\r?$", re.MULTILINE
        )
        self._setext_underline_pattern = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*\r?$", re.MULTILINE)

        self._is_warmed_up = False

        # initialize secondary_splitter only if needed
        if self.secondary_split:
            self.secondary_splitter = DocumentSplitter(
                split_by=self.secondary_split,
                split_length=self.split_length,
                split_overlap=self.split_overlap,
                split_threshold=self.split_threshold,
                tokenizer_encoding=self.tokenizer_encoding,
            )

    def warm_up(self) -> None:
        """
        Warm up the MarkdownHeaderSplitter.

        Loads the tiktoken encoding when `secondary_split="token"`.
        """
        if self.secondary_split and not self._is_warmed_up:
            self.secondary_splitter.warm_up()
            self._is_warmed_up = True

    def _find_header_matches(self, text: str) -> list[re.Match[str]]:
        matches = []
        in_paragraph = False
        line_start = 0
        while line_start < len(text):
            # Skip a block before looking for another opener, so a fence in HTML (or HTML in a fence) is literal.
            code_block = self._code_block_pattern.match(text, line_start)
            if code_block is not None:
                line_start = code_block.end() + 1  # the closing match stops before the newline or at EOF
                in_paragraph = False
                continue

            newline = text.find("\n", line_start)
            next_line = newline + 1 if newline != -1 else len(text)
            if self._html_block_type_1_pattern.match(text, line_start):
                block_end = self._html_block_type_1_end_pattern.search(text, line_start)
                end_line = text.find("\n", block_end.end()) if block_end is not None else -1
                line_start = end_line + 1 if end_line != -1 else len(text)
                in_paragraph = False
                continue
            if self._html_block_type_6_pattern.match(text, line_start) or (
                not in_paragraph and self._html_block_type_7_pattern.match(text, line_start)
            ):
                blank_line = self._blank_line_pattern.search(text, next_line)
                line_start = blank_line.end() + 1 if blank_line is not None else len(text)
                in_paragraph = False
                continue

            header = self._header_pattern.match(text, line_start)
            if header is not None:
                if len(header.group(1)) in self._header_split_levels_set:
                    matches.append(header)
                in_paragraph = False
            elif (
                self._blank_line_pattern.match(text, line_start)
                or self._paragraph_break_pattern.match(text, line_start)
                or (in_paragraph and self._setext_underline_pattern.match(text, line_start))
            ):
                in_paragraph = False
            elif not in_paragraph:
                # Four columns of indentation can start a code block only outside a paragraph.
                in_paragraph = not text.startswith(("    ", "\t", " \t", "  \t", "   \t"), line_start)
            line_start = next_line
        return matches

    def _split_text_by_markdown_headers(self, text: str, doc_id: str) -> list[dict]:
        """
        Split text by ATX-style headers (#) and create chunks with appropriate metadata.

        The internal `source_start_idx` field tracks where each chunk begins in the original text for page counting.
        The internal `from_header_split` field records whether a chunk starts with a header line, which decides
        whether the secondary split may strip that line.
        """
        logger.debug("Splitting text by markdown headers")

        matches = self._find_header_matches(text)

        # return unsplit if no headers found
        if not matches:
            logger.info(
                "No headers found in document {doc_id}; returning full document as single chunk.", doc_id=doc_id
            )
            return [{"content": text, "meta": {}, "source_start_idx": 0, "from_header_split": False}]

        # process headers and build chunks
        chunks: list[dict] = []
        header_stack: list[str | None] = [None] * 6
        pending_start: int | None = None  # start offset in text of the first buffered empty header
        pending_header_text: str | None = None  # text of the last buffered empty header
        pending_level = 0  # level of the last buffered empty header
        has_content = False  # flag to track if any header has content

        # Text before the first header belongs to no section, but it is document content in its own
        # right: a README's opening paragraph, a title block, or front matter. It becomes a chunk with
        # empty header metadata, which counts as content for the headers-only check below. When it holds
        # only whitespace it is buffered onto the first chunk that keeps its header line, so the chunks
        # stay a byte-exact partition of the input without an empty chunk appearing in them.
        preamble = text[: matches[0].start()]
        if preamble.strip():
            chunks.append(
                {
                    "content": preamble,
                    "meta": {"header": "", "parent_headers": []},
                    "source_start_idx": 0,
                    "from_header_split": False,
                }
            )
            has_content = True
        elif preamble and self.keep_headers:
            # Buffering is the mechanism that carries text into a later chunk, and only the
            # `keep_headers` branch consumes and clears it. With headers in metadata the chunk
            # content starts after the header line anyway, so there is nothing to carry into.
            pending_start = 0

        for i, match in enumerate(matches):
            # extract header info
            header_prefix = match.group(1)
            # keep surrounding whitespace and the optional closing "#"s out of the metadata
            header_text = self._closing_sequence_pattern.sub("", match.group(2)).strip()
            level = len(header_prefix)

            # get content
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end]

            # update header stack to track nesting
            header_stack[level - 1] = header_text
            for j in range(level, 6):
                header_stack[j] = None

            # skip splits w/o content
            if not content.strip():  # this strip is needed to avoid counting whitespace as content
                if self.keep_headers:
                    # buffer this header so it gets prepended to the next contentful chunk; only the
                    # offset of the first header in the run is needed since the chunk is sliced from text
                    if pending_start is None:
                        pending_start = match.start()
                    pending_header_text = header_text
                    pending_level = level
                continue

            has_content = True  # at least one header has content
            # Build parent metadata from the current header stack so the first child of a
            # contentful section still inherits its full ancestor chain.
            parent_headers = [h for h in header_stack[: level - 1] if h is not None]

            logger.debug(
                "Creating chunk for header '{header_text}' at level {level}", header_text=header_text, level=level
            )

            if self.keep_headers:
                # Slice from the first buffered empty header (if any) so the buffered header lines and
                # the whitespace between them are preserved byte-exactly.
                source_start_idx = pending_start if pending_start is not None else match.start()
                chunk_content = text[source_start_idx:end]
                chunks.append(
                    {
                        "content": chunk_content,
                        "meta": {"header": header_text, "parent_headers": parent_headers},
                        "source_start_idx": source_start_idx,
                        "from_header_split": True,
                    }
                )
                pending_start = None  # reset buffered headers
            else:
                chunks.append(
                    {
                        "content": content,
                        "meta": {"header": header_text, "parent_headers": parent_headers},
                        "source_start_idx": start,
                        "from_header_split": True,
                    }
                )

        # return doc unchunked if no headers have content
        if not has_content:
            logger.info(
                "Document {doc_id} contains only headers with no content; returning original document.", doc_id=doc_id
            )
            return [{"content": text, "meta": {}, "source_start_idx": 0, "from_header_split": False}]

        # Flush any trailing headers that had no body text of their own. A header at the very end of the
        # document (or a run of such headers) never gets a following content chunk to be prepended to, so
        # without this it would be silently dropped. Slicing the original text keeps reconstruction exact.
        if pending_start is not None:
            parent_headers = [h for h in header_stack[: pending_level - 1] if h is not None]
            chunks.append(
                {
                    "content": text[pending_start:],
                    "meta": {"header": pending_header_text, "parent_headers": parent_headers},
                    "source_start_idx": pending_start,
                    "from_header_split": True,
                }
            )

        return chunks

    def _apply_secondary_splitting(self, documents: list[tuple[Document, bool, int]]) -> list[Document]:
        """
        Apply secondary splitting while preserving header metadata and structure.

        Ensures page counting is maintained across splits.
        """
        result_docs = []
        current_split_id = 0  # track split_id across all secondary splits from the same parent

        for doc, from_header_split, source_start_idx in documents:
            if doc.content is None:
                result_docs.append(doc)
                continue

            content_for_splitting: str = doc.content
            secondary_content_start_idx = 0

            # Only strip a leading header line from chunks that actually start with one.
            # `from_header_split` is set by the chunk builder in _split_text_by_markdown_headers and carried
            # through, rather than inferred from the presence of header metadata: the chunk holding the text
            # before the first header carries header metadata too, and its first line can be a header at a
            # level that is not being split on. Inferring the flag would strip that line and lose it. The
            # fallback paths (no headers found / only headers with no content) return the whole document for
            # the same reason.
            if not self.keep_headers and from_header_split:
                header_match = re.match(self._header_pattern, doc.content)
                if header_match:
                    secondary_content_start_idx = header_match.end()
                    content_for_splitting = doc.content[secondary_content_start_idx:]

            # The page this header chunk's first character is on; its splits are numbered relative to it.
            # doc.meta holds the page the chunk's *text* starts on, which already counts the breaks the chunk
            # opens with, and page_break_ends below counts those same breaks again - so take them back off.
            chunk_start_page = doc.meta.get("page_number", 1) - _leading_page_breaks(
                doc.content, self.page_break_character
            )

            clean_meta = {k: v for k, v in doc.meta.items() if k != "split_id"}

            secondary_splits = self.secondary_splitter.run(
                documents=[Document(content=content_for_splitting, meta=clean_meta)]
            )["documents"]

            # Store where each page break ends so splits after it get the next page number.
            page_break_ends = [match.end() for match in re.finditer(re.escape(self.page_break_character), doc.content)]
            page_break_count = 0

            for split in secondary_splits:
                section_relative_start_idx = secondary_content_start_idx + split.meta["split_idx_start"]
                split.meta["split_idx_start"] = source_start_idx + section_relative_start_idx
                while (
                    page_break_count < len(page_break_ends)
                    and page_break_ends[page_break_count] <= section_relative_start_idx
                ):
                    page_break_count += 1

                split.meta["page_number"] = (
                    chunk_start_page
                    + page_break_count
                    + _leading_page_breaks(split.content or "", self.page_break_character)
                )
                split.meta["split_id"] = current_split_id
                if "source_id" in doc.meta:
                    split.meta["source_id"] = doc.meta["source_id"]
                current_split_id += 1

                if not self.keep_headers:
                    for key in ["header", "parent_headers"]:
                        if key in doc.meta:
                            split.meta[key] = deepcopy(doc.meta[key])

                result_docs.append(split)

        logger.debug(
            "Secondary splitting complete. Final count: {final_count} documents.", final_count=len(result_docs)
        )
        return result_docs

    def _split_documents_by_markdown_headers(self, documents: list[Document]) -> list[tuple[Document, bool, int]]:
        """
        Split a list of documents by markdown headers, preserving metadata.

        Each returned Document is paired with whether it was produced by an actual header split (True) or is a
        whole, unsplit document returned by a fallback path of _split_text_by_markdown_headers (False), and with
        the offset in the original document where its content starts.
        """

        result_docs: list[tuple[Document, bool, int]] = []
        for doc in documents:
            logger.debug("Splitting document with id={doc_id}", doc_id=doc.id)
            # mypy: doc.content is Optional[str], so we must check for None before passing to splitting method
            if doc.content is None:
                continue
            splits = self._split_text_by_markdown_headers(doc.content, doc.id)
            docs: list[tuple[Document, bool, int]] = []

            document_start_page = doc.meta.get("page_number", 1) if doc.meta else 1
            page_break_ends = [match.end() for match in re.finditer(re.escape(self.page_break_character), doc.content)]
            total_page_breaks = len(page_break_ends)
            logger.debug(
                "Processing document with id={doc_id}: starting at page {start_page}, "
                "contains {page_breaks} page breaks in total",
                doc_id=doc.id,
                start_page=document_start_page,
                page_breaks=total_page_breaks,
            )
            for split_idx, split in enumerate(splits):
                meta = deepcopy(doc.meta) if doc.meta else {}
                chunk_start_page = (
                    document_start_page
                    + bisect_right(page_break_ends, split["source_start_idx"])
                    # breaks the chunk opens with end the previous page, so its text is on a later one
                    + _leading_page_breaks(split["content"], self.page_break_character)
                )
                meta.update({"source_id": doc.id, "page_number": chunk_start_page, "split_id": split_idx})
                from_header_split = split["from_header_split"]
                if split["meta"]:
                    meta.update(split["meta"])
                docs.append(
                    (Document(content=split["content"], meta=meta), from_header_split, split["source_start_idx"])
                )
            final_page = document_start_page + total_page_breaks
            logger.debug(
                "Split into {num_docs} documents for id={doc_id}, final page: {final_page}",
                num_docs=len(docs),
                doc_id=doc.id,
                final_page=final_page,
            )
            result_docs.extend(docs)
        return result_docs

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Run the markdown header splitter with optional secondary splitting.

        :param documents: List of documents to split

        :returns: A dictionary with the following key:
            - `documents`: List of documents with the split texts. Each document includes:
                - A metadata field `source_id` to track the original document.
                - A metadata field `page_number` with the page the chunk starts on, counting
                  `page_break_character` occurrences in the original document.
                - A metadata field `split_id` to identify the split chunk index within its parent document.
                - A metadata field `split_idx_start`, when `secondary_split` is enabled, with the
                  character offset where the chunk starts in the original document.
                - All other metadata copied from the original document.
        :raises ValueError: If a document has `None` content.
        :raises TypeError: If a document's content is not a string.
        """
        if self.secondary_split and not self._is_warmed_up:
            self.warm_up()
        # validate input documents
        for doc in documents:
            if doc.content is None:
                raise ValueError(
                    "MarkdownHeaderSplitter only works with text documents but content for document ID"
                    f" {doc.id} is None."
                )
            if not isinstance(doc.content, str):
                raise TypeError("MarkdownHeaderSplitter only works with text documents (str content).")

        final_docs = []
        for doc in documents:
            # handle empty documents
            if not doc.content or not doc.content.strip():  # avoid counting whitespace as content
                if self.skip_empty_documents:
                    logger.warning("Document ID {doc_id} has an empty content. Skipping this document.", doc_id=doc.id)
                    continue
                # keep empty documents
                final_docs.append(doc)
                logger.warning(
                    "Document ID {doc_id} has an empty content. Keeping this document as per configuration.",
                    doc_id=doc.id,
                )
                continue

            # split this document by headers
            header_split_docs = self._split_documents_by_markdown_headers([doc])

            # apply secondary splitting if configured
            if self.secondary_split:
                doc_splits = self._apply_secondary_splitting(header_split_docs)
            else:
                doc_splits = [split_doc for split_doc, _, _ in header_split_docs]

            final_docs.extend(doc_splits)

        return {"documents": final_docs}
