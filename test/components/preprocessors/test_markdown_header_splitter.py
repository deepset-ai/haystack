# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections import defaultdict
from unittest.mock import ANY, Mock

import pytest

import haystack.components.preprocessors.document_splitter as document_splitter_module
from haystack import Document
from haystack.components.preprocessors.document_splitter import DocumentSplitter
from haystack.components.preprocessors.markdown_header_splitter import MarkdownHeaderSplitter
from haystack.core.serialization import component_from_dict, component_to_dict


@pytest.mark.parametrize("keep_headers", [True, False])
@pytest.mark.parametrize("ending", ["\r", "\n", "\r\n"])
def test_standalone_cr_in_markdown_sections(ending, keep_headers):
    body = "Intro\r```\r# Code\r```\r"
    sections = [f"# Guide{ending}{body}", "## Install\rSetup"]
    text = "".join(sections)
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split=None)

    docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [(doc.meta["header"], doc.meta["parent_headers"]) for doc in docs] == [("Guide", []), ("Install", ["Guide"])]
    assert [doc.meta["split_id"] for doc in docs] == [0, 1]
    assert [doc.content for doc in docs] == (sections if keep_headers else [ending[-1] + body, "\rSetup"])


# Fixtures
@pytest.fixture
def sample_text():
    return (
        "# Header 1\n"
        "Content under header 1.\n"
        "## Header 1.1\n"
        "### Subheader 1.1.1\n"
        "Content under sub-header 1.1.1\n"
        "## Header 1.2\n"
        "### Subheader 1.2.1\n"
        "Content under header 1.2.1.\n"
        "### Subheader 1.2.2\n"
        "Content under header 1.2.2.\n"
        "### Subheader 1.2.3\n"
        "Content under header 1.2.3."
    )


@pytest.fixture
def sample_text_with_page_breaks():
    return (
        "# Header 1\n"
        "Content under header 1.\n\f\n"
        "## Header 1.1\n"
        "### Subheader 1.1.1\n"
        "Content under sub-header 1.1.1\n\f\n"
        "## Header 1.2\n"
        "### Subheader 1.2.1\n"
        "Content under header 1.2.1.\n\f\n"
        "### Subheader 1.2.2\n"
        "Content under header 1.2.2.\n\f\n"
        "### Subheader 1.2.3\n"
        "Content under header 1.2.3."
    )


# Basic splitting and structure
@pytest.mark.parametrize("separator", [" ", "\t", " \t", "\t "])
def test_whitespace_after_header_prefix(separator):
    text = f"#{separator}Root\nRoot body.\n##{separator}Child\nChild body."
    split_docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in split_docs] == [
        f"#{separator}Root\nRoot body.\n",
        f"##{separator}Child\nChild body.",
    ]
    assert [(doc.meta["header"], doc.meta["parent_headers"]) for doc in split_docs] == [
        ("Root", []),
        ("Child", ["Root"]),
    ]


@pytest.mark.parametrize("text", ["#No separator", "#######\tToo deep", "#\vVertical tab", "#\u00a0Non-breaking space"])
def test_non_atx_header_prefix_is_not_split(text):
    document = Document(content=text)
    split_docs = MarkdownHeaderSplitter().run(documents=[document])["documents"]

    assert len(split_docs) == 1
    assert split_docs[0].content == text
    assert split_docs[0].meta == {"source_id": document.id, "page_number": 1, "split_id": 0}


@pytest.mark.parametrize("keep_headers", [True, False])
def test_tab_separated_headers_preserve_metadata_with_secondary_splitting(keep_headers):
    text = "##\tParent\n###\tChild\none two three four five six"
    document = Document(content=text)
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split="word", split_length=3)
    split_docs = splitter.run(documents=[document])["documents"]

    first_content = "##\tParent\n###\tChild\none two three " if keep_headers else "\none two three "
    # split_idx_start is relative to the original document, so without headers the first split starts after them
    first_start = text.index(first_content)
    assert [doc.content for doc in split_docs] == [first_content, "four five six"]
    for split_id, doc in enumerate(split_docs):
        assert doc.meta == {
            "source_id": document.id,
            "page_number": 1,
            "split_id": split_id,
            "header": "Child",
            "parent_headers": ["Parent"],
            "split_idx_start": first_start if split_id == 0 else first_start + len(first_content),
        }
    assert "".join(doc.content or "" for doc in split_docs) == (
        text if keep_headers else "\none two three four five six"
    )


def test_basic_split(sample_text):
    splitter = MarkdownHeaderSplitter()
    docs = [Document(content=sample_text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Check that content is present and correct
    # Test first split
    header1_doc = split_docs[0]
    assert header1_doc.meta["split_id"] == 0
    assert header1_doc.meta["page_number"] == 1
    assert header1_doc.content == "# Header 1\nContent under header 1.\n"

    # Test second split
    subheader111_doc = split_docs[1]
    assert subheader111_doc.meta["split_id"] == 1
    assert subheader111_doc.meta["page_number"] == 1
    assert subheader111_doc.content == "## Header 1.1\n### Subheader 1.1.1\nContent under sub-header 1.1.1\n"

    # Test third split
    subheader121_doc = split_docs[2]
    assert subheader121_doc.meta["split_id"] == 2
    assert subheader121_doc.meta["page_number"] == 1
    assert subheader121_doc.content == "## Header 1.2\n### Subheader 1.2.1\nContent under header 1.2.1.\n"

    # Test fourth split
    subheader122_doc = split_docs[3]
    assert subheader122_doc.meta["split_id"] == 3
    assert subheader122_doc.meta["page_number"] == 1
    assert subheader122_doc.content == "### Subheader 1.2.2\nContent under header 1.2.2.\n"

    # Test fifth split
    subheader123_doc = split_docs[4]
    assert subheader123_doc.meta["split_id"] == 4
    assert subheader123_doc.meta["page_number"] == 1
    assert subheader123_doc.content == "### Subheader 1.2.3\nContent under header 1.2.3."

    # Reconstruct original text
    split_contents: list[str] = []
    for doc in split_docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    reconstructed_doc = "".join(split_contents)
    assert reconstructed_doc == sample_text


@pytest.mark.parametrize("indent", ["", " ", "  ", "   "])
@pytest.mark.parametrize("keep_headers", [True, False])
@pytest.mark.parametrize("secondary_split", [None, "line"])
def test_indented_headers(indent, keep_headers, secondary_split):
    sections = [f"{indent}# Guide\nIntroduction.\n\f\n", f"{indent}## Install\nSetup instructions.\n"]
    text = "".join(sections)
    source = Document(content=text)
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split=secondary_split, split_length=10)

    docs = splitter.run(documents=[source])["documents"]

    assert [doc.content for doc in docs] == (
        sections if keep_headers else ["\nIntroduction.\n\f\n", "\nSetup instructions.\n"]
    )
    assert [(doc.meta["header"], doc.meta["parent_headers"]) for doc in docs] == [("Guide", []), ("Install", ["Guide"])]
    assert [doc.meta["page_number"] for doc in docs] == [1, 2]
    assert [doc.meta["split_id"] for doc in docs] == [0, 1]
    assert all(doc.meta["source_id"] == source.id for doc in docs)
    if keep_headers:
        assert "".join(doc.content or "" for doc in docs) == text


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_indented_code_is_not_a_header(indent):
    text = f"# Guide\nIntroduction.\n\n{indent}## Code comment\n\n## Install\nSetup instructions.\n"

    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]

    assert [doc.meta["header"] for doc in docs] == ["Guide", "Install"]
    assert docs[0].content == f"# Guide\nIntroduction.\n\n{indent}## Code comment\n\n"
    assert docs[1].content == "## Install\nSetup instructions.\n"
    assert "".join(doc.content or "" for doc in docs) == text


def test_indented_headers_respect_selected_levels_and_code_fences():
    text = (
        " # Guide\nIntroduction.\n"
        "  ## Unsplit section\nMore text.\n"
        "```python\n   ### Code comment\n```\n"
        "   ### Details\nDetails text.\n"
    )

    docs = MarkdownHeaderSplitter(header_split_levels=[1, 3]).run(documents=[Document(content=text)])["documents"]

    assert [(doc.meta["header"], doc.meta["parent_headers"]) for doc in docs] == [("Guide", []), ("Details", ["Guide"])]
    assert docs[0].content == text[: text.index("   ### Details")]
    assert docs[1].content == "   ### Details\nDetails text.\n"
    assert "".join(doc.content or "" for doc in docs) == text


def test_keep_headers_preserves_parent_headers_for_first_child():
    text = (
        "# Header 1\n"
        "Intro text\n\n"
        "## Header 1.1\n"
        "Text 1\n\n"
        "## Header 1.2\n"
        "Text 2\n\n"
        "### Header 1.2.1\n"
        "Text 3\n\n"
        "### Header 1.2.2\n"
        "Text 4\n"
    )
    splitter = MarkdownHeaderSplitter(keep_headers=True)
    split_docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [(doc.meta["header"], doc.meta["parent_headers"]) for doc in split_docs] == [
        ("Header 1", []),
        ("Header 1.1", ["Header 1"]),
        ("Header 1.2", ["Header 1"]),
        ("Header 1.2.1", ["Header 1", "Header 1.2"]),
        ("Header 1.2.2", ["Header 1", "Header 1.2"]),
    ]
    # reconstruct original text
    split_contents: list[str] = []
    for doc in split_docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    reconstructed_text = "".join(split_contents)
    assert reconstructed_text == text


def test_split_without_headers(sample_text):
    splitter = MarkdownHeaderSplitter(keep_headers=False)
    docs = [Document(content=sample_text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Should split into all headers with content
    headers = [doc.meta["header"] for doc in split_docs]
    assert "Header 1" in headers
    assert "Subheader 1.1.1" in headers
    assert "Subheader 1.2.1" in headers
    assert "Subheader 1.2.2" in headers
    assert "Subheader 1.2.3" in headers

    # Check that content is present and correct
    # Test first split
    header1_doc = split_docs[0]
    assert header1_doc.meta["header"] == "Header 1"
    assert header1_doc.meta["split_id"] == 0
    assert header1_doc.meta["page_number"] == 1
    assert header1_doc.meta["parent_headers"] == []
    assert header1_doc.content == "\nContent under header 1.\n"

    # Test second split
    subheader111_doc = split_docs[1]
    assert subheader111_doc.meta["header"] == "Subheader 1.1.1"
    assert subheader111_doc.meta["split_id"] == 1
    assert subheader111_doc.meta["page_number"] == 1
    assert subheader111_doc.meta["parent_headers"] == ["Header 1", "Header 1.1"]
    assert subheader111_doc.content == "\nContent under sub-header 1.1.1\n"

    # Test third split
    subheader121_doc = split_docs[2]
    assert subheader121_doc.meta["header"] == "Subheader 1.2.1"
    assert subheader121_doc.meta["split_id"] == 2
    assert subheader121_doc.meta["page_number"] == 1
    assert subheader121_doc.meta["parent_headers"] == ["Header 1", "Header 1.2"]
    assert subheader121_doc.content == "\nContent under header 1.2.1.\n"

    # Test fourth split
    subheader122_doc = split_docs[3]
    assert subheader122_doc.meta["header"] == "Subheader 1.2.2"
    assert subheader122_doc.meta["split_id"] == 3
    assert subheader122_doc.meta["page_number"] == 1
    assert subheader122_doc.meta["parent_headers"] == ["Header 1", "Header 1.2"]
    assert subheader122_doc.content == "\nContent under header 1.2.2.\n"

    # Test fifth split
    subheader123_doc = split_docs[4]
    assert subheader123_doc.meta["header"] == "Subheader 1.2.3"
    assert subheader123_doc.meta["split_id"] == 4
    assert subheader123_doc.meta["page_number"] == 1
    assert subheader123_doc.meta["parent_headers"] == ["Header 1", "Header 1.2"]
    assert subheader123_doc.content == "\nContent under header 1.2.3."


def test_split_no_headers():
    splitter = MarkdownHeaderSplitter()
    docs = [Document(content="No headers here."), Document(content="Just some text without headers.")]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]
    # Should return one doc per input, and no header key in meta
    assert len(split_docs) == 2
    for doc in split_docs:
        assert "header" not in doc.meta
    # Sanity Checks
    assert split_docs[0].content == docs[0].content
    assert split_docs[1].content == docs[1].content


def test_split_multiple_documents(sample_text):
    splitter = MarkdownHeaderSplitter(keep_headers=False)
    docs = [
        Document(content=sample_text),
        Document(content="# Another Header\nSome content."),
        Document(content="# H1\nA"),
        Document(content="# H2\nB"),
    ]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    assert len(split_docs) == 8

    # First 5 splits are from sample_text
    assert split_docs[5].meta["header"] == "Another Header"
    assert split_docs[6].meta["header"] == "H1"
    assert split_docs[7].meta["header"] == "H2"

    # Verify that split_ids are per-parent-document
    splits_by_source = defaultdict(list)
    for doc in split_docs:
        splits_by_source[doc.meta["source_id"]].append(doc.meta["split_id"])

    # Each parent document should have split_ids starting from 0
    for split_ids in splits_by_source.values():
        assert split_ids == list(range(len(split_ids)))


def test_split_only_headers():
    text = "# H1\n# H2\n# H3"
    splitter = MarkdownHeaderSplitter()
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]
    # Return doc without content unchunked
    assert len(split_docs) == 1
    assert split_docs[0].content == text


# Metadata preservation
def test_preserve_document_metadata():
    """Test that document metadata is preserved through splitting."""
    splitter = MarkdownHeaderSplitter(keep_headers=False)  # keep_headers=True case is covered by this test too
    docs = [Document(content="# Header\nContent", meta={"source": "test", "importance": "high", "custom_field": 123})]

    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Original metadata should be preserved
    assert split_docs[0].meta["source"] == "test"
    assert split_docs[0].meta["importance"] == "high"
    assert split_docs[0].meta["custom_field"] == 123

    # New metadata should be added
    assert "header" in split_docs[0].meta
    assert split_docs[0].meta["header"] == "Header"
    assert "split_id" in split_docs[0].meta
    assert split_docs[0].meta["split_id"] == 0
    assert split_docs[0].content == "\nContent"


def test_nested_metadata_is_not_shared_between_splits():
    """Each split gets its own copy of nested metadata, so editing one does not reach its siblings."""
    doc = Document(content="# Setup\nInstall it.\n# Usage\nRun it.", meta={"tags": ["docs"]})

    split_docs = MarkdownHeaderSplitter().run(documents=[doc])["documents"]
    split_docs[0].meta["tags"].append("install")

    assert split_docs[1].meta["tags"] == ["docs"]
    assert doc.meta["tags"] == ["docs"]


@pytest.mark.parametrize(
    "keep_headers, prefix, parent_headers, expected_content",
    [
        (False, "# Top\n## Child\n", ["Top"], ["\none two three ", "four five six"]),
        (False, "# Child\n", [], ["\none two three ", "four five six"]),
        (True, "# Top\n## Child\n", ["Top"], ["# Top\n## Child\none ", "two three four ", "five six"]),
        (True, "# Child\n", [], ["# Child\none two ", "three four five ", "six"]),
    ],
)
def test_secondary_splits_have_independent_header_metadata(keep_headers, prefix, parent_headers, expected_content):
    body = "one two three four five six"
    doc = Document(content=prefix + body, meta={"tags": ["docs"]})
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split="word", split_length=3)

    split_docs = splitter.run(documents=[doc])["documents"]

    assert [split.content for split in split_docs] == expected_content
    assert "".join(expected_content) == (doc.content if keep_headers else "\n" + body)
    offset = len(prefix + body) - len("".join(expected_content))
    for split_id, (split, content) in enumerate(zip(split_docs, expected_content, strict=True)):
        assert split.meta == {
            "tags": ["docs"],
            "source_id": doc.id,
            "page_number": 1,
            "header": "Child",
            "parent_headers": parent_headers,
            "split_id": split_id,
            "split_idx_start": offset,
        }
        offset += len(content)

    split_docs[0].meta["parent_headers"].append("changed")
    split_docs[0].meta["tags"].append("changed")

    for sibling in split_docs[1:]:
        assert sibling.meta["parent_headers"] == parent_headers
        assert sibling.meta["tags"] == ["docs"]
    assert doc.meta == {"tags": ["docs"]}


@pytest.mark.parametrize("keep_headers", [False, True])
def test_secondary_splits_without_headings_preserve_independent_input_header_metadata(keep_headers):
    doc = Document(content="one two three four five six", meta={"header": "Existing", "parent_headers": ["Original"]})
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split="word", split_length=3)

    split_docs = splitter.run(documents=[doc])["documents"]

    assert [split.content for split in split_docs] == ["one two three ", "four five six"]
    assert "".join(split.content or "" for split in split_docs) == doc.content
    for split_id, split in enumerate(split_docs):
        assert split.meta == {
            "header": "Existing",
            "parent_headers": ["Original"],
            "source_id": doc.id,
            "page_number": 1,
            "split_id": split_id,
            "split_idx_start": split_id * len("one two three "),
        }

    split_docs[0].meta["parent_headers"].append("changed")

    assert split_docs[1].meta["parent_headers"] == ["Original"]
    assert doc.meta == {"header": "Existing", "parent_headers": ["Original"]}


def test_secondary_split_keeps_content_before_embedded_header():
    """With keep_headers=False, prose before an embedded lower-level header must
    not be dropped during the secondary split."""
    splitter = MarkdownHeaderSplitter(
        keep_headers=False, header_split_levels=[1], secondary_split="word", split_length=100
    )
    docs = splitter.run(documents=[Document(content="# Main\nintro paragraph text\n## Sub\nmore text\n")])["documents"]
    combined = "".join(doc.content or "" for doc in docs)
    assert "intro paragraph text" in combined


def test_secondary_split_keeps_content_before_code_fence_comment():
    """With keep_headers=False, prose before a '#' comment inside a fenced code block must
    not be dropped during the secondary split (the comment is not a real header)."""
    splitter = MarkdownHeaderSplitter(
        keep_headers=False, header_split_levels=[1], secondary_split="word", split_length=100
    )
    content = "# Main\nsome intro text\n```python\n# a comment in code\n```\nmore text\n"
    docs = splitter.run(documents=[Document(content=content)])["documents"]
    combined = "".join(doc.content or "" for doc in docs)
    assert "some intro text" in combined


def test_secondary_split_keeps_header_of_headers_only_document():
    """A document that has only headers and no body text is returned unsplit and without header
    metadata, so the secondary split must not strip its leading header line."""
    splitter = MarkdownHeaderSplitter(keep_headers=False, secondary_split="word", split_length=5)
    docs = splitter.run(documents=[Document(content="# Alpha\n# Beta")])["documents"]
    combined = "".join(doc.content or "" for doc in docs)
    assert "Alpha" in combined
    assert "Beta" in combined


def test_secondary_split_keeps_header_at_non_split_level():
    """A header at a level excluded from header_split_levels never creates a chunk of its own, so
    the secondary split must not strip it from the unsplit document."""
    splitter = MarkdownHeaderSplitter(
        keep_headers=False, header_split_levels=[2], secondary_split="word", split_length=5
    )
    docs = splitter.run(documents=[Document(content="# Title\nsome content here")])["documents"]
    combined = "".join(doc.content or "" for doc in docs)
    assert "Title" in combined
    assert "some content here" in combined


def test_secondary_split_still_strips_header_from_header_split_chunks():
    """With keep_headers=False, chunks produced by a real header split keep the header only in
    metadata and not in the content."""
    splitter = MarkdownHeaderSplitter(keep_headers=False, secondary_split="word", split_length=100)
    docs = splitter.run(documents=[Document(content="# Setup\nInstall it.\n# Usage\nRun it.")])["documents"]

    assert [doc.meta["header"] for doc in docs] == ["Setup", "Usage"]
    for doc in docs:
        assert doc.content is not None
        assert not doc.content.lstrip().startswith("#")
    assert "Install it." in (docs[0].content or "")
    assert "Run it." in (docs[1].content or "")


def test_secondary_split_keeps_header_when_input_meta_has_header_key():
    """A document whose caller-supplied metadata already has a 'header' key must not fool the
    fallback-path guard into stripping its own leading header line."""
    splitter = MarkdownHeaderSplitter(keep_headers=False, secondary_split="word", split_length=5)
    doc = Document(content="# Alpha\n# Beta", meta={"header": "preexisting"})
    docs = splitter.run(documents=[doc])["documents"]
    combined = "".join(doc.content or "" for doc in docs)
    assert "Alpha" in combined
    assert "Beta" in combined


# Error and edge case handling
def test_non_text_document():
    """Test that the component correctly handles non-text documents."""
    splitter = MarkdownHeaderSplitter()
    docs = [Document(content=None)]

    # Should raise ValueError about text documents
    with pytest.raises(ValueError, match="only works with text documents"):
        splitter.run(documents=docs)


def test_empty_document_list():
    """Test handling of an empty document list."""
    splitter = MarkdownHeaderSplitter()
    result = splitter.run(documents=[])
    assert result["documents"] == []


class TestHeaderSplitLevels:
    def test_default_splits_on_all_levels(self, sample_text):
        """Default behaviour: all six header levels create split boundaries.

        Note: empty headers (no content of their own) are folded into the next chunk via pending_headers rather
        than appearing as standalone entries in meta.
        """
        splitter = MarkdownHeaderSplitter()  # header_split_levels defaults to [1,2,3,4,5,6]
        docs = splitter.run(documents=[Document(content=sample_text)])["documents"]

        # sample_text has 5 chunks with content; "Header 1.1" and "Header 1.2" are empty headers prepended to their
        # first child and do not appear as their own split boundary
        assert len(docs) == 5
        assert docs[0].content == "# Header 1\nContent under header 1.\n"
        assert docs[1].content == "## Header 1.1\n### Subheader 1.1.1\nContent under sub-header 1.1.1\n"
        assert docs[2].content == "## Header 1.2\n### Subheader 1.2.1\nContent under header 1.2.1.\n"
        assert docs[3].content == "### Subheader 1.2.2\nContent under header 1.2.2.\n"
        assert docs[4].content == "### Subheader 1.2.3\nContent under header 1.2.3."

        headers = [doc.meta["header"] for doc in docs]
        assert headers == ["Header 1", "Subheader 1.1.1", "Subheader 1.2.1", "Subheader 1.2.2", "Subheader 1.2.3"]

    def test_h1_and_h2_only(self, sample_text):
        """Only h1/h2 headers create splits; h3+ content is absorbed into the preceding chunk."""
        splitter = MarkdownHeaderSplitter(header_split_levels=[1, 2])
        docs = splitter.run(documents=[Document(content=sample_text)])["documents"]

        assert len(docs) == 3
        assert docs[0].content == "# Header 1\nContent under header 1.\n"
        assert docs[1].content == "## Header 1.1\n### Subheader 1.1.1\nContent under sub-header 1.1.1\n"
        assert docs[2].content == (
            "## Header 1.2\n"
            "### Subheader 1.2.1\nContent under header 1.2.1.\n"
            "### Subheader 1.2.2\nContent under header 1.2.2.\n"
            "### Subheader 1.2.3\nContent under header 1.2.3."
        )

        headers = [doc.meta["header"] for doc in docs]
        assert headers == ["Header 1", "Header 1.1", "Header 1.2"]
        # h3 headers must not appear as split boundaries
        assert "Subheader 1.1.1" not in headers
        assert "Subheader 1.2.1" not in headers

    def test_single_level(self, sample_text):
        """Splitting on only h1 yields one chunk that is the full document."""
        splitter = MarkdownHeaderSplitter(header_split_levels=[1])
        docs = splitter.run(documents=[Document(content=sample_text)])["documents"]

        assert len(docs) == 1
        assert docs[0].meta["header"] == "Header 1"
        # entire document is in one chunk — h1 is first, so content equals the full source text
        assert docs[0].content == sample_text

    def test_deep_levels_only(self):
        """Splitting on h3 only; h1/h2 headers above the first h3 land in a leading header-less chunk."""
        text = (
            "# Top Level\n"
            "Ignored top content.\n"
            "## Mid Level\n"
            "Ignored mid content.\n"
            "### Deep Section A\n"
            "Content A.\n"
            "### Deep Section B\n"
            "Content B.\n"
        )
        splitter = MarkdownHeaderSplitter(header_split_levels=[3])
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 3
        # Everything before the first h3 has no h3 chunk to be absorbed into, so it becomes its own
        # chunk with empty header metadata.
        assert docs[0].content == "# Top Level\nIgnored top content.\n## Mid Level\nIgnored mid content.\n"
        assert docs[0].meta["header"] == ""
        assert docs[0].meta["parent_headers"] == []
        assert docs[1].content == "### Deep Section A\nContent A.\n"
        assert docs[2].content == "### Deep Section B\nContent B.\n"

        headers = [doc.meta["header"] for doc in docs[1:]]
        assert "Top Level" not in headers
        assert "Mid Level" not in headers

    def test_non_contiguous_levels(self):
        """Non-contiguous level selection (e.g. [1, 3]) splits on h1 and h3 but not h2."""
        text = "# H1 Title\n## H2 Ignored\nH2 content.\n### H3 Section\nH3 content.\n"
        splitter = MarkdownHeaderSplitter(header_split_levels=[1, 3])
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 2
        # h2 content sits between the h1 and h3 match boundaries, so it is absorbed into the h1 chunk
        assert docs[0].content == "# H1 Title\n## H2 Ignored\nH2 content.\n"
        assert docs[0].meta["header"] == "H1 Title"
        assert docs[1].content == "### H3 Section\nH3 content.\n"
        assert docs[1].meta["header"] == "H3 Section"
        assert "H2 Ignored" not in [doc.meta["header"] for doc in docs]

    def test_validation_empty_list(self):
        with pytest.raises(ValueError, match="non-empty list"):
            MarkdownHeaderSplitter(header_split_levels=[])

    def test_validation_level_zero(self):
        with pytest.raises(ValueError, match="invalid values"):
            MarkdownHeaderSplitter(header_split_levels=[0, 1, 2])

    def test_validation_level_seven(self):
        with pytest.raises(ValueError, match="invalid values"):
            MarkdownHeaderSplitter(header_split_levels=[1, 7])

    def test_validation_non_integer(self):
        with pytest.raises(ValueError, match="invalid values"):
            MarkdownHeaderSplitter(header_split_levels=[1, "2"])  # type: ignore[list-item]

    def test_validation_duplicate_levels(self):
        with pytest.raises(ValueError, match="duplicate"):
            MarkdownHeaderSplitter(header_split_levels=[1, 2, 2])


class TestCodeBlockExclusion:
    """Tests that hash lines inside fenced code blocks are not treated as headers."""

    def test_backtick_fence(self):
        """Hash lines inside triple-backtick fences are ignored."""
        text = (
            "# Real Header\n"
            "Some content.\n"
            "```python\n"
            "# this is a Python comment, not a header\n"
            "## also not a header\n"
            "x = 1\n"
            "```\n"
            "More content.\n"
            "## Real Subheader\n"
            "Subheader content.\n"
        )
        splitter = MarkdownHeaderSplitter()
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 2
        assert docs[0].content == (
            "# Real Header\n"
            "Some content.\n"
            "```python\n"
            "# this is a Python comment, not a header\n"
            "## also not a header\n"
            "x = 1\n"
            "```\n"
            "More content.\n"
        )
        assert docs[0].meta["header"] == "Real Header"
        assert docs[1].content == "## Real Subheader\nSubheader content.\n"
        assert docs[1].meta["header"] == "Real Subheader"

        assert "this is a Python comment, not a header" not in [doc.meta["header"] for doc in docs]
        assert "also not a header" not in [doc.meta["header"] for doc in docs]

    def test_tilde_fence(self):
        """Hash lines inside triple-tilde fences are ignored."""
        text = "# Real Header\n~~~bash\n# shell comment\necho hello\n~~~\n## Real Subheader\nContent.\n"
        splitter = MarkdownHeaderSplitter()
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 2
        assert docs[0].content == "# Real Header\n~~~bash\n# shell comment\necho hello\n~~~\n"
        assert docs[0].meta["header"] == "Real Header"
        assert docs[1].content == "## Real Subheader\nContent.\n"
        assert docs[1].meta["header"] == "Real Subheader"
        assert "shell comment" not in [doc.meta["header"] for doc in docs]

    def test_multiple_code_blocks(self):
        """Multiple fenced code blocks in one document are all excluded."""
        text = (
            "# Section One\n"
            "Intro text.\n"
            "```\n"
            "# fake header A\n"
            "```\n"
            "Middle text.\n"
            "```python\n"
            "# fake header B\n"
            "```\n"
            "## Section Two\n"
            "More content.\n"
        )
        splitter = MarkdownHeaderSplitter()
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 2
        assert docs[0].content == (
            "# Section One\nIntro text.\n```\n# fake header A\n```\nMiddle text.\n```python\n# fake header B\n```\n"
        )
        assert docs[0].meta["header"] == "Section One"
        assert docs[1].content == "## Section Two\nMore content.\n"
        assert docs[1].meta["header"] == "Section Two"
        assert "fake header A" not in [doc.meta["header"] for doc in docs]
        assert "fake header B" not in [doc.meta["header"] for doc in docs]

    def test_longer_fence_delimiters(self):
        """Fences with more than three backticks/tildes are also recognised."""
        text = "# Real Header\n````python\n# not a header\n````\n## Real Subheader\nContent.\n"
        splitter = MarkdownHeaderSplitter()
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 2
        assert docs[0].content == "# Real Header\n````python\n# not a header\n````\n"
        assert docs[0].meta["header"] == "Real Header"
        assert docs[1].content == "## Real Subheader\nContent.\n"
        assert docs[1].meta["header"] == "Real Subheader"
        assert "not a header" not in [doc.meta["header"] for doc in docs]

    @pytest.mark.parametrize(
        ("text", "expected_headers"),
        [
            pytest.param(
                "# Intro\n````python\n# fake\n`````\n## Real\n", ["Intro", "Real"], id="longer-backtick-closer"
            ),
            pytest.param("# Intro\n~~~~\n# fake\n~~~~~\n## Real\n", ["Intro", "Real"], id="longer-tilde-closer"),
            pytest.param(
                "# Intro\n````\n# a\n```\n# b\n````\n## Real\n", ["Intro", "Real"], id="shorter-run-does-not-close"
            ),
            pytest.param(
                "# Intro\n```\n# a\n~~~\n# b\n```\n## Real\n", ["Intro", "Real"], id="other-character-does-not-close"
            ),
            pytest.param(
                "# Intro\n```\n# a\n```python\n# b\n```\n## Real\n", ["Intro", "Real"], id="info-string-does-not-close"
            ),
            pytest.param("# Intro\n```python\n# fake\n## also fake\n", ["Intro"], id="unclosed-runs-to-end"),
            pytest.param("# Intro\n   ```\n# fake\n   ```\n## Real\n", ["Intro", "Real"], id="indented-fences"),
            pytest.param(
                "# Intro\n    ```\n# kept\n    ```\n## Real\n",
                ["Intro", "kept", "Real"],
                id="four-spaces-is-not-a-fence",
            ),
            pytest.param(
                "# Intro\n```foo```\n# kept\nText\n## Real\n",
                ["Intro", "kept", "Real"],
                id="inline-code-is-not-a-fence",
            ),
            pytest.param(
                "# Intro\n~~~ `x`\n# fake\n~~~\n## Real\n", ["Intro", "Real"], id="tilde-info-may-contain-backticks"
            ),
            pytest.param("# Intro\r\n```\r\n# fake\r\n```\r\n## Real\r\n", ["Intro", "Real"], id="crlf-line-endings"),
            pytest.param("# Intro\n```\n# fake\n```", ["Intro"], id="closer-on-last-line"),
        ],
    )
    def test_commonmark_fence_rules(self, text, expected_headers):
        """Code blocks follow the CommonMark fence rules, so hash lines inside them are never headers (#12954)."""
        docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]

        assert [doc.meta["header"] for doc in docs] == expected_headers
        assert "".join(doc.content or "" for doc in docs) == text

    def test_code_block_with_no_real_headers(self):
        """If the only hash lines are inside code blocks, the document is returned unchunked."""
        text = "Plain text before code.\n```\n# entirely fake\n```\nPlain text after code.\n"
        splitter = MarkdownHeaderSplitter()
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert len(docs) == 1
        assert docs[0].content == text
        assert "header" not in docs[0].meta


@pytest.mark.parametrize("keep_headers", [True, False])
def test_html_comment_heading_preserves_section(keep_headers):
    heading = "# 🍕 Pizza delivery"
    body = "\n<!--\n# Old delivery policy\n-->\nDelivery takes 30 minutes."
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers)
    docs = splitter.run(documents=[Document(content=heading + body)])["documents"]

    assert [(doc.meta["header"], doc.content) for doc in docs] == [
        ("🍕 Pizza delivery", heading + body if keep_headers else body)
    ]


@pytest.mark.parametrize(
    ("block", "next_heading"),
    [
        pytest.param("   <!-- archived -->", True, id="single-line-comment"),
        pytest.param("<!-->", True, id="closer-overlaps-opener"),
        pytest.param("<!--\n~~~\n# hidden -->", True, id="fence-opener-inside-comment"),
        pytest.param("~~~html\n<!--\n# hidden\n~~~", True, id="comment-opener-inside-fence"),
        pytest.param("   <!--\r\n# Hidden\r\n-->\r\n<!--\r\n## Also hidden\r\n-->", True, id="adjacent-crlf-comments"),
        pytest.param("    <!--", True, id="indented-code-does-not-open-comment"),
        pytest.param("<!--\n# hidden", False, id="unclosed-comment"),
    ],
)
def test_html_comment_section_boundaries(block, next_heading):
    first = f"# Guide\nIntro\n{block}\n"
    second = "## Contact\nEmail us."
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=first + second)])["documents"]

    expected = (
        [("Guide", [], first), ("Contact", ["Guide"], second)] if next_heading else [("Guide", [], first + second)]
    )
    assert [(doc.meta["header"], doc.meta["parent_headers"], doc.content) for doc in docs] == expected


@pytest.mark.parametrize("keep_headers", [True, False])
def test_html_comment_preserves_secondary_split_offsets(keep_headers):
    text = "# 🍕 Menu\n<!--\n# Draft\n-->\nSame text.\n\f\n## Hours\nSame text."
    splitter = MarkdownHeaderSplitter(
        secondary_split="line", split_length=2, split_overlap=1, keep_headers=keep_headers
    )
    docs = splitter.run(documents=[Document(id="menu", content=text)])["documents"]

    assert [(doc.meta["split_idx_start"], doc.content) for doc in docs] == [
        (0, "# 🍕 Menu\n<!--\n") if keep_headers else (8, "\n<!--\n"),
        (9, "<!--\n# Draft\n"),
        (14, "# Draft\n-->\n"),
        (22, "-->\nSame text.\n"),
        (26, "Same text.\n\f\n"),
        (39, "## Hours\nSame text.") if keep_headers else (47, "\nSame text."),
    ]
    assert [doc.meta["header"] for doc in docs] == ["🍕 Menu"] * 5 + ["Hours"]
    assert [doc.meta["page_number"] for doc in docs] == [1] * 5 + [2]
    assert [doc.meta["split_id"] for doc in docs] == list(range(6))
    assert all(doc.meta["source_id"] == "menu" for doc in docs)


def test_invalid_secondary_split_at_init():
    """Test that an invalid secondary split type raises an error at initialization time."""
    with pytest.raises(ValueError, match="split_by must be one of"):
        MarkdownHeaderSplitter(secondary_split="invalid_split_type")  # type: ignore[arg-type]


def test_invalid_split_parameters_at_init():
    """Test invalid split parameter validation at initialization time."""
    # Test split_length validation
    with pytest.raises(ValueError, match="split_length must be greater than 0"):
        MarkdownHeaderSplitter(secondary_split="word", split_length=0)

    # Test split_overlap validation
    with pytest.raises(ValueError, match="split_overlap must be greater than or equal to 0"):
        MarkdownHeaderSplitter(secondary_split="word", split_overlap=-1)


def test_empty_content_handling():
    """Test handling of documents with empty content."""
    splitter_skip = MarkdownHeaderSplitter()  # skip empty documents by default
    docs = [Document(content="")]
    result = splitter_skip.run(documents=docs)
    assert len(result["documents"]) == 0

    splitter_no_skip = MarkdownHeaderSplitter(skip_empty_documents=False)
    docs = [Document(content="")]
    result = splitter_no_skip.run(documents=docs)
    assert len(result["documents"]) == 1


def test_split_id_sequentiality_primary_and_secondary(sample_text):
    # Test primary splitting with single document
    splitter = MarkdownHeaderSplitter()
    docs = [Document(content=sample_text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Test number of documents
    assert len(split_docs) == 5

    # Check that split_ids are sequential from 0 for this single parent document
    split_ids = [doc.meta["split_id"] for doc in split_docs]
    assert split_ids == list(range(len(split_ids)))

    # Test secondary splitting with single document
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=3)
    docs = [Document(content=sample_text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Test number of documents
    assert len(split_docs) == 12

    # Check that split_ids are sequential from 0 for this single parent document
    split_ids = [doc.meta["split_id"] for doc in split_docs]
    assert split_ids == list(range(len(split_ids)))

    # Test with multiple input documents; each should have its own split_id sequence
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=3)  # Use fresh instance
    docs = [Document(content=sample_text), Document(content="# Another Header\nSome more content here.")]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Test number of documents
    assert len(split_docs) == 14

    # Verify split_ids are per-parent-document
    splits_by_source = defaultdict(list)
    for doc in split_docs:
        splits_by_source[doc.meta["source_id"]].append(doc.meta["split_id"])

    # Each parent document should have split_ids starting from 0
    for split_ids in splits_by_source.values():
        assert split_ids == list(range(len(split_ids)))


def test_secondary_split_with_overlap():
    text = (
        "# Introduction\n"
        "This is the introduction section with some words for testing overlap splitting. "
        "It should be split into chunks with overlap.\n"
        "## Details\n"
        "Here are more details about the topic. "
        "Splitting should work across multiple headers and content blocks.\n"
        "### Subsection\n"
        "This subsection contains additional information and should also be split with overlap."
    )
    # keep_headers=False
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=8, split_overlap=3, keep_headers=False)
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]
    assert len(split_docs) == 9

    for split in split_docs:
        assert split.content is not None
        start = split.meta["split_idx_start"]
        assert text[start : start + len(split.content)] == split.content

    # Verify exact content and metadata of each split
    # intro (4 docs)
    assert split_docs[0].content == "\nThis is the introduction section with some words "
    assert split_docs[0].meta["header"] == "Introduction"
    assert split_docs[0].meta["split_id"] == 0
    assert split_docs[1].content == "with some words for testing overlap splitting. It "
    assert split_docs[1].meta["header"] == "Introduction"
    assert split_docs[1].meta["split_id"] == 1
    assert split_docs[2].content == "overlap splitting. It should be split into chunks "
    assert split_docs[2].meta["header"] == "Introduction"
    assert split_docs[2].meta["split_id"] == 2
    assert split_docs[3].content == "split into chunks with overlap.\n"
    assert split_docs[3].meta["header"] == "Introduction"
    assert split_docs[3].meta["split_id"] == 3

    # details (3 docs)
    assert split_docs[4].content == "\nHere are more details about the topic. Splitting "
    assert split_docs[4].meta["header"] == "Details"
    assert split_docs[4].meta["split_id"] == 4
    assert split_docs[5].content == "the topic. Splitting should work across multiple headers "
    assert split_docs[5].meta["header"] == "Details"
    assert split_docs[5].meta["split_id"] == 5
    assert split_docs[6].content == "across multiple headers and content blocks.\n"
    assert split_docs[6].meta["header"] == "Details"
    assert split_docs[6].meta["split_id"] == 6

    # subsection (2 docs)
    assert split_docs[7].content == "\nThis subsection contains additional information and should also "
    assert split_docs[7].meta["header"] == "Subsection"
    assert split_docs[7].meta["split_id"] == 7
    assert split_docs[8].content == "and should also be split with overlap."
    assert split_docs[8].meta["header"] == "Subsection"
    assert split_docs[8].meta["split_id"] == 8

    # verify 3-word overlap behavior (split_overlap=3)
    # consecutive pairs within a header should share the 3 words at their boundary
    # intro
    assert split_docs[0].content.split()[-3:] == split_docs[1].content.split()[:3]
    assert split_docs[1].content.split()[-3:] == split_docs[2].content.split()[:3]
    assert split_docs[2].content.split()[-3:] == split_docs[3].content.split()[:3]

    # details
    assert split_docs[4].content.split()[-3:] == split_docs[5].content.split()[:3]
    assert split_docs[5].content.split()[-3:] == split_docs[6].content.split()[:3]

    # subsection
    assert split_docs[7].content.split()[-3:] == split_docs[8].content.split()[:3]

    # re-run with keep_headers=True, change split_length and split_overlap
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=4, split_overlap=2)
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]
    assert len(split_docs) == 24

    for split in split_docs:
        assert split.content is not None
        start = split.meta["split_idx_start"]
        assert text[start : start + len(split.content)] == split.content

    assert split_docs[0].content is not None
    assert split_docs[0].content.startswith("# Introduction")
    assert all("header" in doc.meta for doc in split_docs)


def test_secondary_split_with_threshold():
    text = "# Header\n" + " ".join([f"word{i}" for i in range(1, 11)])
    # keep_headers=True
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=3, split_threshold=2, keep_headers=True)
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Explicitly test each split
    assert len(split_docs) == 4
    assert split_docs[0].content == "# Header\nword1 word2 "
    assert split_docs[0].meta["split_id"] == 0
    assert split_docs[1].content == "word3 word4 word5 "
    assert split_docs[1].meta["split_id"] == 1
    assert split_docs[2].content == "word6 word7 word8 "
    assert split_docs[2].meta["split_id"] == 2
    assert split_docs[3].content == "word9 word10"
    assert split_docs[3].meta["split_id"] == 3

    # keep_headers=False
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=3, split_threshold=2, keep_headers=False)
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    # Explicitly test each split
    assert len(split_docs) == 3
    assert split_docs[0].content == "\nword1 word2 word3 "
    assert split_docs[0].meta["split_id"] == 0
    assert split_docs[1].content == "word4 word5 word6 "
    assert split_docs[1].meta["split_id"] == 1
    assert split_docs[2].content == "word7 word8 word9 word10"  # 4 words (due to threshold, not possible to split 3-1)
    assert split_docs[2].meta["split_id"] == 2


def test_code_fence_comments_and_page_breaks_across_multiple_sections():
    text = (
        "# Install\nRun:\n```bash\n# install deps\npip install haystack-ai\n```\n\f\n"
        "## Configure\nSet the key.\n```python\n# set the key\nos.environ['KEY'] = 'x'\n```\n"
        "## Run\nStart it.\n\f\n"
        "# Deploy\nShip it.\n```bash\n# build image\ndocker build .\n```\n"
    )

    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]

    assert [doc.meta["header"] for doc in docs] == ["Install", "Configure", "Run", "Deploy"]
    assert [doc.meta["page_number"] for doc in docs] == [1, 2, 2, 3]
    assert [doc.meta["split_id"] for doc in docs] == [0, 1, 2, 3]
    assert docs[0].content == text[: text.index("## Configure")]
    assert docs[3].content == text[text.index("# Deploy") :]
    assert "".join(doc.content or "" for doc in docs) == text


def test_page_break_handling_in_secondary_split():
    text = "# Header\nFirst page\f Second page\f Third page"
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=1)
    docs = [Document(content=text)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]

    expected_page_numbers = [1, 1, 1, 2, 2, 3, 3]
    actual_page_numbers = [doc.meta.get("page_number") for doc in split_docs]
    assert actual_page_numbers == expected_page_numbers


def test_page_break_handling_with_multiple_headers(sample_text_with_page_breaks):
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=3)
    docs = [Document(content=sample_text_with_page_breaks)]
    result = splitter.run(documents=docs)
    split_docs = result["documents"]
    assert len(split_docs) == 12

    assert split_docs[0].content == "# Header 1\nContent "
    assert split_docs[0].meta == {
        "source_id": ANY,
        "split_id": 0,
        "page_number": 1,
        "split_idx_start": 0,
        "header": "Header 1",
        "parent_headers": [],
    }

    assert split_docs[1].content == "under header 1.\n\f\n"
    assert split_docs[1].meta == {
        "source_id": ANY,
        "split_id": 1,
        "page_number": 1,
        "split_idx_start": 19,
        "header": "Header 1",
        "parent_headers": [],
    }

    assert split_docs[2].content == "## Header 1.1\n### "
    assert split_docs[2].meta == {
        "source_id": ANY,
        "split_id": 2,
        "page_number": 2,
        "split_idx_start": 37,
        "header": "Subheader 1.1.1",
        "parent_headers": ["Header 1", "Header 1.1"],
    }

    assert split_docs[3].content == "Subheader 1.1.1\nContent under "
    assert split_docs[3].meta == {
        "source_id": ANY,
        "split_id": 3,
        "page_number": 2,
        "split_idx_start": 55,
        "header": "Subheader 1.1.1",
        "parent_headers": ["Header 1", "Header 1.1"],
    }

    assert split_docs[4].content == "sub-header 1.1.1\n\f\n"
    assert split_docs[4].meta == {
        "source_id": ANY,
        "split_id": 4,
        "page_number": 2,
        "split_idx_start": 85,
        "header": "Subheader 1.1.1",
        "parent_headers": ["Header 1", "Header 1.1"],
    }

    assert split_docs[5].content == "## Header 1.2\n### "
    assert split_docs[5].meta == {
        "source_id": ANY,
        "split_id": 5,
        "page_number": 3,
        "split_idx_start": 104,
        "header": "Subheader 1.2.1",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[6].content == "Subheader 1.2.1\nContent under "
    assert split_docs[6].meta == {
        "source_id": ANY,
        "split_id": 6,
        "page_number": 3,
        "split_idx_start": 122,
        "header": "Subheader 1.2.1",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[7].content == "header 1.2.1.\n\f\n"
    assert split_docs[7].meta == {
        "source_id": ANY,
        "split_id": 7,
        "page_number": 3,
        "split_idx_start": 152,
        "header": "Subheader 1.2.1",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[8].content == "### Subheader 1.2.2\nContent "
    assert split_docs[8].meta == {
        "source_id": ANY,
        "split_id": 8,
        "page_number": 4,
        "split_idx_start": 168,
        "header": "Subheader 1.2.2",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[9].content == "under header 1.2.2.\n\f\n"
    assert split_docs[9].meta == {
        "source_id": ANY,
        "split_id": 9,
        "page_number": 4,
        "split_idx_start": 196,
        "header": "Subheader 1.2.2",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[10].content == "### Subheader 1.2.3\nContent "
    assert split_docs[10].meta == {
        "source_id": ANY,
        "split_id": 10,
        "page_number": 5,
        "split_idx_start": 218,
        "header": "Subheader 1.2.3",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    assert split_docs[11].content == "under header 1.2.3."
    assert split_docs[11].meta == {
        "source_id": ANY,
        "split_id": 11,
        "page_number": 5,
        "split_idx_start": 246,
        "header": "Subheader 1.2.3",
        "parent_headers": ["Header 1", "Header 1.2"],
    }

    # reconstruct original
    split_contents: list[str] = []
    for doc in split_docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    reconstructed_text = "".join(split_contents)
    assert reconstructed_text == sample_text_with_page_breaks


def test_page_break_inside_overlap_is_not_counted_twice():
    # "\f" sits inside the 2-word overlap window, so it appears in two consecutive splits.
    # Counting it once per appearance used to push page_number past the real number of pages.
    text = "# H1\nw1 w2 w3 \f w4 w5 w6 w7 w8 w9"
    splitter = MarkdownHeaderSplitter(secondary_split="word", split_length=5, split_overlap=2)
    split_docs = splitter.run(documents=[Document(content=text)])["documents"]

    # a single header means the chunk is the whole document, so a plain DocumentSplitter run
    # over the same text with the same settings is the reference for both content and pages
    baseline_docs = DocumentSplitter(split_by="word", split_length=5, split_overlap=2).run(
        documents=[Document(content=text)]
    )["documents"]

    assert [doc.content for doc in split_docs] == [doc.content for doc in baseline_docs]
    assert [doc.meta["page_number"] for doc in split_docs] == [doc.meta["page_number"] for doc in baseline_docs]
    # the text contains one page break, so it spans two pages
    assert [doc.meta["page_number"] for doc in split_docs] == [1, 1, 2]


def test_custom_page_break_character_in_secondary_splitting():
    text = "# H1\nw1 w2 <PAGE> w3 w4"
    splitter = MarkdownHeaderSplitter(page_break_character="<PAGE>", secondary_split="word", split_length=4)

    docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in docs] == ["# H1\nw1 w2 <PAGE> ", "w3 w4"]
    assert [doc.meta["page_number"] for doc in docs] == [1, 2]


def test_page_number_of_split_starting_with_page_break():
    # The break ends the preceding page, so this split's own text starts on the page after it.
    text = "# H1\nSentence one.\fSentence two."
    splitter = MarkdownHeaderSplitter(secondary_split="period", split_length=1)

    docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in docs] == ["# H1\nSentence one.", "\fSentence two."]
    assert [doc.meta["page_number"] for doc in docs] == [1, 2]

    reference = DocumentSplitter(split_by="period", split_length=1).run(documents=[Document(content=text)])["documents"]
    assert [doc.meta["page_number"] for doc in docs] == [doc.meta["page_number"] for doc in reference]


def test_page_number_of_secondary_splits_under_a_chunk_starting_with_a_page_break():
    # The content before the first header opens with a page break, so that break is counted both by the
    # header chunk's own page and by the page-break scan the secondary splits are numbered against.
    text = "\fAAA. BBB.\n# H1\nCCC."

    docs = MarkdownHeaderSplitter(secondary_split="period", split_length=1).run(documents=[Document(content=text)])[
        "documents"
    ]

    assert [doc.content for doc in docs] == ["\fAAA.", " BBB.", "\n", "# H1\nCCC."]
    # the text holds a single page break, so everything after it is on page 2 - never page 3
    assert [doc.meta["page_number"] for doc in docs] == [2, 2, 2, 2]


def test_page_number_of_split_starting_with_multi_character_page_break():
    text = "# H1\nw1 w2.<PAGE>w3 w4."
    splitter = MarkdownHeaderSplitter(page_break_character="<PAGE>", secondary_split="period", split_length=1)

    docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in docs] == ["# H1\nw1 w2.", "<PAGE>w3 w4."]
    assert [doc.meta["page_number"] for doc in docs] == [1, 2]


def test_page_break_in_removed_header_is_counted():
    text = "# H1<PAGE>\nw1 w2 w3 w4"
    splitter = MarkdownHeaderSplitter(
        page_break_character="<PAGE>", keep_headers=False, secondary_split="word", split_length=2
    )

    docs = splitter.run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in docs] == ["\nw1 w2 ", "w3 w4"]
    assert [doc.meta["page_number"] for doc in docs] == [2, 2]


def test_trailing_header_without_content_is_not_dropped():
    text = "# Header 1\nContent 1.\n# Header 2\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    split_contents: list[str] = []
    for doc in docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    assert "".join(split_contents) == text
    assert docs[-1].content == "# Header 2\n"
    assert docs[-1].meta["header"] == "Header 2"
    assert docs[-1].meta["parent_headers"] == []


def test_middle_header_without_content_preserves_blank_lines():
    # buffered headers are sliced from the original text, so blank lines between a header with no
    # body and the next contentful header are preserved instead of collapsed to a single newline
    text = "# Header 1\n\n\n# Header 2\nContent.\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    split_contents: list[str] = []
    for doc in docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    assert "".join(split_contents) == text


def test_header_metadata_is_stripped_but_content_is_byte_exact():
    text = "# Header 1   \nContent.\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    assert docs[0].meta["header"] == "Header 1"
    # the chunk content keeps the header line's original trailing whitespace
    split_contents: list[str] = []
    for doc in docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    assert "".join(split_contents) == text


def test_whitespace_only_trailing_header_has_empty_header_metadata():
    text = "# Header 1\nContent.\n#   \n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    split_contents: list[str] = []
    for doc in docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    assert "".join(split_contents) == text
    assert docs[-1].meta["header"] == ""


@pytest.mark.parametrize(
    ("header_line", "expected_header"),
    [
        ("## Install ##", "Install"),
        ("## Install #####   ", "Install"),
        ("## Install\t#", "Install"),
        ("## Install ##\r", "Install"),
        ("## ##", ""),
        # not a closing sequence: no whitespace before the "#"s, or other text after them
        ("## C#", "C#"),
        ("## Install #1", "Install #1"),
        ("## Install \\#", "Install \\#"),
        # Non-breaking spaces do not delimit an ATX closing sequence.
        ("## Install\u00a0##", "Install\u00a0##"),
        ("## Install ##\u00a0", "Install ##"),
    ],
)
def test_closing_sequence_is_not_part_of_header_metadata(header_line, expected_header):
    text = f"# Guide #\nIntro.\n{header_line}\nContent.\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    assert [doc.meta["header"] for doc in docs] == ["Guide", expected_header]
    assert docs[1].meta["parent_headers"] == ["Guide"]
    # the chunk content keeps the closing sequence
    assert "".join(doc.content or "" for doc in docs) == text


@pytest.mark.parametrize(
    ("text", "keep_headers", "expected_contents", "expected_headers"),
    [
        pytest.param(
            "Intro paragraph before any header.\n\n# Header 1\nContent.\n",
            True,
            ["Intro paragraph before any header.\n\n", "# Header 1\nContent.\n"],
            ["", "Header 1"],
            id="prose-preamble",
        ),
        pytest.param(
            "Intro paragraph before any header.\n# Header 1\nContent.\n",
            False,
            ["Intro paragraph before any header.\n", "\nContent.\n"],
            ["", "Header 1"],
            id="prose-preamble-headers-in-metadata",
        ),
        pytest.param(
            "\n\n# Header 1\nContent.\n",
            True,
            ["\n\n# Header 1\nContent.\n"],
            ["Header 1"],
            id="whitespace-only-preamble-joins-the-first-chunk",
        ),
        pytest.param(
            "\n\n# Header 1\nContent.\n",
            False,
            ["\nContent.\n"],
            ["Header 1"],
            id="whitespace-only-preamble-headers-in-metadata",
        ),
    ],
)
def test_content_before_first_header_is_kept(
    text: str, keep_headers: bool, expected_contents: list[str], expected_headers: list[str]
) -> None:
    docs = MarkdownHeaderSplitter(keep_headers=keep_headers).run(documents=[Document(content=text)])["documents"]

    assert [doc.content for doc in docs] == expected_contents
    # the preamble belongs to no section, so it carries the header metadata every chunk carries, empty
    assert [doc.meta["header"] for doc in docs] == expected_headers
    assert [doc.meta["parent_headers"] for doc in docs] == [[]] * len(docs)
    assert [doc.meta["split_id"] for doc in docs] == list(range(len(docs)))
    if keep_headers:
        assert "".join(expected_contents) == text


def test_page_number_of_content_before_first_header():
    text = "Page one intro.\fPage two intro.\n# Header 1\nContent.\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]
    # the preamble starts on page 1; the header that follows the page break starts on page 2
    assert docs[0].meta["page_number"] == 1
    assert docs[1].meta["page_number"] == 2


def test_content_before_first_header_survives_a_secondary_split():
    """The preamble carries header metadata but no header line, so the secondary split must not strip it."""
    text = "aa bb\fcc dd ee\n# H1\nff gg\n"
    splitter = MarkdownHeaderSplitter(keep_headers=False, secondary_split="word", split_length=2)
    docs = splitter.run(documents=[Document(content=text)])["documents"]

    first_content = docs[0].content
    assert first_content is not None
    assert "aa bb" in first_content
    assert [doc.meta["split_id"] for doc in docs] == list(range(len(docs)))
    # the page break sits inside the preamble, so its later splits are on page 2, as is everything after it
    assert docs[0].meta["page_number"] == 1
    assert [doc.meta["page_number"] for doc in docs[1:]] == [2] * (len(docs) - 1)


def test_preamble_is_kept_when_every_header_is_empty():
    """A document whose headers are all empty still has content when text precedes the first one."""
    text = "Meeting notes draft.\n\n# Agenda\n\n# Actions\n"
    docs = MarkdownHeaderSplitter().run(documents=[Document(content=text)])["documents"]

    split_contents: list[str] = []
    for doc in docs:
        assert doc.content is not None
        split_contents.append(doc.content)
    assert "".join(split_contents) == text
    assert docs[0].content == "Meeting notes draft.\n\n"
    assert docs[0].meta["header"] == ""
    assert docs[-1].meta["header"] == "Actions"


def test_leading_non_split_header_is_kept_through_a_secondary_split():
    """A preamble may start with a header at a level that is not being split on.

    The secondary split strips a leading header line from chunks that came from a header split. The
    preamble is not one, and the header pattern matches every level, so treating it as one would drop
    the line.
    """
    text = "# Top Level\nTop content.\n### Deep Section\nDeep content.\n"
    splitter = MarkdownHeaderSplitter(
        header_split_levels=[3], keep_headers=False, secondary_split="word", split_length=100
    )
    docs = splitter.run(documents=[Document(content=text)])["documents"]

    first_content = docs[0].content
    assert first_content is not None
    assert "# Top Level" in first_content
    assert "Top content." in first_content


# Secondary split by token
@pytest.fixture
def mock_tiktoken_encoding(monkeypatch):
    """
    Replace `tiktoken.get_encoding` with a fake whitespace tokenizer, so these tests need no network access.

    Every word is one token, and every token after the first carries the whitespace in front of it, like
    real BPE tokenizers do. Decoding the tokens of a text gives back exactly that text.
    """

    def encode_ordinary(text: str) -> list[str]:
        return [match.group(0) for match in re.finditer(r"\s*\S+|\s+$", text)]

    def decode_with_offsets(tokens: list[str]) -> tuple[str, list[int]]:
        offsets: list[int] = []
        idx = 0
        for token in tokens:
            offsets.append(idx)
            idx += len(token)
        return "".join(tokens), offsets

    encoding = Mock()
    encoding.encode_ordinary.side_effect = encode_ordinary
    encoding.decode_with_offsets.side_effect = decode_with_offsets
    get_encoding = Mock(return_value=encoding)
    monkeypatch.setattr(document_splitter_module.tiktoken, "get_encoding", get_encoding)
    return get_encoding


class TestSecondarySplitByToken:
    def test_init_passes_settings_to_the_inner_splitter(self):
        splitter = MarkdownHeaderSplitter(
            secondary_split="token",
            split_length=50,
            split_overlap=10,
            split_threshold=5,
            tokenizer_encoding="cl100k_base",
        )

        inner = splitter.secondary_splitter
        assert inner.split_by == "token"
        assert inner.split_length == 50
        assert inner.split_overlap == 10
        assert inner.split_threshold == 5
        assert inner.tokenizer_encoding == "cl100k_base"

    def test_serialization_round_trip(self):
        splitter = MarkdownHeaderSplitter(
            secondary_split="token", split_length=100, split_overlap=20, tokenizer_encoding="cl100k_base"
        )

        restored = component_from_dict(MarkdownHeaderSplitter, component_to_dict(splitter, "splitter"), "splitter")

        assert restored.secondary_split == "token"
        assert restored.split_length == 100
        assert restored.split_overlap == 20
        assert restored.tokenizer_encoding == "cl100k_base"
        assert restored.secondary_splitter.tokenizer_encoding == "cl100k_base"

    def test_warm_up_loads_the_encoding_once(self, mock_tiktoken_encoding):
        splitter = MarkdownHeaderSplitter(secondary_split="token", tokenizer_encoding="cl100k_base")

        splitter.warm_up()
        splitter.warm_up()

        mock_tiktoken_encoding.assert_called_once_with("cl100k_base")
        assert splitter.secondary_splitter._tiktoken_tokenizer is mock_tiktoken_encoding.return_value

    def test_header_metadata_split_id_and_source_id(self, mock_tiktoken_encoding):
        text = "# Intro\nOne two three four five.\n## Details\nA b c d e f."
        source = Document(content=text)
        splitter = MarkdownHeaderSplitter(secondary_split="token", split_length=3)

        docs = splitter.run(documents=[source])["documents"]

        # "#" and "Intro" are tokens too, so the first chunk of a section holds the header and one word
        assert [doc.content for doc in docs] == [
            "# Intro\nOne",
            " two three four",
            " five.\n",
            "## Details\nA",
            " b c d",
            " e f.",
        ]
        assert [doc.meta["header"] for doc in docs] == ["Intro"] * 3 + ["Details"] * 3
        assert [doc.meta["parent_headers"] for doc in docs] == [[]] * 3 + [["Intro"]] * 3
        assert [doc.meta["split_id"] for doc in docs] == [0, 1, 2, 3, 4, 5]
        assert all(doc.meta["source_id"] == source.id for doc in docs)

    def test_keep_headers_false(self, mock_tiktoken_encoding):
        text = "# Intro\nOne two three four five.\n## Details\nA b c."
        splitter = MarkdownHeaderSplitter(secondary_split="token", split_length=3, keep_headers=False)

        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert [doc.content for doc in docs] == ["\nOne two three", " four five.\n", "\nA b c."]
        assert [doc.meta["header"] for doc in docs] == ["Intro", "Intro", "Details"]
        assert [doc.meta["parent_headers"] for doc in docs] == [[], [], ["Intro"]]

    def test_page_numbers_across_headers(self, mock_tiktoken_encoding):
        text = "# One\nAlpha beta.\f\n# Two\nGamma delta epsilon.\f\n# Three\nZeta."
        splitter = MarkdownHeaderSplitter(secondary_split="token", split_length=2)

        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert [(doc.content, doc.meta["header"], doc.meta["page_number"]) for doc in docs] == [
            ("# One", "One", 1),
            ("\nAlpha beta.", "One", 1),
            # a chunk that starts with a page break is on the next page, as with the other split types
            ("\f\n", "One", 2),
            ("# Two", "Two", 2),
            ("\nGamma delta", "Two", 2),
            (" epsilon.\f\n", "Two", 2),
            ("# Three", "Three", 3),
            ("\nZeta.", "Three", 3),
        ]


@pytest.mark.integration
class TestSecondarySplitByTokenIntegration:
    """Integration test for secondary_split="token" that loads a real tiktoken encoding."""

    def test_run(self):
        text = (
            "# Install\n"
            "Run `pip install haystack-ai` and see https://github.com/deepset-ai/haystack for the source code.\n"
            "## Usage\n"
            "Haystack pipelines connect retrievers, rankers and generators.\f"
            "Token-based chunks keep every piece inside the context budget of the model.\n"
            "```python\n# a comment, not a header\npipeline.run({'retriever': {'query': 'What is RAG?'}})\n```\n"
        )
        splitter = MarkdownHeaderSplitter(secondary_split="token", split_length=10)
        splitter.warm_up()

        docs = splitter.run(documents=[Document(content=text)])["documents"]

        tokenizer = splitter.secondary_splitter._tiktoken_tokenizer
        assert tokenizer is not None
        assert len(docs) > 2
        for doc in docs:
            assert doc.content
            assert len(tokenizer.encode_ordinary(doc.content)) <= 10
        assert "".join(str(doc.content) for doc in docs) == text
        assert {doc.meta["header"] for doc in docs} == {"Install", "Usage"}
        assert [doc.meta["split_id"] for doc in docs] == list(range(len(docs)))
        assert docs[-1].meta["page_number"] == 2


@pytest.mark.parametrize("secondary_split", [None, "line", "word"])
def test_page_number_none_in_metadata(secondary_split):
    doc = Document(
        content="# Intro\nSome text.\n## Details\nMore text.",
        meta={"page_number": None, "source": "test"},
    )
    splitter = MarkdownHeaderSplitter(secondary_split=secondary_split)
    chunks = splitter.run(documents=[doc])["documents"]

    assert len(chunks) == 2
    assert chunks[0].meta["page_number"] == 1
    assert chunks[0].meta["header"] == "Intro"
    assert chunks[0].meta["source"] == "test"
    assert chunks[1].meta["page_number"] == 1
    assert chunks[1].meta["header"] == "Details"
    assert chunks[1].meta["source"] == "test"


@pytest.mark.parametrize("keep_headers", [True, False])
@pytest.mark.parametrize("secondary_split", [None, "line"])
def test_header_directly_following_page_break(keep_headers, secondary_split):
    doc = Document(content="# A\ntext\n\f## B\nmore")
    splitter = MarkdownHeaderSplitter(keep_headers=keep_headers, secondary_split=secondary_split)
    chunks = splitter.run(documents=[doc])["documents"]

    assert len(chunks) == 2
    assert chunks[0].meta["header"] == "A"
    assert chunks[0].meta["page_number"] == 1
    assert chunks[1].meta["header"] == "B"
    assert chunks[1].meta["page_number"] == 2


@pytest.mark.parametrize("page_break_character", ["\f", "<PAGE>"])
def test_header_following_consecutive_page_breaks(page_break_character):
    doc = Document(content=f"# A\ntext\n{page_break_character}{page_break_character}## B\nmore")
    splitter = MarkdownHeaderSplitter(page_break_character=page_break_character)
    chunks = splitter.run(documents=[doc])["documents"]

    assert len(chunks) == 2
    assert chunks[0].meta["header"] == "A"
    assert chunks[0].meta["page_number"] == 1
    assert chunks[1].meta["header"] == "B"
    assert chunks[1].meta["page_number"] == 3
