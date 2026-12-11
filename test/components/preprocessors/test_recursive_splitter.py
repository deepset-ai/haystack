# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from itertools import pairwise
from unittest.mock import Mock

import pytest
import tiktoken
from pytest import LogCaptureFixture

from haystack import Document, Pipeline
from haystack.components.preprocessors.document_splitter import DocumentSplitter
from haystack.components.preprocessors.recursive_splitter import RecursiveDocumentSplitter
from haystack.components.preprocessors.sentence_tokenizer import SentenceSplitter
from haystack.components.retrievers.sentence_window_retriever import SentenceWindowRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore


def test_get_custom_sentence_tokenizer_success():
    tokenizer = RecursiveDocumentSplitter._get_custom_sentence_tokenizer({})
    assert isinstance(tokenizer, SentenceSplitter)


def test_init_with_negative_overlap():
    with pytest.raises(ValueError):
        _ = RecursiveDocumentSplitter(split_length=20, split_overlap=-1, separators=["."])


def test_init_with_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        _ = RecursiveDocumentSplitter(split_length=10, split_overlap=15, separators=["."])


def test_init_with_invalid_separators():
    with pytest.raises(ValueError):
        _ = RecursiveDocumentSplitter(separators=[".", 2])  # type: ignore[list-item]


@pytest.mark.parametrize("split_unit", ["Word", "WORD", "words", "sentence", "", " token "])
def test_init_with_invalid_split_unit(split_unit):
    with pytest.raises(ValueError, match="split_unit .* is not recognized"):
        RecursiveDocumentSplitter(split_unit=split_unit)


def test_init_with_negative_split_length():
    with pytest.raises(ValueError):
        _ = RecursiveDocumentSplitter(split_length=-1, separators=["."])


def test_apply_overlap_no_overlap():
    # Test the case where there is no overlap between chunks
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=0, separators=["."], split_unit="char")
    chunks = ["chunk1", "chunk2", "chunk3"]
    result = splitter._apply_overlap(chunks)
    assert result == ["chunk1", "chunk2", "chunk3"]


def test_apply_overlap_with_overlap():
    # Test the case where there is overlap between chunks
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=4, separators=["."], split_unit="char")
    chunks = ["chunk1", "chunk2", "chunk3"]
    result = splitter._apply_overlap(chunks)
    assert result == ["chunk1", "unk1chunk2", "unk2chunk3"]


def test_apply_overlap_with_overlap_capturing_completely_previous_chunk(caplog):
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=6, separators=["."], split_unit="char")
    chunks = ["chunk1", "chunk2", "chunk3", "chunk4"]
    _ = splitter._apply_overlap(chunks)
    assert (
        "Overlap is the same as the previous chunk. Consider increasing the `split_length` parameter or decreasing "
        "the `split_overlap` parameter." in caplog.text
    )


def test_apply_overlap_single_chunk():
    # Test the case where there is only one chunk
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=3, separators=["."], split_unit="char")
    chunks = ["chunk1"]
    result = splitter._apply_overlap(chunks)
    assert result == ["chunk1"]


def test_chunk_text_smaller_than_chunk_size():
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=0, separators=["."])
    text = "small text"
    chunks = splitter._chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_by_period():
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=0, separators=["."], split_unit="char")
    text = "This is a test. Another sentence. And one more."
    chunks = splitter._chunk_text(text)
    assert len(chunks) == 3
    assert chunks[0] == "This is a test."
    assert chunks[1] == " Another sentence."
    assert chunks[2] == " And one more."


def test_run_multiple_new_lines_unit_char():
    splitter = RecursiveDocumentSplitter(split_length=18, separators=["\n\n", "\n"], split_unit="char")
    text = "This is a test.\n\n\nAnother test.\n\n\n\nFinal test."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]
    assert chunks[0].content == "This is a test.\n\n"
    assert chunks[1].content == "\nAnother test.\n\n\n\n"
    assert chunks[2].content == "Final test."


def test_run_empty_documents(caplog: LogCaptureFixture) -> None:
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=0, separators=["."])
    empty_doc = Document(content="")
    result = splitter.run([empty_doc])
    doc_chunks = result["documents"]
    assert len(doc_chunks) == 0
    assert "has an empty content. Skipping this document." in caplog.text


def test_run_using_custom_sentence_tokenizer():
    """
    This test includes abbreviations that are not handled by the simple sentence tokenizer based on "." and requires a
    more sophisticated sentence tokenizer like the one provided by NLTK.
    """
    splitter = RecursiveDocumentSplitter(
        split_length=400,
        split_overlap=0,
        split_unit="char",
        separators=["\n\n", "\n", "sentence", " "],
        sentence_splitter_params={"language": "en", "use_split_rules": True, "keep_white_spaces": False},
    )
    text = """Artificial intelligence (AI) - Introduction

AI, in its broadest sense, is intelligence exhibited by machines, particularly computer systems.
AI technology is widely used throughout industry, government, and science. Some high-profile applications include advanced web search engines (e.g., Google Search); recommendation systems (used by YouTube, Amazon, and Netflix); interacting via human speech (e.g., Google Assistant, Siri, and Alexa); autonomous vehicles (e.g., Waymo); generative and creative tools (e.g., ChatGPT and AI art); and superhuman play and analysis in strategy games (e.g., chess and Go)."""  # noqa: E501

    result = splitter.run([Document(content=text)])
    chunks = result["documents"]

    assert len(chunks) == 4
    assert chunks[0].content == "Artificial intelligence (AI) - Introduction\n\n"
    assert (
        chunks[1].content
        == "AI, in its broadest sense, is intelligence exhibited by machines, particularly computer systems.\n"
    )
    assert chunks[2].content == "AI technology is widely used throughout industry, government, and science. "
    assert (
        chunks[3].content
        == "Some high-profile applications include advanced web search engines (e.g., Google Search); recommendation "
        "systems (used by YouTube, Amazon, and Netflix); interacting via human speech (e.g., Google Assistant, "
        "Siri, and Alexa); autonomous vehicles (e.g., Waymo); generative and creative tools (e.g., ChatGPT and "
        "AI art); and superhuman play and analysis in strategy games (e.g., chess and Go)."
    )
    assert "".join(chunk.content for chunk in chunks if chunk.content is not None) == text


def test_run_split_by_dot_count_page_breaks_split_unit_char() -> None:
    document_splitter = RecursiveDocumentSplitter(separators=["."], split_length=30, split_overlap=0, split_unit="char")

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\f Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])["documents"]

    assert len(documents) == 7
    assert documents[0].content == "Sentence on page 1."
    assert documents[0].meta["page_number"] == 1
    assert documents[0].meta["split_id"] == 0
    assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)

    assert documents[1].content == " Another on page 1."
    assert documents[1].meta["page_number"] == 1
    assert documents[1].meta["split_id"] == 1
    assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)

    assert documents[2].content == "\fSentence on page 2."
    assert documents[2].meta["page_number"] == 2
    assert documents[2].meta["split_id"] == 2
    assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)

    assert documents[3].content == " Another on page 2."
    assert documents[3].meta["page_number"] == 2
    assert documents[3].meta["split_id"] == 3
    assert documents[3].meta["split_idx_start"] == text.index(documents[3].content)

    assert documents[4].content == "\fSentence on page 3."
    assert documents[4].meta["page_number"] == 3
    assert documents[4].meta["split_id"] == 4
    assert documents[4].meta["split_idx_start"] == text.index(documents[4].content)

    assert documents[5].content == " Another on page 3."
    assert documents[5].meta["page_number"] == 3
    assert documents[5].meta["split_id"] == 5
    assert documents[5].meta["split_idx_start"] == text.index(documents[5].content)

    assert documents[6].content == "\f\f Sentence on page 5."
    assert documents[6].meta["page_number"] == 5
    assert documents[6].meta["split_id"] == 6
    assert documents[6].meta["split_idx_start"] == text.index(documents[6].content)


def test_run_split_by_word_count_page_breaks_split_unit_char():
    splitter = RecursiveDocumentSplitter(split_length=19, split_overlap=0, separators=[" "], split_unit="char")
    text = "This is some text. \f This text is on another page. \f This is the last pag3."
    doc = Document(content=text)
    result = splitter.run([doc])
    doc_chunks = result["documents"]

    assert len(doc_chunks) == 5
    assert doc_chunks[0].content == "This is some text. "
    assert doc_chunks[0].meta["page_number"] == 1
    assert doc_chunks[0].meta["split_id"] == 0
    assert doc_chunks[0].meta["split_idx_start"] == text.index(doc_chunks[0].content)

    assert doc_chunks[1].content == "\f This text is on "
    assert doc_chunks[1].meta["page_number"] == 2
    assert doc_chunks[1].meta["split_id"] == 1
    assert doc_chunks[1].meta["split_idx_start"] == text.index(doc_chunks[1].content)

    assert doc_chunks[2].content == "another page. \f "
    assert doc_chunks[2].meta["page_number"] == 2
    assert doc_chunks[2].meta["split_id"] == 2
    assert doc_chunks[2].meta["split_idx_start"] == text.index(doc_chunks[2].content)

    assert doc_chunks[3].content == "This is the last "
    assert doc_chunks[3].meta["page_number"] == 3
    assert doc_chunks[3].meta["split_id"] == 3
    assert doc_chunks[3].meta["split_idx_start"] == text.index(doc_chunks[3].content)

    assert doc_chunks[4].content == "pag3."
    assert doc_chunks[4].meta["page_number"] == 3
    assert doc_chunks[4].meta["split_id"] == 4
    assert doc_chunks[4].meta["split_idx_start"] == text.index(doc_chunks[4].content)


def test_run_split_by_page_break_count_page_breaks() -> None:
    document_splitter = RecursiveDocumentSplitter(
        separators=["\f"], split_length=50, split_overlap=0, split_unit="char"
    )

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\f Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]
    assert len(chunks_docs) == 4
    assert chunks_docs[0].content == "Sentence on page 1. Another on page 1.\f"
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Sentence on page 2. Another on page 2.\f"
    assert chunks_docs[1].meta["page_number"] == 2
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    assert chunks_docs[2].content == "Sentence on page 3. Another on page 3.\f\f"
    assert chunks_docs[2].meta["page_number"] == 3
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == " Sentence on page 5."
    assert chunks_docs[3].meta["page_number"] == 5
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)


def test_run_split_by_new_line_count_page_breaks_split_unit_char() -> None:
    document_splitter = RecursiveDocumentSplitter(
        separators=["\n"], split_length=21, split_overlap=0, split_unit="char"
    )

    text = (
        "Sentence on page 1.\nAnother on page 1.\n\f"
        "Sentence on page 2.\nAnother on page 2.\n\f"
        "Sentence on page 3.\nAnother on page 3.\n\f\f"
        "Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]

    assert len(chunks_docs) == 7

    assert chunks_docs[0].content == "Sentence on page 1.\n"
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Another on page 1.\n"
    assert chunks_docs[1].meta["page_number"] == 1
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    assert chunks_docs[2].content == "\fSentence on page 2.\n"
    assert chunks_docs[2].meta["page_number"] == 2
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == "Another on page 2.\n"
    assert chunks_docs[3].meta["page_number"] == 2
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)

    assert chunks_docs[4].content == "\fSentence on page 3.\n"
    assert chunks_docs[4].meta["page_number"] == 3
    assert chunks_docs[4].meta["split_id"] == 4
    assert chunks_docs[4].meta["split_idx_start"] == text.index(chunks_docs[4].content)

    assert chunks_docs[5].content == "Another on page 3.\n"
    assert chunks_docs[5].meta["page_number"] == 3
    assert chunks_docs[5].meta["split_id"] == 5
    assert chunks_docs[5].meta["split_idx_start"] == text.index(chunks_docs[5].content)

    assert chunks_docs[6].content == "\f\fSentence on page 5."
    assert chunks_docs[6].meta["page_number"] == 5
    assert chunks_docs[6].meta["split_id"] == 6
    assert chunks_docs[6].meta["split_idx_start"] == text.index(chunks_docs[6].content)


def test_run_split_by_sentence_count_page_breaks_split_unit_char() -> None:
    document_splitter = RecursiveDocumentSplitter(
        separators=["sentence"], split_length=28, split_overlap=0, split_unit="char"
    )

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\fSentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]
    assert len(chunks_docs) == 7

    assert chunks_docs[0].content == "Sentence on page 1. "
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Another on page 1.\f"
    assert chunks_docs[1].meta["page_number"] == 1
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    assert chunks_docs[2].content == "Sentence on page 2. "
    assert chunks_docs[2].meta["page_number"] == 2
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == "Another on page 2.\f"
    assert chunks_docs[3].meta["page_number"] == 2
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)

    assert chunks_docs[4].content == "Sentence on page 3. "
    assert chunks_docs[4].meta["page_number"] == 3
    assert chunks_docs[4].meta["split_id"] == 4
    assert chunks_docs[4].meta["split_idx_start"] == text.index(chunks_docs[4].content)

    assert chunks_docs[5].content == "Another on page 3.\f\f"
    assert chunks_docs[5].meta["page_number"] == 3
    assert chunks_docs[5].meta["split_id"] == 5
    assert chunks_docs[5].meta["split_idx_start"] == text.index(chunks_docs[5].content)

    assert chunks_docs[6].content == "Sentence on page 5."
    assert chunks_docs[6].meta["page_number"] == 5
    assert chunks_docs[6].meta["split_id"] == 6
    assert chunks_docs[6].meta["split_idx_start"] == text.index(chunks_docs[6].content)


def test_run_page_number_is_the_page_the_chunk_starts_on():
    text = "aa bb\fcc dd ee ff\fgg hh"
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=0, separators=[" "], split_unit="word")

    chunks = splitter.run(documents=[Document(content=text)])["documents"]

    contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        contents.append(chunk.content)

    assert contents == ["aa bb\fcc dd ee ", "ff\fgg hh"]
    assert "".join(contents) == text
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [0, 15]
    # Both chunks straddle a page break and are reported on the page their text starts on.
    assert [chunk.meta["page_number"] for chunk in chunks] == [1, 2]

    # DocumentSplitter defines the convention; the two must not drift apart.
    reference = DocumentSplitter(split_by="word", split_length=4, split_overlap=0).run(
        documents=[Document(content=text)]
    )["documents"]
    assert [chunk.content for chunk in chunks] == [doc.content for doc in reference]
    assert [chunk.meta["page_number"] for chunk in chunks] == [doc.meta["page_number"] for doc in reference]


def test_run_page_number_does_not_drift_with_overlap():
    # The page break sits inside the overlapping tail, so it appears in two consecutive chunks.
    text = "This is page one.\fThis is page two, it is longer."
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=5, separators=["\n"], split_unit="char")

    chunks = splitter.run(documents=[Document(content=text)])["documents"]

    assert [chunk.content for chunk in chunks] == [
        "This is page one.\fTh",
        "e.\fThis is page two,",
        " two, it is longer.",
    ]
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [0, 15, 30]
    # the text contains one page break, so it spans two pages
    assert [chunk.meta["page_number"] for chunk in chunks] == [1, 1, 2]


@pytest.mark.parametrize(
    "text, split_length, split_overlap, expected_contents, expected_pages",
    [
        pytest.param(
            # every chunk is exactly split_length words, and the overlap is followed by a page break, not a space
            "\f".join(f"p{page}a p{page}b p{page}c." for page in range(1, 9)),
            4,
            1,
            ["p1a p1b p1c."] + [f"p{page}c.\fp{page + 1}a p{page + 1}b p{page + 1}c." for page in range(1, 8)],
            [1, 1, 2, 3, 4, 5, 6, 7],
            id="page_break_after_overlap",
        ),
        pytest.param(
            # the second chunk is trimmed after "ee", and the page break it holds stays in it
            "aa bb cc.\fdd ee ff.",
            3,
            1,
            ["aa bb cc.", "cc.\fdd ee", "ee ff."],
            [1, 1, 2],
            id="trimmed_chunk_with_page_break",
        ),
        pytest.param(
            # no separator matches, so _fall_back_to_fixed_chunking cuts the text before the overlap is applied
            "aa bb\fcc dd\fee ff gg\fhh",
            3,
            1,
            ["aa bb\fcc", "bb\fcc dd\fee ff", "ff gg\fhh"],
            [1, 1, 3],
            id="fixed_size_fallback_with_page_breaks",
        ),
        pytest.param(
            # the page breaks between the words are not words: they are neither counted nor taken as the overlap
            "aa bb \f cc dd \f ee ff gg",
            3,
            1,
            ["aa bb \f cc", "cc dd \f ee", "ee ff gg"],
            [1, 2, 3],
            id="page_breaks_between_words",
        ),
    ],
)
def test_run_word_overlap_keeps_source_text_and_page_numbers(
    text, split_length, split_overlap, expected_contents, expected_pages
):
    splitter = RecursiveDocumentSplitter(
        split_length=split_length, split_overlap=split_overlap, separators=["."], split_unit="word"
    )

    chunks = splitter.run(documents=[Document(content=text)])["documents"]

    assert [chunk.content for chunk in chunks] == expected_contents
    assert [chunk.meta["page_number"] for chunk in chunks] == expected_pages

    reconstructed = ""
    for split_id, chunk in enumerate(chunks):
        assert chunk.content is not None
        assert chunk.meta["split_id"] == split_id
        start = chunk.meta["split_idx_start"]
        assert text[start : start + len(chunk.content)] == chunk.content
        reconstructed += chunk.content[len(reconstructed) - start :]
    assert reconstructed == text

    for prev_chunk, chunk in zip(chunks, chunks[1:], strict=False):
        assert prev_chunk.content is not None
        overlap_length = prev_chunk.meta["split_idx_start"] + len(prev_chunk.content) - chunk.meta["split_idx_start"]
        assert {"doc_id": chunk.id, "range": (0, overlap_length)} in prev_chunk.meta["_split_overlap"]
        prev_range = (len(prev_chunk.content) - overlap_length, len(prev_chunk.content))
        assert {"doc_id": prev_chunk.id, "range": prev_range} in chunk.meta["_split_overlap"]


def test_run_sentence_separator_keeps_whitespace_after_last_sentence():
    # Both paragraphs are longer than split_length, so the default separators split them into sentences, and the
    # sentence tokenizer leaves out the whitespace after the last sentence of each. Losing the first "\n\n" would
    # shift the chunks after it before the page break, onto page 1.
    text = "One two three. Four five six.\n\nalpha.\fomega omega omega omega omega.\n\n"
    splitter = RecursiveDocumentSplitter(split_length=4, split_unit="word")

    chunks = splitter.run(documents=[Document(content=text)])["documents"]

    contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        contents.append(chunk.content)
    assert contents == ["One two three. ", "Four five six.\n\n", "alpha.\f", "omega omega omega omega ", "omega.\n\n"]
    assert "".join(contents) == text
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [0, 15, 31, 38, 62]
    assert [chunk.meta["page_number"] for chunk in chunks] == [1, 1, 1, 2, 2]


@pytest.mark.parametrize(
    "split_unit, split_length, split_overlap, expected_contents, expected_starts, expected_pages",
    [
        pytest.param(
            "word",
            6,
            0,
            [
                "One two three.   Four five six.\f",
                "Seven eight nine.   Ten eleven twelve.\f",
                "Thirteen fourteen fifteen.",
            ],
            [0, 32, 71],
            [1, 2, 3],
            id="word_no_overlap",
        ),
        pytest.param(
            "word",
            6,
            2,
            [
                "One two three.   Four five six.\f",
                "five six.\fSeven eight nine.   Ten",
                "nine.   Ten eleven twelve.\fThirteen fourteen",
                "Thirteen fourteen fifteen.",
            ],
            [0, 22, 44, 71],
            [1, 1, 2, 3],
            id="word_overlap",
        ),
        pytest.param(
            "char",
            40,
            10,
            [
                "One two three.   Four five six.\f",
                "five six.\fSeven eight nine.   Ten eleven",
                "Ten eleven twelve.\fThirteen fourteen fif",
                "urteen fifteen.",
            ],
            [0, 22, 52, 82],
            [1, 1, 2, 3],
            id="char_overlap",
        ),
    ],
)
def test_run_sentence_separator_without_white_spaces_keeps_text_between_sentences(
    split_unit, split_length, split_overlap, expected_contents, expected_starts, expected_pages
):
    # With keep_white_spaces=False the sentence tokenizer leaves out the whitespace between sentences, page breaks
    # included. The chunks still keep it, rather than gluing their sentences together as "three.Four five six."
    text = "One two three.   Four five six.\fSeven eight nine.   Ten eleven twelve.\fThirteen fourteen fifteen."
    splitter = RecursiveDocumentSplitter(
        split_length=split_length,
        split_overlap=split_overlap,
        split_unit=split_unit,
        separators=["sentence"],
        sentence_splitter_params={"keep_white_spaces": False},
    )

    chunks = splitter.run(documents=[Document(content=text)])["documents"]

    assert [chunk.content for chunk in chunks] == expected_contents
    assert [chunk.meta["split_id"] for chunk in chunks] == list(range(len(expected_contents)))
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == expected_starts
    assert [chunk.meta["page_number"] for chunk in chunks] == expected_pages
    for chunk in chunks:
        assert chunk.content is not None
        start = chunk.meta["split_idx_start"]
        assert text[start : start + len(chunk.content)] == chunk.content


def test_run_split_document_with_overlap_character_unit():
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=10, separators=["."], split_unit="char")
    text = """A simple sentence1. A bright sentence2. A clever sentence3"""

    doc = Document(content=text)
    result = splitter.run([doc])
    doc_chunks = result["documents"]

    assert len(doc_chunks) == 5
    assert doc_chunks[0].content == "A simple sentence1."
    assert doc_chunks[0].meta["split_id"] == 0
    assert doc_chunks[0].meta["split_idx_start"] == text.index(doc_chunks[0].content)
    assert doc_chunks[0].meta["_split_overlap"] == [{"doc_id": doc_chunks[1].id, "range": (0, 10)}]

    assert doc_chunks[1].content == "sentence1. A bright "
    assert doc_chunks[1].meta["split_id"] == 1
    assert doc_chunks[1].meta["split_idx_start"] == text.index(doc_chunks[1].content)
    assert doc_chunks[1].meta["_split_overlap"] == [
        {"doc_id": doc_chunks[0].id, "range": (9, 19)},
        {"doc_id": doc_chunks[2].id, "range": (0, 10)},
    ]

    assert doc_chunks[2].content == " A bright sentence2."
    assert doc_chunks[2].meta["split_id"] == 2
    assert doc_chunks[2].meta["split_idx_start"] == text.index(doc_chunks[2].content)
    assert doc_chunks[2].meta["_split_overlap"] == [
        {"doc_id": doc_chunks[1].id, "range": (10, 20)},
        {"doc_id": doc_chunks[3].id, "range": (0, 10)},
    ]

    assert doc_chunks[3].content == "sentence2. A clever "
    assert doc_chunks[3].meta["split_id"] == 3
    assert doc_chunks[3].meta["split_idx_start"] == text.index(doc_chunks[3].content)
    assert doc_chunks[3].meta["_split_overlap"] == [
        {"doc_id": doc_chunks[2].id, "range": (10, 20)},
        {"doc_id": doc_chunks[4].id, "range": (0, 10)},
    ]

    assert doc_chunks[4].content == " A clever sentence3"
    assert doc_chunks[4].meta["split_id"] == 4
    assert doc_chunks[4].meta["split_idx_start"] == text.index(doc_chunks[4].content)
    assert doc_chunks[4].meta["_split_overlap"] == [{"doc_id": doc_chunks[3].id, "range": (10, 20)}]


def test_run_split_document_with_overlap_and_fallback_character_unit():
    splitter = RecursiveDocumentSplitter(split_length=8, split_overlap=4, separators=["."], split_unit="char")
    text = "A simple sentence1. Short. Short."

    doc = Document(content=text)
    result = splitter.run([doc])
    doc_chunks = result["documents"]

    assert len(doc_chunks) == 8
    assert doc_chunks[0].content == "A simple"
    assert doc_chunks[1].content == "mple sen"
    assert doc_chunks[2].content == " sentenc"
    assert doc_chunks[3].content == "tence1. "
    assert doc_chunks[4].content == "e1. Shor"
    assert doc_chunks[5].content == "Short. S"
    assert doc_chunks[6].content == "t. Short"
    assert doc_chunks[7].content == "hort."


def test_run_separator_exists_but_split_length_too_small_fall_back_to_character_chunking():
    splitter = RecursiveDocumentSplitter(separators=[" "], split_length=2, split_unit="char")
    doc = Document(content="This is some text")
    result = splitter.run(documents=[doc])
    assert len(result["documents"]) == 10
    for doc in result["documents"]:
        assert doc.content is not None
        if re.escape(doc.content) not in ["\\ "]:
            assert len(doc.content) == 2


def test_run_fallback_to_character_chunking_by_default_length_too_short():
    text = "abczdefzghizjkl"
    separators = ["\n\n", "\n", "z"]
    splitter = RecursiveDocumentSplitter(split_length=2, separators=separators, split_unit="char")
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]
    for chunk in chunks:
        assert chunk.content is not None
        assert len(chunk.content) <= 2


def test_run_fallback_to_word_chunking_by_default_length_too_short():
    text = "This is some text. This is some more text, and even more text."
    separators = ["\n\n", "\n", "."]
    splitter = RecursiveDocumentSplitter(split_length=2, separators=separators, split_unit="word")
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]
    for chunk in chunks:
        assert chunk.content is not None
        assert splitter._chunk_length(chunk.content) <= 2


def test_run_custom_sentence_tokenizer_document_and_overlap_char_unit():
    """Test that RecursiveDocumentSplitter works correctly with custom sentence tokenizer and overlap"""
    splitter = RecursiveDocumentSplitter(split_length=25, split_overlap=10, separators=["sentence"], split_unit="char")
    text = "This is sentence one. This is sentence two. This is sentence three."

    doc = Document(content=text)
    doc_chunks = splitter.run([doc])["documents"]

    assert len(doc_chunks) == 4
    assert doc_chunks[0].content == "This is sentence one. "
    assert doc_chunks[0].meta["split_id"] == 0
    assert doc_chunks[0].meta["split_idx_start"] == text.index(doc_chunks[0].content)
    assert doc_chunks[0].meta["_split_overlap"] == [{"doc_id": doc_chunks[1].id, "range": (0, 10)}]

    assert doc_chunks[1].content == "ence one. This is sentenc"
    assert doc_chunks[1].meta["split_id"] == 1
    assert doc_chunks[1].meta["split_idx_start"] == text.index(doc_chunks[1].content)
    assert doc_chunks[1].meta["_split_overlap"] == [
        {"doc_id": doc_chunks[0].id, "range": (12, 22)},
        {"doc_id": doc_chunks[2].id, "range": (0, 10)},
    ]

    assert doc_chunks[2].content == "is sentence two. This is "
    assert doc_chunks[2].meta["split_id"] == 2
    assert doc_chunks[2].meta["split_idx_start"] == text.index(doc_chunks[2].content)
    assert doc_chunks[2].meta["_split_overlap"] == [
        {"doc_id": doc_chunks[1].id, "range": (15, 25)},
        {"doc_id": doc_chunks[3].id, "range": (0, 10)},
    ]

    assert doc_chunks[3].content == ". This is sentence three."
    assert doc_chunks[3].meta["split_id"] == 3
    assert doc_chunks[3].meta["split_idx_start"] == text.index(doc_chunks[3].content)
    assert doc_chunks[3].meta["_split_overlap"] == [{"doc_id": doc_chunks[2].id, "range": (15, 25)}]


def test_run_split_by_dot_count_page_breaks_word_unit() -> None:
    document_splitter = RecursiveDocumentSplitter(separators=["."], split_length=4, split_overlap=0, split_unit="word")

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\f Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])["documents"]

    assert len(documents) == 7
    assert documents[0].content == "Sentence on page 1."
    assert documents[0].meta["page_number"] == 1
    assert documents[0].meta["split_id"] == 0
    assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)

    assert documents[1].content == " Another on page 1."
    assert documents[1].meta["page_number"] == 1
    assert documents[1].meta["split_id"] == 1
    assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)

    assert documents[2].content == "\fSentence on page 2."
    assert documents[2].meta["page_number"] == 2
    assert documents[2].meta["split_id"] == 2
    assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)

    assert documents[3].content == " Another on page 2."
    assert documents[3].meta["page_number"] == 2
    assert documents[3].meta["split_id"] == 3
    assert documents[3].meta["split_idx_start"] == text.index(documents[3].content)

    assert documents[4].content == "\fSentence on page 3."
    assert documents[4].meta["page_number"] == 3
    assert documents[4].meta["split_id"] == 4
    assert documents[4].meta["split_idx_start"] == text.index(documents[4].content)

    assert documents[5].content == " Another on page 3."
    assert documents[5].meta["page_number"] == 3
    assert documents[5].meta["split_id"] == 5
    assert documents[5].meta["split_idx_start"] == text.index(documents[5].content)

    assert documents[6].content == "\f\f Sentence on page 5."
    assert documents[6].meta["page_number"] == 5
    assert documents[6].meta["split_id"] == 6
    assert documents[6].meta["split_idx_start"] == text.index(documents[6].content)


def test_run_split_by_word_count_page_breaks_word_unit():
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=0, separators=[" "], split_unit="word")
    text = "This is some text. \f This text is on another page. \f This is the last pag3."
    doc = Document(content=text)
    result = splitter.run([doc])
    doc_chunks = result["documents"]

    # the page breaks between the words are not words, so they don't take up any of the split_length
    assert len(doc_chunks) == 4
    assert doc_chunks[0].content == "This is some text. \f "
    assert doc_chunks[0].meta["page_number"] == 1
    assert doc_chunks[0].meta["split_id"] == 0
    assert doc_chunks[0].meta["split_idx_start"] == text.index(doc_chunks[0].content)

    assert doc_chunks[1].content == "This text is on "
    assert doc_chunks[1].meta["page_number"] == 2
    assert doc_chunks[1].meta["split_id"] == 1
    assert doc_chunks[1].meta["split_idx_start"] == text.index(doc_chunks[1].content)

    assert doc_chunks[2].content == "another page. \f This is "
    assert doc_chunks[2].meta["page_number"] == 2
    assert doc_chunks[2].meta["split_id"] == 2
    assert doc_chunks[2].meta["split_idx_start"] == text.index(doc_chunks[2].content)

    assert doc_chunks[3].content == "the last pag3."
    assert doc_chunks[3].meta["page_number"] == 3
    assert doc_chunks[3].meta["split_id"] == 3
    assert doc_chunks[3].meta["split_idx_start"] == text.index(doc_chunks[3].content)

    assert "".join(chunk.content for chunk in doc_chunks if chunk.content is not None) == text


def test_run_split_by_page_break_count_page_breaks_word_unit() -> None:
    document_splitter = RecursiveDocumentSplitter(separators=["\f"], split_length=8, split_overlap=0, split_unit="word")

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\f Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]

    assert len(chunks_docs) == 4
    assert chunks_docs[0].content == "Sentence on page 1. Another on page 1.\f"
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Sentence on page 2. Another on page 2.\f"
    assert chunks_docs[1].meta["page_number"] == 2
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    # the blank page holds no words, so it fits in the previous chunk
    assert chunks_docs[2].content == "Sentence on page 3. Another on page 3.\f\f"
    assert chunks_docs[2].meta["page_number"] == 3
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == " Sentence on page 5."
    assert chunks_docs[3].meta["page_number"] == 5
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)


def test_run_split_by_new_line_count_page_breaks_word_unit() -> None:
    document_splitter = RecursiveDocumentSplitter(separators=["\n"], split_length=4, split_overlap=0, split_unit="word")

    text = (
        "Sentence on page 1.\nAnother on page 1.\n\f"
        "Sentence on page 2.\nAnother on page 2.\n\f"
        "Sentence on page 3.\nAnother on page 3.\n\f\f"
        "Sentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]

    assert len(chunks_docs) == 7

    assert chunks_docs[0].content == "Sentence on page 1.\n"
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Another on page 1.\n"
    assert chunks_docs[1].meta["page_number"] == 1
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    assert chunks_docs[2].content == "\fSentence on page 2.\n"
    assert chunks_docs[2].meta["page_number"] == 2
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == "Another on page 2.\n"
    assert chunks_docs[3].meta["page_number"] == 2
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)

    assert chunks_docs[4].content == "\fSentence on page 3.\n"
    assert chunks_docs[4].meta["page_number"] == 3
    assert chunks_docs[4].meta["split_id"] == 4
    assert chunks_docs[4].meta["split_idx_start"] == text.index(chunks_docs[4].content)

    assert chunks_docs[5].content == "Another on page 3.\n"
    assert chunks_docs[5].meta["page_number"] == 3
    assert chunks_docs[5].meta["split_id"] == 5
    assert chunks_docs[5].meta["split_idx_start"] == text.index(chunks_docs[5].content)

    assert chunks_docs[6].content == "\f\fSentence on page 5."
    assert chunks_docs[6].meta["page_number"] == 5
    assert chunks_docs[6].meta["split_id"] == 6
    assert chunks_docs[6].meta["split_idx_start"] == text.index(chunks_docs[6].content)


def test_run_split_by_sentence_count_page_breaks_word_unit() -> None:
    document_splitter = RecursiveDocumentSplitter(
        separators=["sentence"], split_length=7, split_overlap=0, split_unit="word"
    )

    text = (
        "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
        "Sentence on page 3. Another on page 3.\f\fSentence on page 5."
    )

    documents = document_splitter.run(documents=[Document(content=text)])
    chunks_docs = documents["documents"]
    assert len(chunks_docs) == 7

    assert chunks_docs[0].content == "Sentence on page 1. "
    assert chunks_docs[0].meta["page_number"] == 1
    assert chunks_docs[0].meta["split_id"] == 0
    assert chunks_docs[0].meta["split_idx_start"] == text.index(chunks_docs[0].content)

    assert chunks_docs[1].content == "Another on page 1.\f"
    assert chunks_docs[1].meta["page_number"] == 1
    assert chunks_docs[1].meta["split_id"] == 1
    assert chunks_docs[1].meta["split_idx_start"] == text.index(chunks_docs[1].content)

    assert chunks_docs[2].content == "Sentence on page 2. "
    assert chunks_docs[2].meta["page_number"] == 2
    assert chunks_docs[2].meta["split_id"] == 2
    assert chunks_docs[2].meta["split_idx_start"] == text.index(chunks_docs[2].content)

    assert chunks_docs[3].content == "Another on page 2.\f"
    assert chunks_docs[3].meta["page_number"] == 2
    assert chunks_docs[3].meta["split_id"] == 3
    assert chunks_docs[3].meta["split_idx_start"] == text.index(chunks_docs[3].content)

    assert chunks_docs[4].content == "Sentence on page 3. "
    assert chunks_docs[4].meta["page_number"] == 3
    assert chunks_docs[4].meta["split_id"] == 4
    assert chunks_docs[4].meta["split_idx_start"] == text.index(chunks_docs[4].content)

    assert chunks_docs[5].content == "Another on page 3.\f\f"
    assert chunks_docs[5].meta["page_number"] == 3
    assert chunks_docs[5].meta["split_id"] == 5
    assert chunks_docs[5].meta["split_idx_start"] == text.index(chunks_docs[5].content)

    assert chunks_docs[6].content == "Sentence on page 5."
    assert chunks_docs[6].meta["page_number"] == 5
    assert chunks_docs[6].meta["split_id"] == 6
    assert chunks_docs[6].meta["split_idx_start"] == text.index(chunks_docs[6].content)


def test_run_split_by_sentence_tokenizer_document_and_overlap_word_unit_no_overlap():
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=0, separators=["."], split_unit="word")
    text = "This is sentence one. This is sentence two. This is sentence three."
    chunks = splitter.run([Document(content=text)])["documents"]
    assert len(chunks) == 3
    assert chunks[0].content == "This is sentence one."
    assert chunks[1].content == " This is sentence two."
    assert chunks[2].content == " This is sentence three."


def test_run_split_by_dot_and_overlap_1_word_unit():
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=1, separators=["."], split_unit="word")
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
    chunks = splitter.run([Document(content=text)])["documents"]
    assert len(chunks) == 5
    assert chunks[0].content == "This is sentence one."
    assert chunks[1].content == "one. This is sentence"
    assert chunks[2].content == "sentence two. This is"
    assert chunks[3].content == "is sentence three. This"
    assert chunks[4].content == "This is sentence four."


def test_run_split_by_dot_and_overlap_1_word_unit_split_idx_start():
    """
    split_idx_start must be a character offset into the original text,
    even when split_unit="word" and split_overlap > 0.
    """
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=1, separators=["."], split_unit="word")
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
    chunks = splitter.run([Document(content=text)])["documents"]
    assert len(chunks) == 5
    for chunk in chunks:
        assert chunk.content is not None
        # split_idx_start must equal the character index of the chunk content in the original text
        assert chunk.meta["split_idx_start"] == text.index(chunk.content), (
            f"Wrong split_idx_start for chunk {chunk.content!r}: "
            f"got {chunk.meta['split_idx_start']}, expected {text.index(chunk.content)}"
        )


def test_word_unit_split_populates_split_overlap_metadata():
    """
    _split_overlap ranges must be character offsets into the referenced chunk when
    split_unit="word" and split_overlap > 0
    """
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=1, separators=["."], split_unit="word")
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
    chunks = splitter.run([Document(content=text)])["documents"]
    assert len(chunks) == 5

    assert chunks[0].content == "This is sentence one."
    assert chunks[0].meta["_split_overlap"] == [{"doc_id": chunks[1].id, "range": (0, 4)}]  # "one."

    assert chunks[1].content == "one. This is sentence"
    assert chunks[1].meta["_split_overlap"] == [
        {"doc_id": chunks[0].id, "range": (17, 21)},  # "one."
        {"doc_id": chunks[2].id, "range": (0, 8)},  # "sentence"
    ]

    assert chunks[2].content == "sentence two. This is"
    assert chunks[2].meta["_split_overlap"] == [
        {"doc_id": chunks[1].id, "range": (13, 21)},  # "sentence"
        {"doc_id": chunks[3].id, "range": (0, 2)},  # "is"
    ]

    assert chunks[3].content == "is sentence three. This"
    assert chunks[3].meta["_split_overlap"] == [
        {"doc_id": chunks[2].id, "range": (19, 21)},  # "is"
        {"doc_id": chunks[4].id, "range": (0, 4)},  # "This"
    ]

    assert chunks[4].content == "This is sentence four."
    assert chunks[4].meta["_split_overlap"] == [{"doc_id": chunks[3].id, "range": (19, 23)}]  # "This"


@pytest.mark.integration
def test_token_unit_split_populates_split_overlap_metadata():
    """
    _split_overlap ranges must be character offsets into the referenced chunk when
    split_unit="token" and split_overlap > 0
    """
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=1, separators=["."], split_unit="token")
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
    chunks = splitter.run([Document(content=text)])["documents"]
    assert len(chunks) == 8

    assert chunks[0].meta["_split_overlap"] == [{"doc_id": chunks[1].id, "range": (0, 4)}]
    assert chunks[1].meta["_split_overlap"] == [
        {"doc_id": chunks[0].id, "range": (16, 20)},
        {"doc_id": chunks[2].id, "range": (0, 1)},
    ]
    assert chunks[7].meta["_split_overlap"] == [{"doc_id": chunks[6].id, "range": (9, 18)}]


def test_run_trigger_dealing_with_remaining_word_larger_than_split_length():
    splitter = RecursiveDocumentSplitter(split_length=3, split_overlap=2, separators=["."], split_unit="word")
    text = """A simple sentence1. A bright sentence2. A clever sentence3"""
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]
    assert len(chunks) == 7
    assert chunks[0].content == "A simple sentence1."
    assert chunks[1].content == "simple sentence1. A"
    assert chunks[2].content == "sentence1. A bright"
    assert chunks[3].content == "A bright sentence2."
    assert chunks[4].content == "bright sentence2. A"
    assert chunks[5].content == "sentence2. A clever"
    assert chunks[6].content == "A clever sentence3"


def test_run_trigger_dealing_with_remaining_char_larger_than_split_length():
    splitter = RecursiveDocumentSplitter(split_length=20, split_overlap=15, separators=["."], split_unit="char")
    text = """A simple sentence1. A bright sentence2. A clever sentence3"""
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) == 9

    assert chunks[0].content == "A simple sentence1."
    assert chunks[0].meta["split_id"] == 0
    assert chunks[0].meta["split_idx_start"] == text.index(chunks[0].content)
    assert chunks[0].meta["_split_overlap"] == [{"doc_id": chunks[1].id, "range": (0, 15)}]

    assert chunks[1].content == "mple sentence1. A br"
    assert chunks[1].meta["split_id"] == 1
    assert chunks[1].meta["split_idx_start"] == text.index(chunks[1].content)
    assert chunks[1].meta["_split_overlap"] == [
        {"doc_id": chunks[0].id, "range": (4, 19)},
        {"doc_id": chunks[2].id, "range": (0, 15)},
    ]

    assert chunks[2].content == "sentence1. A bright "
    assert chunks[2].meta["split_id"] == 2
    assert chunks[2].meta["split_idx_start"] == text.index(chunks[2].content)
    assert chunks[2].meta["_split_overlap"] == [
        {"doc_id": chunks[1].id, "range": (5, 20)},
        {"doc_id": chunks[3].id, "range": (0, 15)},
    ]

    assert chunks[3].content == "nce1. A bright sente"
    assert chunks[3].meta["split_id"] == 3
    assert chunks[3].meta["split_idx_start"] == text.index(chunks[3].content)
    assert chunks[3].meta["_split_overlap"] == [
        {"doc_id": chunks[2].id, "range": (5, 20)},
        {"doc_id": chunks[4].id, "range": (0, 15)},
    ]

    assert chunks[4].content == " A bright sentence2."
    assert chunks[4].meta["split_id"] == 4
    assert chunks[4].meta["split_idx_start"] == text.index(chunks[4].content)
    assert chunks[4].meta["_split_overlap"] == [
        {"doc_id": chunks[3].id, "range": (5, 20)},
        {"doc_id": chunks[5].id, "range": (0, 15)},
    ]

    assert chunks[5].content == "ight sentence2. A cl"
    assert chunks[5].meta["split_id"] == 5
    assert chunks[5].meta["split_idx_start"] == text.index(chunks[5].content)
    assert chunks[5].meta["_split_overlap"] == [
        {"doc_id": chunks[4].id, "range": (5, 20)},
        {"doc_id": chunks[6].id, "range": (0, 15)},
    ]

    assert chunks[6].content == "sentence2. A clever "
    assert chunks[6].meta["split_id"] == 6
    assert chunks[6].meta["split_idx_start"] == text.index(chunks[6].content)
    assert chunks[6].meta["_split_overlap"] == [
        {"doc_id": chunks[5].id, "range": (5, 20)},
        {"doc_id": chunks[7].id, "range": (0, 15)},
    ]

    assert chunks[7].content == "nce2. A clever sente"
    assert chunks[7].meta["split_id"] == 7
    assert chunks[7].meta["split_idx_start"] == text.index(chunks[7].content)
    assert chunks[7].meta["_split_overlap"] == [
        {"doc_id": chunks[6].id, "range": (5, 20)},
        {"doc_id": chunks[8].id, "range": (0, 15)},
    ]

    assert chunks[8].content == " A clever sentence3"
    assert chunks[8].meta["split_id"] == 8
    assert chunks[8].meta["split_idx_start"] == text.index(chunks[8].content)
    assert chunks[8].meta["_split_overlap"] == [{"doc_id": chunks[7].id, "range": (5, 20)}]


def test_run_custom_split_by_dot_and_overlap_3_char_unit():
    document_splitter = RecursiveDocumentSplitter(separators=["."], split_length=4, split_overlap=0, split_unit="word")
    text = "\x0c\x0c Sentence on page 5."
    chunks = document_splitter._fall_back_to_fixed_chunking(text, split_units="word")
    # The leading page breaks are whitespace, not words, so the four real words fit one chunk
    # instead of being split mid-sentence.
    assert len(chunks) == 1
    assert chunks[0] == "\x0c\x0c Sentence on page 5."


def test_serialization_keeps_split_unit():
    splitter = RecursiveDocumentSplitter(split_length=8, split_overlap=0, split_unit="char", separators=[" "])
    pipeline = Pipeline()
    pipeline.add_component("chunker", splitter)
    assert pipeline.to_dict()["components"]["chunker"]["init_parameters"]["split_unit"] == "char"

    restored = Pipeline.loads(pipeline.dumps()).get_component("chunker")
    assert isinstance(restored, RecursiveDocumentSplitter)
    assert restored.split_units == "char"

    doc = Document(content="alpha beta gamma delta epsilon zeta eta theta")
    original_chunks = [chunk.content for chunk in splitter.run([doc])["documents"]]
    assert [chunk.content for chunk in restored.run([doc])["documents"]] == original_chunks


def test_run_serialization_in_pipeline():
    pipeline = Pipeline()
    pipeline.add_component("chunker", RecursiveDocumentSplitter(split_length=20, split_overlap=5, separators=["."]))
    pipeline_dict = pipeline.dumps()
    new_pipeline = Pipeline.loads(pipeline_dict)
    assert pipeline_dict == new_pipeline.dumps()


@pytest.mark.integration
@pytest.mark.parametrize("split_overlap", [0, 2])
def test_special_token_strings_are_split_as_literal_text(split_overlap):
    splitter = RecursiveDocumentSplitter(
        split_length=5, split_overlap=split_overlap, separators=["."], split_unit="token"
    )
    text = "First <|endoftext|> example. Second <|endoftext|> example. Third <|endoftext|> example."
    source = Document(content=text)

    chunks = splitter.run(documents=[source])["documents"]

    assert len(chunks) > 1
    assert splitter.tiktoken_tokenizer is not None
    reconstructed = ""
    for split_id, chunk in enumerate(chunks):
        assert chunk.content is not None
        assert len(splitter.tiktoken_tokenizer.encode_ordinary(chunk.content)) <= 5
        assert chunk.meta["source_id"] == source.id
        assert chunk.meta["split_id"] == split_id
        start = chunk.meta["split_idx_start"]
        assert text[start : start + len(chunk.content)] == chunk.content
        assert chunk.meta["page_number"] == 1
        reconstructed += chunk.content[len(reconstructed) - start :]
    assert reconstructed == text


@pytest.mark.parametrize(
    ("text", "limits", "expected"),
    [
        ("ab🍕cd", (4, 0), [("ab", 0), ("🍕", 2), ("cd", 3)]),
        ("🍕🍕", (1, 0), [("🍕", 0), ("🍕", 1)]),
        ("a🍕bcd", (6, 2), [("a🍕b", 0), ("bcd", 2)]),
        ("ab한cd", (4, 0), [("ab", 0), ("한c", 2), ("d", 4)]),
        ("ab.cd🍕", (6, 1), [("ab.", 0), (".cd", 2), ("d🍕", 4)]),
    ],
)
def test_token_splitting_preserves_unicode_and_source_offsets(
    monkeypatch: pytest.MonkeyPatch, text: str, limits: tuple[int, int], expected: list[tuple[str, int]]
) -> None:
    byte_encoding = tiktoken.Encoding(
        name="test_bytes",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([byte]): byte for byte in range(256)},
        special_tokens={},
    )
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _: byte_encoding)
    split_length, split_overlap = limits
    splitter = RecursiveDocumentSplitter(
        split_length=split_length, split_overlap=split_overlap, split_unit="token", separators=["\n\n", "."]
    )

    chunks = splitter.run([Document(content=text)])["documents"]

    assert [(chunk.content, chunk.meta["split_idx_start"]) for chunk in chunks] == expected
    assert [chunk.meta["split_id"] for chunk in chunks] == list(range(len(expected)))
    if split_overlap > 0:
        for (previous, current), ((previous_text, previous_start), (_, current_start)) in zip(
            pairwise(chunks), pairwise(expected), strict=True
        ):
            overlap = previous_start + len(previous_text) - current_start
            previous_range = (len(previous_text) - overlap, len(previous_text))
            assert {"doc_id": current.id, "range": (0, overlap)} in previous.meta["_split_overlap"]
            assert {"doc_id": previous.id, "range": previous_range} in current.meta["_split_overlap"]


@pytest.mark.integration
def test_token_splitting_preserves_emoji_with_default_encoding() -> None:
    splitter = RecursiveDocumentSplitter(split_unit="token", split_length=1, split_overlap=0)
    chunks = splitter.run([Document(content="🍕🍕🍕🍕")])["documents"]

    assert [(chunk.content, chunk.meta["split_idx_start"]) for chunk in chunks] == [("🍕", i) for i in range(4)]
    assert [chunk.meta["split_id"] for chunk in chunks] == list(range(4))


@pytest.mark.integration
@pytest.mark.parametrize("encoding", ["o200k_base", "cl100k_base"])
def test_run_split_by_token_count_with_tokenizer_encoding(encoding):
    splitter = RecursiveDocumentSplitter(
        split_length=10, separators=["."], split_unit="token", tokenizer_encoding=encoding
    )
    text = (
        "Haystack pipelines connect retrievers, rankers and generators into search systems. "
        "Embedding models count tokens with their own encoding. Chunks must fit that limit."
    )
    chunks = splitter.run([Document(content=text)])["documents"]

    assert splitter.tiktoken_tokenizer is not None
    assert splitter.tiktoken_tokenizer.name == encoding
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.content is not None
        assert len(splitter.tiktoken_tokenizer.encode_ordinary(chunk.content)) <= 10


@pytest.mark.integration
def test_run_split_by_token_count():
    splitter = RecursiveDocumentSplitter(split_length=5, separators=["."], split_unit="token")

    text = "This is a test. This is another test. This is the final test."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) == 4
    assert chunks[0].content == "This is a test."
    assert chunks[1].content == " This is another test."
    assert chunks[2].content == " This is the final test"
    assert chunks[3].content == "."


@pytest.mark.integration
def test_run_split_by_token_count_with_html_tags():
    splitter = RecursiveDocumentSplitter(split_length=4, separators=["."], split_unit="token")

    text = "This is a test. <h><a><y><s><t><a><c><k><c><o><r><e> This is the final test."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) == 10


@pytest.mark.integration
def test_run_split_by_token_with_sentence_tokenizer():
    splitter = RecursiveDocumentSplitter(split_length=4, separators=["sentence"], split_unit="token")

    text = "This is sentence one. This is sentence two."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) == 4
    assert chunks[0].content == "This is sentence one"
    assert chunks[1].content == ". "
    assert chunks[2].content == "This is sentence two"
    assert chunks[3].content == "."


@pytest.mark.integration
def test_run_split_by_token_with_empty_document(caplog: LogCaptureFixture) -> None:
    splitter = RecursiveDocumentSplitter(split_length=4, separators=["."], split_unit="token")

    empty_doc = Document(content="")
    result = splitter.run([empty_doc])
    doc_chunks = result["documents"]

    assert len(doc_chunks) == 0
    assert "has an empty content. Skipping this document." in caplog.text


@pytest.mark.integration
def test_run_split_by_token_with_fallback():
    splitter = RecursiveDocumentSplitter(split_length=2, separators=["."], split_unit="token")

    text = "This is a very long sentence that will need to be split into smaller chunks."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.content is not None
        assert splitter._chunk_length(chunk.content) <= 2


@pytest.mark.integration
def test_run_split_by_token_with_overlap_and_fallback():
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=2, separators=["."], split_unit="token")

    text = "This is a test. This is another test. This is the final test."
    doc = Document(content=text)
    chunks = splitter.run([doc])["documents"]

    assert len(chunks) == 8
    assert chunks[0].content == "This is a test"
    assert chunks[1].content == " a test."
    assert chunks[2].content == " test. This is"
    assert chunks[3].content == " This is another test"
    assert chunks[4].content == " another test. This"
    assert chunks[5].content == ". This is the"
    assert chunks[6].content == " is the final test"
    assert chunks[7].content == " final test."


def test_run_complex_text_with_multiple_separators():
    """
    Test that RecursiveDocumentSplitter correctly handles complex text with multiple separators and chunks that exceed
    the split_length.
    """
    # Create a complex text with multiple separators and chunks of different sizes
    long_text = (
        "A" * 150
        + "\n\n"  # triggers first-level split on \n\n
        + "B" * 100
        + "\n"
        + "B" * 105
        + "\n\n"  # this chunk exceeds split_length and goes through recursion
        + "C" * 100
        + "\n\n"  # short chunk1
        + "D" * 50  # short chunk2
    )

    doc = Document(content=long_text)
    splitter = RecursiveDocumentSplitter(
        split_length=200, split_overlap=0, split_unit="char", separators=["\n\n", "\n", " "]
    )
    result = splitter.run([doc])
    chunks = result["documents"]

    assert len(chunks) == 4

    assert chunks[0].content is not None
    assert len(chunks[0].content) == 152
    assert chunks[0].content.startswith("A")

    assert chunks[1].content is not None
    assert len(chunks[1].content) == 101
    assert chunks[1].content.startswith("B")

    assert chunks[2].content is not None
    assert len(chunks[2].content) == 107
    assert chunks[2].content.startswith("B")

    assert chunks[3].content is not None
    assert len(chunks[3].content) == 152
    assert chunks[3].content.startswith("C")
    assert chunks[3].content.endswith("D" * 50)


# A text that needs more than one separator level to split, which is what makes the recursive
# chunking in ``_chunk_text`` recurse. See https://github.com/deepset-ai/haystack/issues/12281.
MULTI_SEPARATOR_TEXT = (
    "Overview\n"
    "This module handles ingestion and preprocessing of documents.\n\n"
    "Details\n"
    "It splits text into chunks for embedding."
)


def test_run_multiple_separators_with_overlap_applies_overlap_only_once():
    """
    Regression test for https://github.com/deepset-ai/haystack/issues/12281.

    With multiple separators the recursive chunking calls ``_chunk_text`` at every recursion level.
    Overlap must be applied exactly once, on the final chunk list, otherwise chunks produced at
    inner recursion levels get the overlap prepended a second time, yielding chunks that are not
    substrings of the source text.
    """
    text = MULTI_SEPARATOR_TEXT
    splitter = RecursiveDocumentSplitter(
        split_length=50, split_overlap=10, split_unit="char", separators=["\n\n", "\n", " "]
    )
    chunks = splitter.run([Document(content=text)])["documents"]

    for chunk in chunks:
        assert chunk.content is not None

        # every chunk must be a substring of the source text; the bug produces chunks like
        # "Overview\nOverview\nOverview\nThis module handles ing" that are not present in the source
        assert chunk.content in text

        # the overlap of the very first chunk ("Overview\n") must never be prepended twice
        assert "Overview\nOverview" not in chunk.content

        # the double overlap also shifted the chunks, so "split_idx_start" no longer located them
        start = chunk.meta["split_idx_start"]
        assert text[start : start + len(chunk.content)] == chunk.content

    assert len(chunks) == 5
    assert chunks[0].content == "Overview\n"
    assert chunks[-1].content == "unks for embedding."


@pytest.mark.parametrize(
    "split_unit, split_length, split_overlap",
    [
        # "split_length" is in "split_unit"s, so it has to be scaled per unit: with
        # split_length=50 the text fits in a single word/token chunk and never recurses.
        ("char", 50, 10),
        ("word", 4, 1),
        # the "token" unit needs the tiktoken encoding, which is downloaded on first use, so it
        # only runs in the integration job -- like every other token test in this file
        pytest.param("token", 8, 3, marks=pytest.mark.integration),
    ],
)
def test_run_multiple_separators_with_overlap_keeps_chunks_contiguous(split_unit, split_length, split_overlap):
    """
    The overlap must be applied only once for every split unit, not just for "char".
    """
    text = MULTI_SEPARATOR_TEXT
    splitter = RecursiveDocumentSplitter(
        split_length=split_length, split_overlap=split_overlap, split_unit=split_unit, separators=["\n\n", "\n", " "]
    )
    chunks = splitter.run([Document(content=text)])["documents"]

    assert len(chunks) > 1, "the text must actually be split, otherwise the overlap is never applied"
    for chunk in chunks:
        assert chunk.content is not None
        assert text[chunk.meta["split_idx_start"] :].startswith(chunk.content)
        assert "Overview\nOverview" not in chunk.content


def test_recursive_splitter_generates_unique_ids_and_correct_meta():
    text = "Haystack is awesome. " * 5
    source_doc = Document(content=text)

    splitter = RecursiveDocumentSplitter(split_length=3)

    chunks = splitter.run([source_doc])["documents"]

    # IDs must be unique
    assert len({c.id for c in chunks}) == len(chunks)

    # source_id, parent_id and split_id checks
    for idx, chunk in enumerate(chunks):
        assert chunk.meta["source_id"] == source_doc.id
        assert chunk.meta["parent_id"] == source_doc.id
        assert chunk.meta["split_id"] == idx


def test_recursive_splitter_output_works_with_sentence_window_retriever():
    """SentenceWindowRetriever looks up `source_id` by default and raises when it is
    absent"""
    source_doc = Document(content="Haystack is awesome. " * 10)
    chunks = RecursiveDocumentSplitter(split_length=3).run([source_doc])["documents"]
    assert len(chunks) > 2

    store = InMemoryDocumentStore()
    store.write_documents(chunks)

    result = SentenceWindowRetriever(document_store=store, window_size=1).run(retrieved_documents=[chunks[1]])

    # The middle chunk plus one neighbour on each side.
    assert len(result["context_documents"]) == 3
    assert result["context_windows"]


def test_warm_up_is_idempotent_sentence(monkeypatch):
    splitter = RecursiveDocumentSplitter(separators=["sentence", " "])

    calls = []
    original = RecursiveDocumentSplitter._get_custom_sentence_tokenizer

    def spy(params):
        calls.append(params)
        return original(params)

    monkeypatch.setattr(RecursiveDocumentSplitter, "_get_custom_sentence_tokenizer", staticmethod(spy))

    splitter.warm_up()
    first_tokenizer = splitter.nltk_tokenizer
    splitter.warm_up()

    assert len(calls) == 1
    assert splitter.nltk_tokenizer is first_tokenizer


def test_warm_up_is_idempotent_token(monkeypatch):
    import haystack.components.preprocessors.recursive_splitter as mod

    sentinel = object()
    get_encoding = Mock(return_value=sentinel)
    monkeypatch.setattr(mod.tiktoken, "get_encoding", get_encoding)

    splitter = RecursiveDocumentSplitter(split_unit="token", split_length=10)

    splitter.warm_up()
    splitter.warm_up()

    assert get_encoding.call_count == 1
    assert splitter.tiktoken_tokenizer is sentinel


def test_warm_up_uses_tokenizer_encoding(monkeypatch):
    import haystack.components.preprocessors.recursive_splitter as mod

    get_encoding = Mock()
    monkeypatch.setattr(mod.tiktoken, "get_encoding", get_encoding)

    splitter = RecursiveDocumentSplitter(split_unit="token", split_length=10, tokenizer_encoding="cl100k_base")
    splitter.warm_up()

    get_encoding.assert_called_once_with("cl100k_base")


def test_serialization_keeps_tokenizer_encoding():
    splitter = RecursiveDocumentSplitter(split_length=10, split_unit="token", tokenizer_encoding="cl100k_base")
    pipeline = Pipeline()
    pipeline.add_component("chunker", splitter)

    restored = Pipeline.loads(pipeline.dumps()).get_component("chunker")
    assert isinstance(restored, RecursiveDocumentSplitter)
    assert restored.tokenizer_encoding == "cl100k_base"

    # pipelines serialized before tokenizer_encoding existed get the default
    data = pipeline.to_dict()
    del data["components"]["chunker"]["init_parameters"]["tokenizer_encoding"]
    restored = Pipeline.from_dict(data).get_component("chunker")
    assert isinstance(restored, RecursiveDocumentSplitter)
    assert restored.tokenizer_encoding == "o200k_base"


def test_fallback_overlap_char_unit():
    """split_overlap must be applied even when no separator matches (char unit)."""
    splitter = RecursiveDocumentSplitter(split_length=5, split_overlap=2, separators=["\n\n"], split_unit="char")
    # No \n\n in text → all separators fail → final fixed-chunking fallback
    text = "abcdefghij"
    result = splitter.run([Document(content=text)])["documents"]

    # With overlap=2 and length=5: "abcde", "defgh", "ghij"
    assert len(result) == 3
    assert result[0].content == "abcde"
    assert result[1].content == "defgh"
    assert result[2].content == "ghij"


def test_fallback_overlap_word_unit():
    """split_overlap must be applied even when no separator matches (word unit)."""
    splitter = RecursiveDocumentSplitter(split_length=3, split_overlap=1, separators=["\n\n"], split_unit="word")
    # No \n\n → final fixed-chunking fallback
    text = "one two three four five six seven"
    result = splitter.run([Document(content=text)])["documents"]

    contents = [d.content for d in result]
    # Each chunk must share 1 word with its neighbour
    assert len(result) > 1
    for i in range(len(result) - 1):
        prev_content = result[i].content
        next_content = result[i + 1].content
        assert prev_content is not None
        assert next_content is not None
        prev_words = prev_content.split()
        next_words = next_content.split()
        # The last word of chunk i must appear at the start of chunk i+1
        assert prev_words[-1] == next_words[0], (
            f"No overlap between chunk {i} ({contents[i]!r}) and chunk {i + 1} ({contents[i + 1]!r})"
        )


@pytest.mark.integration
def test_fallback_overlap_token_unit():
    """split_overlap must be applied even when no separator matches (token unit)."""
    splitter = RecursiveDocumentSplitter(split_length=4, split_overlap=2, separators=["\n\n"], split_unit="token")
    # No \n\n → final fixed-chunking fallback
    text = "one two three four five six seven eight"
    result = splitter.run([Document(content=text)])["documents"]

    # Each chunk should be at most 4 tokens; overlap means more than 1 chunk
    assert len(result) > 1
    for chunk in result:
        assert chunk.content is not None
        assert splitter._chunk_length(chunk.content) <= 4


def test_word_fallback_does_not_count_multichar_whitespace_as_words():
    # The word-mode fixed-size fallback (used when no configured separator matches) must treat any
    # run of whitespace as a separator; "  " or "\t" must not be counted as a word.
    splitter = RecursiveDocumentSplitter(split_length=1, split_overlap=0, split_unit="word", separators=["\n\n"])
    chunks = splitter.run([Document(content="hello  world")])["documents"]
    # Exactly one real word per chunk and no whitespace-only chunk.
    stripped_contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        stripped_contents.append(chunk.content.strip())
    assert stripped_contents == ["hello", "world"]
    assert all(stripped_contents)


def test_chunk_length_does_not_count_whitespace_only_pieces_as_words():
    # _chunk_length must count words like the fallback does, or the fallback's chunks measure longer than split_length
    splitter = RecursiveDocumentSplitter(split_length=1, split_overlap=0, split_unit="word", separators=["."])
    text = "a \f b \t c"
    chunks = splitter.run([Document(content=text)])["documents"]

    contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        assert splitter._chunk_length(chunk.content) <= 1
        contents.append(chunk.content)
    assert contents == ["a", " \f b", " \t c"]
    assert "".join(contents) == text
    assert [chunk.meta["split_id"] for chunk in chunks] == [0, 1, 2]
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [0, 1, 5]


def test_fallback_word_unit_no_trailing_whitespace_only_chunk():
    """Trailing whitespace after the last real word must not be emitted as its own whitespace-only chunk."""
    splitter = RecursiveDocumentSplitter(split_length=1, split_overlap=0, split_unit="word", separators=["\n\n"])
    result = splitter.run([Document(content="hello world ")])["documents"]

    for doc in result:
        assert doc.content is not None
        assert doc.content.strip()


BLANK_LINES_TEXT = "A short first paragraph here." + "\n" * 24 + "Second paragraph."


@pytest.mark.parametrize(
    "split_unit, split_length, expected_contents, expected_starts",
    [
        pytest.param(
            # whitespace isn't counted as words, so it always joins a neighbouring chunk
            "word",
            3,
            ["A short first ", "paragraph here.\n\n", "\n" * 22 + "Second paragraph."],
            [0, 14, 31],
            id="word",
        ),
        pytest.param(
            # the single "\n" joins the chunk before it; the run of 20 fits no neighbour within 20 characters
            "char",
            20,
            ["A short first ", "paragraph here.\n\n", "\n" * 20, "\n\nSecond paragraph."],
            [0, 14, 31, 51],
            id="char",
        ),
        pytest.param(
            "token",
            5,
            ["A short ", "first paragraph ", "here." + "\n" * 22, "\n\nSecond paragraph."],
            [0, 8, 24, 51],
            id="token",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_run_runs_of_blank_lines_join_whitespace_to_neighbouring_chunk(
    split_unit, split_length, expected_contents, expected_starts
):
    text = BLANK_LINES_TEXT
    splitter = RecursiveDocumentSplitter(split_length=split_length, split_overlap=0, split_unit=split_unit)

    chunks = splitter.run([Document(content=text)])["documents"]

    contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        contents.append(chunk.content)
    assert contents == expected_contents
    assert "".join(contents) == text
    assert [chunk.meta["split_id"] for chunk in chunks] == list(range(len(expected_contents)))
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == expected_starts


def test_run_sentence_separator_char_unit_whitespace_after_last_sentence_does_not_exceed_split_length():
    # The whitespace after the last sentence of "eta zeta? iota\n\n" belongs to that sentence; adding it after the
    # sentences were grouped into chunks made a chunk of 16 characters out of a split_length of 14.
    text = "eta zeta? iota\n\nkappa lambda mu"
    splitter = RecursiveDocumentSplitter(split_length=14, split_overlap=0, split_unit="char")

    chunks = splitter.run([Document(content=text)])["documents"]

    contents: list[str] = []
    for chunk in chunks:
        assert chunk.content is not None
        assert len(chunk.content) <= 14
        contents.append(chunk.content)
    assert contents == ["eta zeta? ", "iota\n\n", "kappa lambda ", "mu"]
    assert "".join(contents) == text
    assert [chunk.meta["split_id"] for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [0, 10, 16, 29]


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_run_line_break_separators_match_crlf_line_endings(line_break):
    # "\n\n" should find the blank line between paragraphs whether the text uses LF or CRLF line endings
    text = "First paragraph here.\n\nSecond paragraph.\nIt has two lines.".replace("\n", line_break)
    splitter = RecursiveDocumentSplitter(
        split_length=30, split_overlap=0, separators=["\n\n", "\n", " "], split_unit="char"
    )

    chunks = splitter.run([Document(content=text)])["documents"]

    contents = [chunk.content for chunk in chunks]
    expected = ["First paragraph here.\n\n", "Second paragraph.\n", "It has two lines."]
    assert contents == [content.replace("\n", line_break) for content in expected]
    assert "".join(contents) == text
    assert [chunk.meta["split_idx_start"] for chunk in chunks] == [text.index(content) for content in contents]


def test_run_crlf_separator_does_not_match_lf_line_breaks():
    # only a "\n" in a separator gains a CRLF form; an explicit "\r\n\r\n" separator still needs the "\r"
    text = "alpha beta\r\n\r\ngamma delta\n\nepsilon"
    splitter = RecursiveDocumentSplitter(
        split_length=14, split_overlap=0, separators=["\r\n\r\n", " "], split_unit="char"
    )

    chunks = splitter.run([Document(content=text)])["documents"]

    assert [chunk.content for chunk in chunks] == ["alpha beta\r\n\r\n", "gamma ", "delta\n\nepsilon"]
