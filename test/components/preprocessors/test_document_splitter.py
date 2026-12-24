# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from typing import Literal
from unittest.mock import Mock

import pytest

from haystack import Document
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.retrievers import SentenceWindowRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.utils import deserialize_callable, serialize_callable


# custom split function for testing
def custom_split(text):
    return text.split(".")


def merge_documents(documents):
    """Merge a list of doc chunks into a single doc by concatenating their content, eliminating overlapping content."""
    sorted_docs = sorted(documents, key=lambda doc: doc.meta["split_idx_start"])
    merged_text = ""
    last_idx_end = 0
    for doc in sorted_docs:
        start = doc.meta["split_idx_start"]  # start of the current content

        # if the start of the current content is before the end of the last appended content, adjust it
        start = max(start, last_idx_end)

        # append the non-overlapping part to the merged text
        merged_text += doc.content[start - doc.meta["split_idx_start"] :]

        # update the last end index
        last_idx_end = doc.meta["split_idx_start"] + len(doc.content)

    return merged_text


class TestSplittingByFunctionOrCharacterRegex:
    def test_non_text_document(self, caplog):
        with pytest.raises(
            ValueError, match="DocumentSplitter only works with text documents but content for document ID"
        ):
            splitter = DocumentSplitter()
            splitter.run(documents=[Document()])
            assert "DocumentSplitter only works with text documents but content for document ID" in caplog.text

    def test_single_doc(self):
        with pytest.raises(TypeError, match="DocumentSplitter expects a List of Documents as input."):
            splitter = DocumentSplitter()
            splitter.run(documents=Document())  # type: ignore[arg-type]

    def test_empty_list(self):
        splitter = DocumentSplitter()
        res = splitter.run(documents=[])
        assert res == {"documents": []}

    def test_unsupported_split_by(self):
        with pytest.raises(ValueError, match="split_by must be one of "):
            DocumentSplitter(split_by="unsupported")  # type: ignore[arg-type]

    def test_undefined_function(self):
        with pytest.raises(ValueError, match="When 'split_by' is set to 'function', a valid 'splitting_function'"):
            DocumentSplitter(split_by="function", splitting_function=None)

    def test_unsupported_split_length(self):
        with pytest.raises(ValueError, match="split_length must be greater than 0."):
            DocumentSplitter(split_length=0)

    def test_unsupported_split_overlap(self):
        with pytest.raises(ValueError, match="split_overlap must be greater than or equal to 0."):
            DocumentSplitter(split_overlap=-1)

    def test_split_overlap_not_less_than_split_length(self):
        # split_overlap == split_length makes the window step 0, and a larger
        # overlap makes it negative — both crash deep in `windowed` at run time.
        # Fail fast at init with a clear error instead.
        with pytest.raises(ValueError, match="split_overlap must be less than split_length."):
            DocumentSplitter(split_length=3, split_overlap=3)
        with pytest.raises(ValueError, match="split_overlap must be less than split_length."):
            DocumentSplitter(split_length=3, split_overlap=5)

    def test_split_by_word(self):
        splitter = DocumentSplitter(split_by="word", split_length=10)
        text = "This is a text with some words. There is a second sentence. And there is a third sentence."
        result = splitter.run(documents=[Document(content=text)])
        docs = result["documents"]
        assert len(docs) == 2
        assert docs[0].content == "This is a text with some words. There is a "
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)
        assert docs[1].content == "second sentence. And there is a third sentence."
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)

    def test_split_by_word_with_threshold(self):
        splitter = DocumentSplitter(split_by="word", split_length=15, split_threshold=10)
        result = splitter.run(
            documents=[
                Document(
                    content="This is a text with some words. There is a second sentence. And there is a third sentence."
                )
            ]
        )
        assert len(result["documents"]) == 1
        assert (
            result["documents"][0].content
            == "This is a text with some words. There is a second sentence. And there is a third sentence."
        )

    def test_split_by_word_with_threshold_and_overlap_does_not_duplicate_overlap(self):
        # When ``split_threshold`` merges a small trailing segment into the previous split and
        # ``split_overlap`` is set, the overlapping units must not be duplicated: every chunk must
        # remain a substring of the source. Regression test.
        text = "a b c d e f"
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1, split_threshold=3)
        result = splitter.run(documents=[Document(content=text)])
        contents = [doc.content for doc in result["documents"]]
        for content in contents:
            assert content is not None
            assert content in text, f"chunk {content!r} is not present in the source text"
        assert contents == ["a b c ", "c d e f"]

    def test_split_by_word_exact_fit_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="t1 t2 t3")])
        assert [doc.content for doc in result["documents"]] == ["t1 t2 t3"]

    def test_split_by_word_trailing_delimiter_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="t1 t2 t3 ")])
        assert [doc.content for doc in result["documents"]] == ["t1 t2 t3 "]

    def test_split_by_word_partial_final_chunk_is_kept(self):
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="t1 t2 t3 t4")])
        assert [doc.content for doc in result["documents"]] == ["t1 t2 t3 ", "t3 t4"]

    def test_split_by_word_high_overlap_partial_final_chunk_is_kept(self):
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=2)
        result = splitter.run(documents=[Document(content="t1 t2 t3 t4")])
        assert [doc.content for doc in result["documents"]] == ["t1 t2 t3 ", "t2 t3 t4"]

    def test_split_by_line_trailing_delimiter_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="line", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="l1\nl2\nl3\n")])
        assert [doc.content for doc in result["documents"]] == ["l1\nl2\nl3\n"]

    def test_split_by_passage_trailing_delimiter_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="passage", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="p1\n\np2\n\np3\n\n")])
        assert [doc.content for doc in result["documents"]] == ["p1\n\np2\n\np3\n\n"]

    def test_split_by_period_trailing_delimiter_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="period", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="s1.s2.s3.")])
        assert [doc.content for doc in result["documents"]] == ["s1.s2.s3."]

    def test_split_by_period_high_overlap_skips_overlap_only_chunk(self):
        splitter = DocumentSplitter(split_by="period", split_length=3, split_overlap=2)
        result = splitter.run(documents=[Document(content="s1.s2.s3.s4.")])
        assert [doc.content for doc in result["documents"]] == ["s1.s2.s3.", "s2.s3.s4."]

    def test_split_by_page_trailing_delimiter_creates_one_chunk(self):
        splitter = DocumentSplitter(split_by="page", split_length=3, split_overlap=1)
        result = splitter.run(documents=[Document(content="a\fb\fc\f")])
        assert [doc.content for doc in result["documents"]] == ["a\fb\fc\f"]

    def test_split_by_word_multiple_input_docs(self):
        splitter = DocumentSplitter(split_by="word", split_length=10)
        text1 = "This is a text with some words. There is a second sentence. And there is a third sentence."
        text2 = (
            "This is a different text with some words. There is a second sentence. And there is a third sentence. "
            "And there is a fourth sentence."
        )
        result = splitter.run(documents=[Document(content=text1), Document(content=text2)])
        docs = result["documents"]
        assert len(docs) == 5
        # doc 0
        assert docs[0].content == "This is a text with some words. There is a "
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text1.index(docs[0].content)
        # doc 1
        assert docs[1].content == "second sentence. And there is a third sentence."
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text1.index(docs[1].content)
        # doc 2
        assert docs[2].content == "This is a different text with some words. There is "
        assert docs[2].meta["split_id"] == 0
        assert docs[2].meta["split_idx_start"] == text2.index(docs[2].content)
        # doc 3
        assert docs[3].content == "a second sentence. And there is a third sentence. And "
        assert docs[3].meta["split_id"] == 1
        assert docs[3].meta["split_idx_start"] == text2.index(docs[3].content)
        # doc 4
        assert docs[4].content == "there is a fourth sentence."
        assert docs[4].meta["split_id"] == 2
        assert docs[4].meta["split_idx_start"] == text2.index(docs[4].content)

    def test_split_by_period(self):
        splitter = DocumentSplitter(split_by="period", split_length=1)
        text = "This is a text with some words. There is a second sentence. And there is a third sentence."
        result = splitter.run(documents=[Document(content=text)])
        docs = result["documents"]
        assert len(docs) == 3
        assert docs[0].content == "This is a text with some words."
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)
        assert docs[1].content == " There is a second sentence."
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)
        assert docs[2].content == " And there is a third sentence."
        assert docs[2].meta["split_id"] == 2
        assert docs[2].meta["split_idx_start"] == text.index(docs[2].content)

    @pytest.mark.parametrize("delimiter", ["\n\n", "\r\n\r\n"], ids=["lf", "crlf"])
    def test_split_by_passage(self, delimiter):
        splitter = DocumentSplitter(split_by="passage", split_length=1)
        text = delimiter.join(["First passage.", "Second passage.", " Third passage."])
        docs = splitter.run(documents=[Document(content=text)])["documents"]
        assert [doc.content for doc in docs] == [
            f"First passage.{delimiter}",
            f"Second passage.{delimiter}",
            " Third passage.",
        ]
        assert [doc.meta["split_id"] for doc in docs] == [0, 1, 2]
        assert [doc.meta["split_idx_start"] for doc in docs] == [
            0,
            text.index("Second passage."),
            text.index(" Third passage."),
        ]

    def test_split_by_passage_mixed_line_endings(self):
        splitter = DocumentSplitter(split_by="passage", split_length=1, split_overlap=0)
        text = "one\r\n\ntwo\n\r\nthree\r\n\r\nfour"
        docs = splitter.run(documents=[Document(content=text)])["documents"]
        assert [doc.content for doc in docs] == ["one\r\n\n", "two\n\r\n", "three\r\n\r\n", "four"]
        assert [doc.meta["split_idx_start"] for doc in docs] == [0, 6, 12, 21]
        for doc in docs:
            assert doc.content is not None
            start = doc.meta["split_idx_start"]
            assert text[start : start + len(doc.content)] == doc.content

    def test_split_by_page(self):
        splitter = DocumentSplitter(split_by="page", split_length=1)
        text = (
            "This is a text with some words. There is a second sentence.\f And there is a third sentence.\f And "
            "another passage."
        )
        result = splitter.run(documents=[Document(content=text)])
        docs = result["documents"]
        assert len(docs) == 3
        assert docs[0].content == "This is a text with some words. There is a second sentence.\f"
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)
        assert docs[0].meta["page_number"] == 1
        assert docs[1].content == " And there is a third sentence.\f"
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)
        assert docs[1].meta["page_number"] == 2
        assert docs[2].content == " And another passage."
        assert docs[2].meta["split_id"] == 2
        assert docs[2].meta["split_idx_start"] == text.index(docs[2].content)
        assert docs[2].meta["page_number"] == 3

    def test_split_by_function(self):
        splitting_function = lambda s: s.split(".")
        splitter = DocumentSplitter(split_by="function", splitting_function=splitting_function)
        text = "This.Is.A.Test"
        result = splitter.run(documents=[Document(id="1", content=text, meta={"key": "value"})])
        docs = result["documents"]

        assert len(docs) == 4
        assert docs[0].content == "This"
        assert docs[0].meta == {"key": "value", "source_id": "1", "split_id": 0, "split_idx_start": 0, "page_number": 1}
        assert docs[1].content == "Is"
        assert docs[1].meta == {"key": "value", "source_id": "1", "split_id": 1, "split_idx_start": 5, "page_number": 1}
        assert docs[2].content == "A"
        assert docs[2].meta == {"key": "value", "source_id": "1", "split_id": 2, "split_idx_start": 8, "page_number": 1}
        assert docs[3].content == "Test"
        assert docs[3].meta == {
            "key": "value",
            "source_id": "1",
            "split_id": 3,
            "split_idx_start": 10,
            "page_number": 1,
        }

        splitting_function = lambda s: re.split(r"[\s]{2,}", s)
        splitter = DocumentSplitter(split_by="function", splitting_function=splitting_function)
        text = "This       Is\n  A  Test"
        result = splitter.run(documents=[Document(id="1", content=text, meta={"key": "value"})])
        docs = result["documents"]
        assert len(docs) == 4
        for split_id, (content, doc) in enumerate(zip(["This", "Is", "A", "Test"], docs, strict=True)):
            assert doc.content == content
            assert doc.meta["key"] == "value"
            assert doc.meta["source_id"] == "1"
            assert doc.meta["split_id"] == split_id
            assert doc.meta["split_idx_start"] == text.index(content)
            assert doc.meta["page_number"] == 1

    def test_split_by_function_tracks_page_numbers(self):
        splitter = DocumentSplitter(split_by="function", splitting_function=lambda s: s.split("\f"))
        chunks = ["First chunk.", "Second chunk.", "Third chunk."]
        text = "\f".join(chunks)
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert [doc.content for doc in docs] == chunks
        assert [doc.meta["page_number"] for doc in docs] == [1, 2, 3]
        assert [doc.meta["split_id"] for doc in docs] == [0, 1, 2]
        assert [doc.meta["split_idx_start"] for doc in docs] == [text.index(chunk) for chunk in chunks]

    def test_split_by_function_with_transformed_splits(self):
        # The splits don't appear verbatim in the source, so they cannot be located in it
        splitter = DocumentSplitter(split_by="function", splitting_function=lambda s: [t.upper() for t in s.split(".")])
        docs = splitter.run(documents=[Document(content="one.two")])["documents"]

        assert [doc.content for doc in docs] == ["ONE", "TWO"]
        assert [doc.meta["split_id"] for doc in docs] == [0, 1]
        assert [doc.meta["split_idx_start"] for doc in docs] == [0, 3]
        assert [doc.meta["page_number"] for doc in docs] == [1, 1]

    def test_split_by_function_skips_empty_splits(self):
        splitting_function = lambda s: s.split("\f")
        splitter = DocumentSplitter(split_by="function", splitting_function=splitting_function)
        docs = splitter.run(documents=[Document(content="a\f\fb")])["documents"]

        assert [doc.content for doc in docs] == ["a", "b"]
        assert [doc.meta["page_number"] for doc in docs] == [1, 3]

        splitter = DocumentSplitter(
            split_by="function", splitting_function=splitting_function, skip_empty_documents=False
        )
        docs = splitter.run(documents=[Document(content="a\f\fb")])["documents"]

        assert [doc.content for doc in docs] == ["a", "", "b"]

    def test_split_by_function_output_usable_by_sentence_window_retriever(self):
        splitter = DocumentSplitter(split_by="function", splitting_function=lambda s: s.split("|"))
        text = "first part|second part|third part"
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        document_store = InMemoryDocumentStore()
        document_store.write_documents(docs)
        retriever = SentenceWindowRetriever(document_store=document_store, window_size=1)
        result = retriever.run(retrieved_documents=[docs[1]])

        assert result["context_windows"] == ["first partsecond partthird part"]
        assert [doc.content for doc in result["context_documents"]] == ["first part", "second part", "third part"]

    def test_split_by_function_with_overlapping_sliding_window(self):
        # Hand-rolled sliding-window splitting function: each split shares words with the next one,
        # so the splits genuinely overlap in the source text.
        def sliding_window(text):
            words = text.split(" ")
            return [" ".join(words[i : i + 3]) for i in range(0, len(words), 2)]

        text = "the quick brown fox jumps"
        assert sliding_window(text) == ["the quick brown", "brown fox jumps", "jumps"]
        # "brown fox jumps" really starts at index 10 in the source text
        assert text.find("brown fox jumps") == 10

        splitter = DocumentSplitter(split_by="function", splitting_function=sliding_window, split_overlap=1)
        docs = splitter.run(documents=[Document(content=text)])["documents"]

        assert [doc.content for doc in docs] == ["the quick brown", "brown fox jumps", "jumps"]

        # content.find(split, cur_start_idx) only searches forward from the end of the previous
        # split, so a split that genuinely starts *before* that point (as any overlapping split
        # does) can never be located, and silently falls back to the wrong cumulative offset.
        assert docs[1].meta["split_idx_start"] == 10  # real index of "brown fox jumps" in the source
        assert docs[2].meta["split_idx_start"] == 20  # real index of "jumps" in the source

        # The real overlap ("brown") between docs[0] and docs[1] should be detected since
        # split_overlap=1 was requested.
        assert docs[1].meta["_split_overlap"] != []

    def test_split_by_word_with_overlap(self):
        splitter = DocumentSplitter(split_by="word", split_length=10, split_overlap=2)
        text = "This is a text with some words. There is a second sentence. And there is a third sentence."
        result = splitter.run(documents=[Document(content=text)])
        docs = result["documents"]
        assert len(docs) == 2
        # doc 0
        assert docs[0].content == "This is a text with some words. There is a "
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)
        assert docs[0].meta["_split_overlap"][0]["range"] == (0, 5)
        assert docs[1].content is not None
        assert docs[1].content[0:5] == "is a "
        # doc 1
        assert docs[1].content == "is a second sentence. And there is a third sentence."
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)
        assert docs[1].meta["_split_overlap"][0]["range"] == (38, 43)
        assert docs[0].content[38:43] == "is a "

    def test_split_by_line(self):
        splitter = DocumentSplitter(split_by="line", split_length=1)
        text = "This is a text with some words.\nThere is a second sentence.\nAnd there is a third sentence."
        result = splitter.run(documents=[Document(content=text)])
        docs = result["documents"]

        assert len(docs) == 3
        assert docs[0].content == "This is a text with some words.\n"
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)
        assert docs[1].content == "There is a second sentence.\n"
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)
        assert docs[2].content == "And there is a third sentence."
        assert docs[2].meta["split_id"] == 2
        assert docs[2].meta["split_idx_start"] == text.index(docs[2].content)

    def test_source_id_stored_in_metadata(self):
        splitter = DocumentSplitter(split_by="word", split_length=10)
        doc1 = Document(content="This is a text with some words.")
        doc2 = Document(content="This is a different text with some words.")
        result = splitter.run(documents=[doc1, doc2])
        assert result["documents"][0].meta["source_id"] == doc1.id
        assert result["documents"][1].meta["source_id"] == doc2.id

    def test_copy_metadata(self):
        splitter = DocumentSplitter(split_by="word", split_length=10)
        documents = [
            Document(content="Text.", meta={"name": "doc 0"}),
            Document(content="Text.", meta={"name": "doc 1"}),
        ]
        result = splitter.run(documents=documents)
        assert len(result["documents"]) == 2
        assert result["documents"][0].id != result["documents"][1].id
        for doc, split_doc in zip(documents, result["documents"], strict=True):
            assert doc.meta.items() <= split_doc.meta.items()
            assert split_doc.content == "Text."

    def test_add_page_number_to_metadata_with_no_overlap_word_split(self):
        splitter = DocumentSplitter(split_by="word", split_length=2)
        doc1 = Document(content="This is some text.\f This text is on another page.")
        doc2 = Document(content="This content has two.\f\f page brakes.")
        result = splitter.run(documents=[doc1, doc2])

        expected_pages = [1, 1, 2, 2, 2, 1, 1, 3]
        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

    def test_add_page_number_to_metadata_with_no_overlap_period_split(self):
        splitter = DocumentSplitter(split_by="period", split_length=1)
        doc1 = Document(content="This is some text.\f This text is on another page.")
        doc2 = Document(content="This content has two.\f\f page brakes.")
        result = splitter.run(documents=[doc1, doc2])

        # The 2nd and 4th chunks open with the page break(s) that end the preceding page, so their text
        # starts on the following page.
        expected = [
            ("This is some text.", 1),
            ("\f This text is on another page.", 2),
            ("This content has two.", 1),
            ("\f\f page brakes.", 3),
        ]
        for doc, (content, page) in zip(result["documents"], expected, strict=True):
            assert doc.content == content
            assert doc.meta["page_number"] == page

    def test_add_page_number_to_metadata_with_no_overlap_passage_split(self):
        splitter = DocumentSplitter(split_by="passage", split_length=1)
        doc1 = Document(
            content="This is a text with some words.\f There is a second sentence.\n\nAnd there is a third sentence."
            "\n\nAnd more passages.\n\n\f And another passage."
        )
        result = splitter.run(documents=[doc1])

        # The last chunk opens with the page break, so its text starts on page 3.
        expected = [
            ("This is a text with some words.\f There is a second sentence.\n\n", 1),
            ("And there is a third sentence.\n\n", 2),
            ("And more passages.\n\n", 2),
            ("\f And another passage.", 3),
        ]
        for doc, (content, page) in zip(result["documents"], expected, strict=True):
            assert doc.content == content
            assert doc.meta["page_number"] == page

    def test_add_page_number_to_metadata_with_no_overlap_page_split(self):
        splitter = DocumentSplitter(split_by="page", split_length=1)
        doc1 = Document(
            content="This is a text with some words. There is a second sentence.\f And there is a third sentence.\f "
            "And another passage."
        )
        result = splitter.run(documents=[doc1])
        expected_pages = [1, 2, 3]
        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

        splitter = DocumentSplitter(split_by="page", split_length=2)
        doc1 = Document(
            content="This is a text with some words. There is a second sentence.\f And there is a third sentence.\f "
            "And another passage."
        )
        result = splitter.run(documents=[doc1])
        expected_pages = [1, 3]

        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

    def test_add_page_number_to_metadata_for_blank_pages(self):
        splitter = DocumentSplitter(split_by="page", split_length=1)

        result = splitter.run(documents=[Document(content="Hello\f\fWorld")])
        # The middle chunk is a blank page: it is page 2 itself, not a chunk pushed onto page 3.
        assert [doc.content for doc in result["documents"]] == ["Hello\f", "\f", "World"]
        assert [doc.meta["page_number"] for doc in result["documents"]] == [1, 2, 3]

        result = splitter.run(documents=[Document(content="\fHello")])
        assert [doc.content for doc in result["documents"]] == ["\f", "Hello"]
        assert [doc.meta["page_number"] for doc in result["documents"]] == [1, 2]

    def test_add_page_number_to_metadata_with_overlap_word_split(self):
        splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1)
        doc1 = Document(content="This is some text. And\f this text is on another page.")
        doc2 = Document(content="This content has two.\f\f page brakes.")
        result = splitter.run(documents=[doc1, doc2])

        expected_pages = [1, 1, 1, 2, 2, 1, 1, 3]
        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

    def test_add_page_number_to_metadata_with_overlap_period_split(self):
        splitter = DocumentSplitter(split_by="period", split_length=2, split_overlap=1)
        doc1 = Document(content="This is some text. And this is more text.\f This text is on another page. End.")
        doc2 = Document(content="This content has two.\f\f page brakes. More text.")
        result = splitter.run(documents=[doc1, doc2])

        # No overlap-only trailing chunks: " End." is fully contained in doc1's previous chunk and
        # " More text." in doc2's previous chunk, so both are skipped instead of creating redundant
        # chunks (the latter even carried a wrong page number).
        # The 3rd and 5th chunks open with the page break(s) that end the preceding page, so their text
        # starts on the following page.
        expected = [
            ("This is some text. And this is more text.", 1),
            (" And this is more text.\f This text is on another page.", 1),
            ("\f This text is on another page. End.", 2),
            ("This content has two.\f\f page brakes.", 1),
            ("\f\f page brakes. More text.", 3),
        ]
        for doc, (content, page) in zip(result["documents"], expected, strict=True):
            assert doc.content == content
            assert doc.meta["page_number"] == page

    def test_add_page_number_to_metadata_with_overlap_passage_split(self):
        splitter = DocumentSplitter(split_by="passage", split_length=2, split_overlap=1)
        doc1 = Document(
            content="This is a text with some words.\f There is a second sentence.\n\nAnd there is a third sentence."
            "\n\nAnd more passages.\n\n\f And another passage."
        )
        result = splitter.run(documents=[doc1])

        expected_pages = [1, 2, 2]
        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

    def test_add_page_number_to_metadata_with_overlap_page_split(self):
        splitter = DocumentSplitter(split_by="page", split_length=2, split_overlap=1)
        doc1 = Document(
            content="This is a text with some words. There is a second sentence.\f And there is a third sentence.\f "
            "And another passage."
        )
        result = splitter.run(documents=[doc1])

        expected_pages = [1, 2]

        for doc, p in zip(result["documents"], expected_pages, strict=True):
            assert doc.meta["page_number"] == p

    def test_add_split_overlap_information(self):
        splitter = DocumentSplitter(split_length=10, split_overlap=5, split_by="word")
        text = "This is a text with some words. There is a second sentence. And a third sentence."
        doc = Document(content="This is a text with some words. There is a second sentence. And a third sentence.")
        docs = splitter.run(documents=[doc])["documents"]

        # check split_overlap is added to all the documents
        assert len(docs) == 3
        # doc 0
        assert docs[0].content == "This is a text with some words. There is a "
        assert docs[0].meta["split_id"] == 0
        assert docs[0].meta["split_idx_start"] == text.index(docs[0].content)  # 0
        assert docs[0].meta["_split_overlap"][0]["range"] == (0, 23)
        assert docs[1].content is not None
        assert docs[1].content[0:23] == "some words. There is a "
        # doc 1
        assert docs[1].content == "some words. There is a second sentence. And a third "
        assert docs[1].meta["split_id"] == 1
        assert docs[1].meta["split_idx_start"] == text.index(docs[1].content)  # 20
        assert docs[1].meta["_split_overlap"][0]["range"] == (20, 43)
        assert docs[1].meta["_split_overlap"][1]["range"] == (0, 29)
        assert docs[0].content[20:43] == "some words. There is a "
        assert docs[2].content is not None
        assert docs[2].content[0:29] == "second sentence. And a third "
        # doc 2
        assert docs[2].content == "second sentence. And a third sentence."
        assert docs[2].meta["split_id"] == 2
        assert docs[2].meta["split_idx_start"] == text.index(docs[2].content)  # 43
        assert docs[2].meta["_split_overlap"][0]["range"] == (23, 52)
        assert docs[1].content[23:52] == "second sentence. And a third "

        # reconstruct the original document content from the split documents
        assert doc.content == merge_documents(docs)

    def test_to_dict(self):
        """
        Test the to_dict method of the DocumentSplitter class.
        """
        splitter = DocumentSplitter(split_by="word", split_length=10, split_overlap=2, split_threshold=5)
        serialized = splitter.to_dict()

        assert serialized["type"] == "haystack.components.preprocessors.document_splitter.DocumentSplitter"
        assert serialized["init_parameters"]["split_by"] == "word"
        assert serialized["init_parameters"]["split_length"] == 10
        assert serialized["init_parameters"]["split_overlap"] == 2
        assert serialized["init_parameters"]["split_threshold"] == 5
        assert serialized["init_parameters"]["skip_empty_documents"]
        assert "splitting_function" not in serialized["init_parameters"]

    def test_to_dict_with_splitting_function(self):
        """
        Test the to_dict method of the DocumentSplitter class when a custom splitting function is provided.
        """

        splitter = DocumentSplitter(split_by="function", splitting_function=custom_split)
        serialized = splitter.to_dict()

        assert serialized["type"] == "haystack.components.preprocessors.document_splitter.DocumentSplitter"
        assert serialized["init_parameters"]["split_by"] == "function"
        assert "splitting_function" in serialized["init_parameters"]
        assert serialized["init_parameters"]["skip_empty_documents"]
        assert callable(deserialize_callable(serialized["init_parameters"]["splitting_function"]))

    def test_from_dict(self):
        """
        Test the from_dict class method of the DocumentSplitter class.
        """
        data = {
            "type": "haystack.components.preprocessors.document_splitter.DocumentSplitter",
            "init_parameters": {
                "split_by": "word",
                "split_length": 10,
                "split_overlap": 2,
                "split_threshold": 5,
                "skip_empty_documents": False,
            },
        }
        splitter = DocumentSplitter.from_dict(data)

        assert splitter.split_by == "word"
        assert splitter.split_length == 10
        assert splitter.split_overlap == 2
        assert splitter.split_threshold == 5
        assert splitter.splitting_function is None
        assert splitter.skip_empty_documents is False

    def test_from_dict_with_splitting_function(self):
        """
        Test the from_dict class method of the DocumentSplitter class when a custom splitting function is provided.
        """

        data = {
            "type": "haystack.components.preprocessors.document_splitter.DocumentSplitter",
            "init_parameters": {"split_by": "function", "splitting_function": serialize_callable(custom_split)},
        }
        splitter = DocumentSplitter.from_dict(data)

        assert splitter.split_by == "function"
        assert callable(splitter.splitting_function)
        assert splitter.splitting_function("a.b.c") == ["a", "b", "c"]

    def test_roundtrip_serialization(self):
        """
        Test the round-trip serialization of the DocumentSplitter class.
        """
        original_splitter = DocumentSplitter(split_by="word", split_length=10, split_overlap=2, split_threshold=5)
        serialized = original_splitter.to_dict()
        deserialized_splitter = DocumentSplitter.from_dict(serialized)

        assert original_splitter.split_by == deserialized_splitter.split_by
        assert original_splitter.split_length == deserialized_splitter.split_length
        assert original_splitter.split_overlap == deserialized_splitter.split_overlap
        assert original_splitter.split_threshold == deserialized_splitter.split_threshold

    def test_roundtrip_serialization_with_splitting_function(self):
        """
        Test the round-trip serialization of the DocumentSplitter class when a custom splitting function is provided.
        """

        original_splitter = DocumentSplitter(split_by="function", splitting_function=custom_split)
        serialized = original_splitter.to_dict()
        deserialized_splitter = DocumentSplitter.from_dict(serialized)

        assert original_splitter.split_by == deserialized_splitter.split_by
        assert callable(deserialized_splitter.splitting_function)
        assert deserialized_splitter.splitting_function("a.b.c") == ["a", "b", "c"]

    def test_run_empty_document_with_skip_empty_documents_true(self):
        """
        Test if the component runs correctly with an empty document.
        """
        splitter = DocumentSplitter()
        doc = Document(content="")
        results = splitter.run([doc])
        assert results["documents"] == []

    def test_run_empty_document_with_skip_empty_documents_false(self):
        splitter = DocumentSplitter(skip_empty_documents=False)
        doc = Document(content="")
        results = splitter.run([doc])
        assert len(results["documents"]) == 1
        assert results["documents"][0].content == ""

    def test_run_document_only_whitespaces(self):
        """
        Test if the component runs correctly with a document containing only whitespaces.
        """
        splitter = DocumentSplitter()
        doc = Document(content="  ")
        results = splitter.run([doc])
        assert results["documents"][0].content == "  "


class TestSplittingNLTKSentenceSplitter:
    @pytest.mark.parametrize(
        "sentences, expected_num_sentences",
        [
            (["The sun set.", "Moonlight shimmered softly, wolves howled nearby, night enveloped everything."], 0),
            (["The sun set.", "It was a dark night ..."], 0),
            (["The sun set.", " The moon was full."], 1),
            (["The sun.", " The moon."], 1),  # Ignores the first sentence
            (["Sun", "Moon"], 1),  # Ignores the first sentence even if its inclusion would be < split_overlap
        ],
    )
    def test_number_of_sentences_to_keep(self, sentences: list[str], expected_num_sentences: int) -> None:
        num_sentences = DocumentSplitter._number_of_sentences_to_keep(
            sentences=sentences, split_overlap=2, overlap_word_budget=5
        )
        assert num_sentences == expected_num_sentences

    def test_number_of_sentences_to_keep_split_overlap_zero(self) -> None:
        sentences = [
            "Moonlight shimmered softly, wolves howled nearby, night enveloped everything.",
            " It was a dark night ...",
            " The moon was full.",
        ]
        num_sentences = DocumentSplitter._number_of_sentences_to_keep(
            sentences=sentences, split_overlap=0, overlap_word_budget=5
        )
        assert num_sentences == 0

    def test_sentence_overlap_stops_when_word_count_is_exact(self) -> None:
        # The last sentence is already exactly split_overlap words, so the sentence before it is not kept.
        text = "Alpha beta. Gamma delta. Epsilon zeta. Eta theta."
        splitter = DocumentSplitter(split_by="word", split_length=6, split_overlap=2, respect_sentence_boundary=True)
        documents = splitter.run(documents=[Document(content=text)])["documents"]
        assert [doc.content for doc in documents] == [
            "Alpha beta. Gamma delta. Epsilon zeta. ",
            "Epsilon zeta. Eta theta.",
        ]

    @pytest.mark.parametrize(
        "next_sentence, expected_second_chunk",
        [
            pytest.param("Night falls.", "Go. Cold rain. Night falls.", id="full-overlap"),
            pytest.param("Night falls quickly.", "Cold rain. Night falls quickly.", id="reduced-overlap"),
            pytest.param("We walk into the woods.", "We walk into the woods.", id="no-overlap"),
            pytest.param(
                "We walk into the woods together.", "We walk into the woods together.", id="long-sentence-kept-whole"
            ),
        ],
    )
    def test_sentence_overlap_respects_split_length(self, next_sentence: str, expected_second_chunk: str) -> None:
        first_chunk = "Blue sky. Go. Cold rain. "
        text = first_chunk + next_sentence
        splitter = DocumentSplitter(split_by="word", split_length=5, split_overlap=3, respect_sentence_boundary=True)
        documents = splitter.run(documents=[Document(content=text)])["documents"]
        assert [doc.content for doc in documents] == [first_chunk, expected_second_chunk]

    def test_run_split_by_sentence_1(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=2,
            split_overlap=0,
            split_threshold=0,
            language="en",
            use_split_rules=True,
            extend_abbreviations=True,
        )

        text = (
            "Moonlight shimmered softly, wolves howled nearby, night enveloped everything. It was a dark night ... "
            "The moon was full."
        )
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 2
        assert (
            documents[0].content == "Moonlight shimmered softly, wolves howled nearby, night enveloped "
            "everything. It was a dark night ... "
        )
        assert documents[1].content == "The moon was full."

    def test_run_split_by_sentence_2(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=1,
            split_overlap=0,
            split_threshold=0,
            language="en",
            use_split_rules=False,
            extend_abbreviations=True,
        )

        text = (
            "This is a test sentence with many many words that exceeds the split length and should not be repeated. "
            "This is another test sentence. (This is a third test sentence.) "
            "This is the last test sentence."
        )
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 4
        assert (
            documents[0].content
            == "This is a test sentence with many many words that exceeds the split length and should not be repeated. "
        )
        assert documents[0].meta["page_number"] == 1
        assert documents[0].meta["split_id"] == 0
        assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)
        assert documents[1].content == "This is another test sentence. "
        assert documents[1].meta["page_number"] == 1
        assert documents[1].meta["split_id"] == 1
        assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)
        assert documents[2].content == "(This is a third test sentence.) "
        assert documents[2].meta["page_number"] == 1
        assert documents[2].meta["split_id"] == 2
        assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)
        assert documents[3].content == "This is the last test sentence."
        assert documents[3].meta["page_number"] == 1
        assert documents[3].meta["split_id"] == 3
        assert documents[3].meta["split_idx_start"] == text.index(documents[3].content)

    def test_run_split_by_sentence_3(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=1,
            split_overlap=0,
            split_threshold=0,
            language="en",
            use_split_rules=True,
            extend_abbreviations=True,
        )
        text = "Sentence on page 1.\fSentence on page 2. \fSentence on page 3. \f\f Sentence on page 5."
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 4
        assert documents[0].content == "Sentence on page 1.\f"
        assert documents[0].meta["page_number"] == 1
        assert documents[0].meta["split_id"] == 0
        assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)
        assert documents[1].content == "Sentence on page 2. \f"
        assert documents[1].meta["page_number"] == 2
        assert documents[1].meta["split_id"] == 1
        assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)
        assert documents[2].content == "Sentence on page 3. \f\f "
        assert documents[2].meta["page_number"] == 3
        assert documents[2].meta["split_id"] == 2
        assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)
        assert documents[3].content == "Sentence on page 5."
        assert documents[3].meta["page_number"] == 5
        assert documents[3].meta["split_id"] == 3
        assert documents[3].meta["split_idx_start"] == text.index(documents[3].content)

    def test_run_split_by_sentence_4(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=2,
            split_overlap=1,
            split_threshold=0,
            language="en",
            use_split_rules=True,
            extend_abbreviations=True,
        )
        text = "Sentence on page 1.\fSentence on page 2. \fSentence on page 3. \f\f Sentence on page 5."
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 3
        assert documents[0].content == "Sentence on page 1.\fSentence on page 2. \f"
        assert documents[0].meta["page_number"] == 1
        assert documents[0].meta["split_id"] == 0
        assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)
        assert documents[1].content == "Sentence on page 2. \fSentence on page 3. \f\f "
        assert documents[1].meta["page_number"] == 2
        assert documents[1].meta["split_id"] == 1
        assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)
        assert documents[2].content == "Sentence on page 3. \f\f Sentence on page 5."
        assert documents[2].meta["page_number"] == 3
        assert documents[2].meta["split_id"] == 2
        assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)

    def test_run_split_by_sentence_quoted_text_keeps_offsets_aligned(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=1,
            split_overlap=0,
            split_threshold=0,
            language="en",
            use_split_rules=True,
            extend_abbreviations=True,
        )
        text = 'One. He said "Two." Three.'
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        rebuilt = ""
        for document in documents:
            assert document.content is not None
            start = document.meta["split_idx_start"]
            assert text[start : start + len(document.content)] == document.content
            rebuilt += document.content
        assert rebuilt == text

    @pytest.mark.parametrize("split_by", ["sentence", "word"])
    def test_run_keeps_trailing_whitespace_on_last_chunk(self, split_by: Literal["sentence", "word"]) -> None:
        splitter = DocumentSplitter(split_by=split_by, split_length=1, respect_sentence_boundary=split_by == "word")

        documents = splitter.run(documents=[Document(content="One. Two.\n\n")])["documents"]

        assert [doc.content for doc in documents] == ["One. ", "Two.\n\n"]

    @pytest.mark.parametrize(
        "split_by, split_length, split_overlap, respect_sentence_boundary",
        [("sentence", 2, 0, False), ("sentence", 2, 1, False), ("word", 12, 3, True)],
    )
    def test_run_preserves_offsets_and_pages_across_inter_sentence_gaps(
        self,
        split_by: Literal["sentence", "word"],
        split_length: int,
        split_overlap: int,
        respect_sentence_boundary: bool,
    ) -> None:
        text = (
            'prompt = """\n'
            "Extract content from the image.\n"
            "Return JSON.\n"
            '"""\n\n'
            "chat_generator = OpenAIResponsesChatGenerator().\n"
            "Second sentence after code.\n"
            ")\n\n"
            'Page one ends.\n"""\f'
            "Page two starts here.\n"
            "Final sentence on page two."
        )
        source_doc = Document(content=text)
        splitter = DocumentSplitter(
            split_by=split_by,
            split_length=split_length,
            split_overlap=split_overlap,
            respect_sentence_boundary=respect_sentence_boundary,
        )

        documents = splitter.run(documents=[source_doc])["documents"]

        assert len(documents) >= 3
        assert [doc.meta["split_id"] for doc in documents] == list(range(len(documents)))
        assert all(doc.meta["source_id"] == source_doc.id for doc in documents)
        assert documents[-1].meta["page_number"] == 2
        assert merge_documents(documents) == text
        for doc in documents:
            assert doc.content is not None
            start = doc.meta["split_idx_start"]
            assert text[start : start + len(doc.content)] == doc.content
            leading_breaks = len(doc.content) - len(doc.content.lstrip("\f"))
            assert doc.meta["page_number"] == 1 + text[: start + leading_breaks].count("\f")
        if split_overlap > 0:
            assert any(doc.meta["_split_overlap"] for doc in documents)

    def test_run_split_by_word_respect_sentence_boundary(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="word",
            split_length=3,
            split_overlap=0,
            split_threshold=0,
            language="en",
            respect_sentence_boundary=True,
        )
        text = (
            "Moonlight shimmered softly, wolves howled nearby, night enveloped everything. It was a dark night.\f"
            "The moon was full."
        )
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 3
        assert documents[0].content == "Moonlight shimmered softly, wolves howled nearby, night enveloped everything. "
        assert documents[0].meta["page_number"] == 1
        assert documents[0].meta["split_id"] == 0
        assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)
        assert documents[1].content == "It was a dark night.\f"
        assert documents[1].meta["page_number"] == 1
        assert documents[1].meta["split_id"] == 1
        assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)
        assert documents[2].content == "The moon was full."
        assert documents[2].meta["page_number"] == 2
        assert documents[2].meta["split_id"] == 2
        assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)

    def test_run_split_by_word_respect_sentence_boundary_no_repeats(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="word",
            split_length=13,
            split_overlap=3,
            split_threshold=0,
            language="en",
            respect_sentence_boundary=True,
            use_split_rules=False,
            extend_abbreviations=False,
        )
        text = (
            "This is a test sentence with many many words that exceeds the split length and should not be repeated. "
            "This is another test sentence. (This is a third test sentence.) "
            "This is the last test sentence."
        )
        documents = document_splitter.run([Document(content=text)])["documents"]
        assert len(documents) == 3
        assert (
            documents[0].content
            == "This is a test sentence with many many words that exceeds the split length and should not be repeated. "
        )
        assert documents[1].content is not None
        assert "This is a test sentence with many many words" not in documents[1].content
        assert documents[2].content is not None
        assert "This is a test sentence with many many words" not in documents[2].content

    def test_run_split_by_word_respect_sentence_boundary_with_split_overlap_and_page_breaks(self) -> None:
        document_splitter = DocumentSplitter(
            split_by="word",
            split_length=8,
            split_overlap=1,
            split_threshold=0,
            language="en",
            use_split_rules=True,
            extend_abbreviations=True,
            respect_sentence_boundary=True,
        )
        text = (
            "Sentence on page 1. Another on page 1.\fSentence on page 2. Another on page 2.\f"
            "Sentence on page 3. Another on page 3.\f\f Sentence on page 5."
        )
        documents = document_splitter.run(documents=[Document(content=text)])["documents"]

        assert len(documents) == 6
        assert documents[0].content == "Sentence on page 1. Another on page 1.\f"
        assert documents[0].meta["page_number"] == 1
        assert documents[0].meta["split_id"] == 0
        assert documents[0].meta["split_idx_start"] == text.index(documents[0].content)
        assert documents[1].content == "Another on page 1.\fSentence on page 2. "
        assert documents[1].meta["page_number"] == 1
        assert documents[1].meta["split_id"] == 1
        assert documents[1].meta["split_idx_start"] == text.index(documents[1].content)
        assert documents[2].content == "Sentence on page 2. Another on page 2.\f"
        assert documents[2].meta["page_number"] == 2
        assert documents[2].meta["split_id"] == 2
        assert documents[2].meta["split_idx_start"] == text.index(documents[2].content)
        assert documents[3].content == "Another on page 2.\fSentence on page 3. "
        assert documents[3].meta["page_number"] == 2
        assert documents[3].meta["split_id"] == 3
        assert documents[3].meta["split_idx_start"] == text.index(documents[3].content)
        assert documents[4].content == "Sentence on page 3. Another on page 3.\f\f "
        assert documents[4].meta["page_number"] == 3
        assert documents[4].meta["split_id"] == 4
        assert documents[4].meta["split_idx_start"] == text.index(documents[4].content)
        assert documents[5].content == "Another on page 3.\f\f Sentence on page 5."
        assert documents[5].meta["page_number"] == 3
        assert documents[5].meta["split_id"] == 5
        assert documents[5].meta["split_idx_start"] == text.index(documents[5].content)

    def test_respect_sentence_boundary_checks(self):
        # this combination triggers the warning
        splitter = DocumentSplitter(split_by="sentence", split_length=10, respect_sentence_boundary=True)
        assert splitter.respect_sentence_boundary is False

    def test_sentence_serialization(self):
        """Test serialization with NLTK sentence splitting configuration and using non-default values"""
        splitter = DocumentSplitter(
            split_by="sentence",
            language="de",
            use_split_rules=False,
            extend_abbreviations=False,
            respect_sentence_boundary=False,
        )
        serialized = splitter.to_dict()
        deserialized = DocumentSplitter.from_dict(serialized)

        assert deserialized.split_by == "sentence"
        assert hasattr(deserialized, "sentence_splitter")
        assert deserialized.language == "de"
        assert deserialized.use_split_rules is False
        assert deserialized.extend_abbreviations is False
        assert deserialized.respect_sentence_boundary is False

    def test_nltk_serialization_roundtrip(self):
        """Test complete serialization roundtrip with actual document splitting"""
        splitter = DocumentSplitter(
            split_by="sentence",
            language="de",
            use_split_rules=False,
            extend_abbreviations=False,
            respect_sentence_boundary=False,
        )
        serialized = splitter.to_dict()
        deserialized_splitter = DocumentSplitter.from_dict(serialized)
        assert splitter.split_by == deserialized_splitter.split_by

    def test_respect_sentence_boundary_serialization(self):
        """Test serialization with respect_sentence_boundary option"""
        splitter = DocumentSplitter(split_by="word", respect_sentence_boundary=True, language="de")
        serialized = splitter.to_dict()
        deserialized = DocumentSplitter.from_dict(serialized)

        assert deserialized.respect_sentence_boundary is True
        assert hasattr(deserialized, "sentence_splitter")
        assert deserialized.language == "de"

    def test_duplicate_pages_get_different_doc_id(self):
        splitter = DocumentSplitter(split_by="page", split_length=1)
        doc1 = Document(content="This is some text.\fThis is some text.\fThis is some text.\fThis is some text.")
        result = splitter.run(documents=[doc1])

        assert len({doc.id for doc in result["documents"]}) == 4


@pytest.fixture
def mock_tiktoken_tokenizer():
    def mock_decode_with_offsets(tokens: list[str]) -> tuple[str, list[int]]:
        full_text = "".join(tokens)
        offsets: list[int] = []
        idx = 0
        for tok in tokens:
            offsets.append(idx)
            idx += len(tok)
        return full_text, offsets

    mock_tokenizer = Mock()
    mock_tokenizer.encode_ordinary.side_effect = lambda text: [
        f" {w}" if i > 0 else w for i, w in enumerate(text.split())
    ]
    mock_tokenizer.decode_with_offsets.side_effect = mock_decode_with_offsets
    return mock_tokenizer


class TestSplittingByToken:
    """Unit tests for split_by="token" mode that do not require external network access."""

    def test_init(self):
        splitter = DocumentSplitter(
            split_by="token", split_length=50, split_overlap=10, tokenizer_encoding="cl100k_base"
        )
        assert splitter.split_by == "token"
        assert splitter.split_length == 50
        assert splitter.split_overlap == 10
        assert splitter.tokenizer_encoding == "cl100k_base"
        assert splitter._tiktoken_tokenizer is None

    def test_warm_up_is_idempotent(self, monkeypatch):
        import haystack.components.preprocessors.document_splitter as mod

        sentinel = Mock()
        get_encoding = Mock(return_value=sentinel)
        monkeypatch.setattr(mod.tiktoken, "get_encoding", get_encoding)

        splitter = DocumentSplitter(split_by="token", split_length=10)
        splitter.warm_up()
        splitter.warm_up()

        assert get_encoding.call_count == 1
        assert splitter._tiktoken_tokenizer is sentinel

    def test_to_dict(self):
        splitter = DocumentSplitter(
            split_by="token", split_length=100, split_overlap=20, tokenizer_encoding="cl100k_base"
        )
        serialized = splitter.to_dict()
        assert serialized["type"] == "haystack.components.preprocessors.document_splitter.DocumentSplitter"
        assert serialized["init_parameters"]["split_by"] == "token"
        assert serialized["init_parameters"]["split_length"] == 100
        assert serialized["init_parameters"]["split_overlap"] == 20
        assert serialized["init_parameters"]["tokenizer_encoding"] == "cl100k_base"

    def test_from_dict(self):
        data = {
            "type": "haystack.components.preprocessors.document_splitter.DocumentSplitter",
            "init_parameters": {
                "split_by": "token",
                "split_length": 100,
                "split_overlap": 20,
                "tokenizer_encoding": "cl100k_base",
            },
        }
        splitter = DocumentSplitter.from_dict(data)
        assert splitter.split_by == "token"
        assert splitter.split_length == 100
        assert splitter.split_overlap == 20
        assert splitter.tokenizer_encoding == "cl100k_base"

    @pytest.mark.parametrize(
        "split_length,split_overlap,split_threshold,content,expected_splits",
        [
            pytest.param(
                3, 1, 0, "t1 t2 t3 t4", ["t1 t2 t3", " t3 t4"], id="four-tokens-create-two-overlapping-chunks"
            ),
            pytest.param(3, 1, 3, "t1 t2 t3 t4", ["t1 t2 t3 t4"], id="final-chunk-below-threshold-is-merged"),
            pytest.param(10, 0, 5, "t1 t2", ["t1 t2"], id="short-document-without-overlap-creates-one-chunk"),
            pytest.param(3, 1, 0, "t1 t2 t3", ["t1 t2 t3"], id="exact-fit-does-not-create-overlap-only-chunk"),
            pytest.param(5, 4, 0, "t1 t2 t3", ["t1 t2 t3"], id="short-document-with-overlap-creates-one-chunk"),
            pytest.param(
                3,
                2,
                0,
                "t1 t2 t3 t4",
                ["t1 t2 t3", " t2 t3 t4"],
                id="partial-final-chunk-does-not-create-overlap-only-chunks",
            ),
        ],
    )
    def test_split_by_token_mock(
        self, mock_tiktoken_tokenizer, split_length, split_overlap, split_threshold, content, expected_splits
    ):
        splitter = DocumentSplitter(
            split_by="token", split_length=split_length, split_overlap=split_overlap, split_threshold=split_threshold
        )
        splitter._tiktoken_tokenizer = mock_tiktoken_tokenizer
        doc = Document(content=content)
        docs = splitter._split_by_token(doc)
        assert [d.content for d in docs] == expected_splits

    @pytest.mark.parametrize("skip_empty_documents,expected_count", [(True, 0), (False, 1)])
    def test_split_by_token_skip_empty_documents_mock(self, skip_empty_documents, expected_count):
        mock_tokenizer = Mock()
        mock_tokenizer.encode_ordinary.return_value = []

        splitter = DocumentSplitter(split_by="token", split_length=5, skip_empty_documents=skip_empty_documents)
        splitter._tiktoken_tokenizer = mock_tokenizer

        doc = Document(content="")
        docs = splitter._split_by_token(doc)
        assert len(docs) == expected_count
        if not skip_empty_documents:
            assert docs[0].content == ""
            assert docs[0].meta["source_id"] == doc.id
            assert docs[0].meta["split_id"] == 0
            assert docs[0].meta["page_number"] == 1

    @staticmethod
    def _mock_tokenizer_with_shared_offsets(text: str) -> Mock:
        """
        Build a tokenizer where the first character spans three tokens.

        The three tokens share the same offsets, like the tokens of an emoji, so the windows that hold only
        some of them decode to no text.
        """
        tokenizer = Mock()
        tokenizer.encode_ordinary.return_value = list(range(len(text) + 2))
        offsets = [0, 0, 0, *range(1, len(text))]
        tokenizer.decode_with_offsets.return_value = (text, offsets)
        return tokenizer

    def test_split_by_token_skips_windows_without_text(self):
        splitter = DocumentSplitter(split_by="token", split_length=1)
        splitter._tiktoken_tokenizer = self._mock_tokenizer_with_shared_offsets("abc")

        docs = splitter._split_by_token(Document(content="abc"))

        assert [d.content for d in docs] == ["a", "b", "c"]
        assert [d.meta["split_id"] for d in docs] == [0, 1, 2]
        assert [d.meta["split_idx_start"] for d in docs] == [0, 1, 2]

    def test_split_by_token_keeps_windows_without_text_when_not_skipping(self):
        splitter = DocumentSplitter(split_by="token", split_length=1, skip_empty_documents=False)
        splitter._tiktoken_tokenizer = self._mock_tokenizer_with_shared_offsets("abc")

        docs = splitter._split_by_token(Document(content="abc"))

        assert [d.content for d in docs] == ["", "", "a", "b", "c"]


@pytest.mark.integration
class TestSplittingByTokenIntegration:
    """Integration tests for split_by="token" mode requiring real tiktoken."""

    @pytest.mark.parametrize("encoding", ["o200k_base", "cl100k_base"])
    @pytest.mark.parametrize("split_overlap", [0, 2])
    def test_special_token_strings_are_split_as_literal_text(self, encoding, split_overlap):
        splitter = DocumentSplitter(
            split_by="token", split_length=5, split_overlap=split_overlap, tokenizer_encoding=encoding
        )
        text = (
            "The manual documents <|endoftext|> as a literal marker.\f"
            "A second example includes <|fim_suffix|> in the source."
        )
        source = Document(content=text)

        chunks = splitter.run(documents=[source])["documents"]

        assert len(chunks) > 1
        assert merge_documents(chunks) == text
        assert splitter._tiktoken_tokenizer is not None
        for split_id, chunk in enumerate(chunks):
            assert chunk.content is not None
            assert len(splitter._tiktoken_tokenizer.encode_ordinary(chunk.content)) <= 5
            assert chunk.meta["source_id"] == source.id
            assert chunk.meta["split_id"] == split_id
            start = chunk.meta["split_idx_start"]
            assert text[start : start + len(chunk.content)] == chunk.content
            # page_number is the page the chunk's text starts on, so breaks it opens with count toward it
            leading_breaks = len(chunk.content) - len(chunk.content.lstrip("\f"))
            assert chunk.meta["page_number"] == 1 + text[: start + leading_breaks].count("\f")

    def test_basic_chunking(self):
        splitter = DocumentSplitter(split_by="token", split_length=5, split_overlap=0)
        doc = Document(content="one two three four five six seven eight nine ten")
        result = splitter.run(documents=[doc])["documents"]
        assert len(result) > 1
        assert splitter._tiktoken_tokenizer is not None
        for chunk in result:
            assert chunk.content is not None
            tokens = splitter._tiktoken_tokenizer.encode(chunk.content)
            assert len(tokens) <= 5

    def test_custom_encoding(self):
        splitter = DocumentSplitter(split_by="token", split_length=5, tokenizer_encoding="cl100k_base")
        doc = Document(content="one two three four five six seven eight")
        result = splitter.run(documents=[doc])["documents"]
        assert len(result) > 0
        assert splitter.tokenizer_encoding == "cl100k_base"

    def test_pipeline_integration(self):
        from haystack import Pipeline

        pipeline = Pipeline()
        pipeline.add_component("splitter", DocumentSplitter(split_by="token", split_length=10, split_overlap=2))
        doc = Document(content="Haystack is an open source framework for building search and LLM applications.")
        result = pipeline.run({"splitter": {"documents": [doc]}})
        assert len(result["splitter"]["documents"]) > 0

    def test_add_split_overlap_information_token(self):
        splitter = DocumentSplitter(split_by="token", split_length=10, split_overlap=3)
        text = "This is a text with some words. There is a second sentence. And a third sentence."
        doc = Document(content=text)
        docs = splitter.run(documents=[doc])["documents"]

        assert len(docs) > 1
        for i in range(len(docs)):
            if i > 0:
                assert len(docs[i].meta["_split_overlap"]) >= 1
                # Overlap between docs[i-1] and docs[i]
                prev_overlap = docs[i - 1].meta["_split_overlap"]
                curr_overlap = docs[i].meta["_split_overlap"]
                assert any(entry["doc_id"] == docs[i].id for entry in prev_overlap)
                assert any(entry["doc_id"] == docs[i - 1].id for entry in curr_overlap)

        # Reconstruct the original document content from the split documents
        assert doc.content == merge_documents(docs)

    def test_unicode_and_emojis_no_corruption(self):
        splitter = DocumentSplitter(split_by="token", split_length=3, split_overlap=1)
        doc = Document(content="I love 🍕 and 🍣 so much! 🌍🚀")
        result = splitter.run(documents=[doc])["documents"]
        assert len(result) > 1
        for chunk in result:
            assert chunk.content is not None
            assert "\ufffd" not in chunk.content
        assert doc.content == merge_documents(result)

    def test_add_page_number_to_metadata_with_no_overlap_token_split(self):
        splitter = DocumentSplitter(split_by="token", split_length=5, split_overlap=0)
        text = "one two three four five\fsix seven eight nine ten\feleven twelve thirteen fourteen fifteen"
        doc = Document(content=text)
        docs = splitter.run(documents=[doc])["documents"]
        assert len(docs) > 1
        assert docs[0].meta["page_number"] == 1
        for d in docs:
            assert d.content is not None
            leading_breaks = len(d.content) - len(d.content.lstrip("\f"))
            expected_page = 1 + text[: d.meta["split_idx_start"] + leading_breaks].count("\f")
            assert d.meta["page_number"] == expected_page
        assert docs[-1].meta["page_number"] == 3

    def test_add_page_number_to_metadata_with_overlap_token_split(self):
        splitter = DocumentSplitter(split_by="token", split_length=5, split_overlap=2)
        text = "one two three four five\fsix seven eight nine ten\feleven twelve thirteen fourteen fifteen"
        doc = Document(content=text)
        docs = splitter.run(documents=[doc])["documents"]
        assert len(docs) > 1
        for d in docs:
            assert d.content is not None
            leading_breaks = len(d.content) - len(d.content.lstrip("\f"))
            expected_page = 1 + text[: d.meta["split_idx_start"] + leading_breaks].count("\f")
            assert d.meta["page_number"] == expected_page
        assert docs[-1].meta["page_number"] == 3

    @pytest.mark.parametrize(("split_length", "split_overlap"), [(1, 0), (2, 1)])
    def test_character_spanning_several_tokens_does_not_produce_empty_documents(self, split_length, split_overlap):
        splitter = DocumentSplitter(
            split_by="token", split_length=split_length, split_overlap=split_overlap, tokenizer_encoding="cl100k_base"
        )
        text = "🍕🍣🚀"
        source = Document(content=text)

        chunks = splitter.run(documents=[source])["documents"]

        assert chunks
        for chunk in chunks:
            assert chunk.content
            assert chunk.meta["source_id"] == source.id
        if split_overlap == 0:
            assert [chunk.content for chunk in chunks] == ["🍕", "🍣", "🚀"]
            assert "".join(chunk.content for chunk in chunks) == text
