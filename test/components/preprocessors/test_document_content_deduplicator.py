# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

import pytest

from haystack import Document, Pipeline
from haystack.components.preprocessors import DocumentContentDeduplicator
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import ByteStream


def test_removes_documents_with_same_content_and_different_ids() -> None:
    first = Document(id="1", content="same", meta={"source": "a"})
    second = Document(id="2", content="same", meta={"source": "b"})
    other = Document(id="3", content="other")

    result = DocumentContentDeduplicator().run(documents=[first, second, other])

    assert result == {"documents": [first, other], "duplicates": [second]}


@pytest.mark.parametrize("variant", ["a  b c", " a b c ", "a\nb\tc", "a\r\n\r\nb c", "a\u00a0b c", "a b c\f"])
def test_normalizes_whitespace(variant: str) -> None:
    original = Document(content="a b c")

    result = DocumentContentDeduplicator().run(documents=[original, Document(content=variant)])

    assert result["documents"] == [original]


def test_does_not_merge_words() -> None:
    documents = [Document(content="now here"), Document(content="nowhere")]

    assert DocumentContentDeduplicator().run(documents=documents)["documents"] == documents


@pytest.mark.parametrize("first, second", [("Hello World", "hello WORLD"), ("STRASSE", "straße")])
def test_ignore_case(first: str, second: str) -> None:
    documents = [Document(content=first), Document(content=second)]

    assert DocumentContentDeduplicator().run(documents=documents)["documents"] == documents
    assert DocumentContentDeduplicator(ignore_case=True).run(documents=documents)["documents"] == documents[:1]


@pytest.mark.parametrize(
    "scores, kept",
    [
        ([0.1, 0.9, 0.5], 1),
        ([None, 0.0], 1),
        ([None, -3.0], 1),
        ([float("nan"), 0.9], 1),
        ([0.5, None], 0),
        ([0.5, 0.5], 0),
        ([None, None], 0),
    ],
)
def test_keeps_highest_score_otherwise_first(scores: list[float | None], kept: int) -> None:
    documents = [Document(id=str(i), content="same", score=score) for i, score in enumerate(scores)]

    result = DocumentContentDeduplicator().run(documents=documents)

    assert result["documents"] == [documents[kept]]


def test_kept_document_takes_position_of_first_occurrence() -> None:
    low = Document(content="a", score=0.2)
    middle = Document(content="b", score=0.5)
    high = Document(content="a", score=0.9)

    result = DocumentContentDeduplicator().run(documents=[low, middle, high])

    assert result["documents"] == [high, middle]


@pytest.mark.parametrize("content", [None, "", "   \n\t"])
def test_keeps_all_documents_without_text(content: str | None) -> None:
    documents = [
        Document(content=content, meta={"n": 1}),
        Document(content=content, meta={"n": 2}),
        Document(content=content, meta={"n": 2}),
        Document(blob=ByteStream(b"image")),
    ]

    assert DocumentContentDeduplicator().run(documents=documents)["documents"] == documents


def test_empty_input() -> None:
    assert DocumentContentDeduplicator().run(documents=[]) == {"documents": [], "duplicates": []}


def test_does_not_modify_input() -> None:
    documents = [Document(content=" A  b ", score=0.1), Document(content="a b", score=0.2)]
    original = deepcopy(documents)

    DocumentContentDeduplicator(ignore_case=True).run(documents=documents)

    assert documents == original


@pytest.mark.parametrize("ignore_case", [False, True])
def test_serialization_round_trip(ignore_case: bool) -> None:
    component = DocumentContentDeduplicator(ignore_case=ignore_case)

    restored = component_from_dict(
        DocumentContentDeduplicator, component_to_dict(component, "deduplicator"), "deduplicator"
    )

    assert restored.ignore_case is ignore_case


def test_run_in_pipeline() -> None:
    pipeline = Pipeline()
    pipeline.add_component("deduplicator", DocumentContentDeduplicator())

    result = pipeline.run({"deduplicator": {"documents": [Document(content="x"), Document(content="x ")]}})

    assert [doc.content for doc in result["deduplicator"]["documents"]] == ["x"]


def texts(result: dict[str, list[Document]]) -> list[str | None]:
    return [document.content for document in result["documents"]]


def run(component: DocumentContentDeduplicator, *contents: str) -> list[str | None]:
    return texts(component.run(documents=[Document(content=content) for content in contents]))


@pytest.mark.parametrize("threshold", [0, -0.5, 1.01, True, float("nan"), "0.5"])
def test_invalid_similarity_threshold(threshold: Any) -> None:
    with pytest.raises(ValueError, match="similarity_threshold"):
        DocumentContentDeduplicator(similarity_threshold=threshold)


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_invalid_shingle_size(size: Any) -> None:
    with pytest.raises(ValueError, match="shingle_size"):
        DocumentContentDeduplicator(shingle_size=size)


def test_invalid_keep() -> None:
    with pytest.raises(ValueError, match="keep must be one of"):
        DocumentContentDeduplicator(keep="random")  # type: ignore[arg-type]


def test_ignore_punctuation_keeps_symbols() -> None:
    component = DocumentContentDeduplicator(ignore_punctuation=True)
    assert run(component, "Hello, world!", "Hello world") == ["Hello, world!"]
    assert run(component, "C++", "C") == ["C++", "C"]


def test_text_made_only_of_punctuation_is_kept() -> None:
    assert run(DocumentContentDeduplicator(ignore_punctuation=True), "...", "!!!") == ["...", "!!!"]


def test_normalize_unicode() -> None:
    ligature, plain = "e\ufb03cient", "efficient"
    assert run(DocumentContentDeduplicator(), ligature, plain) == [ligature, plain]
    assert run(DocumentContentDeduplicator(normalize_unicode=True), ligature, plain) == [ligature]


BASE = "the quick brown fox jumps over the lazy dog near the river bank today"


@pytest.mark.parametrize("threshold, expected_count", [(0.7, 1), (0.95, 2)])
def test_near_duplicates(threshold: float, expected_count: int) -> None:
    component = DocumentContentDeduplicator(similarity_threshold=threshold)
    assert len(run(component, BASE, BASE.replace("today", "tonight"))) == expected_count


def test_unrelated_texts_are_not_near_duplicates() -> None:
    component = DocumentContentDeduplicator(similarity_threshold=0.1)
    assert len(run(component, BASE, "an entirely different sentence about databases")) == 2


def test_short_texts_form_a_single_shingle() -> None:
    component = DocumentContentDeduplicator(similarity_threshold=0.5, shingle_size=5)
    assert run(component, "two words", "two words", "other words") == ["two words", "other words"]


def test_near_duplicate_joins_the_most_similar_group() -> None:
    first = "a b c d"
    second = "a b x y"
    candidate = "a b x y z"
    component = DocumentContentDeduplicator(similarity_threshold=0.2, shingle_size=1, keep="longest")
    assert run(DocumentContentDeduplicator(similarity_threshold=0.6, shingle_size=1), first, second, candidate) == [
        first,
        second,
    ]
    assert len(run(component, first, second, candidate)) == 1


def test_exact_copy_of_a_near_duplicate_stays_in_its_group() -> None:
    near = BASE.replace("today", "tonight")
    result = DocumentContentDeduplicator(similarity_threshold=0.7).run(
        documents=[Document(id="1", content=BASE), Document(id="2", content=near), Document(id="3", content=near)]
    )
    assert [document.id for document in result["documents"]] == ["1"]
    assert [document.id for document in result["duplicates"]] == ["2", "3"]


@pytest.mark.parametrize("keep, kept_id", [("first", "1"), ("last", "3"), ("longest", "2"), ("highest_score", "3")])
def test_keep_strategies(keep: Any, kept_id: str) -> None:
    documents = [
        Document(id="1", content="a b", score=0.1),
        Document(id="2", content="a     b", score=0.2),
        Document(id="3", content="a  b", score=0.9),
    ]
    result = DocumentContentDeduplicator(keep=keep).run(documents=documents)
    assert [document.id for document in result["documents"]] == [kept_id]


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_group_by(threshold: float | None) -> None:
    documents = [
        Document(id="1", content="same", meta={"file": "a"}),
        Document(id="2", content="same", meta={"file": "b"}),
        Document(id="3", content="same", meta={"file": "a"}),
        Document(id="4", content="same"),
    ]
    result = DocumentContentDeduplicator(group_by="file", similarity_threshold=threshold).run(documents=documents)
    assert [document.id for document in result["documents"]] == ["1", "2", "4"]


def test_group_by_unhashable_value() -> None:
    documents = [Document(id=str(i), content="same", meta={"tags": ["a", "b"]}) for i in range(2)]
    result = DocumentContentDeduplicator(group_by="tags").run(documents=documents)
    assert len(result["documents"]) == 1


def test_merge_metadata() -> None:
    first = Document(id="1", content="same", meta={"page": 1})
    second = Document(id="2", content="same", meta={"page": 2, "author": "x"})

    result = DocumentContentDeduplicator(merge_metadata=True).run(documents=[first, second])

    kept = result["documents"][0]
    assert kept.id == "1"
    assert kept.meta == {"page": 1, "author": "x", "duplicate_ids": ["2"]}
    assert first.meta == {"page": 1}


def test_merge_metadata_extends_previous_duplicate_ids() -> None:
    first = Document(id="1", content="same", meta={"duplicate_ids": ["0"]})

    result = DocumentContentDeduplicator(merge_metadata=True).run(documents=[first, Document(id="2", content="same")])

    assert result["documents"][0].meta["duplicate_ids"] == ["0", "2"]
    assert first.meta["duplicate_ids"] == ["0"]


def test_serialization_of_all_options() -> None:
    options = {
        "ignore_case": True,
        "ignore_punctuation": True,
        "normalize_unicode": True,
        "similarity_threshold": 0.8,
        "shingle_size": 2,
        "keep": "last",
        "group_by": "file_path",
        "merge_metadata": True,
    }
    data = component_to_dict(DocumentContentDeduplicator(**options), "deduplicator")  # type: ignore[arg-type]
    restored = component_from_dict(DocumentContentDeduplicator, data, "deduplicator")
    assert {name: getattr(restored, name) for name in options} == options
