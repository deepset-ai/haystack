# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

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

    assert result == {"documents": [first, other]}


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
    assert DocumentContentDeduplicator().run(documents=[]) == {"documents": []}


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
