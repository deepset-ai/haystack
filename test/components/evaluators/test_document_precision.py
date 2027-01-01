# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Any

import pytest

from haystack import Pipeline
from haystack.components.evaluators import DocumentPrecisionEvaluator
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import Document


def docs(*contents: str | None) -> list[Document]:
    return [Document(content=content) for content in contents]


def test_init_defaults() -> None:
    evaluator = DocumentPrecisionEvaluator()
    assert evaluator.document_comparison_field == "content"
    assert evaluator.top_k is None


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "3"])
def test_init_with_invalid_top_k(top_k: Any) -> None:
    with pytest.raises(ValueError, match="top_k must be a positive integer or None"):
        DocumentPrecisionEvaluator(top_k=top_k)


def test_run_scores_each_question_and_averages_them() -> None:
    evaluator = DocumentPrecisionEvaluator()
    result = evaluator.run(
        ground_truth_documents=[docs("a"), docs("b", "c"), docs("d")],
        retrieved_documents=[docs("a"), docs("b", "x", "y", "c"), docs("x", "y")],
    )
    assert result["score"] == 0.5
    assert result["individual_scores"] == [1.0, 0.5, 0.0]


@pytest.mark.parametrize("top_k, expected", [(1, 0.0), (2, 0.5), (4, 0.5), (10, 0.5)])
def test_run_with_top_k(top_k: int, expected: float) -> None:
    evaluator = DocumentPrecisionEvaluator(top_k=top_k)
    result = evaluator.run(ground_truth_documents=[docs("a", "b")], retrieved_documents=[docs("x", "a", "y", "b")])
    assert result["score"] == expected
    assert result["individual_scores"] == [expected]


def test_run_divides_by_retrieved_count_when_fewer_than_top_k() -> None:
    evaluator = DocumentPrecisionEvaluator(top_k=5)
    result = evaluator.run(ground_truth_documents=[docs("a")], retrieved_documents=[docs("a", "x")])
    assert result["individual_scores"] == [0.5]


def test_run_counts_every_repeated_retrieved_document() -> None:
    evaluator = DocumentPrecisionEvaluator()
    result = evaluator.run(ground_truth_documents=[docs("a", "a")], retrieved_documents=[docs("a", "a", "x", "x")])
    assert result["individual_scores"] == [0.5]


@pytest.mark.parametrize("missing", [None, ""])
def test_run_counts_documents_without_value_as_not_relevant(missing: str | None) -> None:
    evaluator = DocumentPrecisionEvaluator()
    result = evaluator.run(ground_truth_documents=[docs("a", missing)], retrieved_documents=[docs("a", missing)])
    assert result["individual_scores"] == [0.5]


@pytest.mark.parametrize(
    "truths, retrieved, message",
    [
        ([], docs("a"), "no ground truth documents"),
        (docs(None, ""), docs("a"), "no ground truth documents"),
        (docs("a"), [], "no retrieved documents"),
        (docs("a"), docs(None, ""), "no retrieved documents"),
    ],
)
def test_run_scores_zero_and_warns_when_a_side_is_empty(
    truths: list[Document], retrieved: list[Document], message: str, caplog: pytest.LogCaptureFixture
) -> None:
    evaluator = DocumentPrecisionEvaluator()
    with caplog.at_level(logging.WARNING):
        result = evaluator.run(ground_truth_documents=[truths], retrieved_documents=[retrieved])
    assert result["score"] == 0.0
    assert result["individual_scores"] == [0.0]
    assert message in caplog.text


def test_run_with_id_comparison() -> None:
    evaluator = DocumentPrecisionEvaluator(document_comparison_field="id")
    result = evaluator.run(
        ground_truth_documents=[[Document(id="1", content="foo")]],
        retrieved_documents=[[Document(id="1", content="different"), Document(id="2", content="foo")]],
    )
    assert result["individual_scores"] == [0.5]


@pytest.mark.parametrize(
    "field, truth_meta, matching_meta, other_meta",
    [
        ("meta.file_id", {"file_id": "a"}, {"file_id": "a"}, {"file_id": "b"}),
        ("meta.source.url", {"source": {"url": "u"}}, {"source": {"url": "u"}}, {"source": "u"}),
        ("meta.ids", {"ids": ["a", "b"]}, {"ids": ["a", "b"]}, {"ids": ["b", "a"]}),
        ("meta.page", {"page": 0}, {"page": 0}, {}),
    ],
)
def test_run_with_meta_comparison(
    field: str, truth_meta: dict[str, Any], matching_meta: dict[str, Any], other_meta: dict[str, Any]
) -> None:
    evaluator = DocumentPrecisionEvaluator(document_comparison_field=field)
    result = evaluator.run(
        ground_truth_documents=[[Document(meta=truth_meta)]],
        retrieved_documents=[[Document(meta=matching_meta), Document(meta=other_meta)]],
    )
    assert result["individual_scores"] == [0.5]


def test_run_with_unsupported_comparison_field() -> None:
    evaluator = DocumentPrecisionEvaluator(document_comparison_field="score")
    with pytest.raises(ValueError, match="Unsupported document_comparison_field: 'score'"):
        evaluator.run(ground_truth_documents=[docs("a")], retrieved_documents=[docs("a")])


@pytest.mark.parametrize(
    "truths, retrieved, message",
    [([], [], "must be provided"), ([[]], [], "must be provided"), ([[], []], [[]], "must be the same")],
)
def test_run_with_invalid_input_lengths(truths: list, retrieved: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DocumentPrecisionEvaluator().run(ground_truth_documents=truths, retrieved_documents=retrieved)


def test_serialization_round_trip() -> None:
    evaluator = DocumentPrecisionEvaluator(document_comparison_field="meta.file_id", top_k=3)
    restored = component_from_dict(DocumentPrecisionEvaluator, component_to_dict(evaluator, "evaluator"), "evaluator")
    assert restored.document_comparison_field == "meta.file_id"
    assert restored.top_k == 3


def test_run_in_pipeline() -> None:
    pipeline = Pipeline()
    pipeline.add_component("evaluator", DocumentPrecisionEvaluator(top_k=1))
    result = pipeline.run(
        {"evaluator": {"ground_truth_documents": [docs("a")], "retrieved_documents": [docs("a", "x")]}}
    )
    assert result["evaluator"]["score"] == 1.0
    assert result["evaluator"]["individual_scores"] == [1.0]


@pytest.mark.parametrize("cutoffs", [[0], [-1], [1.5], [True]])
def test_invalid_cutoffs(cutoffs: list) -> None:
    with pytest.raises(ValueError, match="cutoffs"):
        DocumentPrecisionEvaluator(cutoffs=cutoffs)


def test_invalid_duplicate_policy() -> None:
    with pytest.raises(ValueError, match="duplicate_policy"):
        DocumentPrecisionEvaluator(duplicate_policy="merge")  # type: ignore[arg-type]


def test_cutoffs_are_sorted_and_unique() -> None:
    assert DocumentPrecisionEvaluator(cutoffs=[5, 1, 5]).cutoffs == [1, 5]


def test_scores_at_several_cutoffs() -> None:
    evaluator = DocumentPrecisionEvaluator(cutoffs=[1, 2, 10])
    result = evaluator.run(
        ground_truth_documents=[docs("a"), docs("b")], retrieved_documents=[docs("a", "x"), docs("x", "b")]
    )
    assert result["individual_scores_at_k"] == {1: [1.0, 0.0], 2: [0.5, 0.5], 10: [0.5, 0.5]}
    assert result["scores_at_k"] == {1: 0.5, 2: 0.5, 10: 0.5}


def test_without_cutoffs_the_outputs_are_empty() -> None:
    result = DocumentPrecisionEvaluator().run(ground_truth_documents=[docs("a")], retrieved_documents=[docs("a")])
    assert result["scores_at_k"] == {}
    assert result["individual_scores_at_k"] == {}


def test_details_are_limited_to_top_k() -> None:
    result = DocumentPrecisionEvaluator(top_k=3).run(
        ground_truth_documents=[docs("a", "b")], retrieved_documents=[docs("x", "a", "b", "a")]
    )
    assert result["details"] == [
        {
            "precision": 2 / 3,
            "retrieved_count": 3,
            "relevant_retrieved_count": 2,
            "relevant_ranks": [2, 3],
            "first_relevant_rank": 2,
        }
    ]


def test_details_without_retrieved_documents() -> None:
    result = DocumentPrecisionEvaluator().run(ground_truth_documents=[docs("a")], retrieved_documents=[[]])
    assert result["score"] == 0.0
    assert result["details"][0]["first_relevant_rank"] is None


def test_skip_duplicates_before_the_cutoff() -> None:
    truth, retrieved = [docs("a", "b")], [docs("a", "a", "b")]
    assert DocumentPrecisionEvaluator(top_k=2).run(truth, retrieved)["score"] == 1.0
    retrieved = [docs("x", "x", "a")]
    assert DocumentPrecisionEvaluator(top_k=2).run(truth, retrieved)["score"] == 0.0
    assert DocumentPrecisionEvaluator(top_k=2, duplicate_policy="skip").run(truth, retrieved)["score"] == 0.5


def test_skip_keeps_documents_without_value() -> None:
    retrieved = [[Document(content=None), Document(content=""), *docs("a")]]
    result = DocumentPrecisionEvaluator(duplicate_policy="skip").run([docs("a")], retrieved)
    assert result["details"][0]["retrieved_count"] == 3


def test_normalize_text() -> None:
    truth, retrieved = [docs("The  Eiffel Tower")], [docs("the eiffel\ntower")]
    assert DocumentPrecisionEvaluator().run(truth, retrieved)["score"] == 0.0
    assert DocumentPrecisionEvaluator(normalize_text=True).run(truth, retrieved)["score"] == 1.0


def test_serialization_of_options() -> None:
    evaluator = DocumentPrecisionEvaluator(cutoffs=[3], duplicate_policy="skip", normalize_text=True)
    restored = component_from_dict(DocumentPrecisionEvaluator, component_to_dict(evaluator, "evaluator"), "evaluator")
    assert restored.cutoffs == [3]
    assert restored.duplicate_policy == "skip"
    assert restored.normalize_text is True
