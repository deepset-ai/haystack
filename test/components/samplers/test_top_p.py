# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import random
from typing import Any

import pytest

from haystack import Document
from haystack.components.samplers.top_p import TopPSampler


@pytest.fixture
def documents_with_score_field() -> list[Document]:
    return [
        Document(content="Sarajevo", meta={"similarity_score": 0.7}),
        Document(content="Belgrade", meta={"similarity_score": 0.01}),
        Document(content="Berlin", meta={"similarity_score": 0.001}),
    ]


@pytest.fixture
def documents_with_score() -> list[Document]:
    return [
        Document(content="Sarajevo", score=0.7),
        Document(content="Belgrade", score=0.01),
        Document(content="Berlin", score=0.001),
    ]


class TestTopPSampler:
    @pytest.mark.parametrize("min_top_k", [-1, -10, 1.5, 2.0, "2", True, False])
    def test_init_invalid_min_top_k(self, min_top_k: Any) -> None:
        with pytest.raises(ValueError, match="min_top_k must be a non-negative integer or None"):
            TopPSampler(min_top_k=min_top_k)

    def test_init_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            TopPSampler(top_p=2.0)

    def test_run_raises_value_error(self, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(top_p=0.95)
        with pytest.raises(ValueError):
            sampler.run(documents=documents_with_score, top_p=2.0)

    def test_run_score_field(self, documents_with_score_field: list[Document]) -> None:
        sampler = TopPSampler(top_p=0.7, score_field="similarity_score")
        docs = documents_with_score_field
        output = sampler.run(documents=docs)
        docs = output["documents"]
        assert len(docs) == 2
        assert docs[0].content == "Sarajevo"
        assert docs[1].content == "Belgrade"

    def test_run_score_field_missing_scores(self, caplog: pytest.LogCaptureFixture) -> None:
        sampler = TopPSampler(top_p=1.0, score_field="similarity_score")
        docs = [
            Document(content="Sarajevo", meta={"similarity_score": 0.7}),
            Document(content="Belgrade", meta={"similarity_score": 0.01}),
            Document(content="Berlin", meta={"similarity_score": None}),
        ]
        output = sampler.run(documents=docs)
        docs = output["documents"]
        assert len(docs) == 2
        assert docs[0].content == "Sarajevo"
        assert docs[1].content == "Belgrade"
        assert "Score field" in caplog.text

    def test_run(self, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(top_p=0.7)
        docs = documents_with_score
        random.shuffle(docs)
        sorted_scores = sorted([doc.score for doc in docs if doc.score is not None], reverse=True)
        # The filter narrows `float | None` for mypy. This guard keeps the test sensitive to a
        # document losing its score, which the unfiltered `sorted()` used to catch via TypeError.
        assert len(sorted_scores) == len(docs)

        # top_p = 0.7 will get the top 2 documents
        output = sampler.run(documents=docs)
        docs_filtered = output["documents"]
        assert len(docs_filtered) == 2
        assert docs_filtered[0].content == "Sarajevo"
        assert docs_filtered[1].content == "Belgrade"

        assert [doc.score for doc in docs_filtered] == sorted_scores[:2]

    def test_run_top_p_1(self, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(top_p=1.0)
        docs = documents_with_score
        random.shuffle(docs)
        output = sampler.run(documents=docs)
        docs_filtered = output["documents"]
        assert len(docs_filtered) == len(docs)
        assert docs_filtered[0].content == "Sarajevo"
        assert [doc.score for doc in docs_filtered] == sorted(
            [doc.score for doc in docs if doc.score is not None], reverse=True
        )

    def test_run_top_p_1_keeps_documents_with_negligible_probability(self) -> None:
        # The score gap makes Belgrade's probability vanish from the float32 cumulative sum
        sampler = TopPSampler(top_p=1.0)
        docs = [Document(content="Sarajevo", score=10.0), Document(content="Belgrade", score=-10.0)]
        output = sampler.run(documents=docs)
        assert output["documents"] == docs

    def test_run_top_p_0(self, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(top_p=0.0)
        docs = documents_with_score
        output = sampler.run(documents=docs)
        docs = output["documents"]
        assert len(docs) == 1
        assert docs[0].content == "Sarajevo"

    def test_run_top_p_0_as_run_override(self, documents_with_score: list[Document]) -> None:
        # top_p=0.0 passed to run() must not be silently replaced by the init value
        sampler = TopPSampler(top_p=1.0)
        docs = documents_with_score
        output = sampler.run(documents=docs, top_p=0.0)
        docs = output["documents"]
        assert len(docs) == 1
        assert docs[0].content == "Sarajevo"

    def test_run_with_integer_scores(self) -> None:
        # integer scores must be treated like float scores, not as missing
        sampler = TopPSampler(top_p=0.99)
        docs = [
            Document(content="Sarajevo", score=7),
            Document(content="Belgrade", score=1),
            Document(content="Berlin", score=-5),
        ]
        output = sampler.run(documents=docs)
        docs_filtered = output["documents"]
        assert len(docs_filtered) < len(docs)
        assert docs_filtered[0].content == "Sarajevo"

    def test_run_with_boolean_scores_treated_as_missing(self, caplog: pytest.LogCaptureFixture) -> None:
        sampler = TopPSampler(top_p=0.95)
        docs = [Document(content="Sarajevo", score=True), Document(content="Belgrade", score=0.5)]
        output = sampler.run(documents=docs)
        docs_filtered = output["documents"]
        assert docs_filtered == [docs[1]]
        assert "Ensure all documents have a valid score value" in caplog.text

    def test_run_returns_empty_list_no_documents(self) -> None:
        sampler = TopPSampler()
        output = sampler.run(documents=[])
        assert output["documents"] == []

    def test_run_no_score_field(self, caplog: pytest.LogCaptureFixture, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(top_p=0.95, score_field="similarity_score")
        docs = documents_with_score
        output = sampler.run(documents=docs)
        docs = output["documents"]
        assert len(docs) == 3
        assert docs[0].content == "Sarajevo"
        assert "Score field 'similarity_score' not found" in caplog.text

    def test_run_missing_scores(self, caplog: pytest.LogCaptureFixture) -> None:
        sampler = TopPSampler(top_p=0.5)
        docs = [
            Document(content="Sarajevo", score=0.7),
            Document(content="Belgrade", score=0.01),
            Document(content="Berlin", score=None),
        ]
        output = sampler.run(documents=docs)
        docs = output["documents"]
        assert len(docs) == 1
        assert docs[0].content == "Sarajevo"
        assert "Ensure all documents have a valid score value" in caplog.text

    @pytest.mark.parametrize("min_top_k, expected_count", [(None, 1), (0, 1), (1, 1), (2, 2), (3, 3), (10, 3)])
    def test_run_min_top_k(
        self, documents_with_score: list[Document], min_top_k: int | None, expected_count: int
    ) -> None:
        sampler = TopPSampler(min_top_k=min_top_k, top_p=0.2)
        output = sampler.run(documents=list(reversed(documents_with_score)))
        assert output["documents"] == documents_with_score[:expected_count]

    def test_run_min_top_k_does_not_limit_selection(self, documents_with_score: list[Document]) -> None:
        sampler = TopPSampler(min_top_k=1, top_p=0.7)
        output = sampler.run(documents=documents_with_score)
        assert output["documents"] == documents_with_score[:2]
