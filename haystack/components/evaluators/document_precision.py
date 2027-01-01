# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import unicodedata
from dataclasses import dataclass
from typing import Any, Literal, get_args

from haystack import component, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.utils.misc import _make_metadata_value_hashable

logger = logging.getLogger(__name__)

DuplicatePolicy = Literal["count", "skip"]


@dataclass(frozen=True)
class _QueryRelevance:
    """
    Relevance of the ranked retrieved documents of one question.

    :param flags: One entry per scored document, in rank order, `True` if the document is relevant.
    """

    flags: tuple[bool, ...]

    def precision(self, cutoff: int | None = None) -> float:
        """
        Precision over the first `cutoff` documents, or over all of them if `cutoff` is `None`.
        """
        considered = self.flags[:cutoff]
        return sum(considered) / len(considered) if considered else 0.0

    def details(self, cutoff: int | None) -> dict[str, Any]:
        """
        Summary of the documents within `cutoff`. Ranks start at 1.
        """
        considered = self.flags[:cutoff]
        ranks = [rank for rank, relevant in enumerate(considered, start=1) if relevant]
        return {
            "precision": self.precision(cutoff),
            "retrieved_count": len(considered),
            "relevant_retrieved_count": len(ranks),
            "relevant_ranks": ranks,
            "first_relevant_rank": ranks[0] if ranks else None,
        }


@component
class DocumentPrecisionEvaluator:
    """
    Evaluator that calculates the Precision score for a list of documents.

    Precision is the number of relevant retrieved documents divided by the number of retrieved documents.
    With `top_k` set, only the first `top_k` retrieved documents are considered, which gives Precision@k.
    Returns both a list of scores for each question and the average.

    Beyond the two main outputs, the evaluator can:
    - score several cutoffs in a single run (`cutoffs`), to see how precision changes with the rank;
    - ignore repeated retrieved documents (`duplicate_policy="skip"`);
    - compare texts regardless of letter case, spacing and Unicode representation (`normalize_text`);
    - explain each score (`details`): how many documents were relevant and at which ranks.

    By default, every retrieved document counts, including repeated ones and ones without a comparison value
    (which can never be relevant). When fewer than `top_k` documents are retrieved, the score is divided
    by the number of documents actually retrieved, not by `top_k`.

    Usage example:
    ```python
    from haystack import Document
    from haystack.components.evaluators import DocumentPrecisionEvaluator

    evaluator = DocumentPrecisionEvaluator(top_k=2)
    result = evaluator.run(
        ground_truth_documents=[
            [Document(content="France")],
            [Document(content="9th century"), Document(content="9th")],
        ],
        retrieved_documents=[
            [Document(content="France"), Document(content="Germany"), Document(content="Italy")],
            [Document(content="9th century"), Document(content="9th")],
        ],
    )
    print(result["individual_scores"])
    # >> [0.5, 1.0]
    print(result["score"])
    # >> 0.75
    ```
    """

    def __init__(
        self,
        document_comparison_field: str = "content",
        *,
        top_k: int | None = None,
        cutoffs: list[int] | None = None,
        duplicate_policy: DuplicatePolicy = "count",
        normalize_text: bool = False,
    ) -> None:
        """
        Create a DocumentPrecisionEvaluator component.

        :param document_comparison_field:
            The Document field to use for comparison. Possible options:
            - `"content"`: uses `doc.content`
            - `"id"`: uses `doc.id`
            - A `meta.` prefix followed by a key name: uses `doc.meta["<key>"]`
              (e.g. `"meta.file_id"`, `"meta.page_number"`)
              Nested keys are supported (e.g. `"meta.source.url"`).
              Values may also be lists or dictionaries.
        :param top_k:
            If set, only the first `top_k` retrieved documents of each question are scored, which gives the
            metric at cutoff k (for example, `top_k=5` gives Precision@5). Must be a positive integer.
            Defaults to `None`, which scores all retrieved documents.
        :param cutoffs:
            Additional ranks at which to compute Precision@k, for example `[1, 3, 5, 10]`. The results are
            returned in `scores_at_k` and `individual_scores_at_k`. They are independent of `top_k`.
        :param duplicate_policy:
            What to do with retrieved documents that repeat the comparison value of a higher ranked one.
            - `"count"`: every document counts (default).
            - `"skip"`: repeated documents are removed before any cutoff is applied, so that the next
              different document moves up. Documents without a comparison value are never removed.
        :param normalize_text:
            If `True`, string comparison values are compared after Unicode NFKC normalization, case folding
            and collapsing of whitespace.
        :raises ValueError:
            If `top_k` or a cutoff is not a positive integer, or `duplicate_policy` is unknown.
        """
        if top_k is not None and not _is_positive_int(top_k):
            msg = f"top_k must be a positive integer or None, got {top_k!r}."
            raise ValueError(msg)
        if cutoffs is not None and not all(_is_positive_int(cutoff) for cutoff in cutoffs):
            msg = f"cutoffs must be a list of positive integers or None, got {cutoffs!r}."
            raise ValueError(msg)
        if duplicate_policy not in get_args(DuplicatePolicy):
            msg = f"duplicate_policy must be one of {get_args(DuplicatePolicy)}, got {duplicate_policy!r}."
            raise ValueError(msg)

        self.document_comparison_field = document_comparison_field
        self.top_k = top_k
        self.cutoffs = sorted(set(cutoffs)) if cutoffs else None
        self.duplicate_policy = duplicate_policy
        self.normalize_text = normalize_text

    def _get_comparison_value(self, doc: Document) -> Any:
        """
        Extract the comparison value from a document based on the configured field.
        """
        if self.document_comparison_field == "content":
            return doc.content
        if self.document_comparison_field == "id":
            return doc.id
        if self.document_comparison_field.startswith("meta."):
            value: Any = doc.meta
            for part in self.document_comparison_field[5:].split("."):
                if not isinstance(value, dict) or part not in value:
                    return None
                value = value[part]
            return _make_metadata_value_hashable(value)
        msg = (
            f"Unsupported document_comparison_field: '{self.document_comparison_field}'. "
            "Use 'content', 'id', or 'meta.<key>'."
        )
        raise ValueError(msg)

    def _normalized_value(self, doc: Document) -> Any:
        """
        The comparison value of a document, with text normalization applied if enabled.

        Returns `None` for documents without a usable value.
        """
        value = self._get_comparison_value(doc)
        if self.normalize_text and isinstance(value, str):
            value = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
        return None if value == "" else value

    def _relevance(
        self, ground_truth_documents: list[Document], retrieved_documents: list[Document]
    ) -> _QueryRelevance:
        """
        Determine which of the ranked retrieved documents are relevant.

        Comparison values are computed once per document, whatever the number of cutoffs.
        """
        relevant_values = {
            value for doc in ground_truth_documents if (value := self._normalized_value(doc)) is not None
        }
        if not relevant_values:
            logger.warning(
                "There are no ground truth documents or none of them contain a valid comparison value. "
                "Score will be set to 0."
            )
        retrieved_values = [self._normalized_value(doc) for doc in retrieved_documents]
        if self.duplicate_policy == "skip":
            retrieved_values = _remove_repeated(retrieved_values)
        if all(value is None for value in retrieved_values):
            logger.warning(
                "There are no retrieved documents or none of them contain a valid comparison value. "
                "Score will be set to 0."
            )

        # `None` is never in `relevant_values`, so documents without a value count as not relevant.
        return _QueryRelevance(flags=tuple(value in relevant_values for value in retrieved_values))

    @component.output_types(
        score=float,
        individual_scores=list[float],
        scores_at_k=dict[int, float],
        individual_scores_at_k=dict[int, list[float]],
        details=list[dict[str, Any]],
    )
    def run(
        self, ground_truth_documents: list[list[Document]], retrieved_documents: list[list[Document]]
    ) -> dict[str, Any]:
        """
        Run the DocumentPrecisionEvaluator on the given inputs.

        `ground_truth_documents` and `retrieved_documents` must have the same length.

        :param ground_truth_documents:
            A list of expected documents for each question.
        :param retrieved_documents:
            A list of retrieved documents for each question, ordered by rank.
        :returns:
            A dictionary with the following outputs:
            - `score` - The average of calculated scores.
            - `individual_scores` - A list of numbers from 0.0 to 1.0 that represents the proportion of retrieved
                documents that are relevant.
            - `scores_at_k` - The average Precision@k for each value in `cutoffs` (empty without `cutoffs`).
            - `individual_scores_at_k` - The Precision@k of each question for each value in `cutoffs`.
            - `details` - For each question, a dictionary with `precision`, `retrieved_count`,
                `relevant_retrieved_count`, `relevant_ranks` and `first_relevant_rank`, limited to `top_k`.
        :raises ValueError:
            If either list is empty, if their lengths differ, or if `document_comparison_field` is unsupported.
        """
        if len(ground_truth_documents) == 0 or len(retrieved_documents) == 0:
            msg = "ground_truth_documents and retrieved_documents must be provided."
            raise ValueError(msg)

        if len(ground_truth_documents) != len(retrieved_documents):
            msg = "The length of ground_truth_documents and retrieved_documents must be the same."
            raise ValueError(msg)

        queries = [
            self._relevance(ground_truth_documents=truths, retrieved_documents=retrieved)
            for truths, retrieved in zip(ground_truth_documents, retrieved_documents, strict=True)
        ]
        scores = [query.precision(self.top_k) for query in queries]
        at_k = {cutoff: [query.precision(cutoff) for query in queries] for cutoff in self.cutoffs or []}

        return {
            "score": sum(scores) / len(scores),
            "individual_scores": scores,
            "scores_at_k": {cutoff: sum(values) / len(values) for cutoff, values in at_k.items()},
            "individual_scores_at_k": at_k,
            "details": [query.details(self.top_k) for query in queries],
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            document_comparison_field=self.document_comparison_field,
            top_k=self.top_k,
            cutoffs=self.cutoffs,
            duplicate_policy=self.duplicate_policy,
            normalize_text=self.normalize_text,
        )


def _is_positive_int(value: Any) -> bool:
    # `bool` is a subclass of `int`, but `True` is not a meaningful rank.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _remove_repeated(values: list[Any]) -> list[Any]:
    """
    Keep the first occurrence of each value, and every `None`.
    """
    seen: set[Any] = set()
    kept = []
    for value in values:
        if value is None or value not in seen:
            kept.append(value)
        if value is not None:
            seen.add(value)
    return kept
