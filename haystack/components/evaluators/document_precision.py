# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import component, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.utils.misc import _make_metadata_value_hashable

logger = logging.getLogger(__name__)


@component
class DocumentPrecisionEvaluator:
    """
    Evaluator that calculates the Precision score for a list of documents.

    Precision is the number of relevant retrieved documents divided by the number of retrieved documents.
    With `top_k` set, only the first `top_k` retrieved documents are considered, which gives Precision@k.
    Returns both a list of scores for each question and the average.

    Every retrieved document counts, including repeated ones and ones without a comparison value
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

    def __init__(self, document_comparison_field: str = "content", *, top_k: int | None = None) -> None:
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
        :raises ValueError:
            If `top_k` is not a positive integer or `None`.
        """
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            msg = f"top_k must be a positive integer or None, got {top_k!r}."
            raise ValueError(msg)

        self.document_comparison_field = document_comparison_field
        self.top_k = top_k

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

    def _precision(self, ground_truth_documents: list[Document], retrieved_documents: list[Document]) -> float:
        relevant_values = {
            value for doc in ground_truth_documents if (value := self._get_comparison_value(doc)) not in ("", None)
        }
        if not relevant_values:
            logger.warning(
                "There are no ground truth documents or none of them contain a valid comparison value. "
                "Score will be set to 0."
            )
        retrieved_values = [self._get_comparison_value(doc) for doc in retrieved_documents]
        if all(value in ("", None) for value in retrieved_values):
            logger.warning(
                "There are no retrieved documents or none of the scored ones contain a valid comparison value. "
                "Score will be set to 0."
            )
            return 0.0
        if not relevant_values:
            return 0.0

        # Missing and empty values are never in `relevant_values`, so those documents count as not relevant.
        return sum(value in relevant_values for value in retrieved_values) / len(retrieved_values)

    @component.output_types(score=float, individual_scores=list[float])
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
        :raises ValueError:
            If either list is empty, if their lengths differ, or if `document_comparison_field` is unsupported.
        """
        if len(ground_truth_documents) == 0 or len(retrieved_documents) == 0:
            msg = "ground_truth_documents and retrieved_documents must be provided."
            raise ValueError(msg)

        if len(ground_truth_documents) != len(retrieved_documents):
            msg = "The length of ground_truth_documents and retrieved_documents must be the same."
            raise ValueError(msg)

        scores = [
            self._precision(ground_truth_documents=truths, retrieved_documents=retrieved[: self.top_k])
            for truths, retrieved in zip(ground_truth_documents, retrieved_documents, strict=True)
        ]

        return {"score": sum(scores) / len(scores), "individual_scores": scores}

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(self, document_comparison_field=self.document_comparison_field, top_k=self.top_k)
