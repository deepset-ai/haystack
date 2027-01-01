# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from math import inf, isnan

from haystack import Document, component


@component
class DocumentContentDeduplicator:
    """
    Removes Documents that have the same text, even when their IDs differ.

    Before comparing two texts, every run of whitespace (spaces, tabs, newlines) is treated as a single space,
    and leading and trailing whitespace is ignored. The Documents themselves are not modified.

    Among Documents with the same text, the one with the highest score is kept. A Document with a score wins
    over one without (a `NaN` score counts as none). On equal scores, or when none has a score, the first one
    is kept. The kept Document takes the position where its text first appeared in the input.

    Documents without text (`content` is `None`, empty or only whitespace) are all kept.

    Usage example:
    ```python
    from haystack import Document
    from haystack.components.preprocessors import DocumentContentDeduplicator

    deduplicator = DocumentContentDeduplicator(ignore_case=True)
    result = deduplicator.run(
        documents=[
            Document(content="Rome is in Italy.", score=0.4),
            Document(content="rome is   in italy.", score=0.9),
            Document(content="Paris is in France."),
        ]
    )
    print([doc.content for doc in result["documents"]])
    # >> ['rome is   in italy.', 'Paris is in France.']
    ```
    """

    def __init__(self, *, ignore_case: bool = False) -> None:
        """
        Creates a DocumentContentDeduplicator component.

        :param ignore_case:
            If `True`, texts that differ only in letter case are duplicates.
            Uses Unicode case folding, so for example "STRASSE" matches "straße".
        """
        self.ignore_case = ignore_case

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Removes Documents with duplicate text.

        :param documents:
            Documents to deduplicate.
        :returns:
            A dictionary with the following keys:
            - `documents`: The kept Documents.
        """
        # Maps each key to the Document to keep. Dictionaries preserve insertion order, and replacing a value
        # keeps the key's position. Text keys are strings; the integer keys used for Documents without text
        # can therefore never collide with them.
        kept: dict[str | int, Document] = {}

        for position, document in enumerate(documents):
            text = " ".join(document.content.split()) if document.content else ""
            if not text:
                kept[position] = document
                continue

            if self.ignore_case:
                text = text.casefold()

            best = kept.setdefault(text, document)
            if best is not document and _score(document) > _score(best):
                kept[text] = document

        return {"documents": list(kept.values())}


def _score(document: Document) -> float:
    # NaN compares as neither higher nor lower, so it would never be replaced.
    if document.score is None or isnan(document.score):
        return -inf
    return document.score
