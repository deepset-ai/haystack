# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import unicodedata
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, replace
from math import inf, isnan
from typing import Any, Literal, get_args

from haystack import Document, component, default_to_dict, logging
from haystack.utils.misc import _make_metadata_value_hashable

logger = logging.getLogger(__name__)

KeepStrategy = Literal["highest_score", "first", "last", "longest"]


@dataclass
class _Group:
    """
    Documents considered duplicates of each other.

    :param members: The Documents of the group, in input order.
    :param shingles: Word shingles of the first member, used to match near duplicates.
    """

    members: list[Document]
    shingles: frozenset[str] = frozenset()


class _ShingleIndex:
    """
    Inverted index from word shingles to groups, for near-duplicate lookup.

    Only the groups that share at least one shingle with a text are compared with it, which avoids comparing
    every pair of Documents.
    """

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._postings: dict[tuple[Hashable, str], list[int]] = {}
        self._groups: list[_Group] = []

    def add(self, group: _Group, scope: Hashable) -> None:
        """
        Register a new group within a scope. Groups of different scopes never match each other.
        """
        number = len(self._groups)
        self._groups.append(group)
        for shingle in group.shingles:
            self._postings.setdefault((scope, shingle), []).append(number)

    def find(self, shingles: frozenset[str], scope: Hashable) -> _Group | None:
        """
        Return the most similar group whose Jaccard similarity reaches the threshold.

        On equal similarity, the group that appeared first wins.
        """
        shared: Counter[int] = Counter()
        for shingle in shingles:
            shared.update(self._postings.get((scope, shingle), ()))

        best_group, best_similarity = None, 0.0
        for number in sorted(shared):
            group = self._groups[number]
            overlap = shared[number]
            similarity = overlap / (len(shingles) + len(group.shingles) - overlap)
            if similarity >= self.threshold and similarity > best_similarity:
                best_group, best_similarity = group, similarity
        return best_group


@component
class DocumentContentDeduplicator:
    """
    Removes Documents that have the same text, even when their IDs differ.

    Before comparing two texts, every run of whitespace (spaces, tabs, newlines) is treated as a single space,
    and leading and trailing whitespace is ignored. The text of the Documents is not modified.

    By default, among Documents with the same text, the one with the highest score is kept. A Document with a
    score wins over one without (a `NaN` score counts as none). On equal scores, or when none has a score, the
    first one is kept. The kept Document takes the position where its text first appeared in the input.

    Documents without text (`content` is `None`, empty or only whitespace) are all kept.

    Further options make the comparison more tolerant (`ignore_case`, `ignore_punctuation`,
    `normalize_unicode`), also remove near duplicates (`similarity_threshold`), restrict deduplication to
    Documents that share a metadata value (`group_by`), and preserve the metadata of removed Documents
    (`merge_metadata`).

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

    def __init__(
        self,
        *,
        ignore_case: bool = False,
        ignore_punctuation: bool = False,
        normalize_unicode: bool = False,
        similarity_threshold: float | None = None,
        shingle_size: int = 3,
        keep: KeepStrategy = "highest_score",
        group_by: str | None = None,
        merge_metadata: bool = False,
    ) -> None:
        """
        Creates a DocumentContentDeduplicator component.

        :param ignore_case:
            If `True`, texts that differ only in letter case are duplicates.
            Uses Unicode case folding, so for example "STRASSE" matches "straße".
        :param ignore_punctuation:
            If `True`, punctuation characters are ignored when comparing texts. Symbols such as "+" or "$"
            are not punctuation and still count.
        :param normalize_unicode:
            If `True`, texts are compared in Unicode NFKC form, so that for example ligatures and full-width
            characters, common in text extracted from PDF files, match their plain equivalents.
        :param similarity_threshold:
            If set, Documents whose texts are similar, not only identical, are duplicates. The similarity is the
            Jaccard index of their sets of word shingles: the shared shingles divided by all distinct shingles.
            Each Document is compared with the first Document of every group, so that a chain of small
            differences cannot join unrelated texts. Must be greater than 0 and at most 1.
            Defaults to `None`, which matches identical (normalized) texts only.
        :param shingle_size:
            Number of consecutive words in a shingle. Larger values require longer passages to match.
            A text with fewer words forms a single shingle. Only used with `similarity_threshold`.
        :param keep:
            Which Document of each group of duplicates to keep.
            - `"highest_score"`: the highest score, otherwise the first (default).
            - `"first"`: the first in input order.
            - `"last"`: the last in input order, for example to prefer newer versions.
            - `"longest"`: the one with the longest original text, the first on a tie.
        :param group_by:
            Name of a metadata field. If set, only Documents with the same value of that field are compared,
            for example `"file_path"` to deduplicate within each file. Documents without the field form one group.
        :param merge_metadata:
            If `True`, the kept Document receives the metadata keys that only removed duplicates have, and a
            `duplicate_ids` field listing the IDs of the removed Documents. Existing values are never replaced.
            The input Documents are not modified.
        :raises ValueError:
            If `similarity_threshold`, `shingle_size` or `keep` is invalid.
        """
        if similarity_threshold is not None and (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not 0 < similarity_threshold <= 1
        ):
            msg = f"similarity_threshold must be greater than 0 and at most 1, got {similarity_threshold!r}."
            raise ValueError(msg)
        if isinstance(shingle_size, bool) or not isinstance(shingle_size, int) or shingle_size < 1:
            msg = f"shingle_size must be a positive integer, got {shingle_size!r}."
            raise ValueError(msg)
        if keep not in get_args(KeepStrategy):
            msg = f"keep must be one of {get_args(KeepStrategy)}, got {keep!r}."
            raise ValueError(msg)

        self.ignore_case = ignore_case
        self.ignore_punctuation = ignore_punctuation
        self.normalize_unicode = normalize_unicode
        self.similarity_threshold = similarity_threshold
        self.shingle_size = shingle_size
        self.keep = keep
        self.group_by = group_by
        self.merge_metadata = merge_metadata

    @component.output_types(documents=list[Document], duplicates=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Removes Documents with duplicate text.

        :param documents:
            Documents to deduplicate.
        :returns:
            A dictionary with the following keys:
            - `documents`: The kept Documents.
            - `duplicates`: The removed Documents, in input order within each group.
        """
        kept: list[Document] = []
        duplicates: list[Document] = []

        for group in self._group_documents(documents):
            chosen = self._select(group.members)
            removed = [member for member in group.members if member is not chosen]
            if self.merge_metadata and removed:
                chosen = _merge_metadata(chosen, removed)
            kept.append(chosen)
            duplicates.extend(removed)

        if duplicates:
            logger.debug(
                "Removed {removed} duplicate Documents out of {total}.", removed=len(duplicates), total=len(documents)
            )
        return {"documents": kept, "duplicates": duplicates}

    def _group_documents(self, documents: list[Document]) -> list[_Group]:
        """
        Split Documents into groups of duplicates, ordered by the first appearance of each group.

        Identical texts are found with a dictionary lookup. The shingle index is only consulted for texts that
        have no identical match, and only when `similarity_threshold` is set.
        """
        groups: list[_Group] = []
        exact: dict[tuple[Hashable, str], _Group] = {}
        index = _ShingleIndex(self.similarity_threshold) if self.similarity_threshold is not None else None

        for document in documents:
            text = self._normalize(document.content)
            if not text:
                groups.append(_Group(members=[document]))
                continue

            scope = self._scope(document)
            group = exact.get((scope, text))
            shingles: frozenset[str] = frozenset()
            if group is None and index is not None:
                shingles = _shingles(text, self.shingle_size)
                group = index.find(shingles, scope)

            if group is None:
                group = _Group(members=[document], shingles=shingles)
                groups.append(group)
                if index is not None:
                    index.add(group, scope)
            else:
                group.members.append(document)
            exact[(scope, text)] = group

        return groups

    def _normalize(self, content: str | None) -> str:
        """
        The form of a text that is compared, according to the component options.
        """
        if not content:
            return ""
        if self.normalize_unicode:
            content = unicodedata.normalize("NFKC", content)
        if self.ignore_punctuation:
            content = "".join(char for char in content if not unicodedata.category(char).startswith("P"))
        if self.ignore_case:
            content = content.casefold()
        return " ".join(content.split())

    def _scope(self, document: Document) -> Hashable:
        """
        The `group_by` value of a Document, in a hashable form.
        """
        if self.group_by is None:
            return None
        return _make_metadata_value_hashable(document.meta.get(self.group_by))

    def _select(self, members: list[Document]) -> Document:
        """
        Choose the Document to keep. `max` returns the first of several equally good ones.
        """
        if self.keep == "first":
            return members[0]
        if self.keep == "last":
            return members[-1]
        key: Callable[[Document], float] = _score if self.keep == "highest_score" else _length
        return max(members, key=key)

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            ignore_case=self.ignore_case,
            ignore_punctuation=self.ignore_punctuation,
            normalize_unicode=self.normalize_unicode,
            similarity_threshold=self.similarity_threshold,
            shingle_size=self.shingle_size,
            keep=self.keep,
            group_by=self.group_by,
            merge_metadata=self.merge_metadata,
        )


def _shingles(text: str, size: int) -> frozenset[str]:
    words = text.split()
    return frozenset(" ".join(words[start : start + size]) for start in range(max(1, len(words) - size + 1)))


def _merge_metadata(chosen: Document, removed: list[Document]) -> Document:
    """
    Return a copy of `chosen` enriched with the metadata of the removed Documents.
    """
    meta = dict(chosen.meta)
    for document in removed:
        for key, value in document.meta.items():
            meta.setdefault(key, value)
    previous = chosen.meta.get("duplicate_ids", [])
    meta["duplicate_ids"] = [*previous, *(document.id for document in removed)]
    # `replace` keeps the ID and leaves the input Document untouched.
    return replace(chosen, meta=meta)


def _score(document: Document) -> float:
    # NaN compares as neither higher nor lower, so it would never be replaced.
    if document.score is None or isnan(document.score):
        return -inf
    return document.score


def _length(document: Document) -> float:
    return len(document.content or "")
