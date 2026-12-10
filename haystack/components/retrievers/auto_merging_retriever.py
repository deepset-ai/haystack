# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import replace
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.document_stores.types import DocumentStore
from haystack.utils.async_utils import _call_with_async_fallback
from haystack.utils.misc import _deduplicate_documents


@component
class AutoMergingRetriever:
    """
    A retriever which returns parent documents of the matched leaf nodes documents, based on a threshold setting.

    The AutoMergingRetriever assumes you have a hierarchical tree structure of documents, created by the
    HierarchicalDocumentSplitter, stored in two document stores:
    - the leaf documents, in the document store searched by the retriever that runs before the AutoMergingRetriever;
    - the root and parent documents, in the document store passed to the AutoMergingRetriever.

    The AutoMergingRetriever only accepts leaf documents as input. Indexing the root or parent documents in the
    store searched by the upstream retriever is not supported.

    During retrieval, if the number of matched leaf documents below the same parent is
    higher than a defined threshold, the retriever will return the parent document instead of the individual leaf
    documents.

    The rational is, given that a paragraph is split into multiple chunks represented as leaf documents, and if for
    a given query, multiple chunks are matched, the whole paragraph might be more informative than the individual
    chunks alone.

    Currently the AutoMergingRetriever can only be used by the following DocumentStores:
    - [AstraDB](https://haystack.deepset.ai/integrations/astradb)
    - [ElasticSearch](https://docs.haystack.deepset.ai/docs/elasticsearch-document-store)
    - [OpenSearch](https://docs.haystack.deepset.ai/docs/opensearch-document-store)
    - [PGVector](https://docs.haystack.deepset.ai/docs/pgvectordocumentstore)
    - [Qdrant](https://docs.haystack.deepset.ai/docs/qdrant-document-store)

    ```python
    from haystack import Document
    from haystack.components.preprocessors import HierarchicalDocumentSplitter
    from haystack.components.retrievers.auto_merging_retriever import AutoMergingRetriever
    from haystack.document_stores.in_memory import InMemoryDocumentStore

    # create a hierarchical document structure with 3 levels, where the parent document has 3 children
    text = "The sun rose early in the morning. It cast a warm glow over the trees. Birds began to sing."
    original_document = Document(content=text)
    builder = HierarchicalDocumentSplitter(block_sizes={10, 3}, split_overlap=0, split_by="word")
    docs = builder.run([original_document])["documents"]

    # store level-1 parent documents and initialize the retriever
    doc_store_parents = InMemoryDocumentStore()
    for doc in docs:
        if doc.meta["__children_ids"] and doc.meta["__level"] in [0,1]:  # store the root document and level 1 documents
            doc_store_parents.write_documents([doc])

    retriever = AutoMergingRetriever(doc_store_parents, threshold=0.5)

    # assume we retrieved 2 leaf docs from the same parent, the parent document should be returned,
    # since it has 3 children and the threshold=0.5, and we retrieved 2 children (2/3 > 0.66(6))
    leaf_docs = [doc for doc in docs if not doc.meta["__children_ids"]]
    retrieved_docs = retriever.run(leaf_docs[4:6])
    print(retrieved_docs["documents"])
    # [Document(id=538..),
    # content: 'warm glow over the trees. Birds began to sing.',
    # meta: {'block_size': 10, 'parent_id': '835..', 'children_ids': ['c17...', '3ff...', '352...'], 'level': 1, 'source_id': '835...',
    # 'page_number': 1, 'split_id': 1, 'split_idx_start': 45})]}
    ```
    """  # noqa: E501

    def __init__(self, document_store: DocumentStore, threshold: float = 0.5) -> None:
        """
        Initialize the AutoMergingRetriever.

        :param document_store: DocumentStore holding the root and parent documents created by the
            HierarchicalDocumentSplitter. It's used to look up the parents of the matched leaf documents.
        :param threshold: Threshold to decide whether the parent instead of the individual documents is returned
        """

        if not 0 < threshold < 1:
            raise ValueError("The threshold parameter must be between 0 and 1.")

        self.document_store = document_store
        self.threshold = threshold

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(self, document_store=self.document_store, threshold=self.threshold)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AutoMergingRetriever":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary with serialized data.
        :returns:
            An instance of the component.
        """
        return default_from_dict(cls, data)

    @staticmethod
    def _check_valid_documents(matched_leaf_documents: list[Document]) -> None:
        # A document without a parent is the root or a document not created by HierarchicalDocumentSplitter,
        # which means more than the leaf documents were indexed in the store searched by the upstream retriever.
        parentless_doc = next((doc for doc in matched_leaf_documents if not doc.meta.get("__parent_id")), None)
        if parentless_doc is not None:
            raise ValueError(
                f"The matched leaf documents do not have the required meta field '__parent_id': document "
                f"'{parentless_doc.id}' has none. AutoMergingRetriever only accepts leaf documents created by "
                "HierarchicalDocumentSplitter. Write only the leaf documents to the document store searched by the "
                "upstream retriever, and the root and parent documents to the document store passed to "
                "AutoMergingRetriever."
            )

        # HierarchicalDocumentSplitter uses __level=0 and __block_size=0 for the root, so these
        # fields must be checked for presence rather than truthiness.
        if not all("__level" in doc.meta for doc in matched_leaf_documents):
            raise ValueError("The matched leaf documents do not have the required meta field '__level'")

        if not all("__block_size" in doc.meta for doc in matched_leaf_documents):
            raise ValueError("The matched leaf documents do not have the required meta field '__block_size'")

    @staticmethod
    def _merged_parent(parent_doc: Document, child_docs: list[Document], ranks: dict[str, int]) -> Document:
        """Give a merged parent the best score and earliest rank of the documents it replaces."""
        ranks[parent_doc.id] = min(ranks[doc.id] for doc in child_docs)
        scores = [doc.score for doc in child_docs if doc.score is not None]
        return replace(parent_doc, score=max(scores)) if scores else parent_doc

    @staticmethod
    def _sort_by_rank(documents: list[Document], ranks: dict[str, int]) -> list[Document]:
        return sorted(documents, key=lambda doc: ranks.get(doc.id, len(ranks)))

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Run the AutoMergingRetriever.

        Recursively groups documents by their parents and merges them if they meet the threshold,
        continuing up the hierarchy until no more merges are possible. Deeper levels are processed
        first so leaves at different depths can merge with their promoted siblings.

        :param documents: List of leaf documents that were matched by a retriever. Documents with the same ID are
            counted once, keeping the one with the highest score. Each document must have the `__parent_id`,
            `__level`, and `__block_size` meta fields set by HierarchicalDocumentSplitter.
        :returns:
            List of documents (could be a mix of different hierarchy levels)
        :raises ValueError: If a document is missing the `__parent_id`, `__level`, or `__block_size` meta field.
        """

        AutoMergingRetriever._check_valid_documents(documents)
        deduplicated = _deduplicate_documents(documents)
        ranks = {doc.id: rank for rank, doc in enumerate(deduplicated)}

        def _get_parent_doc(parent_id: str) -> Document:
            parent_docs = self.document_store.filter_documents({"field": "id", "operator": "==", "value": parent_id})
            if len(parent_docs) != 1:
                raise ValueError(f"Expected 1 parent document with id {parent_id}, found {len(parent_docs)}")

            parent_doc = parent_docs[0]
            if not parent_doc.meta.get("__children_ids"):
                raise ValueError(f"Parent document with id {parent_id} does not have any children.")

            return parent_doc

        def _try_merge_level(docs_to_merge: list[Document], docs_to_return: list[Document]) -> list[Document]:
            parent_doc_id_to_child_docs: dict[str, list[Document]] = defaultdict(list)  # to group documents by parent
            deepest_level = max((doc.meta.get("__level", 0) for doc in docs_to_merge), default=0)
            pending_docs = []

            for doc in docs_to_merge:
                # Shorter branches can have shallower leaves whose siblings have not been merged yet.
                if doc.meta.get("__level", 0) < deepest_level:
                    pending_docs.append(doc)
                elif doc.meta.get("__parent_id"):  # only docs that have parents
                    parent_doc_id_to_child_docs[doc.meta["__parent_id"]].append(doc)
                else:
                    docs_to_return.append(doc)  # keep docs that have no parents

            # Process each parent group
            merged_docs = []
            for parent_doc_id, child_docs in parent_doc_id_to_child_docs.items():
                parent_doc = _get_parent_doc(parent_doc_id)

                # Calculate merge score
                score = len(child_docs) / len(parent_doc.meta["__children_ids"])
                if score > self.threshold:
                    merged_docs.append(self._merged_parent(parent_doc, child_docs, ranks))
                else:
                    docs_to_return.extend(child_docs)  # Keep children separate

            if not merged_docs and not pending_docs:
                return self._sort_by_rank(docs_to_return, ranks)

            # Recursively try to merge the next level
            return _try_merge_level(pending_docs + merged_docs, docs_to_return)

        return {"documents": _try_merge_level(deduplicated, [])}

    @component.output_types(documents=list[Document])
    async def run_async(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Asynchronously run the AutoMergingRetriever.

        Recursively groups documents by their parents and merges them if they meet the threshold,
        continuing up the hierarchy until no more merges are possible. Deeper levels are processed
        first so leaves at different depths can merge with their promoted siblings.

        :param documents: List of leaf documents that were matched by a retriever. Documents with the same ID are
            counted once, keeping the one with the highest score. Each document must have the `__parent_id`,
            `__level`, and `__block_size` meta fields set by HierarchicalDocumentSplitter.
        :returns:
            List of documents (could be a mix of different hierarchy levels)
        :raises ValueError: If a document is missing the `__parent_id`, `__level`, or `__block_size` meta field.
        """

        AutoMergingRetriever._check_valid_documents(documents)
        deduplicated = _deduplicate_documents(documents)
        ranks = {doc.id: rank for rank, doc in enumerate(deduplicated)}

        async def _get_parent_doc(parent_id: str) -> Document:
            # The Protocol does not declare the async methods; the helper runs the sync one in a thread.
            parent_docs = await _call_with_async_fallback(
                self.document_store, "filter_documents", filters={"field": "id", "operator": "==", "value": parent_id}
            )
            if len(parent_docs) != 1:
                raise ValueError(f"Expected 1 parent document with id {parent_id}, found {len(parent_docs)}")

            parent_doc = parent_docs[0]
            if not parent_doc.meta.get("__children_ids"):
                raise ValueError(f"Parent document with id {parent_id} does not have any children.")

            return parent_doc

        async def _try_merge_level(docs_to_merge: list[Document], docs_to_return: list[Document]) -> list[Document]:
            parent_doc_id_to_child_docs: dict[str, list[Document]] = defaultdict(list)  # to group documents by parent
            deepest_level = max((doc.meta.get("__level", 0) for doc in docs_to_merge), default=0)
            pending_docs = []

            for doc in docs_to_merge:
                # Shorter branches can have shallower leaves whose siblings have not been merged yet.
                if doc.meta.get("__level", 0) < deepest_level:
                    pending_docs.append(doc)
                elif doc.meta.get("__parent_id"):  # only docs that have parents
                    parent_doc_id_to_child_docs[doc.meta["__parent_id"]].append(doc)
                else:
                    docs_to_return.append(doc)  # keep docs that have no parents

            # Process each parent group
            merged_docs = []
            for parent_doc_id, child_docs in parent_doc_id_to_child_docs.items():
                parent_doc = await _get_parent_doc(parent_doc_id)

                # Calculate merge score
                score = len(child_docs) / len(parent_doc.meta["__children_ids"])
                if score > self.threshold:
                    merged_docs.append(self._merged_parent(parent_doc, child_docs, ranks))
                else:
                    docs_to_return.extend(child_docs)  # Keep children separate

            if not merged_docs and not pending_docs:
                return self._sort_by_rank(docs_to_return, ranks)

            # Recursively try to merge the next level
            return await _try_merge_level(pending_docs + merged_docs, docs_to_return)

        return {"documents": await _try_merge_level(deduplicated, [])}

    def close(self) -> None:
        """
        Release the synchronous resources of the underlying Document Store.
        """
        if hasattr(self.document_store, "close"):
            self.document_store.close()

    async def close_async(self) -> None:
        """
        Release the asynchronous resources of the underlying Document Store.
        """
        if hasattr(self.document_store, "close_async"):
            await self.document_store.close_async()
