# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest

from haystack import Document, Pipeline
from haystack.components.preprocessors import HierarchicalDocumentSplitter
from haystack.components.preprocessors import document_splitter as document_splitter_module
from haystack.components.writers import DocumentWriter


class TestHierarchicalDocumentSplitter:
    def test_init_with_default_params(self):
        builder = HierarchicalDocumentSplitter(block_sizes={100, 200, 300})
        assert builder.block_sizes == [300, 200, 100]
        assert builder.split_overlap == 0
        assert builder.split_by == "word"

    def test_init_with_custom_params(self):
        builder = HierarchicalDocumentSplitter(block_sizes={100, 200, 300}, split_overlap=25, split_by="word")
        assert builder.block_sizes == [300, 200, 100]
        assert builder.split_overlap == 25
        assert builder.split_by == "word"

    def test_init_with_empty_block_sizes_raises(self):
        with pytest.raises(ValueError, match="block_sizes must not be empty"):
            HierarchicalDocumentSplitter(block_sizes=set())

    def test_init_with_negative_split_overlap_raises(self):
        with pytest.raises(ValueError, match="split_overlap must be greater than or equal to 0"):
            HierarchicalDocumentSplitter(block_sizes={10, 5, 2}, split_overlap=-1)

    def test_init_with_split_overlap_equal_to_smallest_block_size_raises(self):
        with pytest.raises(ValueError, match="split_overlap .* must be less than the smallest value in block_sizes"):
            HierarchicalDocumentSplitter(block_sizes={10, 5, 2}, split_overlap=2)

    def test_init_with_split_overlap_greater_than_smallest_block_size_raises(self):
        with pytest.raises(ValueError, match="split_overlap .* must be less than the smallest value in block_sizes"):
            HierarchicalDocumentSplitter(block_sizes={10, 5, 2}, split_overlap=3)

    def test_to_dict(self):
        builder = HierarchicalDocumentSplitter(block_sizes={100, 200, 300}, split_overlap=25, split_by="word")
        expected = builder.to_dict()
        assert expected == {
            "type": "haystack.components.preprocessors.hierarchical_document_splitter.HierarchicalDocumentSplitter",
            "init_parameters": {
                "block_sizes": [300, 200, 100],
                "split_overlap": 25,
                "split_by": "word",
                "tokenizer_encoding": "o200k_base",
            },
        }

    def test_from_dict(self):
        data = {
            "type": "haystack.components.preprocessors.hierarchical_document_splitter.HierarchicalDocumentSplitter",
            "init_parameters": {"block_sizes": [10, 5, 2], "split_overlap": 0, "split_by": "word"},
        }

        builder = HierarchicalDocumentSplitter.from_dict(data)
        assert builder.block_sizes == [10, 5, 2]
        assert builder.split_overlap == 0
        assert builder.split_by == "word"
        # dicts serialized before tokenizer_encoding existed get the default
        assert builder.tokenizer_encoding == "o200k_base"

    def test_run(self):
        builder = HierarchicalDocumentSplitter(block_sizes={10, 5, 2}, split_overlap=0, split_by="word")
        text = "one two three four five six seven eight nine ten"
        doc = Document(content=text)
        output = builder.run([doc])
        docs = output["documents"]
        builder.run([doc])

        assert len(docs) == 9
        assert docs[0].content == "one two three four five six seven eight nine ten"

        # level 1 - root node
        assert docs[0].meta["__level"] == 0
        assert len(docs[0].meta["__children_ids"]) == 2

        # level 2 -left branch
        assert docs[1].meta["__parent_id"] == docs[0].id
        assert docs[1].meta["__level"] == 1
        assert len(docs[1].meta["__children_ids"]) == 3

        # level 2 - right branch
        assert docs[2].meta["__parent_id"] == docs[0].id
        assert docs[2].meta["__level"] == 1
        assert len(docs[2].meta["__children_ids"]) == 3

        # level 3 - left branch - leaf nodes
        assert docs[3].meta["__parent_id"] == docs[1].id
        assert docs[4].meta["__parent_id"] == docs[1].id
        assert docs[5].meta["__parent_id"] == docs[1].id
        assert docs[3].meta["__level"] == 2
        assert docs[4].meta["__level"] == 2
        assert docs[5].meta["__level"] == 2
        assert len(docs[3].meta["__children_ids"]) == 0
        assert len(docs[4].meta["__children_ids"]) == 0
        assert len(docs[5].meta["__children_ids"]) == 0

        # level 3 - right branch - leaf nodes
        assert docs[6].meta["__parent_id"] == docs[2].id
        assert docs[7].meta["__parent_id"] == docs[2].id
        assert docs[8].meta["__parent_id"] == docs[2].id
        assert docs[6].meta["__level"] == 2
        assert docs[7].meta["__level"] == 2
        assert docs[8].meta["__level"] == 2
        assert len(docs[6].meta["__children_ids"]) == 0
        assert len(docs[7].meta["__children_ids"]) == 0
        assert len(docs[8].meta["__children_ids"]) == 0

    def test_run_does_not_mutate_input_document(self):
        builder = HierarchicalDocumentSplitter(block_sizes={5, 2}, split_overlap=0, split_by="word")
        doc = Document(content="one two three four five six seven eight", meta={"source": "test"})
        builder.run([doc])

        # the caller's Document should be untouched
        assert doc.meta == {"source": "test"}
        for key in ("__block_size", "__parent_id", "__children_ids", "__level"):
            assert key not in doc.meta

    def test_nested_metadata_is_not_shared_with_input_document(self):
        builder = HierarchicalDocumentSplitter(block_sizes={5, 2}, split_overlap=0, split_by="word")
        doc = Document(content="one two three four five six seven eight", meta={"authors": ["ada"]})

        root = builder.run([doc])["documents"][0]
        root.meta["authors"].append("grace")

        assert doc.meta["authors"] == ["ada"]

    def test_to_dict_in_pipeline(self, in_memory_doc_store):
        pipeline = Pipeline()
        hierarchical_doc_builder = HierarchicalDocumentSplitter(block_sizes={10, 5, 2})
        doc_writer = DocumentWriter(document_store=in_memory_doc_store)
        pipeline.add_component(name="hierarchical_doc_splitter", instance=hierarchical_doc_builder)
        pipeline.add_component(name="doc_writer", instance=doc_writer)
        pipeline.connect("hierarchical_doc_splitter", "doc_writer")
        expected = pipeline.to_dict()

        assert expected.keys() == {
            "connections",
            "connection_type_validation",
            "components",
            "max_runs_per_component",
            "metadata",
        }

        assert expected["components"].keys() == {"hierarchical_doc_splitter", "doc_writer"}

        assert expected["components"]["hierarchical_doc_splitter"] == {
            "type": "haystack.components.preprocessors.hierarchical_document_splitter.HierarchicalDocumentSplitter",
            "init_parameters": {
                "block_sizes": [10, 5, 2],
                "split_overlap": 0,
                "split_by": "word",
                "tokenizer_encoding": "o200k_base",
            },
        }

    def test_from_dict_in_pipeline(self):
        data = {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "hierarchical_document_splitter": {
                    "type": "haystack.components.preprocessors.hierarchical_document_splitter.HierarchicalDocumentSplitter",  # noqa: E501
                    "init_parameters": {"block_sizes": [10, 5, 2], "split_overlap": 0, "split_by": "word"},
                },
                "doc_writer": {
                    "type": "haystack.components.writers.document_writer.DocumentWriter",
                    "init_parameters": {
                        "document_store": {
                            "type": "haystack.document_stores.in_memory.document_store.InMemoryDocumentStore",
                            "init_parameters": {
                                "bm25_tokenization_regex": "(?u)\\b\\w\\w+\\b",
                                "bm25_algorithm": "BM25L",
                                "bm25_parameters": {},
                                "embedding_similarity_function": "dot_product",
                                "index": "f32ad5bf-43cb-4035-9823-1de1ae9853c1",
                                "shared": True,
                            },
                        },
                        "policy": "NONE",
                    },
                },
            },
            "connections": [{"sender": "hierarchical_document_splitter.documents", "receiver": "doc_writer.documents"}],
        }

        assert Pipeline.from_dict(data)

    @pytest.mark.integration
    def test_example_in_pipeline(self, in_memory_doc_store):
        pipeline = Pipeline()
        hierarchical_doc_builder = HierarchicalDocumentSplitter(
            block_sizes={10, 5, 2}, split_overlap=0, split_by="word"
        )
        doc_writer = DocumentWriter(document_store=in_memory_doc_store)

        pipeline.add_component(name="hierarchical_doc_splitter", instance=hierarchical_doc_builder)
        pipeline.add_component(name="doc_writer", instance=doc_writer)
        pipeline.connect("hierarchical_doc_splitter.documents", "doc_writer")

        text = "one two three four five six seven eight nine ten"
        doc = Document(content=text)
        docs = pipeline.run({"hierarchical_doc_splitter": {"documents": [doc]}})

        assert docs["doc_writer"]["documents_written"] == 9
        assert len(in_memory_doc_store.storage.values()) == 9

    def test_serialization_deserialization_pipeline(self, in_memory_doc_store):
        pipeline = Pipeline()
        hierarchical_doc_builder = HierarchicalDocumentSplitter(
            block_sizes={10, 5, 2}, split_overlap=0, split_by="word"
        )
        doc_writer = DocumentWriter(document_store=in_memory_doc_store)

        pipeline.add_component(name="hierarchical_doc_splitter", instance=hierarchical_doc_builder)
        pipeline.add_component(name="doc_writer", instance=doc_writer)
        pipeline.connect("hierarchical_doc_splitter.documents", "doc_writer")
        pipeline_dict = pipeline.to_dict()

        new_pipeline = Pipeline.from_dict(pipeline_dict)
        assert new_pipeline == pipeline

    def test_split_by_sentence_assure_warm_up_was_called(self, in_memory_doc_store):
        pipeline = Pipeline()
        hierarchical_doc_builder = HierarchicalDocumentSplitter(
            block_sizes={10, 5, 2}, split_overlap=0, split_by="sentence"
        )
        doc_writer = DocumentWriter(document_store=in_memory_doc_store)

        pipeline.add_component(name="hierarchical_doc_splitter", instance=hierarchical_doc_builder)
        pipeline.add_component(name="doc_writer", instance=doc_writer)
        pipeline.connect("hierarchical_doc_splitter.documents", "doc_writer")

        text = "This is one sentence. This is another sentence. This is the third sentence."
        doc = Document(content=text)
        docs = pipeline.run({"hierarchical_doc_splitter": {"documents": [doc]}})

        assert docs["doc_writer"]["documents_written"] == 3
        assert len(in_memory_doc_store.storage.values()) == 3

    def test_hierarchical_splitter_multiple_block_sizes(self):
        # Test with three different block sizes
        doc = Document(
            content="This is a simple test document with multiple sentences. It should be split into various sizes. "
            "This helps test the hierarchy."
        )

        # Using three block sizes: 10, 5, 2 words
        splitter = HierarchicalDocumentSplitter(block_sizes={10, 5, 2}, split_overlap=0, split_by="word")
        result = splitter.run([doc])

        documents = result["documents"]

        # Verify root document
        assert len(documents) > 1
        root = documents[0]
        assert root.meta["__level"] == 0
        assert root.meta["__parent_id"] is None

        # Verify level 1 documents (block_size=10)
        level_1_docs = [d for d in documents if d.meta["__level"] == 1]
        for doc in level_1_docs:
            assert doc.meta["__block_size"] == 10
            assert doc.meta["__parent_id"] == root.id

        # Verify level 2 documents (block_size=5)
        level_2_docs = [d for d in documents if d.meta["__level"] == 2]
        for doc in level_2_docs:
            assert doc.meta["__block_size"] == 5
            assert doc.meta["__parent_id"] in [d.id for d in level_1_docs]

        # Verify level 3 documents (block_size=2)
        level_3_docs = [d for d in documents if d.meta["__level"] == 3]
        for doc in level_3_docs:
            assert doc.meta["__block_size"] == 2
            assert doc.meta["__parent_id"] in [d.id for d in level_2_docs]

        # Verify children references
        for doc in documents:
            if doc.meta["__children_ids"]:
                child_ids = doc.meta["__children_ids"]
                children = [d for d in documents if d.id in child_ids]
                for child in children:
                    assert child.meta["__parent_id"] == doc.id
                    assert child.meta["__level"] == doc.meta["__level"] + 1

    @pytest.mark.parametrize(
        "split_by, block_sizes, split_overlap",
        [("word", {8, 2}, 0), ("word", {8, 3}, 1), ("passage", {4, 2}, 0), ("passage", {4, 2}, 1), ("page", {2, 1}, 0)],
    )
    def test_page_number_and_split_idx_start_refer_to_original_document(self, split_by, block_sizes, split_overlap):
        pages = ["\n\n".join(f"p{i}s{j}a p{i}s{j}b p{i}s{j}c p{i}s{j}d" for j in (1, 2)) for i in range(1, 5)]
        text = "\n\n\f".join(pages)
        splitter = HierarchicalDocumentSplitter(block_sizes=block_sizes, split_overlap=split_overlap, split_by=split_by)
        documents = splitter.run([Document(content=text)])["documents"]

        assert any(doc.meta["__level"] == 2 for doc in documents)
        for doc in documents[1:]:
            assert doc.content is not None
            start = doc.meta["split_idx_start"]
            assert text[start:].startswith(doc.content)
            first_word = doc.content.strip("\f\n ").split()[0]
            assert doc.meta["page_number"] == int(first_word[1])

    def test_page_number_with_leading_page_break_is_not_counted_twice(self):
        # page_number already counts the break the content opens with, at the root and below it.
        doc = Document(content="\falpha beta gamma delta epsilon zeta eta theta", meta={"page_number": 2})
        splitter = HierarchicalDocumentSplitter(block_sizes=[3, 2], split_by="word", split_overlap=0)
        documents = splitter.run([doc])["documents"]

        assert any(d.meta["__level"] == 2 for d in documents)
        assert [d.meta["page_number"] for d in documents] == [2] * len(documents)

    def test_init_with_token_split(self):
        splitter = HierarchicalDocumentSplitter(
            block_sizes={100, 20}, split_by="token", tokenizer_encoding="cl100k_base"
        )
        assert splitter.split_by == "token"
        assert splitter.tokenizer_encoding == "cl100k_base"
        for block_size, inner_splitter in splitter.splitters.items():
            assert inner_splitter.split_by == "token"
            assert inner_splitter.split_length == block_size
            assert inner_splitter.tokenizer_encoding == "cl100k_base"

    def test_serialization_round_trip_with_token_split(self):
        splitter = HierarchicalDocumentSplitter(
            block_sizes={100, 20}, split_overlap=5, split_by="token", tokenizer_encoding="cl100k_base"
        )
        restored = HierarchicalDocumentSplitter.from_dict(splitter.to_dict())
        assert restored.block_sizes == [100, 20]
        assert restored.split_overlap == 5
        assert restored.split_by == "token"
        assert restored.tokenizer_encoding == "cl100k_base"
        assert restored.splitters[20].tokenizer_encoding == "cl100k_base"

    def test_warm_up_loads_the_encoding_for_every_block_size_once(self, monkeypatch):
        encoding = Mock()
        get_encoding = Mock(return_value=encoding)
        monkeypatch.setattr(document_splitter_module.tiktoken, "get_encoding", get_encoding)

        splitter = HierarchicalDocumentSplitter(
            block_sizes={100, 20}, split_by="token", tokenizer_encoding="cl100k_base"
        )
        splitter.warm_up()
        splitter.warm_up()

        # one call per block size, the second warm_up() is a no-op
        assert get_encoding.call_count == 2
        get_encoding.assert_called_with("cl100k_base")
        assert all(inner_splitter._tiktoken_tokenizer is encoding for inner_splitter in splitter.splitters.values())


@pytest.mark.integration
class TestHierarchicalDocumentSplitterByTokenIntegration:
    """Integration tests for split_by="token" that load a real tiktoken encoding."""

    @pytest.mark.parametrize("encoding", ["o200k_base", "cl100k_base"])
    def test_run_split_by_token(self, encoding):
        text = (
            "Haystack pipelines connect retrievers, rankers and generators. Hierarchical chunks let an "
            "AutoMergingRetriever return a parent block when enough of its children match.\f"
            "Token-based block sizes keep every chunk inside the context budget of the model."
        )
        splitter = HierarchicalDocumentSplitter(block_sizes={20, 8}, split_by="token", tokenizer_encoding=encoding)
        splitter.warm_up()

        documents = splitter.run([Document(content=text)])["documents"]

        tokenizer = splitter.splitters[20]._tiktoken_tokenizer
        assert tokenizer is not None
        docs_by_id = {doc.id: doc for doc in documents}
        assert {doc.meta["__level"] for doc in documents} == {0, 1, 2}
        for doc in documents[1:]:
            assert doc.content is not None
            assert len(tokenizer.encode_ordinary(doc.content)) <= doc.meta["__block_size"]
            assert doc.id in docs_by_id[doc.meta["__parent_id"]].meta["__children_ids"]
        # without overlap, the children of every block add up to exactly the block's text
        for doc in documents:
            if doc.meta["__children_ids"]:
                children_text = "".join(str(docs_by_id[child_id].content) for child_id in doc.meta["__children_ids"])
                assert children_text == doc.content
