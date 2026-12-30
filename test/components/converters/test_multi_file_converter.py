# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack import Document, Pipeline
from haystack.components.converters.multi_file_converter import MultiFileConverter
from haystack.core.component.component import Component
from haystack.core.pipeline.base import component_from_dict, component_to_dict
from haystack.dataclasses import ByteStream


@pytest.fixture
def converter():
    converter = MultiFileConverter()
    converter.warm_up()
    return converter


@pytest.fixture
def txt_and_malformed_json(tmp_path):
    txt = tmp_path / "supplier.txt"
    txt.write_text("Acme supplier", encoding="utf-8")
    malformed_json = tmp_path / "quote.json"
    malformed_json.write_text("{not valid json", encoding="utf-8")
    return txt, malformed_json


class TestMultiFileConverter:
    def test_init_default_params(self, converter):
        """Test initialization with default parameters"""
        assert converter.encoding == "utf-8-sig"
        assert converter.json_content_key == "content"
        assert isinstance(converter, Component)

    def test_init_custom_params(self):
        """Test initialization with custom parameters"""
        converter = MultiFileConverter(encoding="latin-1", json_content_key="text")
        assert converter.encoding == "latin-1"
        assert converter.json_content_key == "text"

    def test_to_dict(self, converter):
        """Test serialization to dictionary"""
        data = component_to_dict(converter, "converter")
        assert data == {
            "type": "haystack.components.converters.multi_file_converter.MultiFileConverter",
            "init_parameters": {"encoding": "utf-8-sig", "json_content_key": "content"},
        }

    def test_from_dict(self):
        """Test deserialization from dictionary"""
        data = {
            "type": "haystack.components.converters.multi_file_converter.MultiFileConverter",
            "init_parameters": {"encoding": "latin-1", "json_content_key": "text"},
        }
        conv = component_from_dict(MultiFileConverter, data, "converter")
        assert conv.encoding == "latin-1"
        assert conv.json_content_key == "text"

    def test_wrapped_pipeline_serialization_round_trip(self, converter):
        restored = Pipeline.from_dict(converter.pipeline.to_dict())
        assert restored == converter.pipeline

    @pytest.mark.parametrize(
        "suffix,file_path",
        [
            ("csv", "csv/sample_1.csv"),
            ("docx", "docx/sample_docx.docx"),
            ("html", "html/what_is_haystack.html"),
            ("json", "json/json_conversion_testfile.json"),
            ("md", "markdown/sample.md"),
            ("pdf", "pdf/sample_pdf_1.pdf"),
            ("pptx", "pptx/sample_pptx.pptx"),
            ("txt", "txt/doc_1.txt"),
            ("xlsx", "xlsx/table_empty_rows_and_columns.xlsx"),
        ],
    )
    @pytest.mark.integration
    def test_run(self, test_files_path, converter, suffix, file_path):
        unclassified_bytestream = ByteStream(b"unclassified content")
        unclassified_bytestream.meta["content_type"] = "unknown_type"

        paths = [test_files_path / file_path, unclassified_bytestream]

        output = converter.run(sources=paths)
        docs = output["documents"]
        unclassified = output["unclassified"]

        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert docs[0].content is not None
        assert docs[0].meta["file_path"].endswith(suffix)

        assert len(unclassified) == 1
        assert isinstance(unclassified[0], ByteStream)
        assert unclassified[0].meta["content_type"] == "unknown_type"

    def test_run_with_meta(self, test_files_path, converter):
        """Test conversion with metadata"""
        paths = [test_files_path / "txt" / "doc_1.txt"]
        meta = {"language": "en", "author": "test"}
        output = converter.run(sources=paths, meta=meta)
        docs = output["documents"]
        assert docs[0].meta["language"] == "en"
        assert docs[0].meta["author"] == "test"

    def test_run_with_bytestream(self, converter):
        """Test converting ByteStream input"""
        bytestream = ByteStream(data=b"test content", mime_type="text/plain", meta={"file_path": "test.txt"})
        output = converter.run(sources=[bytestream])
        docs = output["documents"]
        assert len(docs) == 1
        assert docs[0].content == "test content"
        assert docs[0].meta["file_path"] == "test.txt"
        assert "failed" not in output

    def test_run_error_handling(self, test_files_path, converter, caplog):
        """Test error handling for non-existent files"""
        paths = [test_files_path / "non_existent.txt"]
        with caplog.at_level("WARNING"):
            output = converter.run(sources=paths)
            assert "File not found" in caplog.text
            assert len(output["failed"]) == 1

    def test_run_reports_failed_sources_of_every_converter(self, tmp_path, converter):
        contents = {
            "broken.csv": b"\xff invalid utf-8",
            "broken.docx": b"not a docx file",
            "empty.html": b"",
            "broken.json": b"{not valid json",
            "broken.md": b"\xff invalid utf-8",
            "broken.pdf": b"not a pdf file",
            "broken.pptx": b"not a pptx file",
            "broken.txt": b"\xff invalid utf-8",
            "broken.xlsx": b"not a xlsx file",
        }
        sources = []
        for file_name, content in contents.items():
            source = tmp_path / file_name
            source.write_bytes(content)
            sources.append(source)

        output = converter.run(sources=sources)

        assert output["documents"] == []
        assert sorted(output["failed"]) == sorted(sources)

    def test_run_with_converted_failed_and_unclassified_sources(self, tmp_path, converter, txt_and_malformed_json):
        txt, malformed_json = txt_and_malformed_json
        missing = tmp_path / "missing.txt"
        image = tmp_path / "image.png"
        image.write_bytes(b"not converted")

        output = converter.run(sources=[txt, malformed_json, missing, image])

        assert [doc.content for doc in output["documents"]] == ["Acme supplier"]
        assert sorted(output["failed"]) == sorted([malformed_json, missing])
        assert output["unclassified"] == [image]

    def test_run_reports_failed_source_with_same_file_name_as_converted_source(self, tmp_path, converter):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        valid_json = tmp_path / "a" / "data.json"
        valid_json.write_text('{"content": "valid"}', encoding="utf-8")
        malformed_json = tmp_path / "b" / "data.json"
        malformed_json.write_text("{not valid json", encoding="utf-8")

        output = converter.run(sources=[valid_json, malformed_json])

        assert [doc.content for doc in output["documents"]] == ["valid"]
        assert output["failed"] == [malformed_json]

    def test_run_reports_failed_bytestream_without_file_path(self, converter):
        valid_json = ByteStream(data=b'{"content": "valid"}', mime_type="application/json")
        malformed_json = ByteStream(data=b"{not valid json", mime_type="application/json")

        output = converter.run(sources=[valid_json, malformed_json])

        assert [doc.content for doc in output["documents"]] == ["valid"]
        assert output["failed"] == [malformed_json]

    def test_run_with_meta_reports_failed_source(self, converter, txt_and_malformed_json):
        txt, malformed_json = txt_and_malformed_json

        output = converter.run(sources=[txt, malformed_json], meta=[{"upload": 1}, {"upload": 2}])

        assert [doc.meta["upload"] for doc in output["documents"]] == [1]
        assert len(output["failed"]) == 1
        failed = output["failed"][0]
        assert isinstance(failed, ByteStream)
        assert failed.meta == {"file_path": str(malformed_json), "upload": 2}

    def test_run_with_only_failed_sources(self, converter, txt_and_malformed_json):
        _, malformed_json = txt_and_malformed_json

        output = converter.run(sources=[malformed_json])

        assert output == {"documents": [], "failed": [malformed_json]}

    def test_run_in_pipeline_reports_failed_source(self, converter, txt_and_malformed_json):
        txt, malformed_json = txt_and_malformed_json
        pipeline = Pipeline()
        pipeline.add_component("converter", converter)

        output = pipeline.run(data={"sources": [txt, malformed_json]})["converter"]

        assert [doc.content for doc in output["documents"]] == ["Acme supplier"]
        assert output["failed"] == [malformed_json]

    @pytest.mark.asyncio
    async def test_run_async_in_pipeline_reports_failed_source(self, converter, txt_and_malformed_json):
        txt, malformed_json = txt_and_malformed_json
        pipeline = Pipeline()
        pipeline.add_component("converter", converter)

        output = (await pipeline.run_async(data={"sources": [txt, malformed_json]}))["converter"]

        assert [doc.content for doc in output["documents"]] == ["Acme supplier"]
        assert output["failed"] == [malformed_json]

    @pytest.mark.integration
    def test_run_all_file_types(self, test_files_path, converter):
        """Test converting all supported file types in parallel"""
        paths = [
            test_files_path / "csv" / "sample_1.csv",
            test_files_path / "docx" / "sample_docx.docx",
            test_files_path / "html" / "what_is_haystack.html",
            test_files_path / "json" / "json_conversion_testfile.json",
            test_files_path / "markdown" / "sample.md",
            test_files_path / "txt" / "doc_1.txt",
            test_files_path / "pdf" / "sample_pdf_1.pdf",
            test_files_path / "pptx" / "sample_pptx.pptx",
            test_files_path / "xlsx" / "table_empty_rows_and_columns.xlsx",
        ]
        output = converter.run(sources=paths)
        docs = output["documents"]

        # Verify we got a document for each file
        assert len(docs) == len(paths)
        assert all(isinstance(doc, Document) for doc in docs)

    @pytest.mark.integration
    def test_run_in_pipeline(self, test_files_path, converter):
        pipeline = Pipeline(max_runs_per_component=1)
        pipeline.add_component("converter", converter)

        paths = [test_files_path / "txt" / "doc_1.txt", test_files_path / "pdf" / "sample_pdf_1.pdf"]

        output = pipeline.run(data={"sources": paths})
        docs = output["converter"]["documents"]

        assert len(docs) == 2
        assert all(isinstance(doc, Document) for doc in docs)
        assert all(doc.content is not None for doc in docs)
