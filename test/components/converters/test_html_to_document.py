# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from haystack.components.converters import HTMLToDocument
from haystack.dataclasses import ByteStream


class TestHTMLToDocument:
    def test_serde(self):
        converter = HTMLToDocument(encoding="utf-8", extract_metadata=True, extraction_kwargs={"favor_precision": True})
        serde_data = converter.to_dict()
        new_converter = HTMLToDocument.from_dict(serde_data)
        assert new_converter.extraction_kwargs == converter.extraction_kwargs
        assert new_converter.encoding == converter.encoding
        assert new_converter.extract_metadata is True

    def test_run(self, test_files_path):
        sources = [test_files_path / "html" / "what_is_haystack.html"]
        converter = HTMLToDocument()
        results = converter.run(sources=sources, meta={"test": "TEST"})
        docs = results["documents"]
        assert len(docs) == 1
        assert "Haystack" in docs[0].content
        assert docs[0].meta["test"] == "TEST"

    def test_run_difficult_html(self, test_files_path):
        converter = HTMLToDocument()
        result = converter.run(sources=[Path(test_files_path / "html" / "paul_graham_superlinear.html")])

        assert len(result["documents"]) == 1
        assert "Superlinear" in result["documents"][0].content

    def test_mixed_sources_run(self, test_files_path):
        path = test_files_path / "html" / "what_is_haystack.html"
        sources = [path, str(path), ByteStream.from_file_path(path)]

        converter = HTMLToDocument()
        results = converter.run(sources=sources)
        docs = results["documents"]
        assert len(docs) == 3
        for doc in docs:
            assert "Haystack" in doc.content

    @pytest.mark.parametrize(
        ("input_encoding", "converter_encoding"), [("utf-16", None), ("latin-1", "latin-1")], ids=["auto", "explicit"]
    )
    def test_run_decodes_html(self, input_encoding, converter_encoding):
        html = "<html><body><p>café</p></body></html>".encode(input_encoding)
        converter = HTMLToDocument(encoding=converter_encoding)

        result = converter.run(sources=[ByteStream(data=html)])

        assert [doc.content for doc in result["documents"]] == ["café"]

    @patch("haystack.components.converters.html.extract", return_value="test")
    def test_run_merges_extraction_kwargs(self, mock_extract):
        stream = ByteStream(data=b"<html><body><p>Test</p></body></html>")
        converter = HTMLToDocument(extraction_kwargs={"favor_precision": True, "include_tables": False})

        converter.run(sources=[stream], extraction_kwargs={"favor_precision": False})

        mock_extract.assert_called_once_with(stream.data, favor_precision=False, include_tables=False)


class TestSourceMetadata:
    @pytest.mark.parametrize("store_full_path", [True, False])
    def test_run_with_store_full_path(self, test_files_path, store_full_path):
        converter = HTMLToDocument(store_full_path=store_full_path)
        sources = [test_files_path / "html" / "what_is_haystack.html"]

        results = converter.run(sources=sources)
        docs = results["documents"]

        assert len(docs) == 1
        assert "Haystack" in docs[0].content
        assert docs[0].meta["file_path"] == (str(sources[0]) if store_full_path else sources[0].name)

    def test_run_bytestream_metadata(self, test_files_path):
        converter = HTMLToDocument()
        path = test_files_path / "html" / "what_is_haystack.html"
        stream = ByteStream.from_file_path(
            filepath=path, meta={"content_type": "text/html", "url": "test_url", "file_path": ""}
        )

        results = converter.run(sources=[stream])
        docs = results["documents"]

        assert len(docs) == 1
        assert docs[0].meta == {"content_type": "text/html", "url": "test_url", "file_path": ""}

    def test_run_bytestream_doc_overlapping_metadata(self, test_files_path):
        converter = HTMLToDocument()
        path = test_files_path / "html" / "what_is_haystack.html"
        stream = ByteStream.from_file_path(filepath=path, meta={"content_type": "text/html", "url": "test_url_correct"})

        # "url" supplied by the user overwrites value present in metadata
        metadata = [{"file_name": "what_is_haystack.html", "url": "test_url_new"}]
        results = converter.run(sources=[stream], meta=metadata)
        docs = results["documents"]

        assert len(docs) == 1
        assert docs[0].meta == {
            "file_name": "what_is_haystack.html",
            "file_path": path.name,
            "content_type": "text/html",
            "url": "test_url_new",
        }


class TestExtractMetadata:
    def test_run_with_extract_metadata(self, test_files_path):
        sources = [test_files_path / "html" / "what_is_haystack.html"]
        default_doc = HTMLToDocument().run(sources=sources)["documents"][0]

        doc = HTMLToDocument(extract_metadata=True).run(sources=sources)["documents"][0]

        assert "html_title" not in default_doc.meta
        assert doc.content == default_doc.content
        assert doc.meta["file_path"] == "what_is_haystack.html"
        # Some Trafilatura versions strip the " | Haystack" site name suffix from the title.
        assert doc.meta["html_title"].startswith("What is Haystack?")
        assert doc.meta["html_description"].startswith("Haystack is an open source Python framework")
        assert doc.meta["html_sitename"] == "Haystack"
        assert "html_author" not in doc.meta

    @pytest.mark.parametrize(
        ("meta", "expected_title"), [(None, "Stream title"), ({"html_title": "User title"}, "User title")]
    )
    def test_run_with_extract_metadata_precedence(self, test_files_path, meta, expected_title):
        stream = ByteStream.from_file_path(
            filepath=test_files_path / "html" / "what_is_haystack.html", meta={"html_title": "Stream title"}
        )
        converter = HTMLToDocument(extract_metadata=True)

        doc = converter.run(sources=[stream], meta=meta)["documents"][0]

        assert doc.meta["html_title"] == expected_title

    @pytest.mark.parametrize(
        "mock_kwargs", [{"side_effect": ValueError("broken page")}, {"return_value": None}], ids=["error", "none"]
    )
    def test_run_with_extract_metadata_keeps_document_when_metadata_extraction_fails(
        self, test_files_path, caplog, mock_kwargs
    ):
        sources = [test_files_path / "html" / "what_is_haystack.html"]
        converter = HTMLToDocument(extract_metadata=True)

        with patch("haystack.components.converters.html.trafilatura_extract_metadata", **mock_kwargs):
            with caplog.at_level(logging.WARNING):
                docs = converter.run(sources=sources)["documents"]

        assert len(docs) == 1
        assert "Haystack" in docs[0].content
        assert docs[0].meta == {"file_path": "what_is_haystack.html"}
        if "side_effect" in mock_kwargs:
            assert "Could not extract page metadata from" in caplog.text


class TestSkippedSources:
    def test_run_skips_missing_file(self, caplog):
        sources: list[str | Path | ByteStream] = ["non_existing_file.html"]
        converter = HTMLToDocument()
        with caplog.at_level(logging.WARNING):
            results = converter.run(sources=sources)
            assert "Could not read non_existing_file.html" in caplog.text
            assert results["documents"] == []

    def test_run_empty_bytestream(self, caplog):
        """
        Test that an empty ByteStream is skipped without invoking extraction,
        so no noisy lxml parse errors are emitted.
        """
        empty_stream = ByteStream(data=b"", mime_type="text/html")
        converter = HTMLToDocument()

        with patch("haystack.components.converters.html.extract") as mock_extract:
            with caplog.at_level(logging.WARNING):
                results = converter.run(sources=[empty_stream])

        assert results["documents"] == []
        mock_extract.assert_not_called()
        assert "because it is empty" in caplog.text

    @pytest.mark.parametrize(
        ("encoding", "warning"), [(None, "No text could be extracted from"), ("utf-8", "Failed to extract text from")]
    )
    def test_run_skips_source_without_extractable_text(self, test_files_path, caplog, encoding, warning):
        sources = [test_files_path / "audio" / "answer.wav"]
        converter = HTMLToDocument(encoding=encoding)
        with caplog.at_level(logging.WARNING):
            results = converter.run(sources=sources)

        assert warning in caplog.text
        assert results["documents"] == []
