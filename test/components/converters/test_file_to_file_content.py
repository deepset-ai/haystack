# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import base64
from pathlib import Path

import pytest

from haystack.components.converters.file_to_file_content import FileToFileContent
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import ByteStream


class TestFileToFileContent:
    def test_to_dict(self) -> None:
        converter = FileToFileContent()
        assert component_to_dict(converter, "converter") == {
            "init_parameters": {},
            "type": "haystack.components.converters.file_to_file_content.FileToFileContent",
        }

    def test_from_dict(self) -> None:
        data = {"init_parameters": {}, "type": "haystack.components.converters.file_to_file_content.FileToFileContent"}
        converter = component_from_dict(FileToFileContent, data, "name")
        assert component_to_dict(converter, "converter") == data

    @pytest.mark.parametrize(
        ("file_path", "mime_type"),
        [
            ("./test/test_files/pdf/sample_pdf_1.pdf", "application/pdf"),
            ("./test/test_files/txt/doc_1.txt", "text/plain"),
        ],
    )
    def test_run_with_valid_sources(self, file_path: str, mime_type: str) -> None:
        converter = FileToFileContent()
        results = converter.run(sources=[file_path])

        assert len(results["file_contents"]) == 1
        file_content = results["file_contents"][0]

        assert file_content.base64_data is not None
        assert file_content.mime_type == mime_type
        assert file_content.filename == Path(file_path).name
        assert file_content.extra == {}

        with open(file_path, "rb") as f:
            expected_base64 = base64.b64encode(f.read()).decode("utf-8")
        assert file_content.base64_data == expected_base64

    @pytest.mark.parametrize(
        ("file_path", "mime_type"),
        [
            ("./test/test_files/pdf/sample_pdf_1.pdf", "application/pdf"),
            ("./test/test_files/audio/answer.wav", "audio/x-wav"),
        ],
    )
    def test_run_with_bytestream_sources(self, file_path: str, mime_type: str) -> None:
        byte_stream = ByteStream.from_file_path(Path(file_path))

        converter = FileToFileContent()
        results = converter.run(sources=[byte_stream])

        assert len(results["file_contents"]) == 1
        file_content = results["file_contents"][0]

        assert file_content.base64_data is not None
        assert file_content.mime_type == mime_type
        assert file_content.filename == Path(file_path).name
        assert file_content.extra == {}

        expected_base64 = base64.b64encode(byte_stream.data).decode("utf-8")
        assert file_content.base64_data == expected_base64

        anonymous_stream = ByteStream(data=byte_stream.data, mime_type=mime_type)
        results = converter.run(sources=[anonymous_stream])
        assert results["file_contents"][0].filename is None

    @pytest.mark.parametrize(
        ("meta", "expected_filename"),
        [
            ({"file_name": "report.pdf"}, "report.pdf"),
            ({"file_path": "/tmp/uploads/report.pdf"}, "report.pdf"),
            ({"file_name": "report.pdf", "file_path": "/tmp/uploads/1234.pdf"}, "report.pdf"),
        ],
    )
    def test_run_with_bytestream_uses_meta_filename(self, meta: dict[str, str], expected_filename: str) -> None:
        byte_stream = ByteStream.from_file_path(Path("./test/test_files/pdf/sample_pdf_1.pdf"), meta=meta)

        converter = FileToFileContent()
        results = converter.run(sources=[byte_stream])

        assert results["file_contents"][0].filename == expected_filename

    def test_run_with_no_sources(self) -> None:
        converter = FileToFileContent()
        results = converter.run(sources=[])
        assert results == {"file_contents": []}

    def test_run_with_invalid_source_type(self, caplog: pytest.LogCaptureFixture) -> None:
        converter = FileToFileContent()
        # The invalid source type is what this test exercises.
        converter.run(sources=[123])  # type: ignore[list-item]
        assert "Could not read" in caplog.text

    def test_run_with_non_existent_file(self, caplog: pytest.LogCaptureFixture) -> None:
        converter = FileToFileContent()
        converter.run(sources=["./non_existent_file.pdf"])
        assert "Could not read" in caplog.text

    def test_run_with_empty_bytestream(self) -> None:
        byte_stream = ByteStream(data=b"")

        converter = FileToFileContent()
        results = converter.run(sources=[byte_stream])

        assert results["file_contents"] == []

    def test_run_with_extra_dict(self) -> None:
        converter = FileToFileContent()
        extra = {"key": "value"}
        results = converter.run(sources=["./test/test_files/txt/doc_1.txt"], extra=extra)

        assert len(results["file_contents"]) == 1
        assert results["file_contents"][0].extra == extra

    def test_run_with_extra_list(self) -> None:
        converter = FileToFileContent()
        sources: list[str | Path | ByteStream] = ["./test/test_files/txt/doc_1.txt", "./test/test_files/txt/doc_2.txt"]
        extra = [{"key": "value1"}, {"key": "value2"}]
        results = converter.run(sources=sources, extra=extra)

        assert len(results["file_contents"]) == 2
        assert results["file_contents"][0].extra == {"key": "value1"}
        assert results["file_contents"][1].extra == {"key": "value2"}

    def test_run_with_extra_dict_does_not_share_reference(self) -> None:
        # A single ``extra`` dict is applied to every source; each FileContent must get its own copy
        # so that mutating one file's ``extra`` downstream does not leak into the others.
        converter = FileToFileContent()
        sources: list[str | Path | ByteStream] = ["./test/test_files/txt/doc_1.txt", "./test/test_files/txt/doc_2.txt"]
        results = converter.run(sources=sources, extra={"tenant": "acme"})

        file_contents = results["file_contents"]
        assert len(file_contents) == 2
        assert file_contents[0].extra is not file_contents[1].extra

        file_contents[0].extra["page"] = 1
        assert "page" not in file_contents[1].extra

    def test_run_skips_empty_files_among_valid(self, caplog: pytest.LogCaptureFixture) -> None:
        byte_stream_empty = ByteStream(data=b"")
        valid_source = "./test/test_files/txt/doc_1.txt"

        converter = FileToFileContent()
        results = converter.run(sources=[byte_stream_empty, valid_source])

        assert len(results["file_contents"]) == 1
        assert "empty" in caplog.text
