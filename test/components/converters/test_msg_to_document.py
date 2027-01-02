# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import PropertyMock, patch

import pytest
from oxmsg import Message

from haystack import Document
from haystack.components.converters.msg import MSGToDocument
from haystack.dataclasses import ByteStream


class TestMSGToDocument:
    @pytest.mark.parametrize(
        ("bytestream_meta", "expected_parent_meta"),
        [({}, {}), ({"file_path": None}, {"parent_file_path": None})],
        ids=["no_file_path", "null_file_path"],
    )
    def test_run_bytestream_without_file_path(self, test_files_path, bytestream_meta, expected_parent_meta):
        """A ByteStream source without a usable 'file_path' in its meta must not raise."""
        converter = MSGToDocument()
        data = (test_files_path / "msg" / "sample.msg").read_bytes()
        bytestream = ByteStream(data=data, meta=bytestream_meta)

        result = converter.run(sources=[bytestream], meta={"date_added": "2021-09-01T00:00:00"})

        assert len(result["documents"]) == 1
        assert result["documents"][0].meta == {**bytestream_meta, "date_added": "2021-09-01T00:00:00"}
        assert len(result["attachments"]) == 1
        assert result["attachments"][0].meta == {
            "date_added": "2021-09-01T00:00:00",
            "file_path": "sample_pdf_1.pdf",
            **expected_parent_meta,
        }

    def test_run(self, test_files_path):
        converter = MSGToDocument(store_full_path=True)
        paths = [test_files_path / "msg" / "sample.msg"]
        result = converter.run(sources=paths, meta={"date_added": "2021-09-01T00:00:00"})
        assert len(result["documents"]) == 1
        document = result["documents"][0]
        assert isinstance(document, Document)
        assert document.content is not None
        assert document.content.startswith('From: "Example Alice"')
        assert result["documents"][0].meta == {
            "date_added": "2021-09-01T00:00:00",
            "file_path": str(test_files_path / "msg" / "sample.msg"),
        }
        assert len(result["attachments"]) == 1
        attachment = result["attachments"][0]
        assert isinstance(attachment, ByteStream)
        assert attachment.mime_type == "application/pdf"
        assert result["attachments"][0].meta == {
            "date_added": "2021-09-01T00:00:00",
            "parent_file_path": str(test_files_path / "msg" / "sample.msg"),
            "file_path": "sample_pdf_1.pdf",
        }

    @pytest.mark.parametrize(
        ("headers", "expected_lines"),
        [
            (
                {"To": "custom to", "Cc": "custom cc", "Bcc": "custom bcc"},
                ["To: custom to", "Cc: custom cc", "Bcc: custom bcc"],
            ),
            (
                {},
                [
                    "To: Example Alice alice.tester@example.com",
                    "Cc: bob.recipient01@example.com bob.recipient01@example.com",
                    "Bcc: carol.receiver01@example.com carol.receiver01@example.com",
                ],
            ),
            (
                {"To": "", "cC": "custom cc", "Bcc": " \t"},
                [
                    "To: Example Alice alice.tester@example.com",
                    "Cc: custom cc",
                    "Bcc: carol.receiver01@example.com carol.receiver01@example.com",
                ],
            ),
        ],
        ids=["headers", "missing-headers", "strange-headers"],
    )
    def test_run_recipients_from_headers_or_table(self, test_files_path, headers, expected_lines):
        with patch.object(Message, "message_headers", new_callable=PropertyMock, return_value=headers):
            result = MSGToDocument().run(sources=[test_files_path / "msg" / "sample.msg"])

        document = result["documents"][0]
        assert isinstance(document, Document)
        assert document.content is not None
        assert [
            line for line in document.content.splitlines() if line.startswith(("To:", "Cc:", "Bcc:"))
        ] == expected_lines

    @pytest.mark.parametrize("plain_text_body", [None, "", " \r\n"], ids=["missing", "empty", "blank"])
    def test_run_uses_html_body_without_plain_text_body(self, test_files_path, plain_text_body):
        """Outlook on the web can save a message with only an HTML body."""
        with patch.object(Message, "body", new_callable=PropertyMock, return_value=plain_text_body):
            result = MSGToDocument().run(sources=[test_files_path / "msg" / "sample.msg"])

        document = result["documents"][0]
        assert isinstance(document, Document)
        assert document.content is not None
        assert "Subject: This is a Subject" in document.content
        assert "This is an example email with a body" in document.content

    def test_run_prefers_plain_text_body_over_html_body(self, test_files_path):
        result = MSGToDocument().run(sources=[test_files_path / "msg" / "sample.msg"])

        document = result["documents"][0]
        assert isinstance(document, Document)
        assert document.content is not None
        assert "This is an example email with a body" in document.content
        assert "<html>" not in document.content

    def test_run_wrong_file_type(self, test_files_path, caplog):
        converter = MSGToDocument(store_full_path=False)
        paths = [test_files_path / "pdf" / "sample_pdf_1.pdf"]
        result = converter.run(sources=paths, meta={"date_added": "2021-09-01T00:00:00"})
        assert len(result["documents"]) == 0
        assert "msg_file is not an Outlook MSG file" in caplog.text

    def test_run_empty_sources(self, test_files_path):
        converter = MSGToDocument(store_full_path=False)
        result = converter.run(sources=[])
        assert len(result["documents"]) == 0
        assert len(result["attachments"]) == 0
