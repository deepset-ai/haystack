# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from haystack.components.converters.markdown import MarkdownToDocument
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import ByteStream


class TestMarkdownToDocument:
    def test_init_params_default(self):
        converter = MarkdownToDocument()
        assert converter.table_to_single_line is False
        assert converter.progress_bar is True
        assert converter.encoding == "utf-8-sig"
        assert converter.extract_frontmatter is False

    def test_init_params_custom(self):
        converter = MarkdownToDocument(table_to_single_line=True, progress_bar=False, store_full_path=False)
        assert converter.table_to_single_line is True
        assert converter.progress_bar is False
        assert converter.store_full_path is False

    @pytest.mark.parametrize("progress_bar", [True, False])
    def test_progress_bar_override_is_resolved_for_each_run(self, monkeypatch, progress_bar):
        converter = MarkdownToDocument(progress_bar=progress_bar)
        source = ByteStream(data=b"# Example\nDocument text.")
        with patch(
            "haystack.components.converters.markdown.tqdm", side_effect=lambda iterable, **kwargs: iterable
        ) as bar:
            for value, expected in [("0", False), ("1", True), (None, progress_bar)]:
                if value is None:
                    monkeypatch.delenv("HAYSTACK_PROGRESS_BARS", raising=False)
                else:
                    monkeypatch.setenv("HAYSTACK_PROGRESS_BARS", value)
                result = converter.run(sources=[source])
                assert "Document text." in result["documents"][0].content
                assert bar.call_args.kwargs["disable"] is not expected
                assert converter.progress_bar is progress_bar
                data = component_to_dict(obj=converter, name="converter")
                restored = component_from_dict(cls=MarkdownToDocument, data=data, name="converter")
                assert restored.progress_bar is progress_bar

    @pytest.mark.integration
    def test_run(self, test_files_path):
        converter = MarkdownToDocument()
        sources = [test_files_path / "markdown" / "sample.md"]
        results = converter.run(sources=sources)
        docs = results["documents"]

        assert len(docs) == 1
        for doc in docs:
            assert "What to build with Haystack" in doc.content
            assert "# git clone https://github.com/deepset-ai/haystack.git" in doc.content

    def test_run_preserves_markdown_table_by_default(self):
        source = ByteStream(data=b"| A | B |\n| --- | --- |\n| one | two |")
        converter = MarkdownToDocument()

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == "| A | B |\n| --- | --- |\n| one | two |"

    def test_run_keeps_table_cells_apart_on_a_single_line(self):
        converter = MarkdownToDocument(table_to_single_line=True)
        source = ByteStream(
            b"Team:\n\n| Name | Role |\n| --- | --- |\n| Ada | Engineer |\n| Grace | Admiral |\n\nThat is all.\n"
        )

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == "Team:\n\nName Role Ada Engineer Grace Admiral\n\nThat is all."

    def test_run_keeps_consecutive_tables_apart(self):
        source = ByteStream(
            data=(b"| A | B |\n| --- | --- |\n| one | two |\n\n| C | D |\n| --- | --- |\n| three | four |")
        )
        converter = MarkdownToDocument(table_to_single_line=True)

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == "A B one two\n\nC D three four"

    @pytest.mark.parametrize("line_break", ["<br>", "<br/>", "<br />", "<BR>", '<br class="x">', "</br>"])
    def test_run_keeps_words_around_line_break_tag_apart(self, line_break):
        source = ByteStream.from_string(f"Monday{line_break}Tuesday")
        converter = MarkdownToDocument()

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == "Monday Tuesday"

    @pytest.mark.parametrize(
        ("table_to_single_line", "expected"),
        [(False, "| A | B |\n| --- | --- |\n| one | two three |"), (True, "A B one two three")],
    )
    def test_run_keeps_words_around_line_break_tag_in_table_cell_apart(self, table_to_single_line, expected):
        source = ByteStream(data=b"| A | B |\n| --- | --- |\n| one | two<br>three |")
        converter = MarkdownToDocument(table_to_single_line=table_to_single_line)

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == expected

    def test_run_drops_other_inline_html_tags_without_adding_spaces(self):
        source = ByteStream(data=b"H<sub>2</sub>O and a<branch>b")
        converter = MarkdownToDocument()

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == "H2O and ab"

    @pytest.mark.parametrize(
        ("html", "expected"),
        [
            (
                "<table>\n<tr><th>Plan</th><th>Limit</th></tr>\n<tr><td>Free</td><td>100 requests</td></tr>\n</table>",
                "Plan Limit\nFree 100 requests",
            ),
            ("<ul><li>Create users</li><li>Reset passwords</li></ul>", "Create users Reset passwords"),
            ("<p>Monday<br>Tuesday</p>", "Monday Tuesday"),
        ],
        ids=["table", "list", "line_break"],
    )
    def test_run_keeps_words_in_html_block_apart(self, html, expected):
        documents = MarkdownToDocument().run(sources=[ByteStream.from_string(html)])["documents"]

        assert documents[0].content == expected

    def test_run_drops_inline_tags_in_html_block_without_adding_spaces(self):
        source = ByteStream.from_string("<p>H<sub>2</sub>O is <b>wet</b>.</p>")

        documents = MarkdownToDocument().run(sources=[source])["documents"]

        assert documents[0].content == "H2O is wet."

    def test_run_with_store_full_path_false(self, test_files_path):
        """
        Test if the component runs correctly with store_full_path=False
        """
        converter = MarkdownToDocument(store_full_path=False)
        sources = [test_files_path / "markdown" / "sample.md"]
        results = converter.run(sources=sources)
        docs = results["documents"]

        assert len(docs) == 1
        for doc in docs:
            assert "What to build with Haystack" in doc.content
            assert "# git clone https://github.com/deepset-ai/haystack.git" in doc.content
            assert doc.meta["file_path"] == "sample.md"

    def test_run_calls_normalize_metadata(self, test_files_path):
        bytestream = ByteStream(data=b"test", meta={"author": "test_author", "language": "en"})

        converter = MarkdownToDocument()

        with patch("haystack.components.converters.markdown.normalize_metadata") as normalize_metadata:
            normalize_metadata.return_value = [{"language": "it"}, {"language": "it"}]

            converter.run(sources=[bytestream, test_files_path / "markdown" / "sample.md"], meta={"language": "it"})

        # check that the metadata normalizer is called properly
        normalize_metadata.assert_called_with(meta={"language": "it"}, sources_count=2)

    def test_run_with_meta(self, test_files_path):
        bytestream = ByteStream(data=b"test", meta={"author": "test_author", "language": "en"})

        converter = MarkdownToDocument()

        with patch("haystack.components.converters.markdown.MarkdownIt.render") as mock_render:
            mock_render.return_value = "test"
            output = converter.run(
                sources=[bytestream, test_files_path / "markdown" / "sample.md"], meta={"language": "it"}
            )

        # check that the metadata from the bytestream is merged with that from the meta parameter
        assert output["documents"][0].meta["author"] == "test_author"
        assert output["documents"][0].meta["language"] == "it"
        assert output["documents"][1].meta["language"] == "it"

    def test_run_extracts_yaml_frontmatter_into_metadata(self):
        bytestream = ByteStream(
            data=(
                b"---\n"
                b"ticker: AAPL\n"
                b"date: 2026-06-12\n"
                b"rating_score: 4\n"
                b"source: earnings_call\n"
                b"tags:\n"
                b"  - guidance\n"
                b"---\n"
                b"# Thesis\n"
                b"Revenue guidance improved.\n"
            ),
            meta={"file_path": "/tmp/aapl.md"},
        )

        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        output = converter.run(sources=[bytestream])
        document = output["documents"][0]

        assert "Revenue guidance improved." in document.content
        assert "ticker: AAPL" not in document.content
        assert document.meta["ticker"] == "AAPL"
        assert document.meta["date"] == "2026-06-12"
        assert document.meta["rating_score"] == 4
        assert document.meta["source"] == "earnings_call"
        assert document.meta["tags"] == ["guidance"]
        assert document.meta["file_path"] == "aapl.md"

    @pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
    def test_run_extracts_empty_frontmatter_without_consuming_body(self, line_ending):
        markdown = (
            f"---{line_ending}"
            f"---{line_ending}"
            f"# Important heading{line_ending}"
            f"{line_ending}"
            f"Summary: evidence must be preserved.{line_ending}"
            f"{line_ending}"
            f"---{line_ending}"
            f"{line_ending}"
            f"Tail."
        )
        bytestream = ByteStream(data=markdown.encode())

        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        output = converter.run(sources=[bytestream])
        document = output["documents"][0]

        assert document.content == "Important heading\n\nSummary: evidence must be preserved.\n\nTail."
        assert document.meta == {}

    def test_run_keeps_frontmatter_as_content_by_default(self):
        bytestream = ByteStream(data=b"---\nticker: AAPL\n---\n# Thesis\n")

        converter = MarkdownToDocument(progress_bar=False)
        output = converter.run(sources=[bytestream])
        document = output["documents"][0]

        assert "ticker: AAPL" in document.content
        assert "ticker" not in document.meta

    def test_run_meta_overrides_frontmatter_metadata(self):
        bytestream = ByteStream(
            data=b"---\nticker: AAPL\nsource: filing\n---\n# Thesis\n", meta={"source": "bytestream"}
        )

        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        output = converter.run(sources=[bytestream], meta={"ticker": "MSFT"})
        document = output["documents"][0]

        assert document.meta["ticker"] == "MSFT"
        assert document.meta["source"] == "filing"

    def test_run_keeps_malformed_frontmatter_as_content_and_logs_warning(self, caplog):
        bytestream = ByteStream(data=b"---\nticker: [AAPL\n---\n# Thesis\n")

        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        with caplog.at_level(logging.WARNING):
            output = converter.run(sources=[bytestream])

        document = output["documents"][0]
        assert "ticker: [AAPL" in document.content
        assert "ticker" not in document.meta
        assert "Could not parse YAML frontmatter" in caplog.text

    def test_run_keeps_unserializable_frontmatter_as_content_and_logs_warning(self, caplog):
        bytestream = ByteStream(data=b"---\ncycle: &cycle\n  - *cycle\n---\n# Thesis\n")

        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        with caplog.at_level(logging.WARNING):
            output = converter.run(sources=[bytestream])

        document = output["documents"][0]
        assert "cycle:" in document.content
        assert "cycle" not in document.meta
        assert "Could not convert YAML frontmatter" in caplog.text

    @pytest.mark.integration
    def test_run_wrong_file_type(self, test_files_path, caplog):
        """
        Test if the component runs correctly when an input file is not of the expected type.
        """
        sources = [test_files_path / "audio" / "answer.wav"]
        converter = MarkdownToDocument()
        with caplog.at_level(logging.WARNING):
            output = converter.run(sources=sources)
            assert "codec can't decode byte" in caplog.text

        docs = output["documents"]
        assert not docs

    @pytest.mark.integration
    def test_run_error_handling(self, caplog):
        """
        Test if the component correctly handles errors.
        """
        sources: list[str | Path | ByteStream] = ["non_existing_file.md"]
        converter = MarkdownToDocument()
        with caplog.at_level(logging.WARNING):
            result = converter.run(sources=sources)
            assert "Could not read non_existing_file.md" in caplog.text
            assert not result["documents"]

    def test_mixed_sources_run(self, test_files_path):
        """
        Test if the component runs correctly if the input is a mix of strings, paths and ByteStreams.
        """
        sources = [
            test_files_path / "markdown" / "sample.md",
            str((test_files_path / "markdown" / "sample.md").absolute()),
        ]
        with open(test_files_path / "markdown" / "sample.md", "rb") as f:
            byte_stream = f.read()
            sources.append(ByteStream(byte_stream))

        converter = MarkdownToDocument()
        output = converter.run(sources=sources)
        docs = output["documents"]
        assert len(docs) == 3
        for doc in docs:
            assert "What to build with Haystack" in doc.content
            assert "# git clone https://github.com/deepset-ai/haystack.git" in doc.content

    def test_bytestream_encoding_from_meta(self):
        """
        Test that a non-UTF-8 ByteStream is decoded using the encoding specified in its meta.
        """
        # "caf\xe9" is "café" in latin-1; decoding as utf-8 would raise UnicodeDecodeError.
        latin1_md = "# caf\xe9".encode("latin-1")
        bytestream = ByteStream(data=latin1_md, meta={"encoding": "latin-1"})

        converter = MarkdownToDocument(progress_bar=False)
        output = converter.run(sources=[bytestream])
        docs = output["documents"]

        assert len(docs) == 1
        assert "café" in docs[0].content

    def test_bytestream_encoding_from_init(self):
        """
        Test that the encoding passed to __init__ is used as a fallback when not set in ByteStream meta.
        """
        latin1_md = "# caf\xe9".encode("latin-1")
        bytestream = ByteStream(data=latin1_md)

        converter = MarkdownToDocument(encoding="latin-1", progress_bar=False)
        output = converter.run(sources=[bytestream])
        docs = output["documents"]

        assert len(docs) == 1
        assert "café" in docs[0].content

    def test_run_utf8_with_bom(self, tmp_path):
        """
        A Markdown file saved as UTF-8 with a byte order mark must not leak the BOM.

        The BOM lands immediately before the leading "#", which is exactly where a
        heading parser expects the start of the line. The BOM is in the bytes, so this
        is not platform specific.
        """
        path = tmp_path / "bom.md"
        path.write_text("# Heading\n\ncafé body\n", encoding="utf-8-sig")
        assert path.read_bytes().startswith(b"\xef\xbb\xbf")

        docs = MarkdownToDocument().run(sources=[str(path)])["documents"]

        assert len(docs) == 1
        assert not docs[0].content.startswith("﻿")
        # the BOM sits immediately before the leading "#", so with it present the
        # heading is not recognised and the marker is emitted as literal body text
        assert docs[0].content.startswith("Heading")
        assert "#" not in docs[0].content
        assert "café body" in docs[0].content

    def test_run_utf8_without_bom_is_unchanged(self, tmp_path):
        """Reading a plain UTF-8 Markdown file must keep working."""
        path = tmp_path / "plain.md"
        path.write_text("# Heading\n\ncafé body\n", encoding="utf-8")
        assert not path.read_bytes().startswith(b"\xef\xbb\xbf")

        docs = MarkdownToDocument().run(sources=[str(path)])["documents"]

        assert len(docs) == 1
        assert "café body" in docs[0].content
