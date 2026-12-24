# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import io
import logging
import os
from pathlib import Path
from typing import Literal

import pytest
from pptx import Presentation
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches

from haystack.components.converters.pptx import PPTXTableFormat, PPTXToDocument
from haystack.core.serialization import component_from_dict
from haystack.dataclasses import ByteStream


def _pptx_with_speaker_notes() -> ByteStream:
    """
    Creates a PPTX file with two slides: the first one has speaker notes with a link, the second one has no notes.
    """
    presentation = Presentation()
    first_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    first_slide.shapes.add_textbox(left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)).text = "Q3 Results"
    notes = first_slide.notes_slide.notes_text_frame
    notes.text = "Revenue grew 18%."
    run = notes.add_paragraph().add_run()
    run.text = "Report"
    run.hyperlink.address = "https://example.com"

    second_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    second_slide.shapes.add_textbox(left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)).text = "Thanks"

    source = io.BytesIO()
    presentation.save(source)
    return ByteStream(data=source.getvalue())


def _pptx_with_next_slide_link() -> ByteStream:
    """
    Creates a PPTX file with two slides: the first one has a run linking to the next slide
    (a slide-show action with no URL), the second one has a run with an ordinary web link.
    """
    presentation = Presentation()
    first_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    text_frame = first_slide.shapes.add_textbox(
        left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)
    ).text_frame
    text_frame.text = "First slide. "
    run = text_frame.paragraphs[0].add_run()
    run.text = "Go to next slide"
    hlink = OxmlElement("a:hlinkClick")
    hlink.set("action", "ppaction://hlinksldjump")
    run._r.get_or_add_rPr().append(hlink)

    second_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    text_frame = second_slide.shapes.add_textbox(
        left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)
    ).text_frame
    text_frame.text = "Second slide. "
    run = text_frame.paragraphs[0].add_run()
    run.text = "Example"
    run.hyperlink.address = "https://example.com"

    source = io.BytesIO()
    presentation.save(source)
    return ByteStream(data=source.getvalue())


def _pptx_with_table() -> ByteStream:
    """
    Creates a PPTX file with one slide holding a two-column table.
    """
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    table = slide.shapes.add_table(
        rows=2, cols=2, left=Inches(1), top=Inches(1), width=Inches(4), height=Inches(1)
    ).table
    table.cell(row_idx=0, col_idx=0).text = "Region"
    table.cell(row_idx=0, col_idx=1).text = "Revenue"
    table.cell(row_idx=1, col_idx=0).text = "EMEA"
    table.cell(row_idx=1, col_idx=1).text = "1,200"

    source = io.BytesIO()
    presentation.save(source)
    return ByteStream(data=source.getvalue())


class TestPPTXToDocument:
    def test_run(self, test_files_path):
        """
        Test if the component runs correctly.
        """
        bytestream = ByteStream.from_file_path(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["file_path"] = str(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["key"] = "value"
        first_path = str(test_files_path / "pptx" / "sample_pptx.pptx")
        files: list[str | Path | ByteStream] = [first_path, bytestream]
        converter = PPTXToDocument()
        output = converter.run(sources=files)
        docs = output["documents"]

        assert len(docs) == 2
        assert (
            "Sample Title Slide\nJane Doe\fTitle of First Slide\nThis is a bullet point\nThis is another bullet point"
            in docs[0].content
        )
        assert (
            "Sample Title Slide\nJane Doe\fTitle of First Slide\nThis is a bullet point\nThis is another bullet point"
            in docs[0].content
        )
        assert docs[0].meta["file_path"] == os.path.basename(first_path)
        assert docs[1].meta == {"file_path": os.path.basename(bytestream.meta["file_path"]), "key": "value"}

    def test_run_error_non_existent_file(self, caplog):
        sources: list[str | Path | ByteStream] = ["non_existing_file.pptx"]
        converter = PPTXToDocument()
        with caplog.at_level(logging.WARNING):
            results = converter.run(sources=sources)
            assert "Could not read non_existing_file.pptx" in caplog.text
            assert results["documents"] == []

    def test_run_error_wrong_file_type(self, caplog, test_files_path):
        sources: list[str | Path | ByteStream] = [str(test_files_path / "txt" / "doc_1.txt")]
        converter = PPTXToDocument()
        with caplog.at_level(logging.WARNING):
            results = converter.run(sources=sources)
            assert "doc_1.txt and convert it" in caplog.text
            assert results["documents"] == []

    def test_run_with_meta(self, test_files_path):
        bytestream = ByteStream.from_file_path(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["file_path"] = str(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["key"] = "value"

        converter = PPTXToDocument()
        output = converter.run(sources=[bytestream], meta=[{"language": "it"}])
        document = output["documents"][0]

        assert document.meta == {
            "file_path": os.path.basename(test_files_path / "pptx" / "sample_pptx.pptx"),
            "key": "value",
            "language": "it",
        }

    def test_run_with_store_full_path_false(self, test_files_path):
        """
        Test if the component runs correctly with store_full_path=False
        """
        bytestream = ByteStream.from_file_path(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["file_path"] = str(test_files_path / "pptx" / "sample_pptx.pptx")
        bytestream.meta["key"] = "value"

        converter = PPTXToDocument(store_full_path=False)
        output = converter.run(sources=[bytestream], meta=[{"language": "it"}])
        document = output["documents"][0]

        assert document.meta == {"file_path": "sample_pptx.pptx", "key": "value", "language": "it"}

    def test_to_dict(self):
        converter = PPTXToDocument(
            link_format="markdown", store_full_path=True, include_speaker_notes=True, table_format="markdown"
        )
        data = converter.to_dict()
        assert data == {
            "type": "haystack.components.converters.pptx.PPTXToDocument",
            "init_parameters": {
                "link_format": "markdown",
                "store_full_path": True,
                "include_speaker_notes": True,
                "table_format": "markdown",
            },
        }

    def test_to_dict_defaults(self):
        converter = PPTXToDocument()
        data = converter.to_dict()
        assert data == {
            "type": "haystack.components.converters.pptx.PPTXToDocument",
            "init_parameters": {
                "link_format": "none",
                "store_full_path": False,
                "include_speaker_notes": False,
                "table_format": "csv",
            },
        }

    def test_from_dict(self):
        data = {
            "type": "haystack.components.converters.pptx.PPTXToDocument",
            "init_parameters": {
                "link_format": "plain",
                "store_full_path": True,
                "include_speaker_notes": True,
                "table_format": "markdown",
            },
        }
        converter = component_from_dict(PPTXToDocument, data, name="converter")
        assert converter.link_format == "plain"
        assert converter.store_full_path is True
        assert converter.include_speaker_notes is True
        assert converter.table_format == PPTXTableFormat.MARKDOWN

    def test_from_dict_without_table_format_uses_csv(self):
        # Pipelines serialized before the option existed must keep loading.
        data = {
            "type": "haystack.components.converters.pptx.PPTXToDocument",
            "init_parameters": {"link_format": "none", "store_full_path": False, "include_speaker_notes": False},
        }
        converter = component_from_dict(PPTXToDocument, data, name="converter")
        assert converter.table_format == PPTXTableFormat.CSV

    def test_table_format_invalid(self):
        with pytest.raises(ValueError, match="Unknown table format"):
            PPTXToDocument(table_format="html")

    def test_link_format_invalid(self):
        with pytest.raises(ValueError, match="Unknown link format"):
            PPTXToDocument(link_format="invalid")  # type: ignore[arg-type]

    @pytest.mark.parametrize("link_format", ["markdown", "plain"])
    def test_link_extraction(self, test_files_path, link_format):
        converter = PPTXToDocument(link_format=link_format)
        paths = [test_files_path / "pptx" / "sample_pptx_with_link.pptx"]
        output = converter.run(sources=paths)
        content = output["documents"][0].content

        if link_format == "markdown":
            assert "[Example](https://example.com)" in content
        else:
            assert "Example (https://example.com)" in content

    def test_no_link_extraction(self, test_files_path):
        converter = PPTXToDocument()
        paths = [test_files_path / "pptx" / "sample_pptx_with_link.pptx"]
        output = converter.run(sources=paths)
        content = output["documents"][0].content

        assert "https://example.com" not in content
        assert "Example" in content

    @pytest.mark.parametrize(
        "link_format, expected",
        [
            ("none", "First slide. Go to next slide\fSecond slide. Example"),
            ("markdown", "First slide. Go to next slide\fSecond slide. [Example](https://example.com)"),
            ("plain", "First slide. Go to next slide\fSecond slide. Example (https://example.com)"),
        ],
    )
    def test_next_slide_link_keeps_visible_text(
        self, link_format: Literal["none", "markdown", "plain"], expected: str
    ) -> None:
        # A run linking to the next slide has no URL, so its visible text is kept unlinked
        # and the presentation is converted instead of being skipped.
        converter = PPTXToDocument(link_format=link_format)
        documents = converter.run(sources=[_pptx_with_next_slide_link()])["documents"]

        assert len(documents) == 1
        assert documents[0].content == expected

    @pytest.mark.parametrize(
        "link_format, expected",
        [
            ("none", "Slide 3: Report"),
            ("markdown", "Slide 3: [Report](https://example.com)"),
            ("plain", "Slide 3: Report (https://example.com)"),
        ],
    )
    @pytest.mark.parametrize("in_table", [False, True])
    def test_preserves_field_text(
        self, link_format: Literal["none", "markdown", "plain"], expected: str, in_table: bool
    ) -> None:
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        if in_table:
            table = slide.shapes.add_table(
                rows=1, cols=1, left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)
            ).table
            paragraph = table.cell(row_idx=0, col_idx=0).text_frame.paragraphs[0]
        else:
            paragraph = slide.shapes.add_textbox(
                left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)
            ).text_frame.paragraphs[0]

        paragraph.add_run().text = "Slide "
        field = OxmlElement("a:fld")
        field.set("id", "{00000000-0000-0000-0000-000000000001}")
        field.set("type", "slidenum")
        field_text = OxmlElement("a:t")
        field_text.text = "3"
        field.append(field_text)
        paragraph._p.append(field)
        paragraph.add_run().text = ": "
        run = paragraph.add_run()
        run.text = "Report"
        run.hyperlink.address = "https://example.com"

        source = io.BytesIO()
        presentation.save(source)
        converter = PPTXToDocument(link_format=link_format)
        documents = converter.run(sources=[ByteStream(data=source.getvalue())])["documents"]

        assert len(documents) == 1
        assert documents[0].content == expected

    @pytest.mark.parametrize(
        "link_format, expected",
        [
            ("none", "before\vexample"),
            ("markdown", "before\v[example](https://example.com)"),
            ("plain", "before\vexample (https://example.com)"),
        ],
    )
    def test_preserves_soft_line_breaks(self, link_format: Literal["none", "markdown", "plain"], expected: str) -> None:
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        text_frame = slide.shapes.add_textbox(
            left=Inches(1), top=Inches(1), width=Inches(6), height=Inches(1)
        ).text_frame
        # python-pptx stores the vertical tab as a soft line break (<a:br/>) between two runs.
        text_frame.text = "before\vexample"
        text_frame.paragraphs[0].runs[1].hyperlink.address = "https://example.com"

        source = io.BytesIO()
        presentation.save(source)
        converter = PPTXToDocument(link_format=link_format)
        documents = converter.run(sources=[ByteStream(data=source.getvalue())])["documents"]

        assert len(documents) == 1
        assert documents[0].content == expected

    def test_run_reads_nested_groups_and_table_with_links(self, test_files_path):
        # The slide includes nested text groups, a grouped table, and an empty decorative shape.
        converter = PPTXToDocument(link_format="markdown")
        source = test_files_path / "pptx" / "complex_groups_and_table.pptx"

        documents = converter.run(sources=[source])["documents"]

        assert len(documents) == 1
        assert documents[0].content == (
            "PPTX extraction playground\n"
            "One slide • text boxes • nested groups • table cells • hyperlinks\n"
            "PLAIN TEXTBOX\n"
            "First paragraph.\n"
            "Second paragraph: café, naïve, 日本語.\n"
            "[Haystack documentation](https://docs.haystack.deepset.ai/)\n"
            "OUTER GROUP\n"
            "Text directly inside the outer group.\n"
            "NESTED GROUP\n"
            "Text two levels deep.\n"
            "[deepset website](https://www.deepset.ai/)\n"
            "TABLE INSIDE A GROUP\n"
            "Case,Content,Reference\r\n"
            'CSV escaping,"Hello, world\nHe said ""yes""",\r\n'
            "Markdown,left | right,[Docs](https://docs.haystack.deepset.ai/)\r\n"
            'Unicode,café / 日本語,"Two\nparagraphs"\n'
            "\n"
            "END OF SLIDE — text after the groups and table"
        )

    def test_table_format_markdown(self):
        converter = PPTXToDocument(table_format="markdown")

        documents = converter.run(sources=[_pptx_with_table()])["documents"]

        assert documents[0].content == ("| Region | Revenue |\n| ------ | ------- |\n| EMEA   | 1,200   |")

    @pytest.mark.parametrize("link_format", ["none", "markdown", "plain"])
    def test_table_format_markdown_collapses_soft_line_breaks_in_cells(
        self, link_format: Literal["none", "markdown", "plain"]
    ) -> None:
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        table = slide.shapes.add_table(
            rows=2, cols=2, left=Inches(1), top=Inches(1), width=Inches(4), height=Inches(1)
        ).table
        table.cell(row_idx=0, col_idx=0).text = "A"
        table.cell(row_idx=0, col_idx=1).text = "B"
        table.cell(row_idx=1, col_idx=0).text = "1"
        # A soft line break inside a cell is stored as <a:br/>, which python-pptx exposes as "\v".
        table.cell(row_idx=1, col_idx=1).text = "a\vb"

        source = io.BytesIO()
        presentation.save(source)
        documents = PPTXToDocument(link_format=link_format, table_format="markdown").run(
            sources=[ByteStream(data=source.getvalue())]
        )["documents"]

        assert documents[0].content == "| A | B   |\n| - | --- |\n| 1 | a b |"

    def test_table_format_markdown_escapes_cells(self, test_files_path):
        # The table cells contain a pipe, a line break, quotes and non-ASCII text.
        converter = PPTXToDocument(link_format="markdown", table_format="markdown")
        source = test_files_path / "pptx" / "complex_groups_and_table.pptx"

        documents = converter.run(sources=[source])["documents"]

        assert documents[0].content == (
            "PPTX extraction playground\n"
            "One slide • text boxes • nested groups • table cells • hyperlinks\n"
            "PLAIN TEXTBOX\n"
            "First paragraph.\n"
            "Second paragraph: café, naïve, 日本語.\n"
            "[Haystack documentation](https://docs.haystack.deepset.ai/)\n"
            "OUTER GROUP\n"
            "Text directly inside the outer group.\n"
            "NESTED GROUP\n"
            "Text two levels deep.\n"
            "[deepset website](https://www.deepset.ai/)\n"
            "TABLE INSIDE A GROUP\n"
            "| Case         | Content                    | Reference                                 |\n"
            "| ------------ | -------------------------- | ----------------------------------------- |\n"
            '| CSV escaping | Hello, world He said "yes" |                                           |\n'
            "| Markdown     | left \\| right              | [Docs](https://docs.haystack.deepset.ai/) |\n"
            "| Unicode      | café / 日本語                 | Two paragraphs                            |\n"
            "\n"
            "END OF SLIDE — text after the groups and table"
        )

    def test_speaker_notes_excluded_by_default(self):
        converter = PPTXToDocument()
        documents = converter.run(sources=[_pptx_with_speaker_notes()])["documents"]

        assert len(documents) == 1
        assert documents[0].content == "Q3 Results\fThanks"

    def test_include_speaker_notes(self):
        # Notes are added after the slide text, on the same page, so the number of pages stays the same.
        converter = PPTXToDocument(link_format="markdown", include_speaker_notes=True)
        documents = converter.run(sources=[_pptx_with_speaker_notes()])["documents"]

        assert len(documents) == 1
        assert documents[0].content == ("Q3 Results\nRevenue grew 18%.\n[Report](https://example.com)\fThanks")

    def test_include_speaker_notes_with_empty_notes(self, test_files_path):
        # sample_pptx.pptx has notes slides whose notes are empty, so the output must not change.
        source = test_files_path / "pptx" / "sample_pptx.pptx"
        default_content = PPTXToDocument().run(sources=[source])["documents"][0].content
        notes_content = PPTXToDocument(include_speaker_notes=True).run(sources=[source])["documents"][0].content

        assert notes_content == default_content
