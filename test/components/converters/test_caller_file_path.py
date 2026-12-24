# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from haystack.components.converters import (
    CSVToDocument,
    DOCXToDocument,
    HTMLToDocument,
    JSONConverter,
    MarkdownToDocument,
    MSGToDocument,
    PDFMinerToDocument,
    PPTXToDocument,
    PyPDFToDocument,
    TextFileToDocument,
    XLSXToDocument,
)
from haystack.components.converters.image import ImageFileToDocument
from haystack.dataclasses import ByteStream

CONVERTERS: list[tuple[Callable[..., Any], str]] = [
    (TextFileToDocument, "txt/doc_1.txt"),
    (lambda **kwargs: MarkdownToDocument(progress_bar=False, **kwargs), "markdown/sample.md"),
    (CSVToDocument, "csv/sample_1.csv"),
    (lambda **kwargs: JSONConverter(content_key="content", **kwargs), "json/json_conversion_testfile.json"),
    (HTMLToDocument, "html/what_is_haystack.html"),
    (DOCXToDocument, "docx/sample_docx_1.docx"),
    (PPTXToDocument, "pptx/sample_pptx.pptx"),
    (XLSXToDocument, "xlsx/basic_tables_two_sheets.xlsx"),
    (PyPDFToDocument, "pdf/sample_pdf_1.pdf"),
    (PDFMinerToDocument, "pdf/sample_pdf_1.pdf"),
    (MSGToDocument, "msg/sample.msg"),
    (ImageFileToDocument, "images/apple.jpg"),
]


@pytest.mark.parametrize("store_full_path", [False, True])
@pytest.mark.parametrize("make_converter, relative_path", CONVERTERS)
def test_file_path_passed_in_meta_wins(
    make_converter: Callable[..., Any], relative_path: str, store_full_path: bool, test_files_path: Path
) -> None:
    """
    A `file_path` passed in `meta`, e.g. the original name of an uploaded file saved to a temporary path,
    takes precedence over the path the file was read from, whether or not `store_full_path` is set.
    """
    converter = make_converter(store_full_path=store_full_path)
    original = "uploads/quarterly report"
    documents = converter.run(sources=[test_files_path / relative_path], meta={"file_path": original})["documents"]

    assert documents
    expected = original if store_full_path else "quarterly report"
    assert {document.meta["file_path"] for document in documents} == {expected}


@pytest.mark.parametrize("store_full_path", [False, True])
@pytest.mark.parametrize("source_file_path", [None, "tmp/source"])
@pytest.mark.parametrize("make_converter, relative_path", CONVERTERS)
def test_file_path_in_meta_that_is_not_a_path_is_kept(
    make_converter: Callable[..., Any],
    relative_path: str,
    source_file_path: str | None,
    store_full_path: bool,
    test_files_path: Path,
) -> None:
    source = ByteStream.from_file_path(test_files_path / relative_path)
    if source_file_path:
        source.meta["file_path"] = source_file_path
    converter = make_converter(store_full_path=store_full_path)
    documents = converter.run(sources=[source], meta={"file_path": 123})["documents"]

    assert documents
    assert {document.meta["file_path"] for document in documents} == {123}


@pytest.mark.parametrize("content_file_path", ["a/b/c.txt", 123])
@pytest.mark.parametrize(
    "source_meta, caller_meta, expected",
    [
        ({}, {}, None),
        ({"file_path": "tmp/source.json"}, {}, "source.json"),
        ({}, {"file_path": "uploads/report.json"}, "report.json"),
        ({"file_path": "tmp/source.json"}, {"file_path": "uploads/report.json"}, "report.json"),
    ],
)
def test_file_path_from_the_content_is_not_shortened(
    source_meta: dict[str, str], caller_meta: dict[str, str], expected: str | None, content_file_path: str | int
) -> None:
    """
    A `file_path` field in a JSON record or in Markdown frontmatter is content, not a source path. It is kept as is
    unless the source or the caller has a `file_path`.
    """
    record = json.dumps({"content": "x", "file_path": content_file_path})
    json_source = ByteStream.from_string(record, meta=source_meta)
    markdown_source = ByteStream.from_string(f"---\nfile_path: {content_file_path}\n---\n\nx", meta=source_meta)

    documents = [
        *JSONConverter(content_key="content", extra_meta_fields={"file_path"}).run([json_source], meta=caller_meta)[
            "documents"
        ],
        *MarkdownToDocument(progress_bar=False, extract_frontmatter=True).run([markdown_source], meta=caller_meta)[
            "documents"
        ],
    ]

    assert [document.meta["file_path"] for document in documents] == [expected or content_file_path] * 2
