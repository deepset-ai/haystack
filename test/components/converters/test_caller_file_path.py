# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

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
