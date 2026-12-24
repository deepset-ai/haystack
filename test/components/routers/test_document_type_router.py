# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack import Pipeline
from haystack.components.routers import DocumentTypeRouter
from haystack.core.pipeline.base import component_from_dict, component_to_dict
from haystack.dataclasses import Document


class TestDocumentTypeRouter:
    def test_init(self):
        router = DocumentTypeRouter(
            mime_type_meta_field="mime_type",
            file_path_meta_field="file_path",
            mime_types=["text/plain", "audio/x-wav", "image/jpeg"],
            additional_mimetypes={"application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"},
        )
        assert router.mime_types == ["text/plain", "audio/x-wav", "image/jpeg"]
        assert router.mime_type_meta_field == "mime_type"
        assert router.file_path_meta_field == "file_path"
        assert router.additional_mimetypes == {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
        }

    def test_init_fail_wo_mime_types(self):
        with pytest.raises(ValueError, match="The list of mime types cannot be empty"):
            DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=[])

    def test_init_fail_wo_meta_fields(self):
        with pytest.raises(
            ValueError, match="At least one of 'mime_type_meta_field' or 'file_path_meta_field' must be provided"
        ):
            DocumentTypeRouter(mime_types=["text/plain"])

    def test_init_rejects_reserved_output_name(self):
        with pytest.raises(ValueError, match="'unclassified'.*reserved"):
            DocumentTypeRouter(mime_types=["unclassified", "text/plain"], mime_type_meta_field="mime_type")

    def test_from_dict_rejects_reserved_output_name(self):
        data = component_to_dict(
            DocumentTypeRouter(mime_types=["text/plain"], mime_type_meta_field="mime_type"), "router"
        )
        data["init_parameters"]["mime_types"] = ["unclassified", "text/plain"]
        with pytest.raises(ValueError, match="'unclassified'.*reserved"):
            component_from_dict(DocumentTypeRouter, data, "router")

    def test_init_with_invalid_regex(self):
        with pytest.raises(ValueError, match="Invalid regex pattern"):
            DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["[Invalid-Regex"])

    def test_to_dict(self):
        router = DocumentTypeRouter(
            mime_type_meta_field="mime_type",
            file_path_meta_field="file_path",
            mime_types=["text/plain", "audio/x-wav", "image/jpeg"],
            additional_mimetypes={"application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"},
        )
        expected_dict = {
            "type": "haystack.components.routers.document_type_router.DocumentTypeRouter",
            "init_parameters": {
                "mime_type_meta_field": "mime_type",
                "file_path_meta_field": "file_path",
                "mime_types": ["text/plain", "audio/x-wav", "image/jpeg"],
                "additional_mimetypes": {
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
                },
            },
        }
        assert component_to_dict(router, "router") == expected_dict

    def test_from_dict(self):
        router_dict = {
            "type": "haystack.components.routers.document_type_router.DocumentTypeRouter",
            "init_parameters": {
                "mime_type_meta_field": "mime_type",
                "file_path_meta_field": "file_path",
                "mime_types": ["text/plain", "audio/x-wav", "image/jpeg"],
                "additional_mimetypes": {
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
                },
            },
        }
        loaded_router = component_from_dict(DocumentTypeRouter, router_dict, name="router")

        expected_router = DocumentTypeRouter(
            mime_type_meta_field="mime_type",
            file_path_meta_field="file_path",
            mime_types=["text/plain", "audio/x-wav", "image/jpeg"],
            additional_mimetypes={"application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"},
        )

        assert loaded_router.mime_types == expected_router.mime_types
        assert loaded_router.mime_type_meta_field == expected_router.mime_type_meta_field
        assert loaded_router.file_path_meta_field == expected_router.file_path_meta_field
        assert loaded_router.additional_mimetypes == expected_router.additional_mimetypes
        assert loaded_router._additional_mime_by_extension == expected_router._additional_mime_by_extension

    def test_run_with_mime_type_meta_field(self):
        docs = [
            Document(content="Example text", meta={"mime_type": "text/plain"}),
            Document(content="Another document", meta={"mime_type": "application/pdf"}),
            Document(content="Audio content", meta={"mime_type": "audio/x-wav"}),
            Document(content="Unknown type", meta={"mime_type": "application/unknown"}),
        ]

        router = DocumentTypeRouter(
            mime_type_meta_field="mime_type", mime_types=["text/plain", "application/pdf", "audio/x-wav"]
        )
        result = router.run(documents=docs)

        assert len(result["text/plain"]) == 1
        assert len(result["application/pdf"]) == 1
        assert len(result["audio/x-wav"]) == 1
        assert len(result["unclassified"]) == 1
        assert result["text/plain"][0].content == "Example text"
        assert result["application/pdf"][0].content == "Another document"
        assert result["audio/x-wav"][0].content == "Audio content"
        assert result["unclassified"][0].content == "Unknown type"

    def test_run_with_literal_mime_type_containing_regex_metacharacter(self):
        # 'image/svg+xml' is a standard IANA type; the '+' must be treated as a
        # literal, not a regex quantifier. A regex pattern like 'audio/.*' must
        # still match by regex.
        docs = [
            Document(content="An SVG", meta={"mime_type": "image/svg+xml"}),
            Document(content="Some audio", meta={"mime_type": "audio/mpeg"}),
        ]

        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["image/svg+xml", "audio/.*"])
        result = router.run(documents=docs)

        assert "unclassified" not in result
        assert len(result["image/svg+xml"]) == 1
        assert result["image/svg+xml"][0].content == "An SVG"
        assert len(result["audio/.*"]) == 1
        assert result["audio/.*"][0].content == "Some audio"

    def test_run_with_file_path_meta_field(self):
        docs = [
            Document(content="Example text", meta={"file_path": "example.txt"}),
            Document(content="PDF document", meta={"file_path": "document.pdf"}),
            Document(content="Markdown content", meta={"file_path": "readme.md"}),
            Document(content="Unknown extension", meta={"file_path": "file.xyz"}),
        ]

        router = DocumentTypeRouter(
            file_path_meta_field="file_path", mime_types=["text/plain", "application/pdf", "text/markdown"]
        )
        result = router.run(documents=docs)

        assert len(result["text/plain"]) == 1
        assert len(result["application/pdf"]) == 1
        assert len(result["text/markdown"]) == 1
        assert len(result["unclassified"]) == 1

    def test_run_with_both_meta_fields(self):
        docs = [
            Document(
                content="Text with explicit mime type", meta={"mime_type": "application/pdf", "file_path": "file.txt"}
            ),
            Document(content="Text inferred from path", meta={"file_path": "file.txt"}),
        ]

        router = DocumentTypeRouter(
            mime_type_meta_field="mime_type",
            file_path_meta_field="file_path",
            mime_types=["text/plain", "application/pdf"],
        )
        result = router.run(documents=docs)

        # First doc should be classified as PDF (explicit mime type)
        assert len(result["application/pdf"]) == 1
        assert result["application/pdf"][0].content == "Text with explicit mime type"

        # Second doc should be classified as text/plain (inferred from .txt)
        assert len(result["text/plain"]) == 1
        assert result["text/plain"][0].content == "Text inferred from path"

    def test_run_with_missing_metadata(self):
        docs = [
            Document(content="No metadata"),
            Document(content="Empty meta", meta={}),
            Document(content="Wrong meta field", meta={"other_field": "value"}),
        ]

        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["text/plain"])
        result = router.run(documents=docs)

        assert len(result["unclassified"]) == 3
        assert "text/plain" not in result

    def test_run_with_regex_patterns(self):
        docs = [
            Document(content="Plain text", meta={"mime_type": "text/plain"}),
            Document(content="HTML text", meta={"mime_type": "text/html"}),
            Document(content="Markdown text", meta={"mime_type": "text/markdown"}),
            Document(content="JPEG image", meta={"mime_type": "image/jpeg"}),
            Document(content="PNG image", meta={"mime_type": "image/png"}),
            Document(content="PDF document", meta={"mime_type": "application/pdf"}),
        ]

        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=[r"text/.*", r"image/.*"])
        result = router.run(documents=docs)

        assert len(result[r"text/.*"]) == 3
        assert len(result[r"image/.*"]) == 2
        assert len(result["unclassified"]) == 1

    def test_run_with_exact_matching(self):
        docs = [
            Document(content="Plain text", meta={"mime_type": "text/plain"}),
            Document(content="Markdown text", meta={"mime_type": "text/markdown"}),
            Document(content="PDF document", meta={"mime_type": "application/pdf"}),
        ]

        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["text/plain", "application/pdf"])
        result = router.run(documents=docs)

        assert len(result["text/plain"]) == 1
        assert len(result["application/pdf"]) == 1
        assert len(result["unclassified"]) == 1
        assert result["unclassified"][0].content == "Markdown text"

    def test_run_with_empty_documents_list(self):
        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["text/plain", "application/pdf"])
        result = router.run(documents=[])

        assert len(result) == 0

    def test_run_with_custom_mime_types(self):
        docs = [
            Document(content="Word document", meta={"file_path": "document.docx"}),
            Document(content="Markdown file", meta={"file_path": "readme.md"}),
            Document(content="Outlook message", meta={"file_path": "email.msg"}),
        ]

        router = DocumentTypeRouter(
            file_path_meta_field="file_path",
            mime_types=[
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "text/markdown",
                "application/vnd.ms-outlook",
            ],
            additional_mimetypes={"application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"},
        )
        result = router.run(documents=docs)

        assert len(result["application/vnd.openxmlformats-officedocument.wordprocessingml.document"]) == 1
        assert len(result["text/markdown"]) == 1
        assert len(result["application/vnd.ms-outlook"]) == 1

    @pytest.mark.parametrize(
        "file_path,override_mime,extension",
        [
            ("readme.md", "text/x-markdown", ".md"),
            ("notes.markdown", "text/x-markdown", ".markdown"),
            ("email.msg", "application/x-ole-storage", ".msg"),
            ("data.csv", "application/vnd.ms-excel", ".csv"),
        ],
    )
    def test_additional_mimetypes_override_custom_extensions(self, file_path, override_mime, extension):
        """User-supplied additional_mimetypes take priority over CUSTOM_MIMETYPES for .md/.markdown/.msg/.csv."""
        docs = [Document(content="content", meta={"file_path": file_path})]
        router = DocumentTypeRouter(
            file_path_meta_field="file_path",
            mime_types=[override_mime],
            additional_mimetypes={override_mime: extension},
        )
        result = router.run(documents=docs)

        assert len(result[override_mime]) == 1
        assert "unclassified" not in result

    def test_additional_mimetypes_override_is_case_insensitive(self):
        docs = [Document(content="content", meta={"file_path": "README.MD"})]
        router = DocumentTypeRouter(
            file_path_meta_field="file_path",
            mime_types=["text/x-markdown"],
            additional_mimetypes={"text/x-markdown": ".md"},
        )
        result = router.run(documents=docs)

        assert len(result["text/x-markdown"]) == 1
        assert "unclassified" not in result

    def test_default_md_and_csv_without_additional_mimetypes(self):
        docs = [
            Document(content="Markdown", meta={"file_path": "readme.md"}),
            Document(content="CSV", meta={"file_path": "data.csv"}),
        ]
        router = DocumentTypeRouter(file_path_meta_field="file_path", mime_types=["text/markdown", "text/csv"])
        result = router.run(documents=docs)

        assert len(result["text/markdown"]) == 1
        assert len(result["text/csv"]) == 1
        assert "unclassified" not in result

    def test_additional_mimetypes_override_does_not_change_default_guess(self):
        """A router with an override must not change default CUSTOM_MIMETYPES routing on another router."""
        docs = [Document(content="Markdown", meta={"file_path": "readme.md"})]
        override_router = DocumentTypeRouter(
            file_path_meta_field="file_path",
            mime_types=["text/x-markdown"],
            additional_mimetypes={"text/x-markdown": ".md"},
        )
        default_router = DocumentTypeRouter(file_path_meta_field="file_path", mime_types=["text/markdown"])

        override_result = override_router.run(documents=docs)
        default_result = default_router.run(documents=docs)

        assert len(override_result["text/x-markdown"]) == 1
        assert len(default_result["text/markdown"]) == 1

    def test_serde_in_pipeline(self):
        document_type_router = DocumentTypeRouter(
            mime_type_meta_field="mime_type", mime_types=["text/plain", "application/pdf"]
        )

        pipeline = Pipeline()
        pipeline.add_component(instance=document_type_router, name="document_type_router")

        pipeline_dict = pipeline.to_dict()

        expected_components = {
            "document_type_router": {
                "type": "haystack.components.routers.document_type_router.DocumentTypeRouter",
                "init_parameters": {
                    "mime_type_meta_field": "mime_type",
                    "file_path_meta_field": None,
                    "mime_types": ["text/plain", "application/pdf"],
                    "additional_mimetypes": None,
                },
            }
        }

        assert pipeline_dict["components"] == expected_components

        pipeline_yaml = pipeline.dumps()
        new_pipeline = Pipeline.loads(pipeline_yaml)
        assert new_pipeline == pipeline

    def test_run_preserves_document_metadata(self):
        docs = [
            Document(
                content="Test content",
                meta={
                    "mime_type": "text/plain",
                    "author": "John Doe",
                    "created_at": "2023-01-01",
                    "custom_field": "custom_value",
                },
            )
        ]

        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=["text/plain"])
        result = router.run(documents=docs)

        classified_doc = result["text/plain"][0]
        assert classified_doc.meta["author"] == "John Doe"
        assert classified_doc.meta["created_at"] == "2023-01-01"
        assert classified_doc.meta["custom_field"] == "custom_value"
        assert classified_doc.meta["mime_type"] == "text/plain"

    def test_run_with_multiple_matching_patterns(self):
        docs = [Document(content="Plain text file", meta={"mime_type": "text/plain"})]

        # Both patterns should match text/plain, but only the first should be used
        router = DocumentTypeRouter(mime_type_meta_field="mime_type", mime_types=[r"text/.*", r"text/plain"])
        result = router.run(documents=docs)

        assert len(result[r"text/.*"]) == 1
        assert r"text/plain" not in result or len(result[r"text/plain"]) == 0

    def test_run_integration_example(self):
        docs = [
            Document(content="Example text", meta={"file_path": "example.txt"}),
            Document(content="Another document", meta={"mime_type": "application/pdf"}),
            Document(content="Unknown type"),
        ]

        router = DocumentTypeRouter(
            mime_type_meta_field="mime_type",
            file_path_meta_field="file_path",
            mime_types=["text/plain", "application/pdf"],
        )

        result = router.run(documents=docs)

        assert len(result["text/plain"]) == 1
        assert len(result["application/pdf"]) == 1
        assert len(result["unclassified"]) == 1
