# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import mimetypes
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.components.converters.utils import get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream

from haystack.utils.misc import _guess_mime_type  # ruff: isort: skip

# We import CUSTOM_MIMETYPES here to prevent breaking change from moving to haystack.utils.misc
from haystack.utils.misc import CUSTOM_MIMETYPES  # noqa: F401

logger = logging.getLogger(__name__)


@component
class FileTypeRouter:
    """
    Categorizes files or byte streams by their MIME types, helping in context-based routing.

    FileTypeRouter supports both exact MIME type matching and regex patterns.

    For file paths, MIME types come from extensions; byte streams use metadata.
    Each entry in `mime_types` is matched against a source's MIME type by exact equality first,
    falling back to regex `fullmatch` if equality misses. So `"image/svg+xml"` routes
    `image/svg+xml` streams correctly via the equality check (without `+` being interpreted as a
    regex quantifier), and patterns like `"audio/.*"` keep matching every audio subtype.

    ### Usage example

    ```python
    from haystack.components.routers import FileTypeRouter
    from pathlib import Path

    # Exact MIME matching — `+`-containing IANA types like image/svg+xml work correctly
    router = FileTypeRouter(mime_types=["text/plain", "application/pdf", "image/svg+xml"])

    # Regex matching — catch every audio subtype
    router_with_regex = FileTypeRouter(mime_types=[r"audio/.*", r"text/plain"])

    sources = [Path("file.txt"), Path("document.pdf"), Path("song.mp3")]
    print(router.run(sources=sources))
    print(router_with_regex.run(sources=sources))

    # Expected output:
    # {'text/plain': [
    #   PosixPath('file.txt')], 'application/pdf': [PosixPath('document.pdf')], 'unclassified': [PosixPath('song.mp3')
    # ]}
    # {'audio/.*': [
    #   PosixPath('song.mp3')], 'text/plain': [PosixPath('file.txt')], 'unclassified': [PosixPath('document.pdf')
    # ]}
    ```
    """

    def __init__(
        self, mime_types: list[str], additional_mimetypes: dict[str, str] | None = None, raise_on_failure: bool = False
    ) -> None:
        """
        Initialize the FileTypeRouter component.

        :param mime_types:
            A list of MIME types or regex patterns to classify the input files or byte streams.
            (for example: `["text/plain", "audio/x-wav", "image/jpeg"]`).
            `"unclassified"` and `"failed"` are reserved output names and cannot be used here.

        :param additional_mimetypes:
            A dictionary containing the MIME type to add to the mimetypes package to prevent unsupported or non-native
            packages from being unclassified.
            (for example: `{"application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"}`).

        :param raise_on_failure:
            If True, raises FileNotFoundError when a file path doesn't exist.
            If False (default), only emits a warning when a file path doesn't exist.
        :raises ValueError:
            If `mime_types` is empty, contains an invalid regex, or uses the reserved names
            `"unclassified"` or `"failed"`.
        """
        if not mime_types:
            raise ValueError("The list of mime types cannot be empty.")

        reserved = {"unclassified", "failed"}
        collisions = reserved.intersection(mime_types)
        if collisions:
            names = ", ".join(repr(name) for name in sorted(collisions))
            raise ValueError(
                f"MIME type(s) {names} are reserved output names in FileTypeRouter "
                "('unclassified' for unmatched sources, 'failed' for unreadable files). "
                "Rename the MIME type to something else."
            )

        if additional_mimetypes:
            for mime, ext in additional_mimetypes.items():
                mimetypes.add_type(mime, ext)

        self.mime_type_patterns = []
        for mime_type in mime_types:
            try:
                pattern = re.compile(mime_type)
            except re.error as e:
                raise ValueError(f"Invalid MIME type or regex pattern '{mime_type}'.") from e
            self.mime_type_patterns.append(pattern)

        # the actual output type is list[Union[Path, ByteStream]],
        # but this would cause PipelineConnectError with Converters
        component.set_output_types(
            self,
            unclassified=list[str | Path | ByteStream],
            failed=list[str | Path | ByteStream],
            **dict.fromkeys(mime_types, list[str | Path | ByteStream]),
        )
        self.mime_types = mime_types
        self._additional_mimetypes = additional_mimetypes
        self._raise_on_failure = raise_on_failure

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            mime_types=self.mime_types,
            additional_mimetypes=self._additional_mimetypes,
            raise_on_failure=self._raise_on_failure,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FileTypeRouter":
        """
        Deserializes the component from a dictionary.

        :param data:
            The dictionary to deserialize from.
        :returns:
            The deserialized component.
        """
        return default_from_dict(cls, data)

    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, list[ByteStream | Path]]:
        """
        Categorize files or byte streams according to their MIME types.

        :param sources:
            A list of file paths or byte streams to categorize.

        :param meta:
            Optional metadata to attach to the sources.
            When provided, the sources are internally converted to ByteStream objects and the metadata is added.
            This value can be a list of dictionaries or a single dictionary.
            If it's a single dictionary, its content is added to the metadata of all ByteStream objects.
            If it's a list, its length must match the number of sources, as they are zipped together.

        :returns: A dictionary where the keys are MIME types and the values are lists of data sources.
                  Two extra keys may be returned: `"unclassified"` when a source's MIME type doesn't match any pattern
                   and `"failed"` when a source cannot be processed (for example, a file path that doesn't exist).
        :raises TypeError: If a source is not a Path, str, or ByteStream.
        """

        mime_types: defaultdict[str, list[Path | ByteStream]] = defaultdict(list)
        meta_list = normalize_metadata(meta=meta, sources_count=len(sources))

        for source, meta_dict in zip(sources, meta_list, strict=True):
            if isinstance(source, str):
                source = Path(source)

            if isinstance(source, Path):
                if not source.exists():
                    if self._raise_on_failure:
                        raise FileNotFoundError(f"File not found: {source}")
                    logger.warning("File not found: {source}. Skipping it.", source=source)
                    mime_types["failed"].append(source)
                    continue

                mime_type = _guess_mime_type(source)

            elif isinstance(source, ByteStream):
                mime_type = source.mime_type
            else:
                raise TypeError(f"Unsupported data source type: {type(source).__name__}")

            # If we have metadata, we convert the source to ByteStream and add the metadata
            if meta_dict:
                try:
                    source = get_bytestream_from_source(source)
                except Exception as e:
                    if self._raise_on_failure:
                        raise e
                    logger.warning("Could not read {source}. Skipping it. Error: {error}", source=source, error=e)
                    mime_types["failed"].append(source)
                    continue

                # `get_bytestream_from_source` hands back a ByteStream source unchanged, so writing the
                # metadata onto it would modify the object the caller still holds. Build a copy instead.
                source = replace(source, meta={**source.meta, **meta_dict}, mime_type=mime_type)

            matched = False
            if mime_type:
                # Try exact equality first so MIMEs containing regex metacharacters (e.g. the `+` in
                # `image/svg+xml`) match themselves before the regex fallback gets a chance to misread them.
                for bucket_key, pattern in zip(self.mime_types, self.mime_type_patterns, strict=True):
                    if mime_type == bucket_key or pattern.fullmatch(mime_type):
                        mime_types[bucket_key].append(source)
                        matched = True
                        break

                # MIME types are case-insensitive and may carry parameters (e.g. `text/plain; charset=utf-8`).
                # If the raw value didn't match, retry with the media type normalized.
                if not matched:
                    normalized = mime_type.split(";", 1)[0].strip().lower()
                    if normalized and normalized != mime_type:
                        for bucket_key, pattern in zip(self.mime_types, self.mime_type_patterns, strict=True):
                            if normalized == bucket_key.lower() or pattern.fullmatch(normalized):
                                mime_types[bucket_key].append(source)
                                matched = True
                                break
            if not matched:
                mime_types["unclassified"].append(source)

        return dict(mime_types)
