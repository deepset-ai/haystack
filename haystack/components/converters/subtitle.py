# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import html
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from haystack import Document, component, logging
from haystack.components.converters.utils import get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream

logger = logging.getLogger(__name__)

# SRT writes "00:01:02,500", WebVTT "00:01:02.500" or "01:02.500". Both separators are accepted for both formats.
_TIMESTAMP = r"(?:(\d{1,4}):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
# Anything after the end time, such as WebVTT cue settings or SRT coordinates, is ignored.
_TIMING_LINE = re.compile(rf"\s*{_TIMESTAMP}\s*-->\s*{_TIMESTAMP}(?!\S)")
# A line that is meant to be a timing line, whether or not it is well formed.
_TIMING_LIKE_LINE = re.compile(r"\s*-?\d+[:,.][\d:,.]*\s*-->")
# Known formatting tags only, so that text such as "x < y" is left alone. Also matches the inline timestamps
# of WebVTT ("<00:01.000>") and the "{\an8}" style overrides found in SRT files.
_MARKUP = re.compile(r"</?(?:[ibus]|c|v|lang|ruby|rt|font)(?:[\s.][^<>]*)?>|<\d[\d:.]*>|\{\\[^{}]*\}", re.IGNORECASE)


@dataclass
class _Cue:
    start_ms: int
    end_ms: int
    lines: list[str] = field(default_factory=list)


@component
class SubtitleToDocument:
    """
    Converts SRT and WebVTT subtitle files to Documents.

    The format is detected from the content: files starting with `WEBVTT` are read as WebVTT, all others as SRT.
    By default, each file becomes one Document. Set `chunk_duration` to split each file into several Documents
    that each cover at most that many seconds.

    The content of a Document has one line per cue, without cue numbers, timings and formatting tags.
    Besides the metadata of the source, each Document has these metadata fields:
    - `file_path`: the source file (only for sources that have a path).
    - `start_time`: when its first cue starts, in seconds.
    - `end_time`: when its last cue ends, in seconds.

    ### Usage example

    ```python
    from haystack.components.converters import SubtitleToDocument

    converter = SubtitleToDocument(chunk_duration=60)
    result = converter.run(sources=["test/test_files/subtitles/sample.srt"])
    for document in result["documents"]:
        print(document.meta["start_time"], document.meta["end_time"], repr(document.content))

    # >> 1.0 7.5 'Welcome to the course.\\nToday we talk about retrieval.'
    # >> 65.0 68.25 'Any questions?'
    ```
    """

    def __init__(
        self, encoding: str = "utf-8-sig", store_full_path: bool = False, *, chunk_duration: float | None = None
    ) -> None:
        """
        Creates a SubtitleToDocument component.

        :param encoding:
            The encoding of the subtitle files. The default, `utf-8-sig`, is UTF-8 with or without a byte order mark.
            If the encoding is specified in the metadata of a source ByteStream,
            it overrides this value.
        :param store_full_path:
            If True, the full path of the file is stored in the metadata of the document.
            If False, only the file name is stored.
        :param chunk_duration:
            Maximum time in seconds covered by one Document, measured from the start of its first cue to the end
            of its last cue. Cues are grouped in order of start time and are never split, so only a cue that is
            longer than `chunk_duration` by itself can exceed it.
            Defaults to `None`, which creates one Document per file.
        :raises ValueError:
            If `chunk_duration` is not a positive number or `None`.
        """
        if chunk_duration is not None and (
            isinstance(chunk_duration, bool)
            or not isinstance(chunk_duration, (int, float))
            or not chunk_duration > 0  # also rejects NaN
        ):
            msg = f"chunk_duration must be a positive number or None, got {chunk_duration!r}."
            raise ValueError(msg)

        self.encoding = encoding
        self.store_full_path = store_full_path
        self.chunk_duration = chunk_duration

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, list[Document]]:
        """
        Converts subtitle files to Documents.

        Sources that cannot be read or decoded, or that contain no cue with text, are skipped with a warning.

        :param sources:
            List of SRT or WebVTT file paths or ByteStream objects to convert.
        :param meta:
            Optional metadata to attach to the documents.
            This value can be a list of dictionaries or a single dictionary.
            If it's a single dictionary, its content is added to the metadata of all produced documents.
            If it's a list, its length must match the number of sources as they're zipped together.
            For ByteStream objects, their `meta` is added to the output documents.
            The `start_time` and `end_time` keys are always set by the converter.

        :returns:
            A dictionary with the following keys:
            - `documents`: A list of converted documents.
        """
        documents: list[Document] = []

        meta_list = normalize_metadata(meta, sources_count=len(sources))

        for source, metadata in zip(sources, meta_list, strict=True):
            try:
                bytestream = get_bytestream_from_source(source)
            except Exception as e:
                logger.warning("Could not read {source}. Skipping it. Error: {error}", source=source, error=e)
                continue
            try:
                encoding = bytestream.meta.get("encoding", self.encoding)
                text = bytestream.data.decode(encoding)
            except Exception as e:
                logger.warning(
                    "Could not convert file {source}. Skipping it. Error message: {error}", source=source, error=e
                )
                continue

            cues = self._parse(text=text, source=source)
            if not cues:
                logger.warning("No subtitle cues with text found in {source}. Skipping it.", source=source)
                continue

            merged_metadata = {**bytestream.meta, **metadata}

            if not self.store_full_path and (file_path := bytestream.meta.get("file_path")):
                merged_metadata["file_path"] = os.path.basename(file_path)

            for chunk in self._group(cues):
                chunk_metadata = deepcopy(merged_metadata)
                chunk_metadata["start_time"] = chunk[0].start_ms / 1000
                chunk_metadata["end_time"] = max(cue.end_ms for cue in chunk) / 1000
                content = "\n".join(" ".join(cue.lines) for cue in chunk)
                documents.append(Document(content=content, meta=chunk_metadata))

        return {"documents": documents}

    @staticmethod
    def _parse(text: str, source: str | Path | ByteStream) -> list[_Cue]:
        """
        Extract the cues that have text, sorted by start time.

        A WebVTT cue ends at the first blank line, which leaves out the NOTE, STYLE and REGION blocks.
        An SRT cue ends at the next timing line, so that blank lines inside its text don't truncate it.
        """
        lines = text.removeprefix("\ufeff").splitlines()
        is_vtt = bool(lines) and lines[0].split(maxsplit=1)[:1] == ["WEBVTT"]

        cues: list[_Cue] = []
        current: _Cue | None = None
        previous_line = ""
        malformed = 0
        for line in lines:
            timing = _TIMING_LINE.match(line)
            if timing or _TIMING_LIKE_LINE.match(line):
                # In SRT the line right above a timing line is the cue number, not text of the cue before it.
                if not is_vtt and current and current.lines and previous_line.isdecimal():
                    current.lines.pop()
                if timing:
                    groups = timing.groups()
                    start_ms = _to_milliseconds(*groups[:4])
                    current = _Cue(start_ms=start_ms, end_ms=max(start_ms, _to_milliseconds(*groups[4:])))
                    cues.append(current)
                else:
                    current = None
                    malformed += 1
            elif not line.strip():
                if is_vtt:
                    current = None
            elif current:
                current.lines.append(line.strip())
            previous_line = line.strip()

        if malformed:
            logger.warning(
                "Skipped {count} cues with a malformed timing line in {source}.", count=malformed, source=source
            )

        for cue in cues:
            cleaned = (_clean_line(line, is_vtt=is_vtt) for line in cue.lines)
            cue.lines = [line for line in cleaned if line]

        return sorted((cue for cue in cues if cue.lines), key=lambda cue: cue.start_ms)

    def _group(self, cues: list[_Cue]) -> list[list[_Cue]]:
        """
        Group consecutive cues into chunks spanning at most `chunk_duration` seconds.
        """
        if self.chunk_duration is None:
            return [cues]

        chunks: list[list[_Cue]] = []
        for cue in cues:
            # Subtracting integer milliseconds before dividing keeps the comparison exact at the boundary.
            if not chunks or (cue.end_ms - chunks[-1][0].start_ms) / 1000 > self.chunk_duration:
                chunks.append([cue])
            else:
                chunks[-1].append(cue)
        return chunks


def _to_milliseconds(hours: str | None, minutes: str, seconds: str, fraction: str) -> int:
    total_seconds = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
    return total_seconds * 1000 + int(fraction.ljust(3, "0"))


def _clean_line(line: str, *, is_vtt: bool) -> str:
    line = _MARKUP.sub("", line)
    # WebVTT requires characters such as "<" and "&" to be written as entities. SRT has no such rule.
    if is_vtt:
        line = html.unescape(line)
    return line.strip()
