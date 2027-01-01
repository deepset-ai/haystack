# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from haystack import Document, component, logging
from haystack.components.converters._subtitle_parsing import CleaningOptions, Cue, clean_cues, parse_subtitles
from haystack.components.converters.utils import get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream

logger = logging.getLogger(__name__)


@component
class SubtitleToDocument:
    """
    Converts SRT and WebVTT subtitle files to Documents.

    The format is detected from the content: files starting with `WEBVTT` are read as WebVTT, all others as SRT.
    By default, each file becomes one Document. Set `chunk_duration` to split each file into several Documents
    that each cover at most that many seconds.

    Further options control chunking and cleaning:
    - `chunk_overlap` repeats the last cues of a chunk at the start of the next one;
    - `max_gap` starts a new Document after a long silence;
    - `include_speaker_names` writes the speakers of WebVTT voice tags into the text;
    - `remove_sound_descriptions` drops descriptions such as "[Music]";
    - `remove_rolling_captions` removes the repeated lines of automatic, scrolling captions;
    - `store_cues` keeps the timing of every cue, to cite the exact moment of a passage.

    The content of a Document has one line per cue, without cue numbers, timings and formatting tags.
    Besides the metadata of the source, each Document has these metadata fields:
    - `file_path`: the source file (only for sources that have a path).
    - `start_time`: when its first cue starts, in seconds.
    - `end_time`: when its last cue ends, in seconds.
    - `subtitle_format`: `"srt"` or `"webvtt"`.
    - `chunk_index`: position of the Document among those of its source, starting at 0.
    - `cue_count`: number of cues in the Document.
    - `speakers`: names found in WebVTT voice tags (only when there are any).
    - `cues`: start, end and text of every cue (only with `store_cues`).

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
        self,
        encoding: str = "utf-8-sig",
        store_full_path: bool = False,
        *,
        chunk_duration: float | None = None,
        chunk_overlap: float = 0,
        max_gap: float | None = None,
        include_speaker_names: bool = False,
        remove_sound_descriptions: bool = False,
        remove_rolling_captions: bool = False,
        store_cues: bool = False,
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
        :param chunk_overlap:
            Time in seconds that consecutive Documents share. The cues that start within the last
            `chunk_overlap` seconds of a Document are repeated at the start of the next one, as long as at least
            one new cue still fits within `chunk_duration`. Requires `chunk_duration` and must be smaller than it.
            Defaults to `0`.
        :param max_gap:
            If set, a pause longer than this many seconds between two cues starts a new Document, even if
            `chunk_duration` would allow joining them. Documents separated by such a pause never overlap.
        :param include_speaker_names:
            If True, the name in a WebVTT voice tag is written before its text, as in "Anna: Hello".
        :param remove_sound_descriptions:
            If True, removes descriptions in square brackets, lines entirely in parentheses and lines with only
            music symbols. Sung words are kept.
        :param remove_rolling_captions:
            If True, removes lines that a cue repeats from the cue just before it, as found in automatically
            generated captions. A line that is really said twice in a row is removed too.
        :param store_cues:
            If True, the `cues` metadata field lists the `start_time`, `end_time` and `text` of every cue.
        :raises ValueError:
            If `chunk_duration`, `chunk_overlap` or `max_gap` is invalid.
        """
        if chunk_duration is not None and not (_is_number(chunk_duration) and chunk_duration > 0):
            msg = f"chunk_duration must be a positive number or None, got {chunk_duration!r}."
            raise ValueError(msg)
        if not (_is_number(chunk_overlap) and chunk_overlap >= 0):
            msg = f"chunk_overlap must be zero or a positive number, got {chunk_overlap!r}."
            raise ValueError(msg)
        if chunk_overlap and (chunk_duration is None or chunk_overlap >= chunk_duration):
            msg = "chunk_overlap requires a chunk_duration that is larger than the overlap."
            raise ValueError(msg)
        if max_gap is not None and not (_is_number(max_gap) and max_gap >= 0):
            msg = f"max_gap must be zero, a positive number or None, got {max_gap!r}."
            raise ValueError(msg)

        self.encoding = encoding
        self.store_full_path = store_full_path
        self.chunk_duration = chunk_duration
        self.chunk_overlap = chunk_overlap
        self.max_gap = max_gap
        self.include_speaker_names = include_speaker_names
        self.remove_sound_descriptions = remove_sound_descriptions
        self.remove_rolling_captions = remove_rolling_captions
        self.store_cues = store_cues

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
            The metadata fields listed in the description of the component are always set by the converter.

        :returns:
            A dictionary with the following keys:
            - `documents`: A list of converted documents.
        """
        documents: list[Document] = []
        options = CleaningOptions(
            include_speaker_names=self.include_speaker_names,
            remove_sound_descriptions=self.remove_sound_descriptions,
            remove_rolling_captions=self.remove_rolling_captions,
        )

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

            parsed = parse_subtitles(text)
            if parsed.malformed_count:
                logger.warning(
                    "Skipped {count} cues with a malformed timing line in {source}.",
                    count=parsed.malformed_count,
                    source=source,
                )
            cues = clean_cues(parsed, options)
            if not cues:
                logger.warning("No subtitle cues with text found in {source}. Skipping it.", source=source)
                continue

            merged_metadata = {**bytestream.meta, **metadata}
            # These keys describe the chunk, so a value inherited from the source would be wrong.
            merged_metadata.pop("speakers", None)
            merged_metadata.pop("cues", None)

            if not self.store_full_path and (file_path := bytestream.meta.get("file_path")):
                merged_metadata["file_path"] = os.path.basename(file_path)

            for index, chunk in enumerate(self._group(cues)):
                chunk_metadata = {**deepcopy(merged_metadata), "subtitle_format": parsed.format, "chunk_index": index}
                documents.append(self._to_document(chunk, chunk_metadata))

        return {"documents": documents}

    def _to_document(self, cues: list[Cue], metadata: dict[str, Any]) -> Document:
        """
        Build the Document of one chunk of cues.
        """
        metadata["start_time"] = cues[0].start_ms / 1000
        metadata["end_time"] = max(cue.end_ms for cue in cues) / 1000
        metadata["cue_count"] = len(cues)
        if speakers := list(dict.fromkeys(name for cue in cues for name in cue.speakers)):
            metadata["speakers"] = speakers
        texts = [" ".join(cue.lines) for cue in cues]
        if self.store_cues:
            metadata["cues"] = [
                {"start_time": cue.start_ms / 1000, "end_time": cue.end_ms / 1000, "text": text}
                for cue, text in zip(cues, texts, strict=True)
            ]
        return Document(content="\n".join(texts), meta=metadata)

    def _group(self, cues: list[Cue]) -> list[list[Cue]]:
        """
        Group consecutive cues into chunks, respecting `chunk_duration`, `max_gap` and `chunk_overlap`.

        `cues` must be sorted by start time.
        """
        chunks: list[list[Cue]] = []
        first = 0
        while first < len(cues):
            stop, end_ms = self._extend(cues, first)
            chunks.append(cues[first:stop])
            first = self._next_start(cues, first, stop, end_ms)
        return chunks

    def _extend(self, cues: list[Cue], first: int) -> tuple[int, int]:
        """
        Extend a chunk that starts at `first` for as long as the next cue fits.

        :returns:
            The index after the last cue of the chunk, and the time in milliseconds at which the chunk ends.
        """
        end_ms = cues[first].end_ms
        stop = first + 1
        while stop < len(cues) and not self._is_pause(end_ms, cues[stop]):
            if self._is_too_long(cues[first].start_ms, max(end_ms, cues[stop].end_ms)):
                break
            end_ms = max(end_ms, cues[stop].end_ms)
            stop += 1
        return stop, end_ms

    def _next_start(self, cues: list[Cue], first: int, stop: int, end_ms: int) -> int:
        """
        Index of the first cue of the chunk that follows `cues[first:stop]`.

        With an overlap, this is the earliest cue within the last `chunk_overlap` seconds whose chunk reaches
        beyond the current one, so that every chunk adds new text.
        """
        if not self.chunk_overlap or stop >= len(cues) or self._is_pause(end_ms, cues[stop]):
            return stop
        for start in range(first + 1, stop):
            within_overlap = (end_ms - cues[start].start_ms) / 1000 <= self.chunk_overlap
            if within_overlap and self._extend(cues, start)[0] > stop:
                return start
        return stop

    def _is_too_long(self, start_ms: int, end_ms: int) -> bool:
        # Subtracting integer milliseconds before dividing keeps the comparison exact at the boundary.
        return self.chunk_duration is not None and (end_ms - start_ms) / 1000 > self.chunk_duration

    def _is_pause(self, end_ms: int, following: Cue) -> bool:
        return self.max_gap is not None and (following.start_ms - end_ms) / 1000 > self.max_gap


def _is_number(value: Any) -> bool:
    # `bool` is a subclass of `int`. NaN fails every comparison made by the callers.
    return isinstance(value, (int, float)) and not isinstance(value, bool)
