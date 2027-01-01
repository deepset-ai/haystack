# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Parsing and text cleaning of SRT and WebVTT subtitles, used by `SubtitleToDocument`.

Parsing happens in two steps: `parse_subtitles` reads the cues with their raw text lines, then `clean_cues`
turns those lines into the text that ends up in the Documents.
"""

import html
import re
from dataclasses import dataclass, field
from typing import Literal

SubtitleFormat = Literal["srt", "webvtt"]

# SRT writes "00:01:02,500", WebVTT "00:01:02.500" or "01:02.500". Both separators are accepted for both formats.
_TIMESTAMP = r"(?:(\d{1,4}):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
# Anything after the end time, such as WebVTT cue settings or SRT coordinates, is ignored.
_TIMING_LINE = re.compile(rf"\s*{_TIMESTAMP}\s*-->\s*{_TIMESTAMP}(?!\S)")
# A line that is meant to be a timing line, whether or not it is well formed.
_TIMING_LIKE_LINE = re.compile(r"\s*-?\d+[:,.][\d:,.]*\s*-->")
# Known formatting tags only, so that text such as "x < y" is left alone. Also matches the inline timestamps
# of WebVTT ("<00:01.000>") and the "{\an8}" style overrides found in SRT files.
_MARKUP = re.compile(r"</?(?:[ibus]|c|v|lang|ruby|rt|font)(?:[\s.][^<>]*)?>|<\d[\d:.]*>|\{\\[^{}]*\}", re.IGNORECASE)
# A WebVTT voice tag, such as "<v Anna>" or "<v.loud Anna>".
_VOICE_TAG = re.compile(r"<v(?:\.[^\s<>]*)?[ \t]+([^<>]+)>", re.IGNORECASE)
# "[Music]" or "[door slams]", anywhere in a line.
_BRACKETED = re.compile(r"\[[^\[\]]*\]")
# "(applause)" is only treated as a description when it makes up the whole line, because parentheses are
# common in spoken text.
_PARENTHESIZED_LINE = re.compile(r"[-\s]*\([^()]*\)\s*")
_MUSIC_SYMBOLS = frozenset("♩♪♫♬")
# Rolling captions repeat text only between cues that follow each other without a noticeable pause.
_ROLLING_MAX_PAUSE_MS = 100


@dataclass
class Cue:
    """
    One subtitle cue.

    :param start_ms: Start time in milliseconds.
    :param end_ms: End time in milliseconds, never before `start_ms`.
    :param lines: Text lines.
    :param speakers: Speaker names found in WebVTT voice tags, without repetitions.
    """

    start_ms: int
    end_ms: int
    lines: list[str] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CleaningOptions:
    """
    What to do with the text of the cues. Formatting tags are always removed.
    """

    include_speaker_names: bool = False
    remove_sound_descriptions: bool = False
    remove_rolling_captions: bool = False


@dataclass
class ParsedSubtitles:
    """
    The content of one subtitle file.

    :param format: The detected format.
    :param cues: The cues as written in the file, with raw text lines.
    :param malformed_count: Number of cues skipped because of a malformed timing line.
    """

    format: SubtitleFormat
    cues: list[Cue]
    malformed_count: int


def parse_subtitles(text: str) -> ParsedSubtitles:
    """
    Read the cues of an SRT or WebVTT text. Text starting with `WEBVTT` is WebVTT, everything else SRT.

    A WebVTT cue ends at the first empty line, which leaves out the NOTE, STYLE and REGION blocks. A line that
    only holds spaces is part of the cue. An SRT cue ends at the next timing line, so that blank lines inside
    its text don't truncate it.
    """
    lines = text.removeprefix("\ufeff").splitlines()
    is_vtt = bool(lines) and lines[0].split(maxsplit=1)[:1] == ["WEBVTT"]

    cues: list[Cue] = []
    current: Cue | None = None
    previous_line = ""
    malformed = 0
    for line in lines:
        stripped = line.strip()
        timing = _TIMING_LINE.match(line)
        if timing or _TIMING_LIKE_LINE.match(line):
            # In SRT the line right above a timing line is the cue number, not text of the cue before it.
            if not is_vtt and current and current.lines and previous_line.isdecimal():
                current.lines.pop()
            if timing:
                groups = timing.groups()
                start_ms = _to_milliseconds(*groups[:4])
                current = Cue(start_ms=start_ms, end_ms=max(start_ms, _to_milliseconds(*groups[4:])))
                cues.append(current)
            else:
                current = None
                malformed += 1
        elif is_vtt and not line:
            current = None
        elif current and stripped:
            current.lines.append(stripped)
        previous_line = stripped

    return ParsedSubtitles(format="webvtt" if is_vtt else "srt", cues=cues, malformed_count=malformed)


def clean_cues(parsed: ParsedSubtitles, options: CleaningOptions) -> list[Cue]:
    """
    Return the cues that have text after cleaning, sorted by start time. The parsed cues are not modified.
    """
    is_vtt = parsed.format == "webvtt"
    cleaned: list[Cue] = []
    for cue in sorted(parsed.cues, key=lambda item: item.start_ms):
        lines = []
        speakers: list[str] = []
        for raw_line in cue.lines:
            if is_vtt:
                speakers.extend(_speaker_names(raw_line))
            if line := _clean_line(raw_line, is_vtt=is_vtt, options=options):
                lines.append(line)
        if lines:
            # `dict.fromkeys` removes repeated names while keeping their order.
            cleaned.append(Cue(cue.start_ms, cue.end_ms, lines, list(dict.fromkeys(speakers))))

    return _remove_rolling_repetitions(cleaned) if options.remove_rolling_captions else cleaned


def _remove_rolling_repetitions(cues: list[Cue]) -> list[Cue]:
    """
    Remove the lines that a cue repeats from the end of the cue just before it.

    Automatic captions scroll: each cue shows the last line of the previous one again, followed by a new line.
    """
    result: list[Cue] = []
    previous: Cue | None = None
    for cue in cues:
        repeated = 0
        if previous and cue.start_ms - previous.end_ms <= _ROLLING_MAX_PAUSE_MS:
            # The longest start of this cue that is also the end of the previous one.
            for size in range(min(len(cue.lines), len(previous.lines)), 0, -1):
                if cue.lines[:size] == previous.lines[-size:]:
                    repeated = size
                    break
        if new_lines := cue.lines[repeated:]:
            result.append(Cue(cue.start_ms, cue.end_ms, new_lines, cue.speakers))
        # Compare the next cue with everything this one showed, including the repeated lines.
        previous = cue
    return result


def _speaker_names(line: str) -> list[str]:
    return [name for match in _VOICE_TAG.finditer(line) if (name := html.unescape(match.group(1)).strip())]


def _clean_line(line: str, *, is_vtt: bool, options: CleaningOptions) -> str:
    if is_vtt and options.include_speaker_names:
        line = _VOICE_TAG.sub(lambda match: f"{match.group(1).strip()}: ", line)
    line = _MARKUP.sub("", line)
    # WebVTT requires characters such as "<" and "&" to be written as entities. SRT has no such rule.
    if is_vtt:
        line = html.unescape(line)
    if options.remove_sound_descriptions:
        line = _remove_sound_description(line)
    return line.strip()


def _remove_sound_description(line: str) -> str:
    """
    Remove bracketed descriptions, and drop lines that only describe a sound. Sung words are kept.
    """
    without_brackets = " ".join(_BRACKETED.sub(" ", line).split())
    has_words = any(char.isalnum() for char in without_brackets)
    removed_something = without_brackets != " ".join(line.split()) or not _MUSIC_SYMBOLS.isdisjoint(line)
    if _PARENTHESIZED_LINE.fullmatch(without_brackets) or (removed_something and not has_words):
        return ""
    return without_brackets


def _to_milliseconds(hours: str | None, minutes: str, seconds: str, fraction: str) -> int:
    total_seconds = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
    return total_seconds * 1000 + int(fraction.ljust(3, "0"))
