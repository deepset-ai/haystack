# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from haystack import Pipeline
from haystack.components.converters import SubtitleToDocument
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import ByteStream, Document


def srt(*cues: tuple[str, str, str]) -> ByteStream:
    blocks = [f"{index}\n{start} --> {end}\n{text}\n" for index, (start, end, text) in enumerate(cues, start=1)]
    return ByteStream.from_string("\n".join(blocks))


def convert(source: str | Path | ByteStream, **init_args: Any) -> list[Document]:
    return SubtitleToDocument(**init_args).run(sources=[source])["documents"]


def spans(documents: list[Document]) -> list[tuple[str | None, float, float]]:
    return [(doc.content, doc.meta["start_time"], doc.meta["end_time"]) for doc in documents]


def test_convert_srt_file(test_files_path: Path) -> None:
    documents = convert(test_files_path / "subtitles" / "sample.srt")

    assert spans(documents) == [("Welcome to the course.\nToday we talk about retrieval.\nAny questions?", 1.0, 68.25)]
    assert documents[0].meta["file_path"] == "sample.srt"


def test_convert_vtt_file(test_files_path: Path) -> None:
    documents = convert(test_files_path / "subtitles" / "sample.vtt")

    content = "Welcome to the course.\nToday we talk about retrieval & ranking.\nAny questions?"
    assert spans(documents) == [(content, 1.0, 3668.25)]


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
def test_line_endings_and_byte_order_mark(line_ending: str) -> None:
    text = line_ending.join(["WEBVTT", "", "00:01.000 --> 00:02.000", "Hello", "world", ""])

    documents = convert(ByteStream(data=text.encode("utf-8-sig")), encoding="utf-8")

    assert spans(documents) == [("Hello world", 1.0, 2.0)]


def test_chunk_duration_groups_cues_without_exceeding_it() -> None:
    source = srt(
        ("00:00:10,000", "00:00:20,000", "a"),
        ("00:00:30,000", "00:00:40,000", "b"),
        ("00:00:50,000", "00:01:10,000", "c"),  # ends exactly 60 s after the chunk starts
        ("00:01:10,000", "00:01:10,001", "d"),  # ends 1 ms too late
        ("00:05:00,000", "00:05:01,000", "e"),
    )

    documents = convert(source, chunk_duration=60)

    assert spans(documents) == [("a\nb\nc", 10.0, 70.0), ("d", 70.0, 70.001), ("e", 300.0, 301.0)]


def test_chunk_duration_boundary_is_exact_for_fractions() -> None:
    source = srt(("00:00:00,000", "00:00:00,500", "a"), ("00:00:00,600", "00:00:01,001", "b"))

    assert len(convert(source, chunk_duration=1.001)) == 1


def test_cue_longer_than_chunk_duration_is_not_split() -> None:
    source = srt(("00:00:00,000", "00:01:30,000", "long"), ("00:01:31,000", "00:01:32,000", "next"))

    assert spans(convert(source, chunk_duration=60)) == [("long", 0.0, 90.0), ("next", 91.0, 92.0)]


def test_overlapping_and_unordered_cues() -> None:
    source = srt(("00:00:05,000", "00:00:06,000", "second"), ("00:00:01,000", "00:00:09,000", "first"))

    assert spans(convert(source)) == [("first\nsecond", 1.0, 9.0)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ('<b>Bold</b> <font color="red">red</font>', "Bold red"),
        ("{\\an8}On top", "On top"),
        ("if x < y and y > 0", "if x < y and y > 0"),
        ("A &amp; B", "A &amp; B"),  # entities are only part of WebVTT
        ("1984", "1984"),
    ],
)
def test_srt_text_cleaning(text: str, expected: str) -> None:
    source = srt(("00:00:01,000", "00:00:02,000", text), ("00:00:03,000", "00:00:04,000", "next"))

    assert convert(source)[0].content == f"{expected}\nnext"


@pytest.mark.parametrize(
    "text, expected",
    [
        # no blank line between cues
        ("1\n00:00:01,000 --> 00:00:02,000\na\n2\n00:00:03,000 --> 00:00:04,000\nb", "a\nb"),
        # blank line inside the text of a cue
        ("1\n00:00:01,000 --> 00:00:02,000\na\n\nb\n\n2\n00:00:03,000 --> 00:00:04,000\nc", "a b\nc"),
        # no cue numbers, and a number as the last line of a cue
        ("00:00:01,000 --> 00:00:02,000\n1984\n\n00:00:03,000 --> 00:00:04,000\nb", "1984\nb"),
    ],
)
def test_irregular_srt_files(text: str, expected: str) -> None:
    assert convert(ByteStream.from_string(text))[0].content == expected


@pytest.mark.parametrize("bad_start", ["00:00:03", "9" * 5000 + ":00:03,000"])
def test_skips_cues_with_malformed_timing(bad_start: str, caplog: pytest.LogCaptureFixture) -> None:
    source = srt(
        ("00:00:01,000", "00:00:02,000", "good"),
        (bad_start, "00:00:04,000", "bad"),
        ("00:00:05,000", "00:00:06,000", "also good"),
    )

    with caplog.at_level(logging.WARNING):
        documents = convert(source)

    assert documents[0].content == "good\nalso good"
    assert "Skipped 1 cues with a malformed timing line" in caplog.text


def test_skips_cues_without_text() -> None:
    source = srt(
        ("00:00:01,000", "00:00:02,000", "<i></i>"),
        ("00:00:03,000", "00:00:04,000", "text"),
        ("00:00:05,000", "00:00:06,000", ""),
    )

    assert spans(convert(source)) == [("text", 3.0, 4.0)]


@pytest.mark.parametrize("data", [b"", b"WEBVTT\n", b"just some plain text"])
def test_skips_sources_without_cues(data: bytes, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        documents = convert(ByteStream(data=data))

    assert documents == []
    assert "No subtitle cues with text found" in caplog.text


def test_skips_unreadable_and_undecodable_sources(test_files_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    sources: list[str | Path | ByteStream] = [
        "missing.srt",
        ByteStream(data=b"\xff\xfe\xff"),
        test_files_path / "subtitles" / "sample.srt",
    ]

    with caplog.at_level(logging.WARNING):
        documents = SubtitleToDocument().run(sources=sources)["documents"]

    assert len(documents) == 1
    assert "Could not read missing.srt" in caplog.text
    assert "Could not convert file" in caplog.text


def test_encoding_from_bytestream_meta() -> None:
    data = "1\n00:00:01,000 --> 00:00:02,000\nperché\n".encode("cp1252")

    documents = convert(ByteStream(data=data, meta={"encoding": "cp1252"}))

    assert documents[0].content == "perché"


@pytest.mark.parametrize("store_full_path", [True, False])
def test_store_full_path(store_full_path: bool, test_files_path: Path) -> None:
    path = test_files_path / "subtitles" / "sample.srt"

    documents = convert(path, store_full_path=store_full_path)

    assert documents[0].meta["file_path"] == (str(path) if store_full_path else "sample.srt")


def test_meta_per_source_and_independent_between_chunks() -> None:
    source = srt(("00:00:01,000", "00:00:02,000", "a"), ("00:00:03,000", "00:00:04,000", "b"))
    source = replace(source, meta={"from_source": True})

    converter = SubtitleToDocument(chunk_duration=1)
    documents = converter.run(sources=[source, source], meta=[{"tags": ["x"], "start_time": -1}, {"tags": ["y"]}])[
        "documents"
    ]

    assert [doc.meta["tags"] for doc in documents] == [["x"], ["x"], ["y"], ["y"]]
    assert [doc.meta["start_time"] for doc in documents] == [1.0, 3.0, 1.0, 3.0]
    assert all(doc.meta["from_source"] for doc in documents)
    documents[0].meta["tags"].append("changed")
    assert documents[1].meta["tags"] == ["x"]


@pytest.mark.parametrize("chunk_duration", [0, -5, float("nan"), True, "60"])
def test_init_with_invalid_chunk_duration(chunk_duration: Any) -> None:
    with pytest.raises(ValueError, match="chunk_duration must be a positive number or None"):
        SubtitleToDocument(chunk_duration=chunk_duration)


def test_serialization_round_trip() -> None:
    converter = SubtitleToDocument(encoding="cp1252", store_full_path=True, chunk_duration=30.5)

    restored = component_from_dict(SubtitleToDocument, component_to_dict(converter, "converter"), "converter")

    assert (restored.encoding, restored.store_full_path, restored.chunk_duration) == ("cp1252", True, 30.5)


def test_run_in_pipeline(test_files_path: Path) -> None:
    pipeline = Pipeline()
    pipeline.add_component("converter", SubtitleToDocument(chunk_duration=60))

    result = pipeline.run({"converter": {"sources": [test_files_path / "subtitles" / "sample.srt"]}})

    assert len(result["converter"]["documents"]) == 2


def vtt(*blocks: str) -> ByteStream:
    return ByteStream.from_string("\n\n".join(["WEBVTT", *blocks]) + "\n")


def contents(documents: list[Document]) -> list[str | None]:
    return [document.content for document in documents]


def numbered(count: int, step: int = 10) -> ByteStream:
    return srt(*[(f"00:00:{i * step:02},000", f"00:00:{i * step + 5:02},000", str(i)) for i in range(count)])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"chunk_overlap": -1}, "chunk_overlap"),
        ({"chunk_overlap": float("nan")}, "chunk_overlap"),
        ({"chunk_overlap": 5}, "requires a chunk_duration"),
        ({"chunk_duration": 5, "chunk_overlap": 5}, "requires a chunk_duration"),
        ({"max_gap": -1}, "max_gap"),
        ({"max_gap": True}, "max_gap"),
    ],
)
def test_init_with_invalid_chunking_options(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SubtitleToDocument(**kwargs)


def test_chunk_overlap_repeats_last_cues() -> None:
    documents = convert(numbered(5), chunk_duration=25, chunk_overlap=8)

    assert contents(documents) == ["0\n1\n2", "2\n3\n4"]


def test_chunk_overlap_is_skipped_when_no_new_cue_would_fit() -> None:
    source = srt(
        ("00:00:00,000", "00:00:05,000", "a"),
        ("00:00:06,000", "00:00:10,000", "b"),
        ("00:00:11,000", "00:00:40,000", "c"),
    )

    assert contents(convert(source, chunk_duration=12, chunk_overlap=8)) == ["a\nb", "c"]


def test_every_overlapping_chunk_adds_new_text() -> None:
    documents = convert(numbered(6), chunk_duration=35, chunk_overlap=30)

    seen: set[str] = set()
    for document in documents:
        lines = set((document.content or "").split())
        assert lines - seen
        seen |= lines
    assert seen == {str(i) for i in range(6)}


def test_max_gap_splits_without_chunk_duration() -> None:
    source = srt(
        ("00:00:00,000", "00:00:02,000", "a"),
        ("00:00:05,000", "00:00:06,000", "b"),
        ("00:01:00,000", "00:01:01,000", "c"),
    )

    assert contents(convert(source, max_gap=3)) == ["a\nb", "c"]


def test_no_overlap_across_a_pause() -> None:
    source = srt(
        ("00:00:00,000", "00:00:02,000", "a"),
        ("00:00:02,000", "00:00:04,000", "b"),
        ("00:00:30,000", "00:00:31,000", "c"),
    )

    assert contents(convert(source, chunk_duration=20, chunk_overlap=10, max_gap=5)) == ["a\nb", "c"]


def test_chunk_metadata() -> None:
    documents = convert(numbered(3), chunk_duration=5)

    assert [document.meta["chunk_index"] for document in documents] == [0, 1, 2]
    assert all(document.meta["cue_count"] == 1 for document in documents)
    assert all(document.meta["subtitle_format"] == "srt" for document in documents)
    assert "speakers" not in documents[0].meta
    assert "cues" not in documents[0].meta


def test_store_cues() -> None:
    documents = convert(numbered(2), store_cues=True)

    assert documents[0].meta["cues"] == [
        {"start_time": 0.0, "end_time": 5.0, "text": "0"},
        {"start_time": 10.0, "end_time": 15.0, "text": "1"},
    ]


@pytest.mark.parametrize("include_speaker_names", [False, True])
def test_speakers(include_speaker_names: bool) -> None:
    source = vtt(
        "00:01.000 --> 00:02.000\n<v Anna>Hello</v>",
        "00:03.000 --> 00:04.000\n<v.loud Bob &amp; Co>Hi</v>",
        "00:05.000 --> 00:06.000\n<v Anna>Bye",
    )

    documents = convert(source, include_speaker_names=include_speaker_names)

    assert documents[0].meta["speakers"] == ["Anna", "Bob & Co"]
    expected = "Anna: Hello\nBob & Co: Hi\nAnna: Bye" if include_speaker_names else "Hello\nHi\nBye"
    assert documents[0].content == expected


def test_vtt_line_with_only_spaces_does_not_end_the_cue() -> None:
    source = vtt("00:01.000 --> 00:02.000\n \nfirst words")

    assert contents(convert(source)) == ["first words"]


@pytest.mark.parametrize(
    "line, expected",
    [
        ("[Music]", None),
        ("- [door slams]", None),
        ("(applause)", None),
        ("♪♪", None),
        ("[laughs] That is funny", "That is funny"),
        ("Call f(x) first", "Call f(x) first"),
        ("♪ happy birthday ♪", "♪ happy birthday ♪"),
        ("...", "..."),
    ],
)
def test_remove_sound_descriptions(line: str, expected: str | None) -> None:
    source = srt(("00:00:01,000", "00:00:02,000", line))

    assert contents(convert(source, remove_sound_descriptions=True)) == ([expected] if expected else [])
    assert contents(convert(source)) == [line]


def test_remove_rolling_captions() -> None:
    source = vtt(
        "00:00.000 --> 00:02.000\n \nwelcome<00:01.000><c> everyone</c>",
        "00:02.000 --> 00:02.010\nwelcome everyone",
        "00:02.010 --> 00:04.000\nwelcome everyone\nto the lecture",
        "00:04.000 --> 00:06.000\nto the lecture\nabout retrieval",
    )

    documents = convert(source, remove_rolling_captions=True)

    assert contents(documents) == ["welcome everyone\nto the lecture\nabout retrieval"]
    assert documents[0].meta["cue_count"] == 3


def test_repeated_lines_after_a_pause_are_kept() -> None:
    source = srt(("00:00:01,000", "00:00:02,000", "No."), ("00:00:09,000", "00:00:10,000", "No."))

    assert contents(convert(source, remove_rolling_captions=True)) == ["No.\nNo."]


def test_serialization_of_all_options() -> None:
    options = {
        "chunk_duration": 60,
        "chunk_overlap": 5,
        "max_gap": 10,
        "include_speaker_names": True,
        "remove_sound_descriptions": True,
        "remove_rolling_captions": True,
        "store_cues": True,
    }
    data = component_to_dict(SubtitleToDocument(**options), "converter")  # type: ignore[arg-type]

    restored = component_from_dict(SubtitleToDocument, data, "converter")

    assert {name: getattr(restored, name) for name in options} == options


def test_overlap_with_a_long_cue_covering_a_pause() -> None:
    # "a" covers the silence between "b" and "c", so a chunk starting at "b" could not reach "c".
    source = srt(
        ("00:00:00,000", "00:00:10,000", "a"),
        ("00:00:01,000", "00:00:02,000", "b"),
        ("00:00:10,000", "00:00:11,000", "c"),
        ("00:00:11,000", "00:00:16,000", "d"),
    )

    documents = convert(source, chunk_duration=15, chunk_overlap=10, max_gap=0.5)

    assert contents(documents) == ["a\nb\nc", "c\nd"]
