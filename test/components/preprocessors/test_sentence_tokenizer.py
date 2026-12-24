# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pytest import LogCaptureFixture

from haystack.components.preprocessors.sentence_tokenizer import (
    QUOTE_SPANS_RE,
    CustomPunktLanguageVars,
    Language,
    SentenceSplitter,
)


def test_apply_split_rules_no_join() -> None:
    text = "This is a test. This is another test. And a third test."
    spans = [(0, 15), (16, 36), (37, 54)]
    result = SentenceSplitter._apply_split_rules(text, spans)
    assert len(result) == 3
    assert result == [(0, 15), (16, 36), (37, 54)]


def test_apply_split_rules_join_case_1():
    text = 'He said "This is sentence one. This is sentence two." Then he left.'
    result = SentenceSplitter._apply_split_rules(text, [(0, 30), (31, 53), (54, 67)])
    assert len(result) == 2
    assert result == [(0, 53), (54, 67)]


def test_apply_split_rules_join_case_3():
    splitter = SentenceSplitter(language="en", use_split_rules=True)
    text = """
    1. First item
    2. Second item
    3. Third item."""
    spans = [(0, 7), (8, 25), (26, 44), (45, 56)]
    result = splitter._apply_split_rules(text, spans)
    assert len(result) == 1
    assert result == [(0, 56)]


def test_apply_split_rules_join_case_4() -> None:
    text = "This is a test. (With a parenthetical statement.) And another sentence."
    spans = [(0, 15), (16, 50), (51, 74)]
    result = SentenceSplitter._apply_split_rules(text, spans)
    assert len(result) == 2
    assert result == [(0, 50), (51, 74)]


@pytest.fixture
def mock_file_content():
    return "Mr.\nDr.\nProf."


def test_read_abbreviations_existing_file(tmp_path, mock_file_content):
    abbrev_dir = tmp_path / "data" / "abbreviations"
    abbrev_dir.mkdir(parents=True)
    abbrev_file = abbrev_dir / "en.txt"
    abbrev_file.write_text(mock_file_content)

    with patch("haystack.components.preprocessors.sentence_tokenizer.Path") as mock_path:
        mock_path.return_value.parent.parent.parent = tmp_path
        result = SentenceSplitter._read_abbreviations("en")
        assert result == ["Mr.", "Dr.", "Prof."]


def test_read_abbreviations_missing_file(caplog: LogCaptureFixture) -> None:
    with patch("haystack.components.preprocessors.sentence_tokenizer.Path") as mock_path:
        mock_path.return_value.parent.parent = Path("/nonexistent")
        result = SentenceSplitter._read_abbreviations("pt")
        assert result == []
        assert "No abbreviations file found for pt. Using default abbreviations." in caplog.text


def test_read_abbreviations_decodes_utf8_regardless_of_locale() -> None:
    # simulate a Windows locale: without an explicit encoding, the file would be decoded as cp1252
    original_read_text = Path.read_text

    def read_text_with_cp1252_default(self, encoding=None, *args, **kwargs):
        return original_read_text(self, encoding or "cp1252", *args, **kwargs)

    with patch.object(Path, "read_text", read_text_with_cp1252_default):
        abbreviations = SentenceSplitter._read_abbreviations("de")

    assert "ggü" in abbreviations


def test_quote_spans_regex():
    # double quotes
    text1 = 'He said "Hello world" and left.'
    matches1 = list(QUOTE_SPANS_RE.finditer(text1))
    assert len(matches1) == 1
    assert matches1[0].group() == '"Hello world"'

    # single quotes
    text2 = "She replied 'Goodbye world' and smiled."
    matches2 = list(QUOTE_SPANS_RE.finditer(text2))
    assert len(matches2) == 1
    assert matches2[0].group() == "'Goodbye world'"

    # multiple quotes
    text3 = 'First "quote" and second "quote" in same text.'
    matches3 = list(QUOTE_SPANS_RE.finditer(text3))
    assert len(matches3) == 2
    assert matches3[0].group() == '"quote"'
    assert matches3[1].group() == '"quote"'

    # quotes containing newlines
    text4 = 'Text with "quote\nspanning\nmultiple\nlines"'
    matches4 = list(QUOTE_SPANS_RE.finditer(text4))
    assert len(matches4) == 1
    assert matches4[0].group() == '"quote\nspanning\nmultiple\nlines"'

    # no quotes
    text5 = "This text has no quotes."
    matches5 = list(QUOTE_SPANS_RE.finditer(text5))
    assert len(matches5) == 0

    # apostrophes in contractions and possessives are not quote marks
    text6 = "I don't know. She said it's fine. The dogs' bowls are empty."
    matches6 = list(QUOTE_SPANS_RE.finditer(text6))
    assert len(matches6) == 0

    # word characters include digits and accented letters
    text7 = "In the 90's the café's menu was short. It wasn't."
    matches7 = list(QUOTE_SPANS_RE.finditer(text7))
    assert len(matches7) == 0

    # an apostrophe inside a word does not close a quote
    text8 = "She said 'Don't go. Stay here.' Then left."
    matches8 = list(QUOTE_SPANS_RE.finditer(text8))
    assert len(matches8) == 1
    assert matches8[0].group() == "'Don't go. Stay here.'"

    # a closing quote does not open a new span that would close on a later contraction
    text9 = "'I like the dogs' bowls. They're big.' She left. It's late."
    matches9 = list(QUOTE_SPANS_RE.finditer(text9))
    assert len(matches9) == 1
    assert matches9[0].group() == "'I like the dogs'"


@pytest.mark.parametrize(
    "text",
    [
        'He said "Two." Three.',
        "He said 'Two.' Three.",
        "He said “Two.” Three.",
        "He said ‘Two.’ Three.",
        "Il a dit «Deux.» Trois.",
        'He shouted "Stop!" Three.',
        "He said (two.) Three.",  # brackets are already handled, this is the control case
    ],
)
def test_split_sentences_keeps_white_spaces_after_a_closing_quote(text: str) -> None:
    splitter = SentenceSplitter(language="en", keep_white_spaces=True)
    sentences = splitter.split_sentences(text)

    # no character of the original text is lost
    assert "".join(sentence["sentence"] for sentence in sentences) == text

    # and the spans still tile the text, so they can be mapped back onto it
    assert sentences[0]["start"] == 0
    assert sentences[-1]["end"] == len(text)
    for index in range(1, len(sentences)):
        assert sentences[index]["start"] == sentences[index - 1]["end"]


@pytest.mark.parametrize("keep_white_spaces, expected_last", [(True, "Two. \f\n"), (False, "Two.")])
def test_split_sentences_trailing_whitespace(keep_white_spaces: bool, expected_last: str) -> None:
    splitter = SentenceSplitter(keep_white_spaces=keep_white_spaces)

    sentences = splitter.split_sentences("One. Two. \f\n")

    assert sentences[-1] == {"sentence": expected_last, "start": 5, "end": 5 + len(expected_last)}


@pytest.mark.parametrize("use_split_rules", [True, False])
@pytest.mark.parametrize(
    "text, expected_second_start",
    [
        ('Return JSON.\n"""\n\nNext sentence.', 18),
        ("Return JSON.\n)\n\nNext sentence.", 16),
        ('He said "Two. " Three.', 16),
        ('Page one.\n"""\fPage two.', 14),
        ('Return JSON.\r\n"""\r\n\r\nNext sentence.', 21),
    ],
)
def test_split_sentences_preserves_inter_sentence_whitespace_gaps(
    text: str, expected_second_start: int, use_split_rules: bool
) -> None:
    splitter = SentenceSplitter(language="en", use_split_rules=use_split_rules, keep_white_spaces=True)

    sentences = splitter.split_sentences(text)

    assert sentences == [
        {"sentence": text[:expected_second_start], "start": 0, "end": expected_second_start},
        {"sentence": text[expected_second_start:], "start": expected_second_start, "end": len(text)},
    ]


def test_split_sentences_keep_white_spaces_false_does_not_fill_gaps() -> None:
    text = 'Return JSON.\n"""\n\nNext sentence.'
    splitter = SentenceSplitter(language="en", keep_white_spaces=False)

    sentences = splitter.split_sentences(text)

    assert sentences == [
        {"sentence": 'Return JSON.\n"""', "start": 0, "end": 16},
        {"sentence": "Next sentence.", "start": 18, "end": 32},
    ]


def test_split_sentences_keeps_a_cited_question_joined() -> None:
    # a quoted question is not a sentence boundary, the split rules must keep joining it
    text = 'She asked "Are you sure?" Then she left.'
    splitter = SentenceSplitter(language="en", keep_white_spaces=True)

    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"] for sentence in sentences] == [text]


@pytest.mark.parametrize(
    "text",
    [
        'He said "Hi.", then left.',  # comma directly after the closing quote
        "He said 'Hi.', then left.",  # single quotes
        'He said "Hi."; then left.',  # semicolon
        'He said "Hi.": then left.',  # colon
        'He said "Hi."—then left.',  # em dash
        'He said "Hi."–then left.',  # en dash
        'He said "Hi."-then left.',  # hyphen
        'He said "Hi."then left.',  # no space at all
    ],
)
def test_split_sentences_keeps_a_quote_with_trailing_punctuation_joined(text: str) -> None:
    # a closing quote that is not followed by whitespace is not a sentence boundary; widening the
    # closing-char class must not turn e.g. `.",` into a split that would start a chunk with a comma
    splitter = SentenceSplitter(language="en", keep_white_spaces=True)

    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"] for sentence in sentences] == [text]


def test_split_sentences_splits_across_contractions() -> None:
    # contractions and possessives must not be treated as quote spans that join sentences
    text = "I don't know. She said it's fine. We left early. It's late now. They didn't come."
    splitter = SentenceSplitter(language="en")
    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"].rstrip() for sentence in sentences] == [
        "I don't know.",
        "She said it's fine.",
        "We left early.",
        "It's late now.",
        "They didn't come.",
    ]


@pytest.mark.parametrize("language", ["hi", "ml"])
@pytest.mark.parametrize("keep_white_spaces", [False, True])
def test_split_sentences_splits_on_danda(language: Language, keep_white_spaces: bool) -> None:
    text = "भारत एक विशाल देश है।  \nइसकी राजधानी नई दिल्ली है। हिमालय उत्तर में स्थित है॥ गंगा एक नदी है।"
    splitter = SentenceSplitter(language=language, keep_white_spaces=keep_white_spaces)

    sentences = splitter.split_sentences(text)
    expected = ["भारत एक विशाल देश है।  \n", "इसकी राजधानी नई दिल्ली है। ", "हिमालय उत्तर में स्थित है॥ ", "गंगा एक नदी है।"]
    if not keep_white_spaces:
        expected = [sentence.rstrip() for sentence in expected]

    assert [sentence["sentence"] for sentence in sentences] == expected
    for sentence in sentences:
        assert text[sentence["start"] : sentence["end"]] == sentence["sentence"]
    if keep_white_spaces:
        assert "".join(sentence["sentence"] for sentence in sentences) == text


@pytest.mark.parametrize("keep_white_spaces", [False, True])
def test_split_sentences_does_not_split_on_danda_for_english(keep_white_spaces: bool) -> None:
    text = "भारत एक विशाल देश है। हिमालय उत्तर में स्थित है॥ गंगा एक नदी है।"
    splitter = SentenceSplitter(language="en", keep_white_spaces=keep_white_spaces)

    assert splitter.split_sentences(text) == [{"sentence": text, "start": 0, "end": len(text)}]


@pytest.mark.parametrize("keep_white_spaces", [False, True])
def test_split_sentences_splits_on_full_width_terminators(keep_white_spaces: bool) -> None:
    # Chinese and Japanese put no space between sentences
    text = "我今天去了银行。利息是多少？我不知道！  \n今日は銀行に行きました。わかりません。"
    splitter = SentenceSplitter(language="en", keep_white_spaces=keep_white_spaces)

    sentences = splitter.split_sentences(text)
    expected = ["我今天去了银行。", "利息是多少？", "我不知道！  \n", "今日は銀行に行きました。", "わかりません。"]
    if not keep_white_spaces:
        expected = [sentence.rstrip() for sentence in expected]

    assert [sentence["sentence"] for sentence in sentences] == expected
    for sentence in sentences:
        assert text[sentence["start"] : sentence["end"]] == sentence["sentence"]
    if keep_white_spaces:
        assert "".join(sentence["sentence"] for sentence in sentences) == text


@pytest.mark.parametrize("keep_white_spaces", [False, True])
def test_split_sentences_does_not_split_on_a_full_width_terminator_inside_quotes(keep_white_spaces: bool) -> None:
    # stacked terminators before a closing quote, as in `？！」`, must not be split in the middle either
    text = "他说：“我走了。”然后离开了。「利息はいくらですか？！」と聞きました。"
    splitter = SentenceSplitter(language="en", keep_white_spaces=keep_white_spaces)

    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"] for sentence in sentences] == [
        "他说：“我走了。”然后离开了。",
        "「利息はいくらですか？！」と聞きました。",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "“你来了。”“嗯，来了。”“吃饭了吗？”“还没有。”他们沉默了一会儿。",
        "“你来了。”\n“嗯，来了。”\n“吃饭了吗？”\n“还没有。”\n他们沉默了一会儿。",
    ],
)
def test_split_sentences_splits_quoted_dialogue(text: str) -> None:
    # a closing quote that a new quote follows ends a line of dialogue, with or without whitespace in between
    splitter = SentenceSplitter(language="en")

    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"] for sentence in sentences] == [
        "“你来了。”",
        "“嗯，来了。”",
        "“吃饭了吗？”",
        text[text.index("“还没有。”") :],
    ]


def test_split_sentences_splits_on_full_width_full_stop_but_not_next_to_digits() -> None:
    text = "１．はじめに\n結果は３．５でした．次の文．"
    splitter = SentenceSplitter(language="en")

    sentences = splitter.split_sentences(text)

    assert [sentence["sentence"] for sentence in sentences] == ["１．はじめに\n結果は３．５でした．", "次の文．"]


def test_split_sentences_performance() -> None:
    # make sure our regex is not vulnerable to Regex Denial of Service (ReDoS)
    # https://owasp.org/www-community/attacks/Regular_expression_Denial_of_Service_-_ReDoS
    # this is a very long string, roughly 50 MB, but it should not take more than 3 seconds to process
    splitter = SentenceSplitter()
    text = " " + '"' * 20 + "A" * 50000000 + "B"
    start = time.time()
    _ = splitter.split_sentences(text)
    end = time.time()

    assert end - start < 3, f"Execution time exceeded 3 seconds: {end - start:.2f} seconds"


def test_split_sentences_performance_on_a_run_of_full_width_terminators() -> None:
    # a long run of terminators before a closing quote must take linear time, see test_split_sentences_performance
    splitter = SentenceSplitter(language="en")
    text = "他说：“" + "。" * 1_000_000 + "”"
    start = time.time()
    sentences = splitter.split_sentences(text)
    end = time.time()

    assert [sentence["sentence"] for sentence in sentences] == [text]
    assert end - start < 2, f"Execution time exceeded 2 seconds: {end - start:.2f} seconds"


def test_period_context_re_does_not_swallow_unexpected_errors() -> None:
    class FailingLanguageVars(CustomPunktLanguageVars):
        def __getattr__(self, name: str) -> Any:
            if name == "_re_period_context":
                raise RuntimeError("unexpected")
            raise AttributeError(name)

    with pytest.raises(RuntimeError, match="unexpected"):
        FailingLanguageVars().period_context_re()
