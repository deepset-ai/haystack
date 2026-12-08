# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack import Pipeline
from haystack.components.preprocessors import TextCleaner


def test_init_default():
    cleaner = TextCleaner()
    assert cleaner._remove_regexps is None
    assert not cleaner._convert_to_lowercase
    assert not cleaner._remove_punctuation
    assert not cleaner._remove_numbers
    assert cleaner._regexes == []
    assert cleaner._translator is None


def test_run():
    cleaner = TextCleaner()
    texts = ["Some text", "Some other text", "Yet another text"]
    result = cleaner.run(texts=texts)
    assert len(result) == 1
    assert result["texts"] == texts


def test_run_with_empty_inputs():
    cleaner = TextCleaner()
    result = cleaner.run(texts=[])
    assert len(result) == 1
    assert result["texts"] == []


def test_run_rejects_invalid_inputs():
    cleaner = TextCleaner()

    with pytest.raises(TypeError):
        cleaner.run(texts=["Hello, World!", None, 42, ""])  # type: ignore[list-item]

    with pytest.raises(TypeError):
        cleaner.run(texts=15)  # type: ignore[arg-type]


def test_run_with_regex():
    cleaner = TextCleaner(remove_regexps=[r"\d+"])
    result = cleaner.run(texts=["Open123 Source", "HaystackAI"])
    assert len(result) == 1
    assert result["texts"] == ["Open Source", "HaystackAI"]


def test_run_with_multiple_regexps():
    cleaner = TextCleaner(remove_regexps=[r"\d+", r"[^\w\s]"])
    result = cleaner.run(texts=["Open123! Source", "Haystack.AI"])
    assert len(result) == 1
    assert result["texts"] == ["Open Source", "HaystackAI"]


@pytest.mark.parametrize(
    ("remove_regexps", "text", "expected"),
    [
        # a backreference keeps pointing at its own pattern's group
        ([r"(\[\d+\])", r"\b(\w+) \1\b"], "see [1] the the cat", "see   cat"),
        # the same group name may be used in more than one pattern
        ([r"(?P<n>\d+)px", r"(?P<n>\d+)em"], "10px and 2em", " and "),
        # a global inline flag is allowed in any pattern, not just the first
        ([r"\d+", r"(?m)^>.*\n"], "> quoted 1\nreply 2\n", "reply \n"),
        # patterns run in list order, each on the text left by the ones before it
        (["bc", "ab"], "abc", "a"),
    ],
)
def test_run_applies_each_regexp_independently(remove_regexps, text, expected):
    cleaner = TextCleaner(remove_regexps=remove_regexps)
    assert cleaner.run(texts=[text])["texts"] == [expected]


def test_run_with_regex_is_case_insensitive_unless_scoped_otherwise():
    assert TextCleaner(remove_regexps=[r"haystack"]).run(texts=["Haystack and HAYSTACK"])["texts"] == [" and "]
    cleaner = TextCleaner(remove_regexps=[r"\b(?-i:[A-Z]{2,})\b"])
    assert cleaner.run(texts=["NASA sent an email"])["texts"] == [" sent an email"]


def test_run_with_convert_to_lowercase():
    cleaner = TextCleaner(convert_to_lowercase=True)
    result = cleaner.run(texts=["Open123! Source", "Haystack.AI"])
    assert len(result) == 1
    assert result["texts"] == ["open123! source", "haystack.ai"]


def test_run_with_remove_punctuation():
    cleaner = TextCleaner(remove_punctuation=True)
    result = cleaner.run(texts=["Open123! Source", "Haystack.AI"])
    assert len(result) == 1
    assert result["texts"] == ["Open123 Source", "HaystackAI"]


def test_run_with_remove_numbers():
    cleaner = TextCleaner(remove_numbers=True)
    result = cleaner.run(texts=["Open123! Source", "Haystack.AI"])
    assert len(result) == 1
    assert result["texts"] == ["Open! Source", "Haystack.AI"]


def test_run_with_remove_punctuation_removes_unicode_punctuation():
    cleaner = TextCleaner(remove_punctuation=True)
    result = cleaner.run(texts=["“Paris” — the capital…", "भारत है।"])
    assert result["texts"] == ["Paris  the capital", "भारत है"]


def test_run_with_remove_numbers_removes_unicode_digits():
    cleaner = TextCleaner(remove_numbers=True)
    result = cleaner.run(texts=["वर्ष २०२६", "٣ apples"])
    assert result["texts"] == ["वर्ष ", " apples"]


def test_run_with_multiple_parameters():
    cleaner = TextCleaner(
        remove_regexps=[r"\d+", r"[^\w\s]"], convert_to_lowercase=True, remove_punctuation=True, remove_numbers=True
    )
    result = cleaner.run(texts=["Open%123. !$Source", "Haystack.AI##"])
    assert len(result) == 1
    assert result["texts"] == ["open source", "haystackai"]


def test_serialization_keeps_init_parameters():
    cleaner = TextCleaner(
        remove_regexps=["World"], convert_to_lowercase=True, remove_punctuation=True, remove_numbers=True
    )
    pipeline = Pipeline()
    pipeline.add_component("cleaner", cleaner)
    assert pipeline.to_dict()["components"]["cleaner"]["init_parameters"] == {
        "remove_regexps": ["World"],
        "convert_to_lowercase": True,
        "remove_punctuation": True,
        "remove_numbers": True,
    }

    restored = Pipeline.loads(pipeline.dumps()).get_component("cleaner")

    texts = ["Hello, World 42!"]
    assert restored.run(texts=texts) == cleaner.run(texts=texts) == {"texts": ["hello  "]}
