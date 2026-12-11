# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
import string
import sys
import unicodedata
from functools import cache
from typing import Any

from haystack import component, default_to_dict


@cache
def _punctuation_characters() -> str:
    """
    Return every Unicode punctuation character, plus the ASCII symbols in `string.punctuation`.

    The result is cached because scanning all of Unicode takes a moment.
    """
    unicode_punctuation = "".join(
        char for char in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(char).startswith("P")
    )
    return string.punctuation + unicode_punctuation


@cache
def _digit_characters() -> str:
    """
    Return every Unicode decimal digit, such as `0-9`, Devanagari `०-९` and Arabic-Indic `٠-٩`.

    The result is cached because scanning all of Unicode takes a moment.
    """
    return "".join(char for char in map(chr, range(sys.maxunicode + 1)) if char.isdecimal())


@component
class TextCleaner:
    """
    Cleans text strings.

    It can remove substrings matching a list of regular expressions, convert text to lowercase,
    remove punctuation, and remove numbers.
    Use it to clean up text data before evaluation.

    ### Usage example

    ```python
    from haystack.components.preprocessors import TextCleaner

    text_to_clean = "1Moonlight shimmered softly, 300 Wolves howled nearby, Night enveloped everything."

    cleaner = TextCleaner(convert_to_lowercase=True, remove_punctuation=False, remove_numbers=True)
    result = cleaner.run(texts=[text_to_clean])
    ```
    """

    def __init__(
        self,
        remove_regexps: list[str] | None = None,
        convert_to_lowercase: bool = False,
        remove_punctuation: bool = False,
        remove_numbers: bool = False,
    ) -> None:
        """
        Initializes the TextCleaner component.

        :param remove_regexps: A list of regex patterns to remove matching substrings from the text.
            The patterns are applied one after another, in list order, and match case-insensitively.
            To match a part of a pattern case-sensitively, use an inline flag group such as `(?-i:[A-Z]+)`.
        :param convert_to_lowercase: If `True`, converts all characters to lowercase.
        :param remove_punctuation: If `True`, removes punctuation in any script from the text: all Unicode punctuation,
            such as curly quotes, dashes and the Hindi danda `।`, and the ASCII symbols in `string.punctuation`.
        :param remove_numbers: If `True`, removes decimal digits in any script from the text, such as `0-9` and `०-९`.
        """
        self._remove_regexps = remove_regexps
        self._convert_to_lowercase = convert_to_lowercase
        self._remove_punctuation = remove_punctuation
        self._remove_numbers = remove_numbers

        self._regexes = [re.compile(regexp, flags=re.IGNORECASE) for regexp in remove_regexps or []]
        to_remove = ""
        if remove_punctuation:
            to_remove = _punctuation_characters()
        if remove_numbers:
            to_remove += _digit_characters()

        self._translator = str.maketrans("", "", to_remove) if to_remove else None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            remove_regexps=self._remove_regexps,
            convert_to_lowercase=self._convert_to_lowercase,
            remove_punctuation=self._remove_punctuation,
            remove_numbers=self._remove_numbers,
        )

    @component.output_types(texts=list[str])
    def run(self, texts: list[str]) -> dict[str, Any]:
        """
        Cleans up the given list of strings.

        :param texts: List of strings to clean.
        :returns: A dictionary with the following key:
            - `texts`:  the cleaned list of strings.
        :raises TypeError:
            If `texts` is not a list or any element is not a string.
        """
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise TypeError("`texts` must be a list of strings.")

        for regex in self._regexes:
            texts = [regex.sub("", text) for text in texts]

        if self._convert_to_lowercase:
            texts = [text.lower() for text in texts]

        if self._translator:
            texts = [text.translate(self._translator) for text in texts]

        return {"texts": texts}
