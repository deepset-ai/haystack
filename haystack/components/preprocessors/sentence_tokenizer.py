# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from bisect import bisect_left
from pathlib import Path
from typing import Any, Literal

from haystack import logging
from haystack.lazy_imports import LazyImport

with LazyImport("Run 'pip install nltk>=3.9.1'") as nltk_imports:
    import nltk

logger = logging.getLogger(__name__)

Language = Literal[
    "ru",
    "sl",
    "es",
    "sv",
    "tr",
    "cs",
    "da",
    "nl",
    "en",
    "et",
    "fi",
    "fr",
    "de",
    "el",
    "it",
    "no",
    "pl",
    "pt",
    "ml",
    "hi",
    "mr",
    "bn",
    "sa",
    "ne",
    "gu",
    "pa",
    "or",
    "as",
    "kn",
    "te",
]

ISO639_TO_NLTK = {
    "ru": "russian",
    "sl": "slovene",
    "es": "spanish",
    "sv": "swedish",
    "tr": "turkish",
    "cs": "czech",
    "da": "danish",
    "nl": "dutch",
    "en": "english",
    "et": "estonian",
    "fi": "finnish",
    "fr": "french",
    "de": "german",
    "el": "greek",
    "it": "italian",
    "no": "norwegian",
    "pl": "polish",
    "pt": "portuguese",
    "ml": "malayalam",
}

# Languages that use the danda (।) and double danda (॥) as sentence terminators
DANDA_LANGUAGES = {"hi", "mr", "bn", "sa", "ne", "gu", "pa", "or", "as", "kn", "te", "ml"}

# A single quote opens a span only at the start of a word and closes it only at the end of one, while an apostrophe
# between word characters (`don't`, `90's`) stays inside: otherwise the text between two contractions reads as a quote
# and its sentences never split. Quotes glued to a word (`replied'Hi`) are missed.
QUOTE_SPANS_RE = re.compile(r'"[^"]*"|(?<!\w)\'(?:[^\']|(?<=\w)\'(?=\w))*\'(?!\w)')

# Closing brackets and quotes that can trail a sentence ending, as in `He said "Hi." Bye.` or `(Hi.) Bye.`
SENTENCE_CLOSING_CHARS_RE = r"[\)\]}\"'’”»]*"

# Keep verse numbers such as ॥१२॥ with the preceding verse, but split before ordinary numeric text.
_DANDA_SENTENCE_BOUNDARY_RE = re.compile(r"(?:।|॥(?!\d+॥))(?=\w)")

if nltk_imports.is_successful():

    def load_sentence_tokenizer(
        language: Language, keep_white_spaces: bool = False
    ) -> nltk.tokenize.punkt.PunktSentenceTokenizer:
        """
        Utility function to load the nltk sentence tokenizer.

        :param language: The language for the tokenizer.
        :param keep_white_spaces: If True, the tokenizer will keep white spaces between sentences.
        :returns: nltk sentence tokenizer.
        """
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            try:
                nltk.download("punkt_tab")
            except FileExistsError as error:
                logger.debug("NLTK punkt tokenizer seems to be already downloaded. Error message: {error}", error=error)

        language_name = ISO639_TO_NLTK.get(language)

        if language_name is None:
            logger.warning(
                "No pretrained NLTK Punkt model is configured for {language}. Using the English model instead.",
                language=language,
            )
            language_name = "english"

        sentence_tokenizer = nltk.data.load(f"tokenizers/punkt_tab/{language_name}.pickle")

        use_danda = language in DANDA_LANGUAGES
        if keep_white_spaces:
            sentence_tokenizer._lang_vars = DandaCustomPunktLanguageVars() if use_danda else CustomPunktLanguageVars()
        elif use_danda:
            sentence_tokenizer._lang_vars = DandaPunktLanguageVars()

        return sentence_tokenizer

    class DandaPunktLanguageVars(nltk.tokenize.punkt.PunktLanguageVars):
        # NLTK only ends sentences on ".", "?" and "!". The danda (U+0964) and double danda (U+0965) are the
        # sentence terminators in Hindi, Marathi, Bengali and other Indic scripts.
        sent_end_chars = (".", "?", "!", "।", "॥")

    class CustomPunktLanguageVars(nltk.tokenize.punkt.PunktLanguageVars):
        # The following adjustment of PunktSentenceTokenizer is inspired by:
        # https://stackoverflow.com/questions/33139531/preserve-empty-lines-with-nltks-punkt-tokenizer
        # It is needed for preserving whitespace while splitting text into sentences.
        _period_context_fmt = r"""
                %(SentEndChars)s             # a potential sentence ending
                \s*                          # match potential whitespace [ \t\n\x0B\f\r]
                (?=(?P<after_tok>
                    %(NonWord)s              # either other punctuation
                    |
                    (?P<next_tok>\S+)        # or some other token - original version: \s+(?P<next_tok>\S+)
                ))"""

        def period_context_re(self) -> re.Pattern:
            """
            Compiles and returns a regular expression to find contexts including possible sentence boundaries.

            :returns: A compiled regular expression pattern.
            """
            try:
                return self._re_period_context  # type: ignore
            except AttributeError:
                self._re_period_context = re.compile(
                    self._period_context_fmt
                    % {
                        "NonWord": self._re_non_word_chars,
                        # SentEndChars might be followed by closing brackets or quotes, so we match them here.
                        # If we don't, the whitespace after e.g. `."` is behind the closing quote, the pattern
                        # above can't reach it and it ends up in none of the sentences we return.
                        "SentEndChars": self._re_sent_end_chars + SENTENCE_CLOSING_CHARS_RE,
                    },
                    re.UNICODE | re.VERBOSE,
                )
                return self._re_period_context

    class DandaCustomPunktLanguageVars(CustomPunktLanguageVars):
        sent_end_chars = DandaPunktLanguageVars.sent_end_chars


class SentenceSplitter:
    """
    SentenceSplitter splits a text into sentences using the nltk sentence tokenizer
    """

    def __init__(
        self,
        language: Language = "en",
        use_split_rules: bool = True,
        extend_abbreviations: bool = True,
        keep_white_spaces: bool = False,
    ) -> None:
        """
        Initializes the SentenceSplitter with the specified language, split rules, and abbreviation handling.

        :param language: The language for the tokenizer. Default is "en".
        :param use_split_rules: If True, the additional split rules are used. If False, the rules are not used.
        :param extend_abbreviations: If True, the abbreviations used by NLTK's PunktTokenizer are extended by a list
            of curated abbreviations if available. If False, the default abbreviations are used.
            Currently supported languages are: en, de.
        :param keep_white_spaces: If True, preserve whitespace between sentences and after the last sentence.
        """
        nltk_imports.check()
        self.language = language
        # after checking nltk_imports, we are sure that load_sentence_tokenizer is defined
        self.sentence_tokenizer = load_sentence_tokenizer(language, keep_white_spaces=keep_white_spaces)
        self.use_split_rules = use_split_rules
        if extend_abbreviations:
            abbreviations = SentenceSplitter._read_abbreviations(language)
            self.sentence_tokenizer._params.abbrev_types.update(abbreviations)
        self.keep_white_spaces = keep_white_spaces

    def split_sentences(self, text: str) -> list[dict[str, Any]]:
        """
        Splits a text into sentences including references to original char positions for each split.

        :param text: The text to split.
        :returns: list of sentences with positions.
        """
        sentence_spans = list(self.sentence_tokenizer.span_tokenize(text))
        if self.language in DANDA_LANGUAGES:
            sentence_spans = SentenceSplitter._split_adjacent_danda_spans(text, sentence_spans)
        if self.use_split_rules:
            sentence_spans = SentenceSplitter._apply_split_rules(text, sentence_spans)

        # NLTK drops trailing whitespace after the last sentence and can leave whitespace gaps
        # between sentences (for example, after realigning a closing quote or bracket).
        if self.keep_white_spaces and sentence_spans:
            for i, (start, end) in enumerate(sentence_spans):
                next_start = sentence_spans[i + 1][0] if i + 1 < len(sentence_spans) else len(text)
                if end < next_start and text[end:next_start].isspace():
                    sentence_spans[i] = (start, next_start)

        return [{"sentence": text[start:end], "start": start, "end": end} for start, end in sentence_spans]

    @staticmethod
    def _split_adjacent_danda_spans(text: str, sentence_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """
        Splits sentence spans at danda terminators followed directly by a word.

        :param text: The text containing the sentence spans.
        :param sentence_spans: The sentence spans to split.
        :returns: The sentence spans after splitting adjacent danda boundaries.
        """
        new_sentence_spans = []
        for start, end in sentence_spans:
            previous_start = start
            for match in _DANDA_SENTENCE_BOUNDARY_RE.finditer(text, start, end):
                boundary = match.end()
                new_sentence_spans.append((previous_start, boundary))
                previous_start = boundary
            new_sentence_spans.append((previous_start, end))
        return new_sentence_spans

    @staticmethod
    def _apply_split_rules(text: str, sentence_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """
        Applies additional split rules to the sentence spans.

        :param text: The text to split.
        :param sentence_spans: The list of sentence spans to split.
        :returns: The list of sentence spans after applying the split rules.
        """
        if len(sentence_spans) < 2:
            return list(sentence_spans)

        new_sentence_spans = []
        quote_spans = [match.span() for match in QUOTE_SPANS_RE.finditer(text)]
        span_index = 0
        while span_index < len(sentence_spans):
            span = sentence_spans[span_index]
            span_index += 1
            while span_index < len(sentence_spans):
                next_span = sentence_spans[span_index]
                if not SentenceSplitter._needs_join(text, span, next_span, quote_spans):
                    break
                span = (span[0], next_span[1])
                span_index += 1
            new_sentence_spans.append(span)
        return new_sentence_spans

    @staticmethod
    def _needs_join(
        text: str, span: tuple[int, int], next_span: tuple[int, int], quote_spans: list[tuple[int, int]]
    ) -> bool:
        """
        Checks if the spans need to be joined as parts of one sentence.

        This method determines whether two adjacent sentence spans should be joined back together as a single sentence.
        It's used to prevent incorrect sentence splitting in specific cases like quotations, numbered lists,
        and parenthetical expressions.

        :param text: The text containing the spans.
        :param span: Tuple of (start, end) positions for the current sentence span.
        :param next_span: Tuple of (start, end) positions for the next sentence span.
        :param quote_spans: All quoted spans within text.
        :returns:
            True if the spans needs to be joined.
        """
        start, end = span
        next_start, next_end = next_span

        # with keep_white_spaces=True a span also covers the whitespace up to the next sentence, the rules below
        # look at where the sentence itself ends
        end = start + len(text[start:end].rstrip())

        # sentence. sentence"\nsentence -> no split (end << quote_end)
        # sentence.", sentence -> no split (end < quote_end)
        # sentence?", sentence -> no split (end < quote_end)
        quote_index = bisect_left(quote_spans, (end,))
        quote_span = quote_spans[quote_index - 1] if quote_index else None
        if quote_span and quote_span[0] < end < quote_span[1]:
            # sentence boundary is inside a quote
            return True

        # sentence." sentence -> split (end == quote_end)
        # sentence?" sentence -> no split (end == quote_end)
        if quote_span and quote_span[0] < end == quote_span[1] and text[quote_span[1] - 2] == "?":
            # question is cited
            return True

        # sentence.", sentence -> no split (end == quote_end): widening the closing-char class (see
        # period_context_re) moves the boundary just past the closing quote instead of leaving it inside,
        # so anything other than whitespace directly after the quote continues the sentence.
        if quote_span and quote_span[0] < end == quote_span[1] and end < len(text) and not text[end].isspace():
            # e.g. `He said "Hi.", then left.` -> the punctuation continues the sentence
            return True

        if re.search(r"(^|\n)\s*\d{1,2}\.$", text[start:end]) is not None:
            # sentence ends with a numeration
            return True

        # next sentence starts with a bracket or we return False
        return re.search(r"^\s*[\(\[]", text[next_start:next_end]) is not None

    @staticmethod
    def _read_abbreviations(lang: Language) -> list[str]:
        """
        Reads the abbreviations for a given language from the abbreviations file.

        :param lang: The language to read the abbreviations for.
        :returns: List of abbreviations.
        """
        abbreviations_file = Path(__file__).parent.parent.parent / f"data/abbreviations/{lang}.txt"
        if not abbreviations_file.exists():
            logger.warning("No abbreviations file found for {language}. Using default abbreviations.", language=lang)
            return []

        return abbreviations_file.read_text(encoding="utf-8").split("\n")
