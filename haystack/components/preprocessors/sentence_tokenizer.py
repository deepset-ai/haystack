# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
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

# Full-width sentence terminators of Chinese and Japanese. These scripts put no space between sentences, so NLTK,
# which looks for whitespace after a sentence ending, never splits there. A run of terminators is matched together
# with the closing quotes and brackets right after it, so the match is linear in the length of the run. A run that
# closing characters follow ends quoted or bracketed text, as in `他说：“我走了。”然后离开了。`, which stays one
# sentence, unless the next text opens a new quote or bracket, as in quoted dialogue `“你来了。”“嗯。”`. The full-width
# full stop `．` (common in Japanese technical writing) is also a decimal point and a list number, as in `３．５`
# and `１．はじめに`, so a lone `．` next to a digit is not a split point either.
_CJK_SENTENCE_END_RE = re.compile(r"([。！？｡．]+)([」』”’）】〕》〉\)\]}\"']*)")
_CJK_OPENING_CHARS = frozenset("「『“‘（【〔《〈")
_DIGITS = frozenset("0123456789０１２３４５６７８９")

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
        sentence_spans = self._split_at_cjk_sentence_ends(text, list(self.sentence_tokenizer.span_tokenize(text)))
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

    def _split_at_cjk_sentence_ends(self, text: str, sentence_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """
        Splits the sentence spans after the full-width sentence terminators of Chinese and Japanese (。！？．).

        :param text: The text to split.
        :param sentence_spans: The sentence spans found by the NLTK tokenizer.
        :returns: The sentence spans, split after each full-width terminator that has more text after it.
        """
        new_sentence_spans = []
        for start, end in sentence_spans:
            for match in _CJK_SENTENCE_END_RE.finditer(text, start, end):
                terminators_end = match.end(1)
                if match.group(1) == "．" and (
                    (match.start() > 0 and text[match.start() - 1] in _DIGITS)
                    or (terminators_end < len(text) and text[terminators_end] in _DIGITS)
                ):
                    continue
                next_start = match.end()
                while next_start < end and text[next_start].isspace():
                    next_start += 1
                if next_start == end:
                    break
                # after closing quotes or brackets, split only where a new quote or bracket opens
                if match.group(2) and text[next_start] not in _CJK_OPENING_CHARS:
                    continue
                # with keep_white_spaces=True a sentence keeps the whitespace up to the next one
                new_sentence_spans.append((start, next_start if self.keep_white_spaces else match.end()))
                start = next_start
            new_sentence_spans.append((start, end))
        return new_sentence_spans

    @staticmethod
    def _apply_split_rules(text: str, sentence_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """
        Applies additional split rules to the sentence spans.

        :param text: The text to split.
        :param sentence_spans: The list of sentence spans to split.
        :returns: The list of sentence spans after applying the split rules.
        """
        new_sentence_spans = []
        quote_spans = [match.span() for match in QUOTE_SPANS_RE.finditer(text)]
        while sentence_spans:
            span = sentence_spans.pop(0)
            next_span = sentence_spans[0] if len(sentence_spans) > 0 else None
            while next_span and SentenceSplitter._needs_join(text, span, next_span, quote_spans):
                sentence_spans.pop(0)
                span = (span[0], next_span[1])
                next_span = sentence_spans[0] if len(sentence_spans) > 0 else None
            start, end = span
            new_sentence_spans.append((start, end))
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
        if any(quote_start < end < quote_end for quote_start, quote_end in quote_spans):
            # sentence boundary is inside a quote
            return True

        # sentence." sentence -> split (end == quote_end)
        # sentence?" sentence -> no split (end == quote_end)
        if any(quote_start < end == quote_end and text[quote_end - 2] == "?" for quote_start, quote_end in quote_spans):
            # question is cited
            return True

        # sentence.", sentence -> no split (end == quote_end): widening the closing-char class (see
        # period_context_re) moves the boundary just past the closing quote instead of leaving it inside,
        # so anything other than whitespace directly after the quote continues the sentence.
        if any(
            quote_start < end == quote_end and quote_end < len(text) and not text[quote_end].isspace()
            for quote_start, quote_end in quote_spans
        ):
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
