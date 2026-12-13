"""Text analysis: the terms a text is indexed and searched by.

The same function makes both, so whatever it does to a word, a query matches the
documents it was done to.  Every word becomes itself plus its stem in each configured
language (no language detection), casefolded, without diacritics (ё=е, é=e, ü=u).
No stopwords: BM25's IDF weighs common words down.  Scripts without spaces between
words (CJK) get whatever the split gives.
"""

import logging
import re
import unicodedata
from collections.abc import Iterable, Iterator

import Stemmer

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+")
# Longer "words" (hashes, base64, URLs run together) are not indexed.
MAX_WORD_CHARS = 64
# Words whose terms an Analyzer remembers at most; past that it starts over.
WORD_CACHE = 200_000


class Analyzer:
    """Turns text into terms with the stemmers of ``languages`` (Snowball names, as
    ``Stemmer.algorithms()`` lists them); an unknown name is warned about and skipped.

    A text's new words are stemmed in one ``stemWords`` call per language: a
    ``stemWord`` call each would release and retake the GIL per word, which starves
    the event loop while the build's thread analyses."""

    def __init__(self, languages: Iterable[str]) -> None:
        known = set(Stemmer.algorithms())
        self._stemmers: list[Stemmer.Stemmer] = []
        for name in dict.fromkeys(languages):
            if name in known:
                self._stemmers.append(Stemmer.Stemmer(name))
            else:
                logger.warning("chat search: no stemmer for language %r, skipped", name)
        self._known: dict[str, tuple[str, ...]] = {}  # casefolded word → its terms

    def terms(self, text: str) -> list[str]:
        """The terms of ``text``, word by word: a word said twice counts twice (BM25
        weighs how often), its variants once each."""
        folded = [word.casefold() for _, word in words(text)]
        self._learn(folded)
        found = [term for word in folded for term in self._known[word]]
        if len(self._known) > WORD_CACHE:  # a text with more new words than the cache
            self._known = {}
        return found

    def _learn(self, folded: list[str]) -> None:
        """Learn the terms of the casefolded words not known yet; a full cache starts
        over first."""
        new = [word for word in dict.fromkeys(folded) if word not in self._known]
        if not new:
            return
        if len(self._known) + len(new) > WORD_CACHE:
            self._known = {}
            new = list(dict.fromkeys(folded))
        stems = [s.stemWords(new) for s in self._stemmers]
        for i, word in enumerate(new):
            forms = dict.fromkeys([word, *(found[i] for found in stems)])
            self._known[word] = tuple(dict.fromkeys(_strip_marks(f) for f in forms if f))


def normalize(text: str) -> str:
    """NFC: the form ``words`` positions refer to."""
    return unicodedata.normalize("NFC", text)


def words(text: str) -> Iterator[tuple[int, str]]:
    """The words of ``text`` worth indexing, each with where it starts in
    ``normalize(text)``."""
    for match in _WORD.finditer(normalize(text)):
        if len(match.group()) <= MAX_WORD_CHARS:
            yield match.start(), match.group()


def _strip_marks(term: str) -> str:
    decomposed = unicodedata.normalize("NFKD", term)
    return "".join(c for c in decomposed if not unicodedata.combining(c))
