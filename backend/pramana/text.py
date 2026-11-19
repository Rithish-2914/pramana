"""Tokenisation shared by the retriever and the verifier.

Handles English and IAST transliteration (diacritics folded: "Vāta" -> "vata")
and keeps Devanagari intact.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9ऀ-ॿ]+")

STOPWORDS = frozenset(
    """a an and are as at be been by can could do does for from has have how i if in
    into is it its may of on or should such that the their them then there these this
    to was were what when which who why will with you your also not no than other
    described sample note per""".split()
)


def fold(text: str) -> str:
    """Lower-case and strip Latin diacritics while leaving Devanagari unchanged."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.combining(ch) and out and out[-1].isascii():
            continue
        out.append(ch)
    return "".join(out).lower()


def _stem(tok: str) -> str:
    if tok.isascii() and len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(fold(text)) if len(t) > 1 and t not in STOPWORDS]
