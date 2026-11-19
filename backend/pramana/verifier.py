"""Claim-level verification of generated answers.

Each sentence is treated as one claim. A claim is shown only when:
  * it carries at least one [cite:ID] tag,
  * every cited ID was actually retrieved (no invented citations), and
  * its content words are sufficiently supported by a cited verse.

The support score is currently lexical overlap. `SupportScorer` is the hook for
an NLI/entailment model (planned), which is a drop-in replacement.
"""

from __future__ import annotations

import re
from typing import Protocol

from .models import Claim, Verse
from .text import tokenize

CITE_RE = re.compile(r"\[\s*cite\s*:\s*([^\]]+)\]", re.IGNORECASE)
# Split after sentence punctuation, or after a closing citation tag when a new sentence begins.
_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|(?<=\])\s+(?=[A-Zऀ-ॿ])")


_NUM_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_BARE_ID_RE = re.compile(r"\[\s*([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+)\s*\]")


def normalize_citations(text: str, verses: list[Verse]) -> str:
    """Turn the model's citation styles into [cite:ID] tags.

    `[2]` -> the ID of passage 2 in the prompt (an out-of-range number becomes an
    invalid ID so the claim is rejected); a bare `[S-AGNI-01]` -> `[cite:S-AGNI-01]`.
    """

    def from_numbers(m: re.Match) -> str:
        ids = []
        for n in m.group(1).split(","):
            k = int(n)
            ids.append(verses[k - 1].id if 1 <= k <= len(verses) else f"INVALID-{k}")
        return f"[cite:{', '.join(ids)}]"

    text = _NUM_RE.sub(from_numbers, text)
    return _BARE_ID_RE.sub(lambda m: f"[cite:{m.group(1)}]", text)


class SupportScorer(Protocol):
    def score(self, claim: str, evidence: str) -> float: ...


class LexicalOverlapScorer:
    def score(self, claim: str, evidence: str) -> float:
        c = set(tokenize(claim))
        if not c:
            return 0.0
        return len(c & set(tokenize(evidence))) / len(c)


def split_claims(text: str) -> list[str]:
    parts = [p.strip() for p in _SPLIT_RE.split(text.strip()) if p.strip()]
    merged: list[str] = []
    for p in parts:
        # A citation that landed after the full stop belongs to the previous sentence.
        if merged and CITE_RE.match(p):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _clean(sentence: str) -> str:
    text = CITE_RE.sub("", sentence)
    text = re.sub(r"\s+([.,;:!?।])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


class Verifier:
    """`attribute_uncited`: give an uncited sentence the best-supporting retrieved passage
    (post-hoc attribution) when that support clears the threshold. Such claims are marked
    `attributed=True`. Invented citations are never repaired."""

    def __init__(self, threshold: float = 0.5, scorer: SupportScorer | None = None,
                 attribute_uncited: bool = False, min_content_words: int = 4) -> None:
        self.threshold = threshold
        self.scorer = scorer or LexicalOverlapScorer()
        self.attribute_uncited = attribute_uncited
        # Fragments like "The causes of Prameha include: 1." carry no checkable claim.
        self.min_content_words = min_content_words

    def _substantial(self, text: str) -> bool:
        return len(tokenize(text)) >= self.min_content_words

    def _attribute(self, text: str, retrieved: dict[str, Verse]) -> Claim:
        if not self._substantial(text):
            return Claim(text=text, status="uncited")
        best_id, best = None, 0.0
        for vid, v in retrieved.items():
            sc = self.scorer.score(text, v.translation)
            if sc > best:
                best_id, best = vid, sc
        if best_id is not None and best >= self.threshold:
            return Claim(text=text, citations=[best_id], status="supported",
                         support_score=round(best, 3), attributed=True)
        return Claim(text=text, status="uncited", support_score=round(best, 3))

    def verify(self, answer: str, retrieved: dict[str, Verse]) -> list[Claim]:
        claims: list[Claim] = []
        for sentence in split_claims(answer):
            ids = [i.strip() for m in CITE_RE.findall(sentence) for i in m.split(",") if i.strip()]
            text = _clean(sentence)
            if not text:
                continue
            if not ids:
                claims.append(self._attribute(text, retrieved) if self.attribute_uncited
                              else Claim(text=text, status="uncited"))
                continue
            if any(i not in retrieved for i in ids):
                claims.append(Claim(text=text, citations=ids, status="invalid_citation"))
                continue
            score = max(self.scorer.score(text, retrieved[i].translation) for i in ids)
            status = "supported" if score >= self.threshold and self._substantial(text) else "unverified"
            claims.append(Claim(text=text, citations=ids, status=status, support_score=round(score, 3)))
        return claims
