"""Extractive answers: quote the sentences of the retrieved passages that answer the question.

AyurParam's own sentences are shown only when they verify, which on the pilot set is rare.
Quoting the classical text itself is correct by construction; what has to be judged is only
relevance. Sentences are ranked by meaning-similarity to the question (multilingual-e5, the
model already used for retrieval) or, without it, by word overlap. Quotes then go through the
same safety rules as generated claims.
"""

from __future__ import annotations

import re

from .models import Verse
from .text import tokenize

# Split after sentence punctuation unless the next word is lower-case (keeps "etc., (the..." whole).
_SPLIT = re.compile(r"(?<=[.!?;])\s+(?![a-z])")


def candidate_sentences(verse: Verse, min_words: int = 7, max_words: int = 70) -> list[str]:
    """Clean, self-contained sentences of a passage (OCR debris and chapter openings skipped)."""
    out = []
    for s in _SPLIT.split(verse.translation):
        s = s.strip()
        words = s.split()
        if not (min_words <= len(words) <= max_words):
            continue
        letters = sum(c.isalpha() for c in s)
        if letters / max(len(s), 1) < 0.75:                      # numbers, symbols, OCR noise
            continue
        # Chapter openings / colophons, also mid-sentence ("Specific Treatments: —Now we shall describe…")
        if re.search(r"\bnow\s+\S{1,3}\s+shall\b|\bthus\s+ends\b|\bshall\s+now\s+(describe|discourse|deal)", s, re.I):
            continue
        if len(re.findall(r"[\\^{}|<>]", s)) > 1:                # garbled OCR characters
            continue
        # Lead-ins that announce content without giving it ("…treated in the following manner.")
        if s.rstrip().endswith(":") or re.search(
                r"\b(in the following (manner|way)|as follows|given below|described below)\W*$", s, re.I):
            continue
        out.append(s)
    return out


class QuoteSelector:
    def __init__(self, encoder=None, min_similarity: float = 0.85, min_overlap: float = 0.5) -> None:
        self.encoder = encoder                # DenseRetriever (has _encode) or None
        self.min_similarity = min_similarity
        self.min_overlap = min_overlap

    def select(self, question: str, verses: list[Verse], k: int = 2) -> list[tuple[str, Verse, float]]:
        pool = [(s, v) for v in verses for s in candidate_sentences(v)]
        if not pool:
            return []
        if self.encoder is not None:
            q = self.encoder._encode([f"query: {question}"], self.encoder.query_device)[0]
            emb = self.encoder._encode([f"passage: {s}" for s, _ in pool], self.encoder.query_device)
            scores = (emb @ q).tolist()
            floor = self.min_similarity
        else:
            qt = set(tokenize(question))
            scores = [len(qt & set(tokenize(s))) / max(len(qt), 1) for s, _ in pool]
            floor = self.min_overlap
        ranked = sorted(zip(pool, scores), key=lambda x: x[1], reverse=True)
        chosen, seen = [], set()
        for (s, v), sc in ranked:
            if sc < floor or len(chosen) >= k:
                break
            key = frozenset(tokenize(s))
            if any(len(key & o) / max(len(key | o), 1) > 0.6 for o in seen):  # near-duplicate
                continue
            seen.add(key)
            chosen.append((s, v, round(float(sc), 3)))
        return chosen
