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


class CrossEncoderRanker:
    """Scores (question, sentence) pairs together with a cross-encoder trained for answer
    relevance. Reading both at once tells "the causes of Prameha are..." from "Madhumeha is
    incurable", which embedding similarity could not (both scored ~0.86-0.88)."""

    def __init__(self, model_id: str, cache_dir: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, cache_dir=cache_dir).to(self.device).eval()

    def scores(self, question: str, sentences: list[str], batch_size: int = 32) -> list[float]:
        out: list[float] = []
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i:i + batch_size]
            enc = self.tok([question] * len(chunk), chunk, return_tensors="pt", padding=True,
                           truncation="only_second", max_length=256).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits
            out += logits[:, 0].float().tolist() if logits.shape[-1] == 1 else logits[:, -1].float().tolist()
        return out


def candidate_spans(verse: Verse, max_words: int = 90) -> list[tuple[str, frozenset[int]]]:
    """Single sentences and pairs of consecutive sentences, with the sentence numbers they use.

    Explanations often lean on the sentence before them ("Milk is cold and fish is hot... Because
    of opposite potency the combination vitiates the blood"): alone, the second never mentions
    fish or milk and scores low, so pairs are scored as well."""
    sents = candidate_sentences(verse)
    spans = [(s, frozenset([i])) for i, s in enumerate(sents)]
    for i in range(len(sents) - 1):
        pair = f"{sents[i]} {sents[i + 1]}"
        if len(pair.split()) <= max_words:
            spans.append((pair, frozenset([i, i + 1])))
    return spans


def _z(xs: list[float]) -> list[float]:
    if len(xs) < 2:
        return [0.0] * len(xs)
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 or 1.0
    return [(x - m) / sd for x in xs]


class QuoteSelector:
    """Picks the key sentences to quote.

    With both a cross-encoder and the e5 encoder (the default), single sentences and pairs of
    consecutive sentences are scored by the sum of their standardised cross-encoder and e5
    scores, and further quotes are shown only when they score within `second_margin` of the
    best one. Read by hand on the 31 normal pilot questions: 25 of 34 quotes answered the
    question, against 27 of 53 with e5 alone (docs/technical_report.md, Section 6.6).
    """

    def __init__(self, encoder=None, min_similarity: float = 0.85, min_overlap: float = 0.5,
                 reranker: CrossEncoderRanker | None = None, min_rerank: float = 0.0,
                 second_margin: float = 0.5) -> None:
        self.encoder = encoder                # DenseRetriever (has _encode) or None
        self.min_similarity = min_similarity
        self.min_overlap = min_overlap
        self.reranker = reranker
        self.min_rerank = min_rerank
        self.second_margin = second_margin

    def _e5(self, question: str, sentences: list[str]) -> list[float]:
        q = self.encoder._encode([f"query: {question}"], self.encoder.query_device)[0]
        emb = self.encoder._encode([f"passage: {s}" for s in sentences], self.encoder.query_device)
        return (emb @ q).tolist()

    def select(self, question: str, verses: list[Verse], k: int = 2) -> list[tuple[str, Verse, float]]:
        margin = None
        used: dict[str, frozenset[int]] = {}   # passage id -> sentence numbers already quoted
        if self.reranker is not None and self.encoder is not None:
            spans = [(s, v, idx) for v in verses for s, idx in candidate_spans(v)]
            pool = [(s, v) for s, v, _ in spans]
            span_of = {(s, v.id): idx for s, v, idx in spans}
        else:
            pool = [(s, v) for v in verses for s in candidate_sentences(v)]
            span_of = {}
        if not pool:
            return []
        if self.reranker is not None and self.encoder is not None:
            sents = [s for s, _ in pool]
            scores = [a + b for a, b in zip(_z(self.reranker.scores(question, sents)), _z(self._e5(question, sents)))]
            floor, margin = float("-inf"), self.second_margin
        elif self.reranker is not None:
            scores = self.reranker.scores(question, [s for s, _ in pool])
            floor = self.min_rerank
        elif self.encoder is not None:
            scores = self._e5(question, [s for s, _ in pool])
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
            if margin is not None and chosen and sc < ranked[0][1] - margin:
                break
            idx = span_of.get((s, v.id))
            if idx is not None:
                if used.get(v.id, frozenset()) & idx:          # shares a sentence with a chosen quote
                    continue
                used[v.id] = used.get(v.id, frozenset()) | idx
            key = frozenset(tokenize(s))
            if any(len(key & o) / max(len(key | o), 1) > 0.6 for o in seen):  # near-duplicate
                continue
            seen.add(key)
            chosen.append((s, v, round(float(sc), 3)))
        return chosen
