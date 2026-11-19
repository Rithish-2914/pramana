"""Sparse BM25 retriever over the verse corpus.

This is the baseline retriever. Dense embeddings (Qdrant), knowledge-graph
expansion and a cross-encoder reranker are planned behind the same `search` interface.
"""

from __future__ import annotations

import math
from collections import Counter

from .models import Verse
from .text import tokenize


class BM25Retriever:
    def __init__(self, verses: list[Verse], k1: float = 1.5, b: float = 0.75) -> None:
        self.verses = verses
        self.k1, self.b = k1, b
        self.doc_tf = [Counter(tokenize(v.search_text())) for v in verses]
        self.doc_len = [sum(tf.values()) for tf in self.doc_tf]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        n = len(verses)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def retrieve(self, query: str, k: int = 5, min_score: float = 0.0):
        from .dense import Retrieval

        hits = self.search(query, k)
        top = hits[0][1] if hits else 0.0
        return Retrieval(hits=hits, confident=bool(hits) and top >= min_score, detail={"bm25_top": round(top, 3)})

    def search(self, query: str, k: int = 5) -> list[tuple[Verse, float]]:
        q_terms = set(tokenize(query))
        scored: list[tuple[Verse, float]] = []
        for verse, tf, dl in zip(self.verses, self.doc_tf, self.doc_len):
            score = 0.0
            for term in q_terms:
                f = tf.get(term)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += self.idf[term] * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((verse, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
