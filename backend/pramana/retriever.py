"""Sparse BM25 retriever over the verse corpus.

Two retrieval aids, both measured with scripts/eval_retrieval.py:
  * contextual indexing: each passage is indexed together with its section and chapter title,
    since many passages never name their topic ("Articles of diet: old rice, barley…");
  * query expansion: plain-English question words are expanded with the Ayurvedic and
    translator's terms the texts actually use (causes -> nidana, etiology…).
"""

from __future__ import annotations

import math
from collections import Counter

from .models import Verse
from .text import tokenize

# English question word -> words used by the classical texts / the 1907 translation.
EXPANSIONS: dict[str, list[str]] = {
    "cause": ["nidana", "nidanam", "etiology", "originate", "brought", "produced"],
    "causes": ["nidana", "nidanam", "etiology", "originate", "brought", "produced"],
    "reason": ["nidana", "etiology"],
    "symptom": ["rupa", "indications", "characterised", "marked"],
    "symptoms": ["rupa", "indications", "characterised", "marked"],
    "premonitory": ["purvarupa", "purvarupam", "advent"],
    "pathology": ["samprapti", "pathogenesis", "deranged"],
    "pathogenesis": ["samprapti", "pathology"],
    "treatment": ["chikitsa", "remedied", "remedy", "medical treatment", "therapeutics"],
    "treated": ["chikitsa", "remedied", "remedy"],
    "diet": ["pathya", "food", "articles of diet", "meal"],
    "food": ["ahara", "diet", "articles"],
    "avoid": ["apathya", "forbidden", "forego", "refrained"],
    "forbidden": ["apathya", "forego", "avoid"],
    "pregnant": ["garbhini", "enciente", "pregnancy", "gestation"],
    "pregnancy": ["garbhini", "enciente", "gestation"],
    "incompatible": ["viruddha", "incompatibility"],
    "harmless": ["harmless", "habituated", "satmya", "strong digestion"],
    "types": ["subheads", "subgroups", "varieties", "kinds"],
    "child": ["infant", "suckling", "kaumarabhritya"],
}


def expand_query(query: str) -> str:
    words = query.lower().replace("?", " ").split()
    extra = [t for w in words for t in EXPANSIONS.get(w.strip(".,;:!"), [])]
    return query + (" " + " ".join(extra) if extra else "")


class BM25Retriever:
    def __init__(self, verses: list[Verse], k1: float = 1.5, b: float = 0.75,
                 contextual: bool = False, expand: bool = False) -> None:
        self.verses = verses
        self.k1, self.b = k1, b
        self.expand = expand
        self.doc_tf = [Counter(tokenize(v.search_text(contextual=contextual))) for v in verses]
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
        q_terms = set(tokenize(expand_query(query) if self.expand else query))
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
