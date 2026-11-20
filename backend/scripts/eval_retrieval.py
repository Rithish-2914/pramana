"""Compare retrieval configurations on the gold set (Recall@5, MRR, per-question misses).

    .venv/Scripts/python scripts/eval_retrieval.py [gold.csv]

Runs without the LLM. Each configuration is a set of Settings overrides.
"""

from __future__ import annotations

import csv
import dataclasses
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LLM_BACKEND", "mock")

from pramana.config import Settings  # noqa: E402
from pramana.corpus import load_corpus  # noqa: E402
from pramana.pipeline import build_retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = {
    "baseline (plain text, RRF 1:1)": dict(contextual_index=False, query_expansion=False, dense_weight=1.0),
    "+ contextual index": dict(contextual_index=True, query_expansion=False, dense_weight=1.0),
    "+ contextual + query expansion": dict(contextual_index=True, query_expansion=True, dense_weight=1.0),
    "+ contextual + expansion + dense x2": dict(contextual_index=True, query_expansion=True, dense_weight=2.0),
    "+ contextual + dense x2 (no expansion)": dict(contextual_index=True, query_expansion=False, dense_weight=2.0),
}


def matches(vid: str, expected: list[str]) -> bool:
    return any(vid == e or vid.startswith(e + "-") or (vid.startswith(e) and e.count("-") <= 2) for e in expected)


def main(gold_path: str) -> None:
    gold = [g for g in csv.DictReader(open(gold_path, encoding="utf-8-sig")) if g.get("expected_ids")]
    base = Settings.from_env()
    corpus = load_corpus(base.corpus_path, reviews=base.review_path)
    for name, over in CONFIGS.items():
        s = dataclasses.replace(base, **over)
        r = build_retriever(s, corpus)
        ranks, missed = [], []
        for g in gold:
            exp = [e.strip() for e in g["expected_ids"].split(";")]
            hits = r.search(g["question"], 5)
            rank = next((i for i, (v, _) in enumerate(hits, 1) if matches(v.id, exp)), None)
            ranks.append(rank)
            if rank is None:
                missed.append(g["qid"])
        recall = sum(x is not None for x in ranks) / len(ranks)
        mrr = sum(1 / x for x in ranks if x) / len(ranks)
        print(f"{name:42} Recall@5 {recall:.3f}  MRR {mrr:.3f}  missed: {' '.join(missed)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "eval" / "gold_pilot.csv"))
