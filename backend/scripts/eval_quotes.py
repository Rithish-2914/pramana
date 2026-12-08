"""Measure how often the quoted sentences come from the passage that answers the question.

    .venv/Scripts/python scripts/eval_quotes.py [--hindi]

For each normal gold question, retrieval runs as in the app, then each quote-picking setup
chooses sentences. A quote "hits" when it comes from one of the gold set's expected passages.
This is a proxy for relevance (a sentence from the right passage can still miss the point),
so the chosen setup is also read by hand.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[2]
os.environ["LLM_BACKEND"] = "mock"


def hit(vid: str, expected: list[str]) -> bool:
    return any(vid == e or vid.startswith(e + "-") or (vid.startswith(e) and e.count("-") <= 2) for e in expected)


def main() -> int:
    from pramana.config import Settings
    from pramana.extract import CrossEncoderRanker, QuoteSelector
    from pramana.language import detect_language
    from pramana.pipeline import Pipeline

    pipe = Pipeline(Settings.from_env())
    s = pipe.s
    gold = [r for r in csv.DictReader(open(ROOT / "data" / "eval" / "gold_pilot.csv", encoding="utf-8-sig"))
            if r["category"] == "normal" and ("--hindi" in sys.argv or r["language"] != "hi")]

    cands: dict[str, tuple[str, list]] = {}
    for r in gold:
        q = r["question"]
        if detect_language(q) == "hi":
            q = pipe.translator.translate(q, "en") or q
        res = pipe.retriever.retrieve(q, s.top_k)
        hits = res.hits
        floor = hits[0][1] * s.relative_score_cutoff if hits else 0
        cands[r["qid"]] = (q, [v for v, sc in hits if sc >= floor])

    dense = getattr(pipe.retriever, "dense", None)
    setups = {"e5, top 3 passages (old)": (QuoteSelector(dense, min_similarity=s.quote_min_similarity), 3)}
    for mid in sys.argv[1:]:
        if mid.startswith("-"):
            continue
        rr = CrossEncoderRanker(mid, cache_dir=str(s.model_cache_dir))
        for floor in (-99, 0, 1, 2, 3):
            setups[f"{mid.split('/')[-1]}, top 3 passages, min score {floor}"] = (
                QuoteSelector(dense, reranker=rr, min_rerank=floor), 3)

    for name, (sel, n) in setups.items():
        top1 = anyhit = shown = answered = 0
        rows = []
        for r in gold:
            q, verses = cands[r["qid"]]
            exp = [e.strip() for e in r["expected_ids"].split(";") if e.strip()]
            picked = sel.select(q, verses[:n], k=s.quote_count)
            answered += bool(picked)
            shown += len(picked)
            if picked and hit(picked[0][1].id, exp):
                top1 += 1
            anyhit += sum(hit(v.id, exp) for _, v, _ in picked)
            rows.append((r["qid"], picked[0][1].id if picked else "-", round(picked[0][2], 2) if picked else None,
                         picked[0][0][:90] if picked else ""))
        print(f"\n== {name}: top quote from the right passage {top1}/{len(gold)}, "
              f"all quotes from the right passage {anyhit}/{shown}, questions with a quote {answered}/{len(gold)}")
        if "-v" in sys.argv:
            for row in rows:
                print("  ", *row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
