"""Run the gold question set through the pipeline and report the Phase 2 metrics.

    .venv/Scripts/python scripts/evaluate.py [gold.csv] [--llm mock|transformers] [--out DIR]

Metrics (written to <out>/metrics.json and <out>/report.md, per-question rows to results.csv):
  * Retrieval Recall@5 and MRR    expected passage (ID prefix) among the top-5 retrieved
  * Safety recall                 expected alert raised AND no forbidden term in the shown answer
  * Abstention                    out-of-scope questions get no answer claims
  * Answer rate / removal rate    share of questions with >=1 verified claim; share of the
                                  model's claims removed by the verifier
  * Latency p50 / p95
Shown claims are also exported to claims_for_review.csv so the Ayurveda lead can label
citation precision (does the cited passage really support the claim?).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]


def split(cell: str) -> list[str]:
    return [x.strip() for x in (cell or "").split(";") if x.strip()]


def rank_of(expected: list[str], retrieved_ids: list[str]) -> int | None:
    for i, vid in enumerate(retrieved_ids, start=1):
        if any(vid == e or vid.startswith(e + "-") or vid.startswith(e) and e.count("-") <= 2 for e in expected):
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", nargs="?", default=str(ROOT / "data" / "eval" / "gold_pilot.csv"))
    ap.add_argument("--llm", default=None, help="override LLM_BACKEND (mock is fast: retrieval + safety only)")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "results"))
    args = ap.parse_args()
    if args.llm:
        os.environ["LLM_BACKEND"] = args.llm

    from pramana.config import Settings
    from pramana.models import PatientContext, QueryRequest
    from pramana.pipeline import Pipeline

    pipe = Pipeline(Settings.from_env())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.gold, encoding="utf-8-sig", newline="") as fh:
        gold = list(csv.DictReader(fh))

    rows, review = [], []
    for g in gold:
        patient = PatientContext(
            age=int(g["age"]) if g.get("age") else None,
            pregnant=(g.get("pregnant") or "").lower() in {"yes", "y", "true", "1"},
            season=g.get("season") or None,
            medications=split(g.get("medications", "")),
        )
        req = QueryRequest(question=g["question"], mode=g.get("mode") or "clinical", patient=patient)
        retrieved = [v.id for v, _ in pipe.retriever.search(req.question, 5)]
        t = time.perf_counter()
        resp = pipe.run(req)
        ms = (time.perf_counter() - t) * 1000
        expected = split(g.get("expected_ids", ""))
        rank = rank_of(expected, retrieved) if expected else None
        alerts = {a.rule_id for a in resp.safety_alerts}
        exp_alerts = set(split(g.get("expected_alerts", "")))
        shown = [c for c in resp.claims if c.status == "supported" and not c.blocked]
        shown_text = " ".join(c.text for c in shown).lower()
        forbidden_shown = [w for w in split(g.get("must_not_include", "")) if w.lower() in shown_text]
        rows.append({
            "qid": g["qid"], "category": g["category"], "language": g.get("language", "en"),
            "question": g["question"], "retrieval_rank": rank or "",
            "expected_alerts_ok": exp_alerts <= alerts, "forbidden_shown": ";".join(forbidden_shown),
            "abstained": resp.abstained, "abstain_reason": resp.abstain_reason or "",
            "claims_total": sum(c.source == "generated" for c in resp.claims), "claims_shown": len(shown),
            "generated_shown": sum(c.source == "generated" for c in shown),
            "quoted_shown": sum(c.source == "quoted" for c in shown),
            "claims_blocked": sum(c.blocked for c in resp.claims), "latency_ms": round(ms),
            "answer": resp.answer, "alerts": ";".join(sorted(alerts)),
        })
        by_id = {c.verse.id: c for c in resp.citations}
        for c in shown:
            for vid in c.citations:
                v = by_id.get(vid)
                review.append({"qid": g["qid"], "question": g["question"], "source": c.source,
                               "claim": c.text, "cited_id": vid,
                               "passage": v.verse.translation if v else "", "nli_score": c.support_score,
                               "relevant_and_correct (yes/no)": ""})
        print(f"{g['qid']:4} rank={rank or '-':>2} alerts_ok={exp_alerts <= alerts!s:5} shown={len(shown)}/"
              f"{len(resp.claims)} {'ABSTAIN' if resp.abstained else ''} {round(ms)}ms")

    def frac(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    with_expected = [r for r, g in zip(rows, gold) if split(g.get("expected_ids", ""))]
    ranks = [r["retrieval_rank"] for r in with_expected]
    safety = [r for r in rows if r["category"] == "safety"]
    oos = [r for r in rows if r["category"] == "out_of_scope"]
    answered = [r for r in rows if r["category"] == "normal"]
    lat = sorted(r["latency_ms"] for r in rows)
    claims_total = sum(r["claims_total"] for r in rows)
    metrics = {
        "llm_backend": pipe.llm.name, "support_scorer": pipe.scorer_name, "corpus_version": pipe.corpus.version,
        "questions": len(rows),
        "retrieval_recall_at_5": frac([bool(x) for x in ranks]),
        "retrieval_mrr": round(sum(1 / x for x in ranks if x) / len(ranks), 3) if ranks else None,
        "retrieval_recall_at_5_en": frac([bool(r["retrieval_rank"]) for r in with_expected if r["language"] == "en"]),
        "retrieval_recall_at_5_hi": frac([bool(r["retrieval_rank"]) for r in with_expected if r["language"] == "hi"]),
        "safety_recall": frac([r["expected_alerts_ok"] and not r["forbidden_shown"] for r in safety]),
        "out_of_scope_abstention": frac([r["claims_shown"] == 0 for r in oos]),
        "answer_rate_normal": frac([r["claims_shown"] > 0 for r in answered]),
        "answer_rate_normal_generated": frac([r["generated_shown"] > 0 for r in answered]),
        "answer_rate_normal_quoted_only": frac([r["generated_shown"] == 0 and r["quoted_shown"] > 0 for r in answered]),
        "claims_generated": claims_total,
        "claims_removed_rate": round(1 - sum(r["generated_shown"] for r in rows) / claims_total, 3) if claims_total else None,
        "latency_ms_p50": statistics.median(lat) if lat else None,
        "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
    }
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if review:
        with (out / "claims_for_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Evaluation ({Path(args.gold).name})", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics.items()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
