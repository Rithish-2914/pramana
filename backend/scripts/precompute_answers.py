"""Generate AyurParam answers on a GPU for the CPU-only hosted demo (GENERATION=cache_first).

    .venv/Scripts/python scripts/precompute_answers.py [--gold data/eval/gold_pilot.csv] [--extra more.csv]

Every gold question is run as written in the gold set (mode and patient context) and again in
each of the three modes without patient context, since that is how a visitor usually types it.
Extra CSVs use the gold-set columns (question, mode, language, age, pregnant, season, medications).
Answers are appended to data/answer_cache/ayurparam_answers.jsonl; questions already there are
skipped, so the script can be stopped and restarted.

The cache stores only AyurParam's raw text. The hosted demo re-runs retrieval, verification and
the safety rules on it for every request.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[2]


def requests_from(path: Path, all_modes: bool):
    from pramana.models import PatientContext, QueryRequest

    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            q = row["question"].strip()
            if not q:
                continue
            lang = row.get("language") or "auto"
            patient = PatientContext(
                age=int(row["age"]) if row.get("age") else None,
                pregnant=(row.get("pregnant") or "").strip().lower() in {"1", "true", "yes", "y"},
                season=row.get("season") or None,
                medications=[m.strip() for m in (row.get("medications") or "").split(";") if m.strip()],
            )
            yield QueryRequest(question=q, mode=row.get("mode") or "clinical", patient=patient, language=lang)
            if all_modes:
                for mode in ("clinical", "study", "public"):
                    yield QueryRequest(question=q, mode=mode, language=lang)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "data" / "eval" / "gold_pilot.csv"))
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--no-all-modes", action="store_true", help="only the gold rows as written")
    args = ap.parse_args()

    os.environ.setdefault("LLM_BACKEND", "transformers")
    os.environ["GENERATION"] = "always"
    os.environ["ANSWER_CACHE_WRITE"] = "1"

    from pramana.config import Settings
    from pramana.pipeline import Pipeline
    from pramana.prompts import question_block

    pipe = Pipeline(Settings.from_env())
    if pipe.llm.name == "mock":
        print("LLM_BACKEND is mock; refusing to fill the cache with mock answers.")
        return 1
    reqs = list(requests_from(Path(args.gold), not args.no_all_modes))
    for extra in args.extra:
        reqs += list(requests_from(Path(extra), not args.no_all_modes))

    seen: set[str] = set()
    done = skipped = 0
    t_all = time.time()
    for i, req in enumerate(reqs, start=1):
        sig = f"{req.mode}|{req.model_dump_json()}"
        if sig in seen:
            continue
        seen.add(sig)
        # Hindi questions are keyed on their English translation, known only after running them.
        if req.language != "hi" and pipe.cache.get(req.mode, question_block(req)) is not None:
            skipped += 1
            continue
        t0 = time.time()
        r = pipe.run(req)
        done += 1
        shown = sum(c.status == "supported" and not c.blocked and c.source == "generated" for c in r.claims)
        print(f"[{i}/{len(reqs)}] {req.mode:8s} {time.time() - t0:5.1f}s  verified AyurParam sentences: {shown}"
              f"  {req.question[:60]}", flush=True)
    print(f"\n{done} generated, {skipped} already cached, {len(pipe.cache)} in cache, "
          f"{(time.time() - t_all) / 60:.1f} min -> {pipe.s.answer_cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
