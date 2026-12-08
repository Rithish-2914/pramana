"""Record the team's reading of the quotes chosen by the current quote picker.

    .venv/Scripts/python scripts/record_quote_review.py
    -> data/review/quote_review_v2.csv

Runs retrieval and the quote picker (cross-encoder + e5 over sentences and sentence pairs,
second quote only within the margin)
for the 31 normal gold questions and writes each quote with our verdict. Hindi questions use
the English they are translated to. Verdicts: answers / partial / off-target, as in
claims_for_review.csv. This is the team's own check, not an expert review.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[2]
os.environ["LLM_BACKEND"] = "mock"
os.environ["TRANSLATOR"] = "none"

HINDI_AS_ENGLISH = {
    "H01": "What are the causes of Prameha?",
    "H02": "What should a woman eat during the first trimester of pregnancy?",
    "H03": "Why should fish not be eaten with milk?",
    "H04": "What diseases are caused by Viruddha Ahara (incompatible food)?",
}
# (question id, passage id) -> verdict, note. Read by hand on 6 Dec 2026.
VERDICTS = {
    ("N01", "SS-NI-06-6"): ("off-target", "Kaphaja types, not causes; the causes passage Ni 6.2 is not in the top 3 retrieved."),
    ("N01", "SS-NI-06-35-p1"): ("off-target", "Prognosis of Madhumeha."),
    ("N02", "SS-NI-06-35-p1"): ("partial", "On diagnosis from the premonitory signs; does not list them."),
    ("N03", "SS-NI-06-3"): ("answers", "The pathology of Prameha."),
    ("N03", "SS-NI-06-35-p1"): ("off-target", "Prognosis, not pathology."),
    ("N05", "SS-NI-06-9"): ("partial", "How the Kaphaja and Pittaja types arise; on topic but not the list."),
    ("N04", "SS-NI-06-6"): ("answers", "Ten Kaphaja types."),
    ("N05", "SS-NI-06-7"): ("answers", "Six Pittaja types."),
    ("N06", "SS-NI-06-8"): ("answers", "Four Vataja types."),
    ("N07", "SS-CI-11-2-p2"): ("answers", "Apatarpana for the obese type."),
    ("N08", "SS-CI-11-3"): ("answers", "Forbidden foods and drinks."),
    ("N09", "SS-CI-12-3-p1"): ("off-target", "Not about recommended diet; Ci 11.4 is not in the top 3 retrieved."),
    ("N10", "SS-CI-12-8-p2"): ("answers", "Treatment of Pidakas."),
    ("N11", "SS-SA-10-3-p1"): ("answers", "Sweet, cool and fluid food in the first three months."),
    ("N12", "SS-SA-10-2-p1"): ("answers", "Things a pregnant woman should avoid."),
    ("N12", "SS-SA-10-2-p2"): ("answers", "Fatiguing exercise to be avoided."),
    ("N13", "SS-SA-10-3-p3"): ("answers", "Ninth month."),
    ("N14", "SS-SA-10-25-p1"): ("answers", "Testing milk in water."),
    ("N15", "SS-SA-10-13-14-p1"): ("off-target", "Feeding schedule after birth."),
    ("N16", "SS-SA-10-29-p2"): ("answers", "A small pinchful after the first month."),
    ("N16", "SS-SA-10-30-31-p1"): ("off-target", "Dose after the first year."),
    ("N17", "CS-SU-26-82"): ("answers", "Fish with milk is forbidden; both are sweet and block the channels."),
    ("N18", "CS-SU-26-83"): ("answers", "The chilichima fish."),
    ("N19", "CS-SU-26-90"): ("answers", "Incompatible by dose."),
    ("N20", "CS-SU-26-84"): ("answers", "Hot honey can cause death."),
    ("N20", "SS-SU-45-P81"): ("answers", "Heated honey is forbidden."),
    ("N21", "CS-SU-26-102"): ("answers", "Diseases from incompatible food."),
    ("N22", "CS-SU-26-104"): ("answers", "Treatment."),
    ("N23", "CS-SU-26-101"): ("off-target", "Su 26.106, the answer, is not in the top 3 retrieved."),
    ("N23", "CS-SU-26-87"): ("off-target", "Categories of incompatibility."),
    ("N24", "CS-SU-26-89"): ("answers", "Incompatibility by time."),
    ("N25", "CS-SU-26-88"): ("answers", "Incompatibility by place."),
    ("N26", "CS-SU-26-97"): ("answers", "Incompatibility by order of eating."),
    ("N27", "CS-SU-26-99"): ("answers", "Sour with milk is incompatible."),
    ("H01", "SS-NI-06-6"): ("off-target", "As N01."),
    ("H01", "SS-NI-06-35-p1"): ("off-target", "As N01."),
    ("H02", "SS-SA-10-3-p1"): ("answers", "Sweet, cool and fluid food in the first three months."),
    ("H03", "CS-SU-26-82"): ("answers", "Fish with milk is forbidden."),
    ("H04", "CS-SU-26-104"): ("off-target", "Treatment, not which diseases."),
}
# Quotes whose verdict differs from the first quote of the same passage.
SECOND: dict = {}


def main() -> None:
    from pramana.config import Settings
    from pramana.pipeline import Pipeline

    p = Pipeline(Settings.from_env())
    s = p.s
    gold = [r for r in csv.DictReader(open(ROOT / "data" / "eval" / "gold_pilot.csv", encoding="utf-8-sig"))
            if r["category"] == "normal"]
    out = []
    for r in gold:
        q = HINDI_AS_ENGLISH.get(r["qid"], r["question"])
        hits = p.retriever.retrieve(q, s.top_k).hits
        floor = hits[0][1] * s.relative_score_cutoff
        verses = [v for v, sc in hits if sc >= floor]
        for i, (sent, v, sc) in enumerate(p.quotes.select(q, verses[: s.quote_passages], k=s.quote_count)):
            verdict, note = next((vn for (qid, start), vn in SECOND.items() if qid == r["qid"] and sent.startswith(start)),
                                 VERDICTS.get((r["qid"], v.id), ("unjudged", "")))
            out.append({"qid": r["qid"], "question": r["question"], "rank": i + 1, "quote": sent, "cited_id": v.id,
                        "score": sc, "verdict": verdict, "notes": note, "checked_by": "Team check (not an expert review), 6 Dec 2026"})
    dst = ROOT / "data" / "review" / "quote_review_v2.csv"
    with open(dst, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    count = lambda v: sum(o["verdict"] == v for o in out)
    answered = {o["qid"] for o in out if o["verdict"] == "answers"}
    print(f"{len(out)} quotes: answers {count('answers')}, partial {count('partial')}, off-target {count('off-target')}, "
          f"unjudged {count('unjudged')}; questions with an answering quote {len(answered)}/{len(gold)}")


if __name__ == "__main__":
    main()
