"""Record the team's review of the claims the system showed (data/review/claims_for_review.csv).

Each claim was read against its cited passage and the question it was shown for:
  answers    the claim is faithful to the passage and answers the question
  partial    faithful and on topic, but only part of an answer
  off-target faithful to the passage, but does not answer the question
This is a team check with AI assistance, not a review by a qualified Ayurveda practitioner.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "data" / "review" / "claims_for_review.csv"
CHECKED_BY = "Team check with AI assistance (not an expert review), 29 Nov 2026"

# Row number (1-based, file order) -> verdict, note.
V = {
    1: ("off-target", "Says Madhumeha is incurable; does not give causes (those are in Ni 6.2)."),
    2: ("off-target", "Lists the Kaphaja types, not the causes."),
    3: ("partial", "On diagnosis from premonitory signs; does not list the signs."),
    4: ("partial", "On diagnosis from premonitory signs; does not list the signs."),
    5: ("off-target", "Prognosis of Madhumeha, not the pathology."),
    6: ("off-target", "Diagnosis, not the pathology."),
    7: ("answers", "Ten Kaphaja types."),
    8: ("off-target", "Vataja types given for a Kapha question."),
    9: ("answers", "Six Pittaja types."),
    10: ("off-target", "Vataja types given for a Pitta question."),
    11: ("answers", "Four Vataja types."),
    12: ("answers", "How the Vataja types arise."),
    13: ("answers", "Apatarpana (fasting, exercise, depletion) for the obese type."),
    14: ("off-target", "What happens if early measures are skipped, not how to treat the obese patient."),
    15: ("answers", "Forbidden foods and drinks."),
    16: ("off-target", "Not about recommended diet."),
    17: ("answers", "Pidakas treated as Vrana once suppurating, as swelling before."),
    18: ("answers", "Sweet, cool and fluid food in the first three months."),
    19: ("off-target", "MISLEADING: a diet regimen from Chikitsa 14, another disease, shown for a pregnancy question."),
    20: ("answers", "Things a pregnant woman should avoid."),
    21: ("answers", "Ninth month."),
    22: ("off-target", "About the bed, not the timing."),
    23: ("answers", "Testing milk by casting it in water."),
    24: ("off-target", "How milk is secreted, not how it is tested."),
    25: ("off-target", "Medicines for children, not when not to breastfeed (the answer is in Sha 10.25)."),
    26: ("off-target", "Feeding schedule after birth."),
    27: ("answers", "A small pinchful after the first month."),
    28: ("answers", "Fish with milk is forbidden."),
    29: ("answers", "Opposite potencies: milk cold, fish hot."),
    30: ("answers", "Incompatible by dose."),
    31: ("answers", "Lists honey and ghee in equal quantity as incompatible."),
    32: ("answers", "AyurParam sentence; matches the passage."),
    33: ("answers", "Heated honey is forbidden."),
    34: ("answers", "Heated honey can be fatal."),
    35: ("answers", "Diseases from incompatible food."),
    36: ("off-target", "Categories of incompatibility, not diseases."),
    37: ("answers", "AyurParam sentence; matches the passage (Vamana, Virechana, pacifying substances)."),
    38: ("answers", "Treatment of diseases from incompatible food."),
    39: ("off-target", "Definition of incompatibility by dosha, not treatment."),
    40: ("off-target", "Categories, not when it is harmless (that is Charaka Su 26.105-106)."),
    41: ("off-target", "Definition by rules of eating, not when it is harmless."),
    42: ("answers", "Incompatibility by time."),
    43: ("answers", "Incompatibility by place."),
    44: ("partial", "Names order of eating among the categories without explaining it."),
    45: ("answers", "Incompatibility by order of eating."),
    46: ("answers", "Sour with milk is incompatible by combination."),
    47: ("off-target", "MISLEADING: a remedy for Apatanaka containing sour curd, shown for a question on sour food with milk."),
    48: ("off-target", "Signs of cure, not the treatment approach; starts with OCR debris ('— Ed,')."),
    49: ("off-target", "Definition, not treatment."),
    50: ("off-target", "Definition, not treatment."),
    51: ("off-target", "Not about recommended diet."),
    52: ("off-target", "Says Madhumeha is incurable; does not give causes."),
    53: ("off-target", "Lists the Kaphaja types, not the causes."),
    54: ("answers", "Sweet, cool and fluid food in the first three months."),
    55: ("partial", "Diet by month; only the third month is in scope. OCR 'thmi' for 'third'."),
    56: ("answers", "Fish with milk is forbidden."),
    57: ("answers", "Opposite potencies."),
    58: ("off-target", "Treatment, not which diseases."),
    59: ("off-target", "Categories, not diseases."),
}


def main() -> None:
    with open(SHEET, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(V), (len(rows), len(V))
    out_cols = list(rows[0].keys())
    for extra in ("faithful_to_passage", "verdict", "review_notes", "checked_by"):
        if extra not in out_cols:
            out_cols.append(extra)
    norm = lambda s: " ".join(s.split())
    for i, r in enumerate(rows, start=1):
        verdict, note = V[i]
        # Quotes must appear word for word in the passage; generated claims were read by hand.
        faithful = norm(r["claim"]) in norm(r["passage"]) if r["source"] == "quoted" else True
        r["faithful_to_passage"] = "yes" if faithful else "no"
        r["verdict"] = verdict
        r["relevant_and_correct (yes/no)"] = "yes" if (faithful and verdict == "answers") else "no"
        r["review_notes"] = note
        r["checked_by"] = CHECKED_BY
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_cols)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    count = lambda k, v: sum(r[k] == v for r in rows)
    print(f"faithful: {count('faithful_to_passage', 'yes')}/{n}  answers: {count('verdict', 'answers')}  "
          f"partial: {count('verdict', 'partial')}  off-target: {count('verdict', 'off-target')}")
    gen = [r for r in rows if r["source"] == "generated"]
    print(f"AyurParam sentences: {len(gen)}, answering: {sum(r['verdict'] == 'answers' for r in gen)}")


if __name__ == "__main__":
    main()
