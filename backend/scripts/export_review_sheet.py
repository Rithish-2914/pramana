"""Export corpus passages to a spreadsheet for the Ayurveda lead to check.

    .venv/Scripts/python scripts/export_review_sheet.py SS-NI-06 SS-CI-11 SS-CI-12 SS-SA-10 CS-SU-26

Arguments are ID prefixes. Writes data/review/review_sheet.csv (UTF-8 with BOM so Excel shows
Devanagari correctly). Existing decisions in that file are kept; new passages are appended.

The reviewer fills the `decision` column:
  yes    the passage and its reference are correct            -> verified
  fix    write the corrected English in `corrected_english`   -> replaced and verified
  wrong  wrong text, wrong reference or OCR garbage           -> removed from search
The app applies these decisions at load time (pramana/corpus.py::apply_reviews).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pramana.corpus import load_corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "review" / "review_sheet.csv"
COLUMNS = ["id", "reference", "sanskrit", "english", "decision", "corrected_english", "reviewer", "notes"]


def main(prefixes: list[str]) -> int:
    if not prefixes:
        sys.exit(__doc__)
    corpus = load_corpus(ROOT / "data" / "corpus", reviews=None)
    existing: dict[str, dict] = {}
    if OUT.exists():
        with OUT.open(encoding="utf-8-sig", newline="") as fh:
            existing = {r["id"]: r for r in csv.DictReader(fh)}
    rows = list(existing.values())
    added = 0
    for v in corpus.verses:
        if v.id in existing or not any(v.id.startswith(p) for p in prefixes):
            continue
        if not v.translation and not v.sanskrit:
            continue
        rows.append({"id": v.id, "reference": v.reference(), "sanskrit": v.sanskrit,
                     "english": v.translation, "decision": "", "corrected_english": "",
                     "reviewer": "", "notes": ""})
        added += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{added} passages added, {len(rows)} total in {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
