"""Convert the Ayurveda lead's verse spreadsheet (CSV) into the corpus JSONL.

Usage (from backend/):
    .venv/Scripts/python scripts/csv_to_jsonl.py ../data/templates/verses_template.csv ../data/corpus/verses.jsonl

Rows whose id starts with EXAMPLE are skipped. Each row is validated against the Verse
schema; problems are reported with their row number and nothing is written.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pramana.models import Verse  # noqa: E402

REQUIRED = ("id", "text_name", "translation")
PLACEHOLDER = "<"


def convert(src: Path, dst: Path) -> int:
    # utf-8-sig strips the BOM that Excel adds when saving "CSV UTF-8".
    with src.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    errors: list[str] = []
    verses: list[Verse] = []
    seen: set[str] = set()
    for n, row in enumerate(rows, start=2):  # row 1 is the header
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if not row.get("id") or row["id"].upper().startswith("EXAMPLE"):
            continue
        missing = [c for c in REQUIRED if not row.get(c)]
        if missing:
            errors.append(f"row {n} ({row.get('id')}): missing {', '.join(missing)}")
            continue
        if any(v.startswith(PLACEHOLDER) for v in row.values()):
            errors.append(f"row {n} ({row['id']}): still contains a <placeholder>")
            continue
        if row["id"] in seen:
            errors.append(f"row {n}: duplicate id {row['id']}")
            continue
        seen.add(row["id"])
        verses.append(Verse(
            id=row["id"], text_name=row["text_name"], sthana=row.get("sthana", ""),
            adhyaya=row.get("adhyaya", ""), verse=row.get("verse", ""),
            sanskrit=row.get("sanskrit", ""), iast=row.get("iast", ""),
            translation=row["translation"],
            tags=[t.strip() for t in row.get("tags", "").split(";") if t.strip()],
            source_edition=row.get("source_edition", ""), license=row.get("license", ""),
            verified=row.get("verified", "").lower() in {"yes", "y", "true", "1"},
        ))

    if errors:
        print("Not written; fix these rows first:\n  " + "\n  ".join(errors))
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as out:
        for v in verses:
            out.write(json.dumps(v.model_dump(), ensure_ascii=False) + "\n")
    unverified = sum(not v.verified for v in verses)
    print(f"Wrote {len(verses)} verses to {dst} ({unverified} not yet verified)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(convert(Path(sys.argv[1]), Path(sys.argv[2])))
