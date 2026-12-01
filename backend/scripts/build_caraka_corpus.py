"""Build a verse-level Sanskrit corpus of the Caraka Samhita from GRETIL.

    .venv/Scripts/python scripts/build_caraka_corpus.py

Input:  data/raw/gretil/caraka_parts.txt   (GRETIL plain-text transformation of
        sa_agniveza-carakasaMhitA-parts-comm.xml; ed. J. Trikamji, Chaukhambha 1994;
        data entry by Oliver Hellwig; licence CC BY-NC-SA 4.0)
Output: data/corpus/caraka_gretil.jsonl

Root-text verses are the unindented lines ending in "// car_S,A.V" (S = sthana number,
A = adhyaya, V = verse). The indented lines in between are the Ayurvedadipika commentary
and are skipped. English translations are added from data/translations/caraka_drafts.csv
when present (our own draft, marked unverified); verses without one get an empty
translation and are used for Sanskrit reference only.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from indic_transliteration import sanscript

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "gretil" / "caraka_parts.txt"
DRAFTS = ROOT / "data" / "translations" / "caraka_drafts.csv"
OUT = ROOT / "data" / "corpus" / "caraka_gretil.jsonl"

STHANAS = {1: ("SU", "Sutra Sthana"), 2: ("NI", "Nidana Sthana"), 3: ("VI", "Vimana Sthana"),
           4: ("SA", "Sharira Sthana"), 5: ("IN", "Indriya Sthana"), 6: ("CI", "Chikitsa Sthana")}
# Traditional adhyaya names for the chapters present in the GRETIL selection.
ADHYAYAS = {
    (1, 1): "Dirghanjivitiya", (1, 12): "Vatakalakaliya", (1, 26): "Atreyabhadrakapyiya",
    (1, 27): "Annapanavidhi", (1, 28): "Vividhashitapitiya", (2, 7): "Unmada Nidana",
    (3, 1): "Rasa Vimana", (5, 1): "Varnasvariya Indriya", (6, 1): "Rasayana",
    (6, 2): "Vajikarana", (6, 22): "Trishna Chikitsa",
}
REF_RE = re.compile(r"//\s*car_(\d+),(\d+)\.(\d+(?:-\d+)?)\s*$")


def load_drafts() -> dict[str, str]:
    if not DRAFTS.exists():
        return {}
    with DRAFTS.open(encoding="utf-8-sig", newline="") as fh:
        return {r["id"].strip(): r["translation"].strip() for r in csv.DictReader(fh) if r.get("translation")}


def main() -> int:
    drafts = load_drafts()
    lines = SRC.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == "# Text")
    except StopIteration:
        print("could not find '# Text' marker")
        return 1
    # The file mixes two layouts: one verse per line, and whole chapters on a single line
    # with root text and commentary interleaved. So: work on the full text, strip every
    # commentary block "[{āyurvedadīpikā} ... ]" and every chapter title, then split on refs.
    text = "\n".join(lines[start + 1:])
    text = re.sub(r"\[\{āyurvedadīpikā\}.*?\]", " ", text, flags=re.S)
    text = re.sub(r"carakasaṃhitā,\s*[^,\n]+,\s*\d+(\s*\[[^\]\n]*\])?", " ", text)
    records = []
    pos = 0
    for m in re.finditer(r"//\s*car_(\d+),(\d+)\.(\d+(?:-\d+)?)", text):
        raw = text[pos:m.start()]
        pos = m.end()
        # Keep only unindented lines: indented ones are stray commentary in the line-per-verse layout.
        kept = [ln for ln in raw.split("\n") if ln.strip() and not ln[:1].isspace()] or [raw]
        iast = re.sub(r"\s+", " ", " ".join(kept)).strip().strip("/").strip()
        s, a, v = int(m.group(1)), int(m.group(2)), m.group(3)
        if not iast or len(iast) > 1500:  # empty, or leftover commentary swallowed by a broken bracket
            print(f"  skipped car_{s},{a}.{v} ({'empty' if not iast else 'too long, likely commentary'})")
            continue
        code, sthana = STHANAS[s]
        vid = f"CS-{code}-{a:02d}-{v}"
        # Rasayana/Vajikarana restart verse numbers in each pada, so a ref can repeat.
        n_seen = sum(1 for r in records if r["id"] == vid or r["id"].startswith(vid + "-occ"))
        if n_seen:
            vid = f"{vid}-occ{n_seen + 1}"
            v = f"{v} (occurrence {n_seen + 1}: verse numbers restart per pada; check which pada)"
        records.append({
            "id": vid,
            "text_name": "Charaka Samhita",
            "sthana": sthana,
            "adhyaya": f"Ch. {a}: {ADHYAYAS.get((s, a), '')}".rstrip(": "),
            "verse": v,
            "sanskrit": sanscript.transliterate(iast, sanscript.IAST, sanscript.DEVANAGARI),
            "iast": iast,
            "translation": drafts.get(vid, ""),
            "tags": ["charaka", sthana.split()[0].lower()],
            "source_edition": "Caraka Samhita, ed. J. Trikamji, Chaukhambha Sanskrit Sansthan, Varanasi 1994 "
                              "(Kashi Sanskrit Series 228); e-text by O. Hellwig via GRETIL, SUB Göttingen",
            "license": "CC BY-NC-SA 4.0 (Sanskrit e-text); English: team draft, unverified" if vid in drafts
                       else "CC BY-NC-SA 4.0",
            "verified": False,
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("// Caraka Samhita (selected chapters), Sanskrit from GRETIL (CC BY-NC-SA 4.0). Built by "
                 "backend/scripts/build_caraka_corpus.py. English drafts are AI-generated and UNVERIFIED.\n")
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with_tr = sum(1 for r in records if r["translation"])
    chapters = sorted({r["id"].rsplit("-", 1)[0] for r in records})
    print(f"{len(records)} verses ({with_tr} with English drafts) in {len(chapters)} chapters -> {OUT.relative_to(ROOT)}")
    print("  " + ", ".join(chapters))
    return 0


if __name__ == "__main__":
    sys.exit(main())
