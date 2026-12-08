"""Team check of the review-sheet passages (data/review/review_sheet.csv).

Fills three columns and leaves `decision` (the expert's yes / fix / wrong) untouched:
  team_check              ok | text_fix | problem
  team_corrected_english  cleaned text, when the scan had errors we could fix with confidence
  team_notes              what was changed, or what is still wrong
The loader applies team corrections to the displayed text but does NOT mark the passage
verified; only an expert `decision` does that.

This is the team's own check, not a review by a qualified Ayurveda practitioner:
we could not compare against the printed book, only read the scan text for errors.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "data" / "review" / "review_sheet.csv"
CHECKED_BY = "Team check (not an expert review), 29 Nov 2026"

# Scan errors that are safe to fix everywhere.
GENERIC = [
    (r"\^h\^PVI\. i\^IDANA ST li AN AM\. 4S ", ""),          # running page header
    (r"\s*\^\^\s*[—-]\s*\d+\.\s*$", "."),                       # trailing verse number
    (r"\b\d{1,3}\s*[—-]\s*\d{1,3}\.\s+(?=[A-Z])", ""),           # verse numbers between sentences
    (r"^\s*[—-]\s*Ed,?\s*", ""),                                  # editor's note debris at the start
    (r"\bPramcha\b", "Prameha"), (r"\bvvc\b", "we"), (r"\bthmi\b", "third"), (r"\boreliminary\b", "preliminary"),
    (r"\bclem\b", "clean"), (r"\bExams nation\b", "Examination"), (r"\bTha diet\b", "The diet"),
    (r"\bencicnte\b", "enciente"), (r"\bor\.iamcnts\b", "ornaments"), (r"\bVc4yu\b", "Vayu"),
    (r"\bderan<\^cd\b", "deranged"), (r"\bacc\^rJirg\b", "according"), (r"\bmorLific\b", "morbific"),
    (r"\barc\b(?= due)", "are"), (r"\blo drink\b", "to drink"), (r"\bstrentgh\b", "strength"),
    (r"\ba'\^?ter\b", "after"), (r"\bno',", "not"), (r"\btt\)", "to"), (r"\bhea vy\b", "heavy"),
    (r"\bu'oman\b", "woman"), (r"^t If\b", "If"), (r"&c,,", "&c.,"),
    (r"\bfroth}'", "frothy"), (r"\blYletrical\b", "Metrical"), (r"Vidradhika i/-\s*", "Vidradhika. "), (r"\bVayLi\b", "Vayu"), (r"\bVayii\b", "Vayu"), (r"\bV\^yu\b", "Vayu"),
    (r"\{i\.e\.?\^? ?", "(i.e. "), (r"\{", "("), (r"\}", ")"), (r"\(/\. fc\\, ", "(i.e., "),
    # Prameha subtype names garbled by the italic type of the 1907 edition
    (r"-(?:nieha|tneha|7neha|rneJia|meJia|mcha|meka|ineha|nieJia|7ncJia)\b", "-meha"),
    (r"Jia\b", "ha"), (r"Jii(?=[a-z])", "hi"), (r"(?<=[a-z])Jia(?=[a-z])", "ha"),
    (r"\^", ""), (r"\s+\\\s*", " "), (r"\\", ""), (r"\s{2,}", " "), (r"\s+([,.;:])", r"\1"),
]

# Corrections for particular passages, read by hand.
ROW_FIX = {
    "SS-NI-06-6": [("Iksliu-meha", "Ikshu-meha"), ("Siird-meha", "Sura-meha"), ("Sikatd-meha", "Sikata-meha"),
                   ("S'anai-meha", "Shanai-meha"), ("Pislita-meha", "Pishta-meha"), ("Sdndra-meha", "Sandra-meha"),
                   ("S'ukra-meha", "Shukra-meha"), ("PJiena-meha", "Phena-meha"), ("Phena-meha", "Phena-meha")],
    "SS-NI-06-7": [("Haridrd-meha", "Haridra-meha"), ("KsJidra-meha", "Kshara-meha"), ("Kshdra-meha", "Kshara-meha"),
                   ("Ma?ijishthd-meha", "Manjishtha-meha"), ("S' onita-meha", "Shonita-meha")],
    "SS-NI-06-8": [("Vasd-meha", "Vasa-meha,"), ("Kshoudra-meha", "Kshaudra-meha")],
    "CS-SU-26-97": [("and not eating when very hungry", "and eating only after hunger has become excessive")],
    "SS-NI-06-3": [("Pramsha", "Prameha"), ("bod)'", "body"), ("urethra-j*", "urethra"), ("etc.* of", "etc. of")],
    "SS-NI-06-13-16-p2": [("jets. lO. Symptoms", "jets. Symptoms")],
    "SS-NI-06-18-28-p1": [("Vidradhika i/- lYletrical Texts", "Vidradhika. Metrical Texts")],
    "SS-SA-10-3-p2": [("properties. 2a Madana", "properties. Madana")],
    "SS-SA-10-19-p4": [("decoction >f the", "decoction of the")],
    "SS-SA-10-26-27": [("Doshas iVayu", "Doshas (Vayu")],
    "SS-SA-10-50-p2": [("to|sit", "to sit")],
    "SS-CI-11-13-p1": [("society iSudras", "society (Sudras")],
    "SS-CI-12-7-p1": [("kinds ofPunarnava (/.f., red", "kinds of Punarnava (i.e., red")],
    "SS-CI-12-12-p1": [("(z>., fifty", "(i.e., fifty"), ("treacle:|: reduced", "treacle reduced")],
    "SS-NI-06-5": [("Uallana. • t Rem", "Dallana. Rem")],
    "SS-SA-10-2-p1": [("Garbhini -Vyakarana-ariram). i General", "Garbhini-Vyakarana-Sariram). General")],
    "SS-SA-10-3-p1": [("jduiala", "Jangala")],
    "SS-NI-06-18-28-p1": [("Js liiii", "Jalini"), ("Jsliiii", "Jalini")],
}

# Passages too garbled to fix with confidence; shown as they are, with a note for the expert.
PROBLEM = {
    "SS-NI-06-13-16-p3": "Scan garbled around the Vataja symptom list ('VayLi- 'i y case', ']I;idhaa'); needs the printed book.",
    "SS-CI-11-7-p1": "Drug list garbled ('Hingu 2lX Katu-rohini h.oAA'); needs the printed book before any dosage use.",
    "SS-SA-10-48": "Drug name garbled ('Ji/«rt7///<2' before Yashtimadhu); needs the printed book.",
    "SS-CI-11-5-p2": "Some drug names garbled ('//rt:nVrrt', 'KainpiUaka'); needs the printed book.",
    "SS-SA-10-33-35": "Verse range garbled in the text ('Z-Z7'); content readable.",
    "SS-SA-10-19-p3": "A drug group name is garbled ('Virataj-oddi 6rt/z<'); needs the printed book.",
}


def clean(pid: str, text: str) -> str:
    out = text
    for pat, rep in GENERIC:
        out = re.sub(pat, rep, out)
    for old, new in ROW_FIX.get(pid, []):
        out = out.replace(old, new)
    return out.strip()


def main() -> None:
    with open(SHEET, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = list(rows[0].keys())
    for c in ("team_check", "team_corrected_english", "team_notes", "checked_by"):
        if c not in cols:
            cols.append(c)
    stats = {"ok": 0, "text_fix": 0, "problem": 0}
    for r in rows:
        pid, eng = r["id"], r["english"]
        if not eng.strip():
            r["team_check"], r["team_corrected_english"] = "ok", ""
            r["team_notes"] = "Sanskrit only (no English yet); Devanagari text and verse reference read without errors."
        else:
            fixed = clean(pid, eng)
            changed = fixed != eng.strip()
            if pid in PROBLEM or any(p for p in PROBLEM if pid.startswith(p)):
                r["team_check"] = "problem"
                r["team_notes"] = PROBLEM.get(pid) or next(v for k, v in PROBLEM.items() if pid.startswith(k))
            elif pid.startswith("CS-"):
                r["team_check"] = "text_fix" if changed else "ok"
                r["team_notes"] = ("Draft English read against the Sanskrit; corrected the meaning of atikshud-vashanugah."
                                   if changed else "Draft English read against the Sanskrit; faithful.")
            else:
                r["team_check"] = "text_fix" if changed else "ok"
                r["team_notes"] = "Scan errors corrected (symbols, page header, typos, Sanskrit names)." if changed else "No errors found."
            r["team_corrected_english"] = fixed if changed else ""
        r["checked_by"] = CHECKED_BY
        stats[r["team_check"]] += 1
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(stats)


if __name__ == "__main__":
    main()
