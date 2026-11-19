"""Build a verse-level corpus from K. L. Bhishagratna's public-domain English translation
of the Sushruta Samhita (Calcutta, 1907–1916), using archive.org OCR text.

    .venv/Scripts/python scripts/build_sushruta_corpus.py

Input:  data/raw/sushruta_bhishagratna/*.txt   (archive.org *_djvu.txt files)
Output: data/corpus/sushruta_bhishagratna.jsonl
        data/corpus/sushruta_bhishagratna_report.txt   (chapter list for manual checking)

How the book is laid out, and how this script reads it:
  * Body chapters start with a line "CHAPTER VI." followed by "Now we shall discourse on ...".
  * Paragraphs end with the verse number, right-aligned after a wide gap: "...  11-12."
  * Running page headers ("Chap. I.] NIDANA STHANAM. 5") give the section (Sthana).
  * Each chapter ends with a colophon: "Thus ends the sixth Chapter of the Nidanasthanam
    ... which treats of the Nidanam of Prameha." It gives the chapter title.
All entries are marked verified=false: the OCR contains errors and every passage must be
checked against the printed book by the Ayurveda lead.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "sushruta_bhishagratna"
OUT = ROOT / "data" / "corpus" / "sushruta_bhishagratna.jsonl"
REPORT = ROOT / "data" / "corpus" / "sushruta_bhishagratna_report.txt"

VOLUMES = {  # archive.org identifier -> printed volume
    "englishtranslati01susruoft": "Vol. I (1907)",
    "englishtranslati02susr": "Vol. II (1911)",
    "englishtranslati03susruoft": "Vol. III (1916)",
}

STHANAS = [  # (code, display name, OCR-tolerant pattern used in headers/colophons)
    ("SU", "Sutra Sthana", r"S[UÚ]TRA"),
    ("NI", "Nidana Sthana", r"NIDANA"),
    ("SA", "Sharira Sthana", r"S[HI]*ARIRA"),
    ("CI", "Chikitsa Sthana", r"CHIKITS"),
    ("KA", "Kalpa Sthana", r"KALPA"),
    ("UT", "Uttara Tantra", r"UTTARA"),
]
_UNITS = "first second third fourth fifth sixth seventh eighth ninth".split()
_TEENS = ("tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth "
          "eighteenth nineteenth").split()
_TENS = {"twenty": "twentieth", "thirty": "thirtieth", "forty": "fortieth", "fifty": "fiftieth",
         "sixty": "sixtieth"}


def _ordinal_words() -> dict[str, int]:
    words = {w: i for i, w in enumerate(_UNITS + _TEENS, 1)}
    for t, (stem, round_) in enumerate(_TENS.items(), 2):
        words[round_] = t * 10
        for u, unit in enumerate(_UNITS, 1):
            words[f"{stem}-{unit}"] = t * 10 + u
    return words


ORDINALS = _ordinal_words()
STHANA_WORDS = {"sutra": "SU", "nidana": "NI", "sarira": "SA", "sharira": "SA", "chikitsita": "CI",
                "chikitsa": "CI", "kalpa": "KA", "uttara": "UT"}

CHAPTER_RE = re.compile(r"^\s*CHAPTER\s+([IVXLCivxlc1nUu]+)\s*\.?\s*$")
# OCR variants seen: "Now vvc shall", "Now \vc shall", "Now we shaH".
OPENING_RE = re.compile(r"(now\s+\\?\w{1,3}\s+sha[lH1I]{1,2}|\w{1,3}\s+sha[lH1I]{1,2}\s+now)\s+(discourse|discuss|describe|deal)", re.I)
HEADER_RE = re.compile(r"(chap[.,]?\s*[ivxlc\w]+\.?\s*\]|SUSHRUTA\s+SAMHITA|STHANAM|STIIANAM|TANTRAM)", re.I)
# Paragraph end: text, a wide gap (OCR keeps the right alignment), then the verse number.
PARA_END_RE = re.compile(r"^(.*?\S)?\s{2,}(\d{1,3}(?:\s*-\s*\d{1,3})?)\s*\.?\s*$")
COLOPHON_RE = re.compile(r"Thus\s+en[dj]s\s+the\s+(\w+)", re.I)
FOOTNOTE_START_RE = re.compile(r"^\s*[*†‡§|]\s*\S")
MAX_WORDS = 160


def roman_to_int(s: str) -> int | None:
    s = s.upper().replace("N", "II").replace("U", "II").replace("1", "I")  # common OCR slips
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    if not s or any(c not in vals for c in s):
        return None
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b in vals and vals[b] > v else v
    return total


def _ocr_fold(word: str) -> str:
    """Undo frequent OCR confusions in lower-case words ('twenly-fiflh' -> 'twenty-fifth')."""
    w = word.lower().replace("'", "")
    w = re.sub(r"^u(?=v?enty)", "tw", w)   # 'Uventy' -> 'twenty'
    w = w.replace("ih", "th").replace("li", "h").replace("nintli", "ninth")
    return w


def parse_ordinal(word: str) -> int | None:
    import difflib

    w = _ocr_fold(word)
    if w in ORDINALS:
        return ORDINALS[w]
    match = difflib.get_close_matches(w, ORDINALS.keys(), n=1, cutoff=0.75)
    return ORDINALS[match[0]] if match else None


def sthana_from_colophon(text: str) -> str | None:
    import difflib

    for tok in re.findall(r"[A-Za-z']{4,}", text):
        t = tok.lower().replace("'", "")
        t = re.sub(r"(sthanam|slhanam|sthdnam|sthanam)$", "", t)
        m = difflib.get_close_matches(t, STHANA_WORDS.keys(), n=1, cutoff=0.7)
        if m:
            return STHANA_WORDS[m[0]]
    return None


def sthana_in(text: str) -> str | None:
    up = text.upper()
    for code, _, pat in STHANAS:
        if re.search(pat, up):
            return code
    return None


def clean_ocr(text: str) -> str:
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"\\-|>-", "y", text)              # OCR renders 'y' as '\-' or '>-'
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@dataclass
class Chapter:
    volume: str
    number: int
    start_line: int
    lines: list[str] = field(default_factory=list)
    header_votes: Counter = field(default_factory=Counter)
    title: str = ""
    sthana: str = ""


# OCR variants seen: "Thu ends", "Thus emls", "Thus enjs".
COLOPHON_RE = re.compile(r"Thu[sa]?\s+e[nm][dj]?l?s\s+(?:the\s+)?([A-Za-z'-]+(?:\s+[A-Za-z'-]+)?)\s+Chapter", re.I)
HEADING_RE = re.compile(r"^\s*C\s*H\s*A\s*P\s*\w\s*E\s*R\b", re.I)  # also "C H A P i E R"


def _is_header(stripped: str) -> bool:
    """Running page header, e.g. 'Chap. LVIII.J UTTARA-TANTRA. 363' or
    '4 THE SUSHRUTA SAMHITA. [Chap. I.' (OCR turns ']' into 'J')."""
    if len(stripped) >= 70:
        return False
    if re.match(r"^\s*\d*\s*\[?\s*Chap\b", stripped, re.I) or re.search(r"\[\s*Chap\b", stripped, re.I):
        return True
    letters = [c for c in stripped if c.isalpha()]
    mostly_caps = letters and sum(c.isupper() for c in letters) / len(letters) > 0.7
    return bool(mostly_caps and re.search(r"STH\W?A\W?NAM|STIIANAM|TANTRA|SAMHITA", stripped.upper()))


def split_chapters(path: Path) -> list[Chapter]:
    """Segment one volume into chapters using the closing colophons.

    Body text accumulates between colophons. At each colophon the buffer is cut at CHAPTER
    headings that are followed by an opening phrase: the last piece is the chapter the
    colophon closes (its ordinal gives the number); earlier pieces are chapters whose
    colophon was lost in OCR, numbered by counting back.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    chapters: list[Chapter] = []
    buf: list[tuple[int, str]] = []
    votes: Counter = Counter()
    in_footnote = False
    skip_until_blank = False
    prev: tuple[str, int] | None = None  # (sthana, number) of the last chapter

    def close(number: int | None, sthana: str | None, title: str) -> None:
        nonlocal buf, votes, prev
        starts = [k for k, (ln, text) in enumerate(buf) if HEADING_RE.match(text)
                  and OPENING_RE.search(" ".join(t for _, t in buf[k + 1:k + 8]))]
        if not starts:
            starts = [k for k, (_, text) in enumerate(buf) if OPENING_RE.search(text)][:1] or [0]
        code = sthana or (votes.most_common(1)[0][0] if votes else (prev[0] if prev else ""))
        if number is None:
            number = prev[1] + 1 if prev and prev[0] == code else 1
        segments = [buf[a:b] for a, b in zip(starts, starts[1:] + [len(buf)])]
        for back, seg in enumerate(reversed(segments)):
            n = number - back
            if n < 1 or not seg:
                continue
            ch = Chapter(volume=path.stem, number=n, start_line=seg[0][0] + 1,
                         lines=[t for _, t in seg[1:] if not HEADING_RE.match(t)],
                         title=title if back == 0 else "", sthana=code)
            chapters.append(ch)
        prev = (code, number)
        buf, votes = [], Counter()

    for i, line in enumerate(lines):
        stripped = line.strip()
        if skip_until_blank:
            if not stripped:
                skip_until_blank = False
            continue
        cm = COLOPHON_RE.search(stripped)
        if cm:
            colophon = " ".join(lines[i:i + 4])
            ordinal = cm.group(1).split()[-1]
            t = re.search(r"(?:treats|deals)\s+(?:of|with)\s+(.+?)[.)](?:\s|$)", colophon, re.I | re.S)
            close(parse_ordinal(ordinal), sthana_from_colophon(colophon.split("Chapter", 1)[-1]),
                  clean_ocr(t.group(1))[:120] if t else "")
            skip_until_blank = True
            in_footnote = False
            continue
        if not stripped:
            in_footnote = False
            buf.append((i, ""))
            continue
        if _is_header(stripped):
            code = sthana_in(stripped)
            if code:
                votes[code] += 1
            continue
        if FOOTNOTE_START_RE.match(line):
            in_footnote = True
        if in_footnote:
            continue
        buf.append((i, line))
    chapters.sort(key=lambda c: c.start_line)
    return chapters


def paragraphs(ch: Chapter) -> list[tuple[str, str]]:
    """Return (verse number, text) pairs for one chapter."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    for line in ch.lines:
        if re.fullmatch(r"\s*[\d'^]{1,4}\s*\.?\s*", line):
            continue  # a bare number on its own line is a page number, not a verse number
        m = PARA_END_RE.match(line)
        if m and m.group(1):
            buf.append(m.group(1) or "")
            text = clean_ocr(" ".join(buf))
            if len(text.split()) >= 5:
                out.append((m.group(2).replace(" ", ""), text))
            buf = []
        else:
            buf.append(line)
    if out:
        return out
    # Vol. I (1907) prints no verse numbers: fall back to blank-line paragraphs, numbered
    # ¶1, ¶2 ... Short fragments (topic headings, OCR debris) are merged into the next block.
    blocks, cur = [], []
    for line in ch.lines + [""]:
        if line.strip():
            cur.append(line)
        elif cur:
            blocks.append(clean_ocr(" ".join(cur)))
            cur = []
    merged: list[str] = []
    carry = ""
    for b in blocks:
        b = f"{carry} {b}".strip() if carry else b
        if len(b.split()) < 25:
            carry = b
            continue
        merged.append(b)
        carry = ""
    if carry and merged:
        merged[-1] += " " + carry
    return [(f"¶{k}", text) for k, text in enumerate(merged, start=1)]


def chunk(text: str) -> list[str]:
    """Split very long paragraphs at sentence boundaries so retrieval stays precise."""
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    parts, cur = [], []
    for sent in re.split(r"(?<=[.;])\s+", text):
        if cur and len(" ".join(cur + [sent]).split()) > MAX_WORDS:
            parts.append(" ".join(cur))
            cur = []
        cur.append(sent)
    if cur:
        parts.append(" ".join(cur))
    return parts


def main() -> int:
    name = dict((c, n) for c, n, _ in STHANAS)
    records, report = [], []
    seen: Counter = Counter()
    for vol_id, vol_label in VOLUMES.items():
        path = RAW / f"{vol_id}.txt"
        if not path.exists():
            print(f"missing {path}")
            return 1
        for ch in split_chapters(path):
            paras = paragraphs(ch)
            # A real chapter opens with "Now we shall discourse on ...". If the first passage
            # doesn't, the boundary is uncertain (heading lost in OCR, text may belong to the
            # previous chapter), so the chapter is left out rather than mislabelled.
            ok = bool(ch.sthana and paras and OPENING_RE.search(paras[0][1][:250]))
            report.append(f"{vol_label:15} line {ch.start_line:6}  {ch.sthana or '??'} {ch.number:3}  "
                          f"{len(paras):4} paras  {'' if ok else 'SKIPPED (boundary uncertain)  '}"
                          f"{ch.title or '(no title found)'}")
            if not ok:
                continue
            for verse, text in paras:
                pieces = chunk(text)
                unnumbered = verse.startswith("¶")
                for k, piece in enumerate(pieces, start=1):
                    vnum = f"P{verse[1:]}" if unnumbered else verse
                    vid = f"SS-{ch.sthana}-{ch.number:02d}-{vnum}" + (f"-p{k}" if len(pieces) > 1 else "")
                    seen[vid] += 1
                    if seen[vid] > 1:
                        vid += f"-dup{seen[vid]}"
                    title = f"Ch. {ch.number}" + (f": {ch.title}" if ch.title else "")
                    records.append({
                        "id": vid,
                        "text_name": "Sushruta Samhita (tr. Bhishagratna)",
                        "sthana": name[ch.sthana],
                        "adhyaya": title,
                        "verse": (f"para {verse[1:]} (edition has no verse numbers)" if unnumbered else verse)
                                 + (f" (part {k})" if len(pieces) > 1 else ""),
                        "sanskrit": "",
                        "iast": "",
                        "translation": piece,
                        "tags": [name[ch.sthana].split()[0].lower(), "sushruta"],
                        "source_edition": f"K. L. Bhishagratna, An English Translation of the Sushruta Samhita, "
                                          f"{vol_label}, Calcutta; OCR from archive.org/details/{vol_id}",
                        "license": "public-domain",
                        "verified": False,
                    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("// Sushruta Samhita, tr. K. L. Bhishagratna (1907-1916), public domain. Built by "
                 "backend/scripts/build_sushruta_corpus.py from archive.org OCR. UNVERIFIED: check against the book.\n")
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    by_sthana = Counter(r["sthana"] for r in records)
    print(f"{len(records)} passages written to {OUT.relative_to(ROOT)}")
    for s, n in by_sthana.items():
        print(f"  {s:16} {n}")
    print(f"chapters found: {len(report)} (see {REPORT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
