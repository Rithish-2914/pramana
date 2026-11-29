"""Load the verse-level classical corpus.

`path` may be a single JSONL file or a directory, in which case every *.jsonl file in it is
loaded (sorted by name). Lines starting with `//` are comments. Verses with an empty
`translation` (e.g. Sanskrit not yet translated) are kept for lookup and display, but are
not searchable, because answers are generated and verified from the translation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .models import Verse


@dataclass
class Corpus:
    verses: list[Verse]
    version: str
    files: list[str]

    def __post_init__(self) -> None:
        self.by_id = {v.id: v for v in self.verses}
        self._index = {v.id: i for i, v in enumerate(self.verses)}

    def previous(self, verse: Verse) -> Verse | None:
        """The preceding passage of the same chapter (verses often continue a sentence)."""
        i = self._index.get(verse.id)
        if not i:
            return None
        prev = self.verses[i - 1]
        same = (prev.text_name, prev.sthana, prev.adhyaya) == (verse.text_name, verse.sthana, verse.adhyaya)
        return prev if same and prev.translation else None

    def evidence(self, verse: Verse) -> list[str]:
        """Texts a claim is checked against; the best score counts. The passage alone, and
        (for verses that continue a sentence) the passage preceded by its predecessor."""
        prev = self.previous(verse)
        return [verse.translation] + ([f"{prev.translation} {verse.translation}"] if prev else [])

    @property
    def searchable(self) -> list[Verse]:
        return [v for v in self.verses if v.translation.strip()]

    @property
    def all_verified(self) -> bool:
        return all(v.verified for v in self.verses)


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(p for p in path.glob("*.jsonl"))
        if not files:
            raise ValueError(f"no *.jsonl corpus files in {path}")
        return files
    return [path]


def apply_reviews(verses: list[Verse], path: Path) -> list[Verse]:
    """Apply the review spreadsheet.

    An expert's `decision`: yes -> verified; fix -> corrected English + verified; wrong -> dropped.
    Without a decision, the team's `team_corrected_english` (scan errors fixed, read against the
    Sanskrit) replaces the displayed text but the passage stays unverified: only an expert
    decision marks it verified. Unknown ids are ignored (the sheet may cover other files).
    """
    import csv

    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    decisions = {r["id"].strip(): r for r in rows if (r.get("decision") or "").strip()}
    team_fixes = {r["id"].strip(): r["team_corrected_english"].strip() for r in rows
                  if (r.get("team_corrected_english") or "").strip()}
    out = []
    for v in verses:
        d = decisions.get(v.id)
        if d is None:
            if v.id in team_fixes:
                v = v.model_copy(update={"translation": team_fixes[v.id]})
            out.append(v)
            continue
        kind = d["decision"].strip().lower()
        if kind == "wrong":
            continue
        if kind == "fix":
            corrected = (d.get("corrected_english") or "").strip()
            if not corrected:
                raise ValueError(f"{path}: {v.id} is marked 'fix' but corrected_english is empty")
            v = v.model_copy(update={"translation": corrected, "verified": True})
        elif kind == "yes":
            v = v.model_copy(update={"verified": True})
        else:
            raise ValueError(f"{path}: {v.id} has unknown decision {kind!r} (use yes, fix or wrong)")
        out.append(v)
    return out


def load_corpus(path: Path, reviews: Path | None = None) -> Corpus:
    verses: list[Verse] = []
    seen: dict[str, str] = {}
    digest = hashlib.sha256()
    files = _files(path)
    for f in files:
        raw = f.read_bytes()
        digest.update(f.name.encode() + b"\0" + raw)
        for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                verse = Verse.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{f}:{lineno}: invalid corpus entry: {exc}") from exc
            if verse.id in seen:
                raise ValueError(f"{f}:{lineno}: duplicate verse id {verse.id!r} (also in {seen[verse.id]})")
            seen[verse.id] = f.name
            verses.append(verse)
    if reviews is not None and reviews.exists():
        digest.update(reviews.read_bytes())  # reviews change the corpus version too
        verses = apply_reviews(verses, reviews)
    return Corpus(verses=verses, version=digest.hexdigest()[:12], files=[f.name for f in files])
