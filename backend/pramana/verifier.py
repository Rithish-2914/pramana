"""Claim-level verification of generated answers.

Each sentence is treated as one claim. A claim is shown only when:
  * it carries at least one [cite:ID] tag,
  * every cited ID was actually retrieved (no invented citations), and
  * its content words are sufficiently supported by a cited verse.

The support score is currently lexical overlap. `SupportScorer` is the hook for
an NLI/entailment model (planned), which is a drop-in replacement.
"""

from __future__ import annotations

import re
from typing import Callable, Protocol

from .models import Claim, Verse
from .text import tokenize

CITE_RE = re.compile(r"\[\s*cite\s*:\s*([^\]]+)\]", re.IGNORECASE)
# Split after sentence punctuation, or after a closing citation tag when a new sentence begins.
_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|(?<=\])\s+(?=[A-Zऀ-ॿ])")


_NUM_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_BARE_ID_RE = re.compile(r"\[\s*([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+)\s*\]")


def normalize_citations(text: str, verses: list[Verse]) -> str:
    """Turn the model's citation styles into [cite:ID] tags.

    `[2]` -> the ID of passage 2 in the prompt (an out-of-range number becomes an
    invalid ID so the claim is rejected); a bare `[S-AGNI-01]` -> `[cite:S-AGNI-01]`.
    """

    def from_numbers(m: re.Match) -> str:
        ids = []
        for n in m.group(1).split(","):
            k = int(n)
            ids.append(verses[k - 1].id if 1 <= k <= len(verses) else f"INVALID-{k}")
        return f"[cite:{', '.join(ids)}]"

    text = _NUM_RE.sub(from_numbers, text)
    return _BARE_ID_RE.sub(lambda m: f"[cite:{m.group(1)}]", text)


# ── Deterministic checks that run on top of the NLI score ─────────────────────────────────
# Each was added after a real failure on AyurParam output (pilot evaluation, 2026-11-19):
#   "first three weeks of pregnancy" accepted against "first three months"   -> numbers/units
#   "impotence, blindness, deafness, epilepsy, colic" accepted against a list
#    without deafness, epilepsy or colic                                     -> list items
#   a Hindi sentence scored by the English-only NLI model                     -> language
_NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "hundred": "100", "half": "0.5",
                   "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6",
                   "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10"})
_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+(day|week|month|year|hour|minute)s?\b")


def _numbers_normalised(text: str) -> str:
    return re.sub(r"\b(" + "|".join(_NUM_WORDS) + r")\b", lambda m: _NUM_WORDS[m.group(1)], text.lower())


def numbers_consistent(claim: str, evidence: str) -> bool:
    """Every number (and number + time unit) in the claim must also occur in the evidence."""
    c, e = _numbers_normalised(claim), _numbers_normalised(evidence)
    if not set(_UNIT_RE.findall(c)) <= set(_UNIT_RE.findall(e)):
        return False
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", c)) <= set(re.findall(r"\b\d+(?:\.\d+)?\b", e))


def list_items_consistent(claim: str, evidence: str, min_items: int = 3) -> bool:
    """In an enumeration, every item must share a content word with the evidence."""
    # Only real enumerations (>= 3 comma/semicolon-separated items) are checked; ordinary
    # "x and y" / "x or y" phrasing is left to the NLI model.
    claim = re.sub(r"^\s*(yes|no)\s*,\s*", "", claim, flags=re.I)  # "Yes, it is harmful..." is not a list
    segments = [i for i in re.split(r"[,;]", claim) if i.strip()]
    if len(segments) < 2:
        return True
    # "a, b and c" has one comma but three items: split the last segment on and/or.
    items = segments[:-1] + [i for i in re.split(r"\band\b|\bor\b", segments[-1]) if i.strip()]
    if len(items) < min_items:
        return True
    ev = set(tokenize(evidence))

    def item_ok(item: str) -> bool:
        toks = set(tokenize(item))
        if not toks:
            return True
        # Short items are names ("Kshaava-meha"): every word must be in the passage, so a
        # garbled or invented name fails. Longer items need only share a word.
        return toks <= ev if len(toks) <= 3 else bool(toks & ev)

    return all(item_ok(i) for i in items[1:]) and bool(set(tokenize(items[0])) & ev or not tokenize(items[0]))


def is_english(text: str) -> bool:
    return len(re.findall(r"[ऀ-ॿ]", text)) <= len(re.findall(r"[A-Za-z]", text))


def consistent(claim: str, evidence: str) -> bool:
    return is_english(claim) and numbers_consistent(claim, evidence) and list_items_consistent(claim, evidence)


class SupportScorer(Protocol):
    def score(self, claim: str, evidence: str) -> float: ...


class LexicalOverlapScorer:
    def score(self, claim: str, evidence: str) -> float:
        c = set(tokenize(claim))
        if not c:
            return 0.0
        return len(c & set(tokenize(evidence))) / len(c)


class NLIScorer:
    """Support = P(entailment) from a natural-language-inference cross-encoder.

    The passage is the premise and the claim is the hypothesis. Unlike word overlap, this
    handles paraphrase ("sweet, unctuous foods" vs "sweet liquids, fat-making food") and
    negation ("fish may be taken" does not support "milk with fish is unsafe").
    Loaded lazily; runs on the GPU when available.
    """

    def __init__(self, model_id: str, cache_dir: str | None = None, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, cache_dir=cache_dir, use_safetensors=True).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        try:
            self.entail_idx = next(i for name, i in labels.items() if name.startswith("entail"))
        except StopIteration as exc:
            raise ValueError(f"{model_id} has no entailment label: {labels}") from exc

    def score(self, claim: str, evidence: str) -> float:
        return self.score_batch([(claim, evidence)])[0]

    def score_batch(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        out: list[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            inputs = self.tok([e for _, e in chunk], [c for c, _ in chunk], return_tensors="pt",
                              padding=True, truncation="only_first", max_length=512).to(self.device)
            with self.torch.no_grad():
                probs = self.model(**inputs).logits.softmax(-1)
            out.extend(float(p) for p in probs[:, self.entail_idx])
        return out


def split_claims(text: str) -> list[str]:
    parts = [p.strip() for p in _SPLIT_RE.split(text.strip()) if p.strip()]
    merged: list[str] = []
    for p in parts:
        # A citation that landed after the full stop belongs to the previous sentence.
        if merged and CITE_RE.match(p):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _clean(sentence: str) -> str:
    text = CITE_RE.sub("", sentence)
    # List numbering from the model ("...foods; 2." / "1. Fasting") is not part of the claim.
    text = re.sub(r"[;,]?\s*\b\d{1,2}\.?\s*$", "", text.strip())
    text = re.sub(r"^\s*\d{1,2}[.)]\s+", "", text)
    text = re.sub(r"\s+([.,;:!?।])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


class Verifier:
    """`attribute_uncited`: give an uncited sentence the best-supporting retrieved passage
    (post-hoc attribution) when that support clears the threshold. Such claims are marked
    `attributed=True`. Invented citations are never repaired."""

    def __init__(self, threshold: float = 0.5, scorer: SupportScorer | None = None,
                 attribute_uncited: bool = False, min_content_words: int = 4,
                 evidence: Callable[[Verse], list[str]] | None = None) -> None:
        self.threshold = threshold
        self.scorer = scorer or LexicalOverlapScorer()
        self.attribute_uncited = attribute_uncited
        # Maps a cited verse to the texts it is checked against; the best score counts.
        self.evidence = evidence or (lambda v: [v.translation])
        # Fragments like "The causes of Prameha include: 1." carry no checkable claim.
        self.min_content_words = min_content_words

    def _support(self, text: str, verse: Verse) -> float:
        cache = getattr(self, "_cache", {})
        return max((cache[(text, e)] if (text, e) in cache else self.scorer.score(text, e))
                   if consistent(text, e) else 0.0
                   for e in self.evidence(verse))

    def _prefetch(self, texts: list[str], verses: list[Verse]) -> None:
        """Score every (claim, evidence) pair the verification may need in one batched call."""
        self._cache = {}
        batch = getattr(self.scorer, "score_batch", None)
        if batch is None:
            return
        pairs = list(dict.fromkeys((t, e) for t in texts for v in verses for e in self.evidence(v)))
        if pairs:
            self._cache = dict(zip(pairs, batch(pairs)))

    def _substantial(self, text: str) -> bool:
        # A sentence ending in ":" introduces a list; it states nothing checkable itself
        # (real output: "Here's a list of items that are generally considered contraindicated:").
        if text.rstrip().endswith(":"):
            return False
        words = [t for t in tokenize(text) if not t.isdigit()]
        return len(words) >= self.min_content_words

    def _attribute(self, text: str, retrieved: dict[str, Verse]) -> Claim:
        if not self._substantial(text):
            return Claim(text=text, status="uncited")
        best_id, best = None, 0.0
        for vid, v in retrieved.items():
            sc = self._support(text, v)
            if sc > best:
                best_id, best = vid, sc
        if best_id is not None and best >= self.threshold:
            return Claim(text=text, citations=[best_id], status="supported",
                         support_score=round(best, 3), attributed=True)
        return Claim(text=text, status="uncited", support_score=round(best, 3))

    def verify(self, answer: str, retrieved: dict[str, Verse]) -> list[Claim]:
        claims: list[Claim] = []
        sentences = split_claims(answer)
        self._prefetch([t for t in (_clean(s) for s in sentences) if t and self._substantial(t)],
                       list(retrieved.values()))
        for sentence in sentences:
            ids = [i.strip() for m in CITE_RE.findall(sentence) for i in m.split(",") if i.strip()]
            text = _clean(sentence)
            if not text:
                continue
            if not ids:
                claims.append(self._attribute(text, retrieved) if self.attribute_uncited
                              else Claim(text=text, status="uncited"))
                continue
            if any(i not in retrieved for i in ids):
                claims.append(Claim(text=text, citations=ids, status="invalid_citation"))
                continue
            score = max(self._support(text, retrieved[i]) for i in ids)
            status = "supported" if score >= self.threshold and self._substantial(text) else "unverified"
            claims.append(Claim(text=text, citations=ids, status=status, support_score=round(score, 3)))
        return claims
