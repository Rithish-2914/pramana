"""API and domain schemas."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["clinical", "study", "public"]
Severity = Literal["block", "warn", "refer", "info"]
ClaimStatus = Literal["supported", "unverified", "invalid_citation", "uncited"]


class PatientContext(BaseModel):
    age: int | None = Field(default=None, ge=0, le=130)
    pregnant: bool = False
    season: str | None = Field(default=None, description="Ritu, e.g. varsha, grishma, hemanta")
    medications: list[str] = Field(default_factory=list, description="Current (incl. allopathic) medicines")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Mode = "clinical"
    patient: PatientContext = Field(default_factory=PatientContext)
    language: Literal["auto", "en", "hi"] = "auto"
    # CPU-only demo: run AyurParam now even when no precomputed answer exists (slow).
    live: bool = False


class Verse(BaseModel):
    """One retrievable unit of the classical corpus, ideally a single verse."""

    id: str
    text_name: str
    sthana: str = ""
    adhyaya: str = ""
    verse: str = ""
    sanskrit: str = ""
    iast: str = ""
    translation: str
    tags: list[str] = Field(default_factory=list)
    source_edition: str = ""
    license: str = ""
    verified: bool = False

    def reference(self) -> str:
        parts = [self.text_name, self.sthana, self.adhyaya, self.verse]
        return " · ".join(p for p in parts if p)

    def context(self) -> str:
        """Book · section · chapter title, e.g. 'Sushruta Samhita · Chikitsa Sthana · Ch. 11: the medical
        treatment of Prameha'. Many passages never name their topic ('Articles of diet: old rice,
        barley…'), so retrieval indexes this context together with the passage text."""
        name = re.sub(r"\s*\((tr\.[^)]*|to verify)\)", "", self.text_name)
        return " · ".join(p for p in [name, self.sthana, self.adhyaya] if p)

    def search_text(self, contextual: bool = False) -> str:
        parts = [self.text_name, self.translation, self.iast, self.sanskrit, " ".join(self.tags)]
        if contextual:
            parts += [self.sthana, self.adhyaya]
        return " ".join(parts)


class Citation(BaseModel):
    number: int
    score: float
    reference: str
    verse: Verse


class Claim(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)
    status: ClaimStatus
    support_score: float = 0.0
    blocked: bool = False
    attributed: bool = False  # citation added post hoc by the verifier, not by the model
    # "generated": written by AyurParam and verified; "quoted": copied verbatim from the passage
    source: Literal["generated", "quoted"] = "generated"


class SafetyAlert(BaseModel):
    rule_id: str
    severity: Severity
    message: str
    source: str = ""
    reviewed: bool = False
    matched: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    claims: list[Claim]
    citations: list[Citation]
    safety_alerts: list[SafetyAlert]
    disclaimer: str
    llm_backend: str
    corpus_version: str
    timings_ms: dict[str, float]
    language: str = "en"
    question_en: str | None = None          # English interpretation of a Hindi question
    answer_translated: str | None = None    # Hindi rendering of the verified English answer
    # Where AyurParam's text came from: "live" (generated for this request), "cached"
    # (generated earlier, re-verified now) or "not_run" (verified quotes only).
    answer_source: Literal["live", "cached", "not_run"] = "not_run"
    generated_by: str | None = None
    generated_at: str | None = None
