"""Deterministic Safety Guard.

Rules live in data/safety_rules.yaml and are curated and signed off by the team's
Ayurveda member. The LLM cannot override them: a `block` rule removes matching
claims from the answer, and a `refer` rule on the question stops public-mode answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .models import Claim, QueryRequest, SafetyAlert
from .text import fold

SEVERITIES = {"block", "warn", "refer", "info"}


def mentions(text: str, term: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(fold(term)), fold(text)) is not None


@dataclass
class Rule:
    id: str
    severity: str
    message: str
    triggers: list[str]
    scope: str = "answer"  # "answer" (question + claims) or "question" only
    pregnant: bool | None = None
    min_age: int | None = None
    max_age: int | None = None
    seasons: list[str] = field(default_factory=list)
    medications_any: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    source: str = ""
    reviewed_by: str | None = None
    # Each combo fires only when ALL its parts appear in the same text; a part may list
    # alternatives with "|", e.g. ["fish|matsya", "milk|payas"].
    combos: list[list[str]] = field(default_factory=list)

    def context_matches(self, req: QueryRequest) -> bool:
        p = req.patient
        if self.pregnant is not None and p.pregnant != self.pregnant:
            return False
        if self.min_age is not None and (p.age is None or p.age < self.min_age):
            return False
        if self.max_age is not None and (p.age is None or p.age > self.max_age):
            return False
        if self.seasons and (not p.season or p.season.strip().lower() not in self.seasons):
            return False
        if self.medications_any and not any(mentions(med, m) for med in p.medications for m in self.medications_any):
            return False
        if self.modes and req.mode not in self.modes:
            return False
        return True

    def hits(self, text: str) -> list[str]:
        found = [t for t in self.triggers if mentions(text, t)]
        for combo in self.combos:
            parts = [next((alt for alt in part.split("|") if mentions(text, alt)), None) for part in combo]
            if all(parts):
                found.append(" + ".join(parts))
        return found

    def alert(self, matched: list[str]) -> SafetyAlert:
        return SafetyAlert(
            rule_id=self.id,
            severity=self.severity,  # type: ignore[arg-type]
            message=self.message,
            source=self.source,
            reviewed=bool(self.reviewed_by),
            matched=sorted(set(matched)),
        )


def load_rules(path: Path) -> list[Rule]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules: list[Rule] = []
    for item in data.get("rules", []):
        when = item.get("when", {}) or {}
        rule = Rule(
            id=item["id"],
            severity=item["severity"],
            message=item["message"].strip(),
            triggers=item.get("triggers", []),
            scope=item.get("scope", "answer"),
            pregnant=when.get("pregnant"),
            min_age=when.get("min_age"),
            max_age=when.get("max_age"),
            seasons=[s.lower() for s in when.get("seasons", [])],
            medications_any=when.get("medications_any", []),
            modes=when.get("modes", []),
            source=item.get("source", ""),
            reviewed_by=item.get("reviewed_by"),
            combos=item.get("combos", []),
        )
        if rule.severity not in SEVERITIES:
            raise ValueError(f"rule {rule.id}: severity must be one of {sorted(SEVERITIES)}")
        if rule.scope not in {"answer", "question"}:
            raise ValueError(f"rule {rule.id}: scope must be 'answer' or 'question'")
        if not rule.triggers and not rule.combos:
            raise ValueError(f"rule {rule.id}: needs at least one trigger or combo")
        rules.append(rule)
    return rules


class SafetyGuard:
    def __init__(self, rules: list[Rule]) -> None:
        self.rules = rules

    @property
    def unreviewed_count(self) -> int:
        return sum(1 for r in self.rules if not r.reviewed_by)

    def check_question(self, req: QueryRequest) -> list[SafetyAlert]:
        alerts = []
        for r in self.rules:
            if r.scope == "question" and r.context_matches(req):
                matched = r.hits(req.question)
                if matched:
                    alerts.append(r.alert(matched))
        return alerts

    def check_claims(self, req: QueryRequest, claims: list[Claim]) -> list[SafetyAlert]:
        """Return alerts and mark claims removed by `block` rules (mutates claims)."""
        alerts = []
        for r in self.rules:
            if r.scope != "answer" or not r.context_matches(req):
                continue
            matched = r.hits(req.question)
            for c in claims:
                h = r.hits(c.text)
                if h:
                    matched.extend(h)
                    if r.severity == "block":
                        c.blocked = True
            if matched:
                alerts.append(r.alert(matched))
        return alerts
