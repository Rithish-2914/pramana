"""End-to-end query pipeline: retrieve -> generate -> verify -> safety -> respond."""

from __future__ import annotations

import re
import time

from .config import Settings
from .corpus import Corpus, load_corpus
from .llm import LLM, build_llm
from .models import Citation, QueryRequest, QueryResponse
from .prompts import question_block, system_prompt
from .retriever import BM25Retriever
from .safety import SafetyGuard, load_rules
from .language import Translator, detect_language
from .verifier import LexicalOverlapScorer, NLIScorer, SupportScorer, Verifier, normalize_citations


def _have_transformers() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def build_retriever(s: Settings, corpus: Corpus):
    bm25 = BM25Retriever(corpus.searchable)
    kind = s.retriever
    if kind == "auto":
        kind = "hybrid" if _have_transformers() else "bm25"
    if kind == "bm25":
        return bm25
    if kind == "hybrid":
        from .dense import DenseRetriever, HybridRetriever

        dense = DenseRetriever(corpus.searchable, s.embed_model_id, cache_dir=s.model_cache_dir,
                               index_dir=s.model_cache_dir.parent / "index")
        return HybridRetriever(bm25, dense, bm25_min=s.min_retrieval_score, dense_min=s.dense_min_score)
    raise ValueError(f"Unknown RETRIEVER {s.retriever!r} (expected auto, hybrid or bm25)")


def build_scorer(s: Settings) -> tuple[SupportScorer, float]:
    """NLI (meaning-based) support checking when available; word overlap otherwise."""
    kind = s.support_scorer
    if kind == "auto":
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            kind = "nli"
        except ImportError:
            kind = "lexical"
    if kind == "nli":
        return NLIScorer(s.nli_model_id, cache_dir=str(s.model_cache_dir)), s.nli_threshold
    if kind == "lexical":
        return LexicalOverlapScorer(), s.support_threshold
    raise ValueError(f"Unknown SUPPORT_SCORER {s.support_scorer!r} (expected auto, nli or lexical)")

DISCLAIMERS = {
    "clinical": "Decision support for qualified practitioners only. Verify every citation and apply clinical judgement.",
    "study": "For academic study. Always read the cited passage in its full context.",
    "public": "General wellness information only, not medical advice. Consult a qualified Vaidya or doctor before any treatment.",
}

NOT_FOUND = "Not found in the indexed classical texts."


class Pipeline:
    def __init__(self, settings: Settings, llm: LLM | None = None) -> None:
        self.s = settings
        self.corpus: Corpus = load_corpus(settings.corpus_path, reviews=settings.review_path)
        self.retriever = build_retriever(settings, self.corpus)
        self.retriever_name = type(self.retriever).__name__
        scorer, threshold = build_scorer(settings)
        self.scorer_name = type(scorer).__name__
        self.verifier = Verifier(threshold=threshold, scorer=scorer,
                                 attribute_uncited=settings.attribute_uncited,
                                 evidence=self.corpus.evidence)
        self.safety = SafetyGuard(load_rules(settings.safety_rules_path))
        self.llm = llm or build_llm(settings)
        self.translator = Translator(self.llm)

    def _respond(self, req: QueryRequest, t: dict[str, float], **kw) -> QueryResponse:
        kw.setdefault("claims", [])
        kw.setdefault("citations", [])
        kw.setdefault("safety_alerts", [])
        return QueryResponse(
            disclaimer=DISCLAIMERS[req.mode],
            llm_backend=self.llm.name,
            corpus_version=self.corpus.version,
            timings_ms={k: round(v, 1) for k, v in t.items()},
            **kw,
        )

    def _generate(self, req: QueryRequest, verses: list) -> str:
        """`single`: one answer over all passages. `per_passage`: AyurParam answers from one
        passage at a time with a short budget; each mini-answer is cited to its passage and
        still goes through verification. A 2.9B model given one short context restates it
        far more often than it improvises."""
        if self.s.generation_mode != "per_passage":
            return self.llm.generate(system_prompt(req), question_block(req), verses)
        parts = []
        for v in verses[: self.s.per_passage_count]:
            out = self.llm.generate(system_prompt(req), question_block(req), [v],
                                    max_new_tokens=self.s.per_passage_tokens).strip()
            if not out or out.upper().startswith("NOT_FOUND"):
                continue
            # Every sentence of this mini-answer can only have come from passage v.
            out = re.sub(r"\[\s*[\w ,:-]*\]", "", out)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", out) if s.strip()]
            parts.extend(f"{s.rstrip('.!?।')} [cite:{v.id}]." for s in sentences)
        return " ".join(parts) or "NOT_FOUND"

    def run(self, req: QueryRequest) -> QueryResponse:
        """Answer in the question's language. Hindi questions are translated to English,
        answered and verified in English, and only the verified answer is translated back."""
        lang = req.language if req.language != "auto" else detect_language(req.question)
        if lang != "hi":
            return self._run(req)
        t0 = time.perf_counter()
        question_en = self.translator.translate(req.question, "en")
        translate_ms = (time.perf_counter() - t0) * 1000
        # Red flags are also checked on the original Hindi text (Hindi trigger phrases).
        hindi_alerts = [a for a in self.safety.check_question(req) if a.severity == "refer"]
        resp = self._run(req.model_copy(update={"question": question_en, "language": "en"}))
        if hindi_alerts and req.mode == "public" and resp.abstain_reason != "red_flag":
            resp = self._respond(req, {"total": translate_ms}, answer="These symptoms need urgent medical "
                                 "attention. Please contact a doctor or emergency services now.",
                                 abstained=True, abstain_reason="red_flag", safety_alerts=hindi_alerts)
        known = {a.rule_id for a in resp.safety_alerts}
        alerts = resp.safety_alerts + [a for a in hindi_alerts if a.rule_id not in known]
        t0 = time.perf_counter()
        shown = [c for c in resp.claims if c.status == "supported" and not c.blocked]
        if shown:
            number = {c.verse.id: c.number for c in resp.citations}
            answer_hi = " ".join(
                self.translator.translate(c.text, "hi") + " " + "".join(f"[{number[i]}]" for i in c.citations if i in number)
                for c in shown).strip()
        else:
            answer_hi = self.translator.translate(resp.answer, "hi")
        timings = dict(resp.timings_ms, translate=round(translate_ms + (time.perf_counter() - t0) * 1000, 1))
        return resp.model_copy(update={"language": "hi", "question_en": question_en, "answer_translated": answer_hi,
                                       "safety_alerts": alerts, "timings_ms": timings})

    def _run(self, req: QueryRequest) -> QueryResponse:
        t: dict[str, float] = {}
        start = time.perf_counter()

        q_alerts = self.safety.check_question(req)
        if req.mode == "public" and any(a.severity == "refer" for a in q_alerts):
            t["total"] = (time.perf_counter() - start) * 1000
            return self._respond(
                req, t, answer="These symptoms need urgent medical attention. Please contact a doctor or emergency services now.",
                abstained=True, abstain_reason="red_flag", safety_alerts=q_alerts,
            )

        t0 = time.perf_counter()
        result = self.retriever.retrieve(req.question, self.s.top_k, min_score=self.s.min_retrieval_score) \
            if isinstance(self.retriever, BM25Retriever) else self.retriever.retrieve(req.question, self.s.top_k)
        hits = result.hits
        t["retrieve"] = (time.perf_counter() - t0) * 1000

        if not hits or not result.confident:
            t["total"] = (time.perf_counter() - start) * 1000
            return self._respond(req, t, answer=NOT_FOUND, abstained=True,
                                 abstain_reason="low_retrieval_confidence", safety_alerts=q_alerts)

        floor = hits[0][1] * self.s.relative_score_cutoff
        hits = [(v, s) for v, s in hits if s >= floor]
        verses = [v for v, _ in hits]
        t0 = time.perf_counter()
        raw = self._generate(req, verses)
        t["generate"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        claims = [] if raw.strip().upper().startswith("NOT_FOUND") else self.verifier.verify(
            normalize_citations(raw, verses), {v.id: v for v in verses})
        a_alerts = self.safety.check_claims(req, claims)
        t["verify_and_safety"] = (time.perf_counter() - t0) * 1000

        shown = [c for c in claims if c.status == "supported" and not c.blocked]
        # Number sources 1..n in order of first use in the visible answer.
        number: dict[str, int] = {}
        for c in shown:
            for i in c.citations:
                number.setdefault(i, len(number) + 1)
        answer = " ".join(f"{c.text} " + "".join(f"[{number[i]}]" for i in c.citations) for c in shown).strip()
        scores = {v.id: s for v, s in hits}
        by_id = {v.id: v for v in verses}
        citations = [
            Citation(number=n, score=round(scores[i], 3), reference=by_id[i].reference(), verse=by_id[i])
            for i, n in number.items()
        ]

        abstained = not shown
        reason = None
        if abstained:
            reason = "blocked_by_safety" if any(c.blocked for c in claims) else "no_verified_claims"
            # The model's text failed verification, but retrieval found relevant passages:
            # show those (the classical text itself) instead of a bare "not found".
            citations = [Citation(number=i, score=round(s, 3), reference=v.reference(), verse=v)
                         for i, (v, s) in enumerate(hits[:3], start=1)]
        t["total"] = (time.perf_counter() - start) * 1000
        if abstained and citations:
            answer = ("AyurParam's answer could not be verified against the classical texts, so it is not shown. "
                      "The most relevant passages are listed below.")
        return self._respond(
            req, t,
            answer=answer or NOT_FOUND,
            abstained=abstained,
            abstain_reason=reason,
            claims=claims,
            citations=citations,
            safety_alerts=q_alerts + a_alerts,
        )
