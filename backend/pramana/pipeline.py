"""End-to-end query pipeline: retrieve -> generate -> verify -> safety -> respond."""

from __future__ import annotations

import re
import time

from .config import Settings
from .corpus import Corpus, load_corpus
from .llm import LLM, build_llm
from .models import Claim, Citation, QueryRequest, QueryResponse
from .prompts import question_block, system_prompt
from .retriever import BM25Retriever
from .safety import SafetyGuard, load_rules
from .language import NLLBTranslator, NoTranslator, detect_language
from .verifier import LexicalOverlapScorer, NLIScorer, SupportScorer, Verifier, normalize_citations


def _have_transformers() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def build_retriever(s: Settings, corpus: Corpus):
    bm25 = BM25Retriever(corpus.searchable, contextual=s.contextual_index, expand=s.query_expansion)
    kind = s.retriever
    if kind == "auto":
        kind = "hybrid" if _have_transformers() else "bm25"
    if kind == "bm25":
        return bm25
    if kind == "hybrid":
        from .dense import DenseRetriever, HybridRetriever

        dense = DenseRetriever(corpus.searchable, s.embed_model_id, cache_dir=s.model_cache_dir,
                               index_dir=s.model_cache_dir.parent / "index", contextual=s.contextual_index)
        return HybridRetriever(bm25, dense, bm25_min=s.min_retrieval_score, dense_min=s.dense_min_score,
                               dense_weight=s.dense_weight, dense_soft_min=s.dense_soft_min_score,
                               bm25_support=s.bm25_support_score)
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
NOT_FOUND_HI = "अनुक्रमित शास्त्रीय ग्रंथों में यह नहीं मिला।"
NOT_GENERATED = ("No sentence from the passages answered this directly, and AyurParam was not run for this question "
                 "on the CPU-only demo (choose \"Ask AyurParam live\" to run it; it is slow). "
                 "The most relevant passages are listed below.")
SYSTEM_MESSAGES_HI = {
    "not_generated": "इस प्रश्न के लिए AyurParam नहीं चलाया गया। सबसे प्रासंगिक मूल अंश नीचे दिए गए हैं।",
    "low_retrieval_confidence": NOT_FOUND_HI,
    "no_verified_claims": "AyurParam के उत्तर की पुष्टि शास्त्रीय ग्रंथों से नहीं हो सकी, इसलिए वह नहीं दिखाया गया। "
                          "सबसे प्रासंगिक मूल अंश नीचे दिए गए हैं।",
    "blocked_by_safety": "सुरक्षा नियमों के कारण यह सुझाव रोक दिया गया है। कृपया किसी योग्य वैद्य से परामर्श करें।",
    "red_flag": "इन लक्षणों में तुरंत चिकित्सा सहायता आवश्यक है। कृपया अभी डॉक्टर या आपातकालीन सेवा से संपर्क करें।",
}


class Pipeline:
    def __init__(self, settings: Settings, llm: LLM | None = None) -> None:
        self.s = settings
        self.corpus: Corpus = load_corpus(settings.corpus_path, reviews=settings.review_path)
        self.retriever = build_retriever(settings, self.corpus)
        self.retriever_name = type(self.retriever).__name__
        from .extract import CrossEncoderRanker, QuoteSelector

        ranker = settings.quote_ranker
        if ranker == "auto":
            ranker = "cross" if _have_transformers() else "e5"
        reranker = (CrossEncoderRanker(settings.quote_reranker_id, cache_dir=str(settings.model_cache_dir))
                    if ranker == "cross" else None)
        self.quotes = QuoteSelector(getattr(self.retriever, "dense", None), min_similarity=settings.quote_min_similarity,
                                    reranker=reranker, min_rerank=settings.quote_min_rerank,
                                    second_margin=settings.quote_second_margin)
        scorer, threshold = build_scorer(settings)
        self.scorer_name = type(scorer).__name__
        self.verifier = Verifier(threshold=threshold, scorer=scorer,
                                 attribute_uncited=settings.attribute_uncited,
                                 evidence=self.corpus.evidence)
        self.safety = SafetyGuard(load_rules(settings.safety_rules_path))
        self.llm = llm or build_llm(settings)
        from .answer_cache import AnswerCache

        self.cache = (AnswerCache(settings.answer_cache_path)
                      if settings.generation == "cache_first" or settings.answer_cache_write else None)
        self.translator = (NLLBTranslator(cache_dir=str(settings.model_cache_dir))
                           if settings.translator == "nllb" and _have_transformers() else NoTranslator())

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

    def _generate(self, req: QueryRequest, verses: list) -> tuple[str, dict]:
        """AyurParam's answer with citations as passage IDs, plus where it came from.

        With GENERATION=cache_first (the CPU-only hosted demo) a precomputed answer is reused;
        without one, AyurParam runs only if the visitor asked for a live run."""
        qb = question_block(req)
        max_new = None
        if self.s.generation == "cache_first":
            hit = self.cache.get(req.mode, qb) if self.cache is not None else None
            if hit is not None:
                return hit["text"], {"answer_source": "cached", "generated_by": hit.get("generated_by"),
                                     "generated_at": hit.get("generated_at")}
            if not req.live:
                return "NOT_FOUND", {"answer_source": "not_run"}
            max_new = self.s.live_max_new_tokens
            verses = verses[: self.s.live_passages]
        text = normalize_citations(self._model_text(req, verses, max_new), verses)
        if self.s.answer_cache_write and self.cache is not None:
            self.cache.put(req.mode, qb, text, [v.id for v in verses], self.llm.name)
        return text, {"answer_source": "live", "generated_by": self.llm.name}

    def _model_text(self, req: QueryRequest, verses: list, max_new_tokens: int | None) -> str:
        """`single`: one answer over all passages. `per_passage`: AyurParam answers from one
        passage at a time with a short budget; each mini-answer is cited to its passage and
        still goes through verification. A 2.9B model given one short context restates it
        far more often than it improvises."""
        if self.s.generation_mode != "per_passage":
            return self.llm.generate(system_prompt(req), question_block(req), verses, max_new_tokens=max_new_tokens)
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

    def _checked_hindi(self, english: str) -> str | None:
        """Translate a verified English claim to Hindi, then translate it back and require the
        NLI model to confirm the round trip still says the same thing. None if it doesn't."""
        hindi = self.translator.translate(english, "hi")
        if hindi is None:
            return None
        back = self.translator.translate(hindi, "en")
        if back is None or self.verifier.scorer.score(back, english) < self.verifier.threshold:
            return None
        return hindi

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
        # If translation failed, the Hindi question is still searched (multilingual retrieval);
        # any Hindi generated text then fails verification and passages are shown instead.
        resp = self._run(req.model_copy(update={"question": question_en or req.question, "language": "en"}))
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
            parts = [(self._checked_hindi(c.text), c) for c in shown]
            # All-or-nothing: a partial Hindi answer could misrepresent the verified English one.
            answer_hi = None if any(h is None for h, _ in parts) else " ".join(
                h + " " + "".join(f"[{number[i]}]" for i in c.citations if i in number) for h, c in parts).strip()
        else:
            # System messages use fixed Hindi text: machine translation turned
            # "verified against the texts" into "verified opposite (विपरीत) the texts".
            answer_hi = SYSTEM_MESSAGES_HI.get(resp.abstain_reason or "", NOT_FOUND_HI)
        timings = dict(resp.timings_ms, translate=round(translate_ms + (time.perf_counter() - t0) * 1000, 1))
        return resp.model_copy(update={"language": "hi", "question_en": question_en, "answer_translated": answer_hi,
                                       "safety_alerts": alerts, "timings_ms": timings})

    def _quotes(self, req: QueryRequest, verses: list) -> list[Claim]:
        """Verbatim key sentences from the retrieved passages (not in public mode, where only
        general lifestyle guidance is allowed and a quoted treatment could read as a prescription)."""
        if not self.s.quotes_enabled or req.mode == "public":
            return []
        picked = self.quotes.select(req.question, verses[: self.s.quote_passages], k=self.s.quote_count)
        return [Claim(text=s, citations=[v.id], status="supported", support_score=sc, source="quoted")
                for s, v, sc in picked]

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
        raw, gen = self._generate(req, verses)
        t["generate"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        claims = [] if raw.strip().upper().startswith("NOT_FOUND") else self.verifier.verify(
            raw, {v.id: v for v in verses})
        claims += self._quotes(req, verses)
        a_alerts = self.safety.check_claims(req, claims)   # quotes are safety-checked too
        t["verify_and_safety"] = (time.perf_counter() - t0) * 1000

        shown = [c for c in claims if c.status == "supported" and not c.blocked]
        # Number sources 1..n in order of first use in the visible answer.
        number: dict[str, int] = {}
        for c in shown:
            for i in c.citations:
                number.setdefault(i, len(number) + 1)
        answer = " ".join((f"“{c.text}” " if c.source == "quoted" else f"{c.text} ")
                          + "".join(f"[{number[i]}]" for i in c.citations) for c in shown).strip()
        scores = {v.id: s for v, s in hits}
        by_id = {v.id: v for v in verses}
        citations = [
            Citation(number=n, score=round(scores[i], 3), reference=by_id[i].reference(), verse=by_id[i])
            for i, n in number.items()
        ]

        abstained = not shown
        reason = None
        if abstained:
            reason = ("blocked_by_safety" if any(c.blocked for c in claims)
                      else "not_generated" if gen["answer_source"] == "not_run" else "no_verified_claims")
            # The model's text failed verification, but retrieval found relevant passages:
            # show those (the classical text itself) instead of a bare "not found".
            citations = [Citation(number=i, score=round(s, 3), reference=v.reference(), verse=v)
                         for i, (v, s) in enumerate(hits[:3], start=1)]
        t["total"] = (time.perf_counter() - start) * 1000
        if abstained and citations:
            answer = (NOT_GENERATED if reason == "not_generated" else
                      "The suggestions for this question were withheld by the safety rules for this patient "
                      "(see the safety notes). The most relevant passages are listed below."
                      if reason == "blocked_by_safety" else
                      "AyurParam's answer could not be verified against the classical texts, so it is not shown. "
                      "The most relevant passages are listed below.")
        return self._respond(
            req, t, **gen,
            answer=answer or NOT_FOUND,
            abstained=abstained,
            abstain_reason=reason,
            claims=claims,
            citations=citations,
            safety_alerts=q_alerts + a_alerts,
        )
