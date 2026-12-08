"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"
LOCAL_MODEL_DIR = ROOT / "models" / "AyurParam"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal KEY=VALUE loader. Real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM backend: "mock" (no GPU, for development/tests), "transformers", or "ollama".
    llm_backend: str = "mock"
    ayurparam_model_id: str = "bharatgenai/AyurParam"
    ayurparam_load_4bit: bool = True
    # AyurParam's native context-QA format from the model card. Instructions ({system}) are
    # deliberately left out: the 2.9B model echoes them back instead of following them, so
    # grounding is enforced by the verifier and safety guard rather than by prompting.
    ayurparam_prompt_format: str = "<context> {context} <user> {question} <assistant>"
    ayurparam_max_context: int = 2048
    ayurparam_use_cache: bool = True
    model_cache_dir: Path = ROOT / "models" / "hf"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "ayurparam"
    max_new_tokens: int = 256
    # dtype for AyurParam when no GPU is present. bfloat16 halves memory (5.8 vs 11.5 GB) and was
    # faster than float32 on 2 CPU threads (1.1 vs 0.83 tokens/s, measured 2026-11-27).
    ayurparam_cpu_dtype: str = "bfloat16"

    # "always": run AyurParam for every answerable question (GPU machines).
    # "cache_first": the free CPU-only hosted demo. AyurParam answers generated earlier on a GPU
    # are reused (and re-verified live); other questions get verified quotes only, unless the
    # visitor asks for a live AyurParam run, which is slow on a CPU.
    generation: str = "always"
    answer_cache_path: Path = DATA_DIR / "answer_cache" / "ayurparam_answers.jsonl"
    # Record every AyurParam generation into the cache (scripts/precompute_answers.py).
    answer_cache_write: bool = False
    # Token budget for a live run on the CPU demo (~1 token/s on 2 vCPUs).
    live_max_new_tokens: int = 96
    # ...and only the top passages: reading a full ~1,900-token prompt alone takes minutes on 2 CPUs.
    live_passages: int = 2

    # A JSONL file or a directory of them. Tests use data/sample/sample_verses.jsonl.
    corpus_path: Path = DATA_DIR / "corpus"
    # The Ayurveda lead's yes/fix/wrong decisions (scripts/export_review_sheet.py).
    review_path: Path = DATA_DIR / "review" / "review_sheet.csv"
    safety_rules_path: Path = DATA_DIR / "safety_rules.yaml"

    top_k: int = 5
    # Below this BM25 score for the best hit, the system abstains instead of answering.
    min_retrieval_score: float = 2.0
    # "single" (all passages at once) or "per_passage" (one passage at a time). Measured on the
    # pilot set: per_passage answered fewer questions (0.48 vs 0.52) and was 6x slower, so single.
    generation_mode: str = "single"
    # "nllb" (facebook/nllb-200-distilled-600M, hi<->en on the CPU) or "none".
    translator: str = "nllb"
    # Extractive answers: verbatim sentences from the top passages, ranked by similarity to the question.
    quotes_enabled: bool = True
    quote_count: int = 2
    quote_passages: int = 3
    quote_min_similarity: float = 0.85
    # How quotes are ranked: "cross" (a cross-encoder reading question and sentence together,
    # combined with e5 similarity), "e5" (e5 similarity only, the earlier method), or "auto"
    # (cross when available). Read by hand on the 31 normal pilot questions, 25 of 34 quotes answered
    # the question with cross + e5 over sentences and pairs, against 27 of 53 with e5 alone.
    quote_ranker: str = "auto"
    quote_reranker_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    quote_min_rerank: float = -5.0
    # A second quote is shown only if its combined score is within this margin of the first.
    quote_second_margin: float = 0.5
    per_passage_count: int = 3
    per_passage_tokens: int = 96
    # "hybrid" (BM25 + multilingual dense, fused), "bm25", or "auto" (hybrid if transformers is installed).
    retriever: str = "auto"
    embed_model_id: str = "intfloat/multilingual-e5-small"
    # Index each passage with its section + chapter title; expand question words with the
    # texts' own terms; weight of the dense ranking in rank fusion (BM25 = 1). scripts/eval_retrieval.py
    contextual_index: bool = True
    query_expansion: bool = False  # measured: hurt recall (0.972 -> 0.917) on the pilot set
    dense_weight: float = 1.0
    # Cosine similarity of the best dense hit needed to answer (calibrated on the pilot gold set:
    # on-topic >= 0.856, out-of-scope <= 0.847).
    dense_min_score: float = 0.85
    # ...or a moderately high dense score backed by real keyword evidence (contextual index;
    # pilot set: on-topic dense >= 0.836 with BM25 >= 9.05, out-of-scope BM25 <= 7.8).
    dense_soft_min_score: float = 0.83
    bm25_support_score: float = 8.5
    # Drop passages scoring below this fraction of the best hit (keeps off-topic text out of context).
    relative_score_cutoff: float = 0.5
    # Fraction of a claim's content words that must appear in a cited verse.
    support_threshold: float = 0.5
    # "nli" (meaning-based), "lexical" (word overlap) or "auto" (nli if transformers is installed).
    support_scorer: str = "auto"
    # Chosen with scripts/eval_nli.py on 20 labelled real claim/passage pairs: 19/20 and zero
    # false accepts (xsmall 18/20, base 18/20; word overlap 14/20 and accepted contradictions
    # such as "hot honey is beneficial for a person suffering from heat").
    nli_model_id: str = "cross-encoder/nli-deberta-v3-small"
    # 0.8 let through fluent but wrong AyurParam claims scoring 0.91-0.97 (e.g. honey + ghee
    # incompatible "because of opposing qualities"; the text says by dose). On 27 labelled pairs
    # (15 real AyurParam claims) 0.98 has the same accuracy as 0.8 (23/27) with 0 false accepts
    # instead of 3. Rejected true claims are covered by the verbatim quotes.
    nli_threshold: float = 0.98
    # Attach the best-supporting passage to sentences the model left uncited.
    attribute_uncited: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        d = cls()
        # Prefer the locally downloaded, checksum-verified weights when present.
        default_model = str(LOCAL_MODEL_DIR) if (LOCAL_MODEL_DIR / "config.json").exists() else d.ayurparam_model_id
        return cls(
            llm_backend=_env("LLM_BACKEND", d.llm_backend).lower(),
            ayurparam_model_id=_env("AYURPARAM_MODEL_ID", default_model),
            ayurparam_load_4bit=_env_bool("AYURPARAM_LOAD_4BIT", d.ayurparam_load_4bit),
            ayurparam_prompt_format=os.getenv("AYURPARAM_PROMPT_FORMAT", d.ayurparam_prompt_format),
            ayurparam_max_context=int(_env("AYURPARAM_MAX_CONTEXT", str(d.ayurparam_max_context))),
            ayurparam_use_cache=_env_bool("AYURPARAM_USE_CACHE", d.ayurparam_use_cache),
            model_cache_dir=Path(_env("MODEL_CACHE_DIR", str(d.model_cache_dir))),
            ollama_url=_env("OLLAMA_URL", d.ollama_url),
            ollama_model=_env("OLLAMA_MODEL", d.ollama_model),
            max_new_tokens=int(_env("MAX_NEW_TOKENS", str(d.max_new_tokens))),
            ayurparam_cpu_dtype=_env("AYURPARAM_CPU_DTYPE", d.ayurparam_cpu_dtype).lower(),
            generation=_env("GENERATION", d.generation).lower(),
            answer_cache_path=Path(_env("ANSWER_CACHE_PATH", str(d.answer_cache_path))),
            answer_cache_write=_env_bool("ANSWER_CACHE_WRITE", d.answer_cache_write),
            live_max_new_tokens=int(_env("LIVE_MAX_NEW_TOKENS", str(d.live_max_new_tokens))),
            live_passages=int(_env("LIVE_PASSAGES", str(d.live_passages))),
            corpus_path=Path(_env("CORPUS_PATH", str(d.corpus_path))),
            review_path=Path(_env("REVIEW_PATH", str(d.review_path))),
            safety_rules_path=Path(_env("SAFETY_RULES_PATH", str(d.safety_rules_path))),
            top_k=int(_env("TOP_K", str(d.top_k))),
            min_retrieval_score=float(_env("MIN_RETRIEVAL_SCORE", str(d.min_retrieval_score))),
            relative_score_cutoff=float(_env("RELATIVE_SCORE_CUTOFF", str(d.relative_score_cutoff))),
            retriever=_env("RETRIEVER", d.retriever).lower(),
            generation_mode=_env("GENERATION_MODE", d.generation_mode).lower(),
            translator=_env("TRANSLATOR", d.translator).lower(),
            quotes_enabled=_env_bool("QUOTES_ENABLED", d.quotes_enabled),
            quote_count=int(_env("QUOTE_COUNT", str(d.quote_count))),
            quote_passages=int(_env("QUOTE_PASSAGES", str(d.quote_passages))),
            quote_min_similarity=float(_env("QUOTE_MIN_SIMILARITY", str(d.quote_min_similarity))),
            quote_ranker=_env("QUOTE_RANKER", d.quote_ranker).lower(),
            quote_reranker_id=_env("QUOTE_RERANKER_ID", d.quote_reranker_id),
            quote_min_rerank=float(_env("QUOTE_MIN_RERANK", str(d.quote_min_rerank))),
            quote_second_margin=float(_env("QUOTE_SECOND_MARGIN", str(d.quote_second_margin))),
            per_passage_count=int(_env("PER_PASSAGE_COUNT", str(d.per_passage_count))),
            per_passage_tokens=int(_env("PER_PASSAGE_TOKENS", str(d.per_passage_tokens))),
            embed_model_id=_env("EMBED_MODEL_ID", d.embed_model_id),
            contextual_index=_env_bool("CONTEXTUAL_INDEX", d.contextual_index),
            query_expansion=_env_bool("QUERY_EXPANSION", d.query_expansion),
            dense_weight=float(_env("DENSE_WEIGHT", str(d.dense_weight))),
            dense_min_score=float(_env("DENSE_MIN_SCORE", str(d.dense_min_score))),
            dense_soft_min_score=float(_env("DENSE_SOFT_MIN_SCORE", str(d.dense_soft_min_score))),
            bm25_support_score=float(_env("BM25_SUPPORT_SCORE", str(d.bm25_support_score))),
            support_threshold=float(_env("SUPPORT_THRESHOLD", str(d.support_threshold))),
            attribute_uncited=_env_bool("ATTRIBUTE_UNCITED", d.attribute_uncited),
            support_scorer=_env("SUPPORT_SCORER", d.support_scorer).lower(),
            nli_model_id=_env("NLI_MODEL_ID", d.nli_model_id),
            nli_threshold=float(_env("NLI_THRESHOLD", str(d.nli_threshold))),
        )
