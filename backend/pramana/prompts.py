"""Prompt construction for AyurParam.

AyurParam was trained on a context-QA format: `<context> ... <user> ... <assistant>`.
Prompts are split into instructions, a context block (retrieved passages) and the
question, so each backend can lay them out its own way and trim context to fit.
"""

from __future__ import annotations

from .models import QueryRequest, Verse

_BASE = (
    "Answer ONLY from the passages in the context. Each passage starts with a number in square "
    "brackets. After every sentence, write the number of the passage that supports it, like [2]. "
    "Do not add facts, doses or formulations that are not in the passages. "
    "If the passages do not answer the question, reply only: NOT_FOUND."
)

_MODE = {
    "clinical": "The reader is a qualified Vaidya.",
    "study": "The reader is a BAMS student; explain clearly.",
    "public": (
        "The reader is a member of the public: give only general lifestyle guidance, never "
        "diagnose or prescribe, and advise consulting a qualified Vaidya."
    ),
}


def system_prompt(req: QueryRequest) -> str:
    return f"{_BASE} {_MODE[req.mode]}"


def context_block(verses: list[Verse]) -> str:
    # Small models copy short numeric labels reliably but mangle long IDs, so passages are
    # numbered here and mapped back to IDs by verifier.normalize_citations. The label goes
    # AFTER the passage: the model imitates it, putting citations after its sentences.
    return "\n".join(f"{v.translation} [{i}]" for i, v in enumerate(verses, start=1))


def question_block(req: QueryRequest) -> str:
    p = req.patient
    ctx = []
    if p.age is not None:
        ctx.append(f"age {p.age}")
    if p.pregnant:
        ctx.append("pregnant")
    if p.season:
        ctx.append(f"season {p.season}")
    if p.medications:
        ctx.append("medications: " + ", ".join(p.medications))
    ctx_line = f" Patient: {'; '.join(ctx)}." if ctx else ""
    hint = " Give general lifestyle guidance only." if req.mode == "public" else ""
    return f"{req.question}{ctx_line}{hint}"
