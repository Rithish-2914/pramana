"""Load AyurParam and run two test prompts: plain QA and Pramana's context-QA with citations.

Usage (from backend/):  .venv/Scripts/python scripts/smoke_ayurparam.py
First run downloads ~11.5 GB of weights into pramana/models/hf.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LLM_BACKEND", "transformers")

import torch  # noqa: E402

from pramana.config import Settings  # noqa: E402
from pramana.corpus import load_corpus  # noqa: E402
from pramana.llm import TransformersLLM  # noqa: E402
from pramana.models import QueryRequest  # noqa: E402
from pramana.prompts import question_block, system_prompt  # noqa: E402
from pramana.retriever import BM25Retriever  # noqa: E402


def main() -> None:
    s = Settings.from_env()
    print(f"CUDA: {torch.cuda.is_available()} | model: {s.ayurparam_model_id} | 4bit: {s.ayurparam_load_4bit}")
    t = time.perf_counter()
    llm = TransformersLLM(s)
    print(f"Loaded in {time.perf_counter() - t:.1f}s")
    if torch.cuda.is_available():
        print(f"VRAM allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    # 1. Plain QA (no retrieval), the model card's own format.
    t = time.perf_counter()
    inputs = llm.tok("<user> What is Amavata? <assistant>", return_tensors="pt", return_token_type_ids=False).to(llm.model.device)
    with torch.no_grad():
        out = llm.model.generate(**inputs, max_new_tokens=120, do_sample=False, repetition_penalty=1.1,
                                 eos_token_id=llm.tok.eos_token_id, use_cache=llm.use_cache)
    n = out.shape[1] - inputs["input_ids"].shape[1]
    dt = time.perf_counter() - t
    print(f"\n--- Plain QA ({n} tokens, {n / dt:.1f} tok/s) ---")
    print(llm.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    # 2. Pramana context-QA with citation instructions.
    corpus = load_corpus(s.corpus_path)
    req = QueryRequest(question="What is the treatment approach for Amavata?")
    verses = [v for v, _ in BM25Retriever(corpus.verses).search(req.question, s.top_k)]
    t = time.perf_counter()
    answer = llm.generate(system_prompt(req), question_block(req), verses)
    print(f"\n--- Context QA ({time.perf_counter() - t:.1f}s) ---\n{answer}")
    if torch.cuda.is_available():
        print(f"\nPeak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
