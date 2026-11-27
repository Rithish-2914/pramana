"""LLM backends. AyurParam is served via Transformers or Ollama; `mock` runs without a GPU.

Every backend receives the instructions, the question and the retrieved verses, and
lays out the prompt itself, so it can trim passages to fit its context window.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from .config import Settings
from .models import Verse
from .prompts import context_block


class LLM(Protocol):
    name: str

    def generate(self, system: str, question: str, verses: list[Verse],
                 max_new_tokens: int | None = None) -> str: ...


class MockLLM:
    """Deterministic stand-in: restates the first sentence of the top passages, with citations.

    Exercises the full pipeline (verifier, safety guard, UI) on machines without the model.
    """

    name = "mock"

    def generate(self, system: str, question: str, verses: list[Verse],
                 max_new_tokens: int | None = None) -> str:
        if not verses:
            return "NOT_FOUND"
        sentences = []
        for i, v in enumerate(verses[:3], start=1):
            first = re.split(r"(?<=[.!?])\s+", v.translation.strip(), maxsplit=1)[0].rstrip(".")
            sentences.append(f"{first} [{i}].")
        return " ".join(sentences)

    def complete(self, prompt: str, max_new_tokens: int | None = None) -> str:
        # Translation stand-in: echo the text so the Hindi plumbing can be tested without a model.
        m = re.search(r"<user>.*?:\s*(.*?)\s*<assistant>", prompt, re.S)
        return m.group(1) if m else prompt


class TransformersLLM:
    """AyurParam (bharatgenai/AyurParam) via Hugging Face Transformers.

    Loads in 4-bit NF4 by default (~2 GB VRAM), which fits a 6 GB laptop GPU.
    """

    def __init__(self, s: Settings) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"transformers:{s.ayurparam_model_id}" + (":4bit" if s.ayurparam_load_4bit else "")
        self.max_new_tokens = s.max_new_tokens
        self.max_context = s.ayurparam_max_context
        self.prompt_format = s.ayurparam_prompt_format
        self.use_cache = s.ayurparam_use_cache
        cache_dir = str(s.model_cache_dir)
        self.tok = AutoTokenizer.from_pretrained(s.ayurparam_model_id, cache_dir=cache_dir)
        kwargs: dict = {"trust_remote_code": True, "cache_dir": cache_dir}
        if torch.cuda.is_available():
            kwargs["device_map"] = "cuda:0"
            if s.ayurparam_load_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                )
            else:
                kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            kwargs["torch_dtype"] = {"bfloat16": torch.bfloat16, "float32": torch.float32}[s.ayurparam_cpu_dtype]
            self.name = f"transformers:{Path(s.ayurparam_model_id).name}:cpu-{s.ayurparam_cpu_dtype}"
        self.model = AutoModelForCausalLM.from_pretrained(s.ayurparam_model_id, **kwargs)
        self.model.eval()
        import threading

        self._lock = threading.Lock()

    def build_prompt(self, system: str, question: str, verses: list[Verse]) -> str:
        """Fill the prompt template, dropping the lowest-ranked passages until it fits."""
        budget = self.max_context - self.max_new_tokens
        for n in range(len(verses), -1, -1):
            prompt = self.prompt_format.format(system=system, context=context_block(verses[:n]), question=question)
            if len(self.tok(prompt)["input_ids"]) <= budget:
                return prompt
        raise ValueError("Question too long for the model context window")

    def generate(self, system: str, question: str, verses: list[Verse],
                 max_new_tokens: int | None = None) -> str:
        return self.complete(self.build_prompt(system, question, verses), max_new_tokens)

    def complete(self, prompt: str, max_new_tokens: int | None = None) -> str:
        """Run AyurParam on a ready-made prompt (also used for Hindi <-> English translation)."""
        import torch

        inputs = self.tok(prompt, return_tensors="pt", return_token_type_ids=False).to(self.model.device)
        with self._lock, torch.no_grad():  # one generation at a time on the GPU
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                no_repeat_ngram_size=4,  # stops degenerate "Over-use of X; Over-use of Y; ..." loops
                eos_token_id=self.tok.eos_token_id,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                use_cache=self.use_cache,
            )
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return text.replace("<actual_response>", "").replace("</actual_response>", "").strip()


class OllamaLLM:
    def __init__(self, s: Settings) -> None:
        import httpx

        self.name = f"ollama:{s.ollama_model}"
        self.model = s.ollama_model
        self.max_new_tokens = s.max_new_tokens
        self.client = httpx.Client(base_url=s.ollama_url, timeout=120)

    def generate(self, system: str, question: str, verses: list[Verse],
                 max_new_tokens: int | None = None) -> str:
        user = f"Context:\n{context_block(verses)}\n\nQuestion: {question}"
        r = self.client.post(
            "/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0, "num_predict": max_new_tokens or self.max_new_tokens},
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


def build_llm(s: Settings) -> LLM:
    if s.llm_backend == "mock":
        return MockLLM()
    if s.llm_backend == "transformers":
        return TransformersLLM(s)
    if s.llm_backend == "ollama":
        return OllamaLLM(s)
    raise ValueError(f"Unknown LLM_BACKEND {s.llm_backend!r} (expected mock, transformers or ollama)")
