"""Hindi support: detect Hindi questions and translate with AyurParam (trained on Hindi + English).

Verification always runs on English: a Hindi question is translated to English for retrieval,
generation, NLI verification and the safety rules; only the already-verified English answer
is translated to Hindi for display, and the English original is always returned alongside.
"""

from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")

NAMES = {"en": "English", "hi": "Hindi"}


def detect_language(text: str) -> str:
    """'hi' when the text is mostly Devanagari script, else 'en'."""
    dev = len(_DEVANAGARI.findall(text))
    lat = len(_LATIN.findall(text))
    return "hi" if dev > lat else "en"


class Translator:
    def __init__(self, llm) -> None:
        self.llm = llm

    def translate(self, text: str, target: str) -> str:
        complete = getattr(self.llm, "complete", None)
        if complete is None or not text.strip():
            return text
        prompt = f"<user> Translate into {NAMES[target]}: {text.strip()} <assistant>"
        budget = min(400, 3 * len(text.split()) + 40)
        out = complete(prompt, max_new_tokens=budget).strip()
        out = re.sub(r"^(translation|अनुवाद)\s*[:：-]\s*", "", out, flags=re.I)
        # Keep only the first paragraph: small models sometimes continue with commentary.
        out = out.split("\n\n")[0].strip()
        return out or text
