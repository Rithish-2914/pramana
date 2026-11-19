"""Hindi support.

Verification always runs on English: a Hindi question is translated to English for retrieval,
generation, NLI verification and the safety rules; only the already-verified English answer is
translated to Hindi for display, and the English original is always returned alongside.

Translation uses Meta's NLLB-200 (facebook/nllb-200-distilled-600M, CC BY-NC 4.0) on the CPU,
with an Ayurveda term glossary. Rejected alternatives (tested on the same sentences):
  * AyurParam: asked to translate, it answered the question; asked for Hindi, it produced
    English text with invented Charaka references.
  * Helsinki-NLP opus-mt: invented content ("32-page brochure", "around 1300") and changed
    meaning ("avoid long walks" -> "keep walking").
A translation is only used if it is in the target script; the pipeline additionally checks
each Hindi answer sentence by round-trip translation + NLI.
"""

from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")

NLLB_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_CODES = {"hi": "hin_Deva", "en": "eng_Latn"}

# Ayurveda terms the general-purpose translator mangles (प्रमेह -> "the issue", Prameha ->
# nonsense). They are swapped for the other script's spelling before translation so the model
# copies them through. Longest phrases first.
GLOSSARY = [
    ("विरुद्ध आहार", "Viruddha Ahara (incompatible food)"), ("गर्भिणी परिचर्या", "Garbhini Paricharya"),
    ("दिनचर्या", "Dinacharya"), ("ऋतुचर्या", "Ritucharya"), ("मधुमेह", "Madhumeha"), ("प्रमेह", "Prameha"),
    ("आमवात", "Amavata"), ("अम्लपित्त", "Amlapitta"), ("पंचकर्म", "Panchakarma"), ("वमन", "Vamana"),
    ("विरेचन", "Virechana"), ("बस्ति", "Basti"), ("त्रिदोष", "Tridosha"), ("वात", "Vata"), ("पित्त", "Pitta"),
    ("कफ", "Kapha"), ("दोष", "Dosha"), ("धातु", "Dhatu"), ("अग्नि", "Agni"), ("आम", "Ama"), ("मेद", "Meda"),
    ("स्रोतस", "Srotas"), ("पिडका", "Pidaka"), ("घी", "ghee"), ("शहद", "honey"),
]


def _protect(text: str, source: str) -> str:
    for hi, en in GLOSSARY:
        if source == "hi":
            # absorb a trailing vowel sign / nasal (प्रमेहा, प्रमेहों) so the whole word is replaced
            text = re.sub(re.escape(hi) + "[ा-ौंँ]*(?![ऀ-ॿ])", en, text)
        else:
            text = re.sub(rf"\b{re.escape(en.split(' (')[0])}\b", hi, text)
    return text


def detect_language(text: str) -> str:
    """'hi' when the text is mostly Devanagari script, else 'en'."""
    return "hi" if len(_DEVANAGARI.findall(text)) > len(_LATIN.findall(text)) else "en"


def in_script(text: str, lang: str) -> bool:
    """Is the text (mostly) written in the script of `lang`?"""
    return bool(text.strip()) and detect_language(text) == lang


class NLLBTranslator:
    """Hindi <-> English with NLLB-200 (distilled 600M). Loaded lazily; runs on the CPU."""

    def __init__(self, cache_dir: str | None = None, device: str = "cpu", model_id: str = NLLB_MODEL) -> None:
        self.cache_dir, self.device, self.model_id = cache_dir, device, model_id
        self._tm = None

    def _load(self):
        if self._tm is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, cache_dir=self.cache_dir).to(self.device).eval()
            self._tm = (tok, model)
        return self._tm

    def _generate(self, sentence: str, source: str, target: str) -> str:
        import torch

        tok, model = self._load()
        tok.src_lang = NLLB_CODES[source]
        batch = tok(sentence, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            gen = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODES[target]),
                                 max_new_tokens=256, num_beams=2)  # 4 beams: ~2x slower on CPU
        return tok.decode(gen[0], skip_special_tokens=True).strip()

    def translate(self, text: str, target: str) -> str | None:
        """Translate into `target`; None if the result is not in the target script."""
        source = "hi" if target == "en" else "en"
        if not text.strip():
            return None
        if in_script(text, target):
            return text
        sentences = [x for x in re.split(r"(?<=[.!?।])\s+", _protect(text.strip(), source)) if x]
        result = " ".join(self._generate(x, source, target) for x in sentences).strip()
        return result if in_script(result, target) else None


class NoTranslator:
    """Used when transformers is not installed (and in unit tests): never translates."""

    def translate(self, text: str, target: str) -> str | None:
        return text if in_script(text, target) else None
