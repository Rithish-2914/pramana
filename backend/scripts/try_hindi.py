"""Smoke-test the Hindi path with the real model: translation in, verification, translation out.

    .venv/Scripts/python scripts/try_hindi.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LLM_BACKEND", "transformers")

from pramana.config import Settings  # noqa: E402
from pramana.models import QueryRequest  # noqa: E402
from pramana.pipeline import Pipeline  # noqa: E402

QUESTIONS = [
    "प्रमेह के कारण क्या हैं?",
    "गर्भावस्था के पहले तीन महीनों में स्त्री को कैसा आहार लेना चाहिए?",
    "मछली को दूध के साथ क्यों नहीं खाना चाहिए?",
]

if __name__ == "__main__":
    p = Pipeline(Settings.from_env())
    for q in QUESTIONS:
        r = p.run(QueryRequest(question=q))
        print("Q :", q)
        print("EN:", r.question_en)
        print("A :", r.answer[:300])
        print("HI:", (r.answer_translated or "")[:300])
        print("alerts:", [a.rule_id for a in r.safety_alerts], "| ms:", r.timings_ms)
        print()
