import os

import pytest

os.environ["LLM_BACKEND"] = "mock"
os.environ["REVIEW_PATH"] = "__no_reviews_in_tests__.csv"
# Unit tests use the deterministic word-overlap scorer; NLI is checked by scripts/eval_nli.py.
os.environ["SUPPORT_SCORER"] = "lexical"
os.environ["RETRIEVER"] = "bm25"
os.environ["TRANSLATOR"] = "none"
os.environ["QUOTE_RANKER"] = "e5"  # no reranker download in unit tests (falls back to word overlap)
# Tests run against the small, stable sample corpus, not the real (growing) one.
os.environ["CORPUS_PATH"] = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_verses.jsonl")

from pramana.config import Settings  # noqa: E402
from pramana.pipeline import Pipeline  # noqa: E402


@pytest.fixture(scope="session")
def pipeline() -> Pipeline:
    return Pipeline(Settings.from_env())
