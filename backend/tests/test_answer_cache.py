"""GENERATION=cache_first (the CPU-only hosted demo) and the precompute cache."""

import dataclasses
import time

from fastapi.testclient import TestClient

from pramana.answer_cache import AnswerCache
from pramana.config import Settings
from pramana.models import QueryRequest
from pramana.pipeline import Pipeline

Q = "What is the treatment approach for Amavata with joint pain and swelling?"


class CountingLLM:
    """Mock-like LLM that records how often it was called."""

    name = "counting"

    def __init__(self):
        from pramana.llm import MockLLM

        self.inner, self.calls, self.max_new = MockLLM(), 0, []

    def generate(self, system, question, verses, max_new_tokens=None):
        self.calls += 1
        self.max_new.append(max_new_tokens)
        return self.inner.generate(system, question, verses, max_new_tokens)


def make(tmp_path, **kw):
    s = dataclasses.replace(Settings.from_env(), answer_cache_path=tmp_path / "cache.jsonl", **kw)
    llm = CountingLLM()
    return Pipeline(s, llm=llm), llm


def test_precompute_then_reuse_without_calling_the_model(tmp_path):
    writer, llm = make(tmp_path, generation="always", answer_cache_write=True)
    first = writer.run(QueryRequest(question=Q))
    assert llm.calls == 1 and first.answer_source == "live"
    entry = next(iter(AnswerCache(tmp_path / "cache.jsonl").entries.values()))
    assert "[cite:" in entry["text"] and "[1]" not in entry["text"]  # IDs, not prompt positions

    demo, llm2 = make(tmp_path, generation="cache_first")
    again = demo.run(QueryRequest(question=Q))
    assert llm2.calls == 0
    assert again.answer_source == "cached" and again.generated_at
    assert again.answer == first.answer  # re-verified live to the same result


def test_cache_key_includes_mode_and_patient_context(tmp_path):
    writer, _ = make(tmp_path, generation="always", answer_cache_write=True)
    writer.run(QueryRequest(question=Q))
    demo, llm = make(tmp_path, generation="cache_first")
    assert demo.run(QueryRequest(question=Q, mode="study")).answer_source == "not_run"
    assert demo.run(QueryRequest(question=Q, patient={"pregnant": True})).answer_source == "not_run"
    assert llm.calls == 0


def test_uncached_question_gets_quotes_only_unless_live(tmp_path):
    demo, llm = make(tmp_path, generation="cache_first")
    r = demo.run(QueryRequest(question=Q))
    assert llm.calls == 0 and r.answer_source == "not_run"
    assert all(c.source == "quoted" for c in r.claims)
    live = demo.run(QueryRequest(question=Q, live=True))
    assert llm.calls == 1 and live.answer_source == "live"
    assert llm.max_new == [demo.s.live_max_new_tokens]


def test_not_generated_message_when_nothing_is_shown(tmp_path):
    demo, _ = make(tmp_path, generation="cache_first", quotes_enabled=False)
    r = demo.run(QueryRequest(question=Q))
    assert r.abstained and r.abstain_reason == "not_generated"
    assert "not run" in r.answer and r.citations


def test_jobs_api_runs_and_reports_result():
    from pramana.main import app

    client = TestClient(app)
    job = client.post("/api/jobs", json={"question": Q}).json()
    for _ in range(100):
        st = client.get(f"/api/jobs/{job['id']}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["status"] == "done", st
    assert st["result"]["citations"]
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/examples").json() == []  # GENERATION=always in tests: no cache
