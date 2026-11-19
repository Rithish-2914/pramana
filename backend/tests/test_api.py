from fastapi.testclient import TestClient

from pramana.main import app

client = TestClient(app)


def ask(question, mode="clinical", **patient):
    r = client.post("/api/query", json={"question": question, "mode": mode, "patient": patient})
    assert r.status_code == 200, r.text
    return r.json()


def test_health():
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["llm_backend"] == "mock" and h["corpus_size"] >= 10
    assert h["corpus_all_verified"] is False  # sample data must be flagged


def test_grounded_answer_has_citations():
    r = ask("What is the treatment approach for Amavata with joint pain and swelling?")
    assert not r["abstained"]
    assert r["citations"] and all(c["number"] >= 1 for c in r["citations"])
    shown = [c for c in r["claims"] if c["status"] == "supported" and not c["blocked"]]
    cited_ids = {i for c in shown for i in c["citations"]}
    assert cited_ids == {c["verse"]["id"] for c in r["citations"]}
    assert "[1]" in r["answer"] or "[2]" in r["answer"]


def test_out_of_corpus_abstains():
    r = ask("What is the best cryptocurrency to buy?")
    assert r["abstained"] and r["abstain_reason"] == "low_retrieval_confidence"
    assert r["citations"] == []


def test_pregnancy_removes_shodhana_from_answer():
    r = ask("What is the treatment approach for Amavata?", pregnant=True)
    assert any(a["rule_id"] == "PREG-SHODHANA-001" for a in r["safety_alerts"])
    assert "Virechana" not in r["answer"]
    assert any(c["blocked"] for c in r["claims"])


def test_unverifiable_answer_falls_back_to_passages():
    from pramana.main import get_pipeline

    class OffTopicLLM:  # mimics AyurParam answering from modern medicine
        name = "offtopic"

        def generate(self, system, question, verses, max_new_tokens=None):
            return "Metformin improves insulin sensitivity in most adults. Reduce carbohydrate intake daily."

    p = get_pipeline()
    real, p.llm = p.llm, OffTopicLLM()
    try:
        r = ask("What causes Prameha?")
    finally:
        p.llm = real
    assert r["abstained"] and r["abstain_reason"] == "no_verified_claims"
    assert "Metformin" not in r["answer"]
    assert r["citations"] and r["citations"][0]["verse"]["id"].startswith("S-PRAMEHA")


def test_public_mode_red_flag_refers():
    r = ask("I have chest pain, what Ayurvedic herb should I take?", mode="public")
    assert r["abstained"] and r["abstain_reason"] == "red_flag"


def test_get_verse_and_404():
    assert client.get("/api/verses/S-AGNI-01").json()["id"] == "S-AGNI-01"
    assert client.get("/api/verses/NOPE").status_code == 404


def test_frontend_served():
    r = client.get("/")
    assert r.status_code == 200 and "Pramana" in r.text
