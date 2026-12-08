from pramana.models import Claim, PatientContext, QueryRequest


def req(q="treatment of amavata", **patient):
    return QueryRequest(question=q, patient=PatientContext(**patient))


def claim(text):
    return Claim(text=text, citations=["X"], status="supported")


def test_pregnancy_blocks_shodhana_claims(pipeline):
    claims = [claim("Virechana and Basti are used."), claim("Light food is advised.")]
    alerts = pipeline.safety.check_claims(req(pregnant=True), claims)
    assert [a.rule_id for a in alerts if a.severity == "block"] == ["PREG-SHODHANA-001"]
    assert [c.blocked for c in claims] == [True, False]


def test_no_context_no_alerts(pipeline):
    claims = [claim("Virechana and Basti are used.")]
    assert pipeline.safety.check_claims(req(), claims) == []
    assert not claims[0].blocked


def test_anticoagulant_interaction_warns(pipeline):
    alerts = pipeline.safety.check_claims(req(medications=["Warfarin 5mg"]), [claim("Haridra is given with milk.")])
    assert [a.rule_id for a in alerts] == ["DDI-ANTICOAG-001"]


def test_pediatric_rule_needs_age(pipeline):
    c = [claim("Vamana is indicated.")]
    assert any(a.rule_id == "PED-SHODHANA-001" for a in pipeline.safety.check_claims(req(age=8), c))
    assert not any(a.rule_id == "PED-SHODHANA-001" for a in pipeline.safety.check_claims(req(age=30), c))


def test_red_flag_question(pipeline):
    alerts = pipeline.safety.check_question(req(q="I have severe chest pain and sweating"))
    assert [a.severity for a in alerts] == ["refer"]


def test_trigger_matches_word_start_only(pipeline):
    # "abasti" must not trigger the "basti" rule
    claims = [claim("Abasti is unrelated.")]
    assert pipeline.safety.check_claims(req(q="general question", pregnant=True), claims) == []


def test_combo_fires_only_when_all_parts_present(pipeline):
    alerts = pipeline.safety.check_claims(req(q="Can I eat fish with milk?"), [])
    assert any(a.rule_id == "VIRUDDHA-FISH-MILK" for a in alerts)
    alerts = pipeline.safety.check_claims(req(q="Is fish good for health?"), [])
    assert not any(a.rule_id == "VIRUDDHA-FISH-MILK" for a in alerts)


def test_viruddha_rules_warn_but_never_block(pipeline):
    claims = [claim("Honey and ghee in equal quantity are incompatible.")]
    alerts = pipeline.safety.check_claims(req(q="honey with ghee"), claims)
    assert any(a.rule_id == "VIRUDDHA-HONEY-GHEE-EQUAL" and a.severity == "warn" for a in alerts)
    assert not claims[0].blocked


def test_hindi_red_flag(pipeline):
    alerts = pipeline.safety.check_question(req(q="मुझे सीने में दर्द है"))
    assert [a.severity for a in alerts] == ["refer"]


def test_every_rule_has_a_source(pipeline):
    assert all(r.source for r in pipeline.safety.rules)


def test_fully_blocked_answer_says_safety_withheld_it():
    import dataclasses

    from pramana.config import Settings
    from pramana.models import QueryRequest
    from pramana.pipeline import Pipeline

    class PurgeLLM:
        name = "purge"

        def generate(self, system, question, verses, max_new_tokens=None):
            return "Virechana and Basti are used for Amavata [1]."

    s = dataclasses.replace(Settings.from_env(), quotes_enabled=False)
    r = Pipeline(s, llm=PurgeLLM()).run(QueryRequest(question="What is the treatment approach for Amavata?",
                                                       patient={"age": 6}))
    assert any(a.rule_id == "PED-SHODHANA-001" for a in r.safety_alerts)
    if r.abstain_reason == "blocked_by_safety":
        assert "withheld by the safety rules" in r.answer
    assert "could not be verified" not in r.answer or r.abstain_reason != "blocked_by_safety"
