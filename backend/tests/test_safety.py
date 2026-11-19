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
