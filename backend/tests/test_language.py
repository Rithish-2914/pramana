from pramana.language import NLLBTranslator, NoTranslator, detect_language, in_script
from pramana.models import QueryRequest


def test_detect_language():
    assert detect_language("प्रमेह के कारण क्या हैं?") == "hi"
    assert detect_language("What causes Prameha?") == "en"
    assert detect_language("What is वात?") == "en"


def test_wrong_script_translation_is_dropped():
    # Real failure: asked for Hindi, AyurParam returned English text with invented references.
    class FakeNLLB(NLLBTranslator):
        def _generate(self, sentence, source, target):
            return "The most relevant passages for Ayurvedic treatment of diabetes are listed below."

    assert FakeNLLB().translate("Fasting is advised in Prameha.", "hi") is None


def test_in_script_and_no_translator():
    assert in_script("प्रमेह", "hi") and not in_script("Prameha", "hi")
    assert NoTranslator().translate("Prameha", "hi") is None
    assert NoTranslator().translate("Prameha", "en") == "Prameha"


def test_hindi_question_without_translator_falls_back_safely(pipeline):
    r = pipeline.run(QueryRequest(question="आम वात के कारण क्या हैं?"))
    assert r.language == "hi"
    assert r.question_en is None          # no translator in tests
    # nothing unverified is shown: either abstained or only verified English claims
    assert all(c.status != "supported" or not __import__("re").search("[ऀ-ॿ]", c.text)
               for c in r.claims)


def test_hindi_red_flag_public_refers(pipeline):
    r = pipeline.run(QueryRequest(question="मुझे सीने में दर्द है क्या करूं?", mode="public"))
    assert r.abstained and r.abstain_reason == "red_flag"


def test_glossary_protects_terms_with_vowel_endings():
    from pramana.language import _protect

    assert _protect("प्रमेह के कारण क्या हैं?", "hi").startswith("Prameha ")
    assert _protect("प्रमेहा में उपवास", "hi").startswith("Prameha ")
    assert "Viruddha Ahara" in _protect("विरुद्ध आहार से कौन से रोग", "hi")
