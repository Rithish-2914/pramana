from pramana.language import Translator, detect_language
from pramana.models import QueryRequest


def test_detect_language():
    assert detect_language("प्रमेह के कारण क्या हैं?") == "hi"
    assert detect_language("What causes Prameha?") == "en"
    assert detect_language("What is वात?") == "en"


def test_translator_uses_complete_and_strips_label():
    class Fake:
        def complete(self, prompt, max_new_tokens=None):
            assert "Translate into English" in prompt
            return "Translation: What are the causes of Prameha?\n\nExtra commentary."

    assert Translator(Fake()).translate("प्रमेह के कारण क्या हैं?", "en") == "What are the causes of Prameha?"


def test_hindi_question_returns_language_fields(pipeline):
    r = pipeline.run(QueryRequest(question="आम वात के कारण क्या हैं?"))
    assert r.language == "hi" and r.question_en is not None and r.answer_translated is not None
    assert "translate" in r.timings_ms


def test_hindi_red_flag_public_refers(pipeline):
    r = pipeline.run(QueryRequest(question="मुझे सीने में दर्द है क्या करूं?", mode="public"))
    assert r.abstained and r.abstain_reason == "red_flag"
