from pramana.text import fold, tokenize


def test_fold_strips_iast_diacritics_but_keeps_devanagari():
    assert fold("Vāta Āma") == "vata ama"
    assert fold("वात") == "वात"


def test_tokenize_drops_stopwords_and_plural():
    assert tokenize("The joints of Vata") == ["joint", "vata"]


def test_relevant_verse_ranks_first(pipeline):
    hits = pipeline.retriever.search("joint pain and swelling from ama", k=3)
    assert hits[0][0].id == "S-AMAVATA-01"


def test_iast_query_matches(pipeline):
    hits = pipeline.retriever.search("Āmavāta chikitsā", k=3)
    assert {v.id for v, _ in hits} >= {"S-AMAVATA-02"}


def test_out_of_domain_query_scores_low(pipeline):
    hits = pipeline.retriever.search("quarterly stock market forecast", k=3)
    assert not hits or hits[0][1] < pipeline.s.min_retrieval_score
