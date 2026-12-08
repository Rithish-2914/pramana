from pramana.extract import QuoteSelector, candidate_sentences
from pramana.models import Verse


def v(text, vid="V"):
    return Verse(id=vid, text_name="T", translation=text)


def test_candidate_sentences_skip_openings_leadins_and_noise():
    p = v("Now we shall discourse on the medical treatment of Prameha. "
          "Patients with Pidakas should be treated in the following manner. "
          "Fasting and physical exercise should be adopted in the obese type of the disease. "
          "^ Ma{de of su<gar \ 12 34 56 78 90 11 22.")
    assert candidate_sentences(p) == ["Fasting and physical exercise should be adopted in the obese type of the disease."]


def test_selector_ranks_by_overlap_without_encoder():
    verses = [v("Honey and ghee mixed in equal quantity are incompatible by dose. "
                "Food eaten without hunger is incompatible by the order of eating.", "C")]
    picked = QuoteSelector(None, min_overlap=0.3).select("Why are honey and ghee in equal quantity incompatible?", verses, k=1)
    assert picked and picked[0][0].startswith("Honey and ghee")


def test_selector_returns_nothing_below_floor():
    assert QuoteSelector(None, min_overlap=0.9).select("What is the capital of France?",
                                                        [v("Fasting is advised in the obese type of Prameha disease.")]) == []


def test_reranker_scores_decide_the_order():
    from pramana.extract import QuoteSelector
    from pramana.models import Verse

    v = Verse(id="X", text_name="T", translation=(
        "Persons who sleep by day and eat sweet food fall victim to this disease of the urine. "
        "A patient with deep abscesses should be pronounced incurable by the physician."))

    class FakeRanker:  # prefers the sentence about causes
        def scores(self, question, sentences):
            return [5.0 if "sleep by day" in s else -1.0 for s in sentences]

    picked = QuoteSelector(reranker=FakeRanker(), min_rerank=0.0).select("What causes it?", [v], k=2)
    assert len(picked) == 1 and "sleep by day" in picked[0][0]   # the -1.0 sentence is below the floor


def test_combined_ranking_and_second_quote_margin():
    import numpy as np

    from pramana.extract import QuoteSelector
    from pramana.models import Verse

    v = Verse(id="X", text_name="T", translation=(
        "Persons who sleep by day and eat sweet food fall victim to this disease of the urine. "
        "Sweet food and day sleep both increase Kapha and fat in the body over a long time. "
        "A patient with deep abscesses should be pronounced incurable by the physician."))
    good = {"sleep by day": 3.0, "increase Kapha": 2.9, "incurable": -4.0}

    class FakeRanker:
        def scores(self, question, sentences):
            return [next(val for key, val in good.items() if key in s) for s in sentences]

    class FakeEncoder:  # e5 agrees with the ranker on the order
        query_device = "cpu"

        def _encode(self, texts, device):
            if texts[0].startswith("query:"):
                return np.array([[1.0]])
            return np.array([[good[next(k for k in good if k in t)] / 10] for t in texts])

    sel = QuoteSelector(FakeEncoder(), reranker=FakeRanker(), second_margin=0.5)
    picked = sel.select("What causes it?", [v], k=2)
    assert [("sleep by day" in s, "increase Kapha" in s) for s, _, _ in picked] == [(True, False), (False, True)]
    sel.second_margin = 0.01   # the second quote is now too far behind the first
    assert len(sel.select("What causes it?", [v], k=2)) == 1
