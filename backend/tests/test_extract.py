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
