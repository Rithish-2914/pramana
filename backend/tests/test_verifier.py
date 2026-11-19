from pramana.models import Verse
from pramana.verifier import Verifier, normalize_citations, split_claims

V = Verse(id="V1", text_name="T", translation="Amavata arises when Ama combines with aggravated Vata in the joints.")
RETRIEVED = {"V1": V}


def statuses(answer: str) -> list[str]:
    return [c.status for c in Verifier(0.5).verify(answer, RETRIEVED)]


def test_supported_claim():
    assert statuses("Amavata arises when Ama combines with Vata in the joints [cite:V1].") == ["supported"]


def test_citation_after_full_stop_is_attached():
    assert split_claims("Ama combines with Vata. [cite:V1] Next claim.") == ["Ama combines with Vata. [cite:V1]", "Next claim."]


def test_uncited_claim():
    assert statuses("Amavata is caused by Ama.") == ["uncited"]


def test_invented_citation_is_rejected():
    assert statuses("Amavata arises from Ama [cite:CHARAKA-9-99].") == ["invalid_citation"]


def test_unsupported_content_with_real_citation():
    assert statuses("Give 500 mg of Shilajit twice daily with honey [cite:V1].") == ["unverified"]


def test_attribution_cites_supported_uncited_claim():
    [c] = Verifier(0.5, attribute_uncited=True).verify("Ama combines with aggravated Vata in the joints.", RETRIEVED)
    assert (c.status, c.citations, c.attributed) == ("supported", ["V1"], True)


def test_attribution_leaves_unsupported_claim_uncited():
    [c] = Verifier(0.5, attribute_uncited=True).verify("Give 500 mg of Shilajit with honey.", RETRIEVED)
    assert (c.status, c.citations) == ("uncited", [])


def test_attribution_never_repairs_invented_citation():
    [c] = Verifier(0.5, attribute_uncited=True).verify("Ama combines with Vata [cite:FAKE-1].", RETRIEVED)
    assert c.status == "invalid_citation"


def test_normalize_numeric_and_bare_id_citations():
    verses = [V, Verse(id="V-TWO", text_name="T", translation="x")]
    assert normalize_citations("A [1]. B [1, 2]. C [7].", verses) == \
        "A [cite:V1]. B [cite:V1, V-TWO]. C [cite:INVALID-7]."
    assert normalize_citations("D [S-DINA-02].", verses) == "D [cite:S-DINA-02]."


def test_hallucinated_bare_id_is_rejected():
    claims = Verifier(0.5, attribute_uncited=True).verify(
        normalize_citations("Ama combines with Vata [S-FAKE-02].", [V]), RETRIEVED)
    assert claims[0].status == "invalid_citation"


def test_fragment_is_never_supported():
    # Real AyurParam output: a list header split off as its own "sentence".
    [c] = Verifier(0.5, attribute_uncited=True).verify("The causes of Ama include: 1. [cite:V1]", RETRIEVED)
    assert c.status == "unverified"


def test_list_numbering_is_stripped_and_not_counted():
    from pramana.verifier import _clean

    assert _clean("Excessive intake of sweet foods; 2.") == "Excessive intake of sweet foods"
    assert _clean("1. Fasting is advised") == "Fasting is advised"
    # "Over - sexual activity; 22." has only 3 real words once the number is dropped
    [c] = Verifier(0.0, attribute_uncited=True).verify("Over - sexual activity; 22.", RETRIEVED)
    assert c.status == "uncited"


def test_batch_scorer_called_once_per_answer():
    class Counting:
        calls = 0

        def score(self, claim, evidence):
            raise AssertionError("single scoring should not be needed when batching")

        def score_batch(self, pairs):
            Counting.calls += 1
            return [1.0 if "Vata" in c else 0.0 for c, _ in pairs]

    claims = Verifier(0.5, Counting(), attribute_uncited=True).verify(
        "Ama combines with aggravated Vata in the joints. Give Shilajit with honey every morning [cite:V1].",
        RETRIEVED)
    assert Counting.calls == 1
    assert [c.status for c in claims] == ["supported", "unverified"]


def test_multiple_citations_in_one_tag():
    claims = Verifier(0.5).verify("Ama combines with Vata [cite:V1, V2].", RETRIEVED)
    assert claims[0].status == "invalid_citation"  # V2 was never retrieved


# Regression cases from the 2026-11-19 pilot evaluation (real AyurParam output).
def test_number_unit_mismatch_rejected():
    from pramana.verifier import numbers_consistent

    ev = "During the first three months of pregnancy an enciente should partake of sweet, cool food."
    assert not numbers_consistent("In the first three weeks of pregnancy eat light food.", ev)
    assert numbers_consistent("In the first 3 months of pregnancy she should eat sweet food.", ev)
    assert not numbers_consistent("Kapha causes twelve types of Prameha.", "Kapha causes ten types.")


def test_list_with_invented_items_rejected():
    from pramana.verifier import list_items_consistent

    ev = ("Incompatible food is said to cause impotence, blindness, erysipelas (visarpa), ascites, "
          "insanity (unmada), fainting and anaemia.")
    assert not list_items_consistent(
        "Incompatible food causes impotence, blindness, deafness, epilepsy, insanity and colic.", ev)
    assert list_items_consistent("Incompatible food causes impotence, blindness, insanity and anaemia.", ev)


def test_hindi_claim_never_supported():
    class AlwaysYes:  # an NLI model that (wrongly) accepts everything
        def score(self, claim, evidence):
            return 1.0

    claims = Verifier(0.5, AlwaysYes(), attribute_uncited=True).verify(
        "मछली में प्रोटीन होते हैं जो दूध से भिन्न होते हैं [cite:V1].", RETRIEVED)
    assert claims[0].status == "unverified"


def test_list_header_is_not_a_claim():
    [c] = Verifier(0.5, attribute_uncited=True).verify(
        "Here's a list of items that are generally considered contraindicated:", RETRIEVED)
    assert c.status == "uncited"


def test_garbled_name_in_short_list_rejected():
    from pramana.verifier import list_items_consistent

    ev = ("The types brought about by deranged Pittam are named Nila-meha, Haridra-meha, Amlameha, "
          "Kshara-meha, Manjishtha-meha and Shonita-meha.")
    assert not list_items_consistent("The Pittaja types include Kshara-meha, Kshaava-meha and Haridra-meha.", ev)
    assert list_items_consistent("The Pittaja types include Nila-meha, Kshara-meha and Haridra-meha.", ev)
