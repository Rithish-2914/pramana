"""Integrity checks for the real corpus in data/corpus (skipped if it hasn't been built)."""

from pathlib import Path

import pytest

from pramana.corpus import load_corpus

REAL = Path(__file__).resolve().parents[2] / "data" / "corpus"


@pytest.fixture(scope="module")
def corpus():
    if not any(REAL.glob("*.jsonl")):
        pytest.skip("real corpus not built")
    return load_corpus(REAL)  # raises on malformed lines or duplicate ids


def test_every_verse_has_source_and_licence(corpus):
    missing = [v.id for v in corpus.verses if not v.source_edition or not v.license]
    assert not missing, missing[:10]


def test_nothing_is_marked_verified_without_review(corpus):
    # Flip this test when the Ayurveda lead starts verifying entries.
    assert not any(v.verified for v in corpus.verses)


def test_key_chapters_present(corpus):
    ids = set(corpus.by_id)
    for prefix in ("SS-NI-06-", "SS-CI-11-", "SS-SA-10-", "CS-SU-26-84"):
        assert any(i.startswith(prefix) for i in ids), prefix


def test_review_decisions_are_applied(tmp_path):
    from pramana.corpus import apply_reviews
    from pramana.models import Verse

    vs = [Verse(id=i, text_name="T", translation=f"text {i}") for i in ("A", "B", "C", "D")]
    sheet = tmp_path / "review.csv"
    sheet.write_text(
        "﻿id,decision,corrected_english\nA,yes,\nB,fix,Corrected meaning.\nC,wrong,\nD,,\n",
        encoding="utf-8")
    out = {v.id: v for v in apply_reviews(vs, sheet)}
    assert out["A"].verified and out["A"].translation == "text A"
    assert out["B"].verified and out["B"].translation == "Corrected meaning."
    assert "C" not in out
    assert not out["D"].verified


def test_review_fix_without_text_is_rejected(tmp_path):
    from pramana.corpus import apply_reviews
    from pramana.models import Verse

    sheet = tmp_path / "review.csv"
    sheet.write_text("id,decision,corrected_english\nA,fix,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrected_english is empty"):
        apply_reviews([Verse(id="A", text_name="T", translation="x")], sheet)


def test_no_page_headers_or_placeholders_in_searchable_text(corpus):
    import re

    # Template placeholders look like "<verse no.>"; a lone "<" is just OCR noise.
    bad = [v.id for v in corpus.searchable
           if re.search(r"<[A-Za-z][^<>]{1,40}>", v.translation) or "SAMPLE" in v.source_edition]
    assert not bad, bad[:10]
