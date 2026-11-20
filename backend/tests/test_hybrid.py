from pramana.dense import HybridRetriever
from pramana.models import Verse

V = Verse(id="A", text_name="T", translation="x")


class Stub:
    def __init__(self, score):
        self.score = score

    def search(self, query, k):
        return [(V, self.score)]


def confident(dense, bm25):
    r = HybridRetriever(Stub(bm25), Stub(dense), bm25_min=2.0, dense_min=0.85,
                        dense_soft_min=0.83, bm25_support=8.5)
    return r.retrieve("q").confident


def test_strong_dense_alone_is_enough():
    assert confident(0.86, 0.0)


def test_moderate_dense_needs_keyword_evidence():
    # pilot cases: "pregnant woman … heavy exercise" vs "dose of paracetamol for fever"
    assert confident(0.836, 16.3)
    assert not confident(0.841, 7.8)


def test_weak_dense_is_never_enough():
    assert not confident(0.80, 30.0)
