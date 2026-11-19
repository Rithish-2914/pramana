from pathlib import Path

from pramana.config import DATA_DIR
from pramana.corpus import load_corpus
from pramana.samprapti import load_graphs, verify_graph
from pramana.verifier import LexicalOverlapScorer

REAL = Path(__file__).resolve().parents[2] / "data" / "corpus"


def test_graphs_load_and_reference_known_nodes():
    graphs = load_graphs(DATA_DIR / "samprapti")
    assert {"prameha", "viruddha_ahara"} <= set(graphs)


def test_every_edge_source_exists_in_corpus():
    corpus = load_corpus(REAL)
    for g in load_graphs(DATA_DIR / "samprapti").values():
        missing = [e["source"] for e in g["edges"] if e["source"] not in corpus.by_id]
        assert not missing, (g["id"], missing)


def test_verify_graph_annotates_edges():
    corpus = load_corpus(REAL)
    g = load_graphs(DATA_DIR / "samprapti")["prameha"]
    out = verify_graph(g, corpus, LexicalOverlapScorer(), 0.5)
    assert all(e["status"] in {"verified", "unverified"} and e["reference"] for e in out["edges"])
    assert out["verified_edges"] > 0
