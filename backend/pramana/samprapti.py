"""Samprapti (pathogenesis) graphs whose every edge is a claim cited to a passage.

Graphs live in data/samprapti/*.yaml (nodes + edges). Each edge's claim is checked against
its cited passage by the same verifier used for answers, so the graph is held to the same
standard as generated text: verified edges are drawn solid, unverified ones dashed.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .corpus import Corpus

ORDER = ["nidana", "dosha", "dushya", "srotas", "purvarupa", "rupa", "upadrava", "chikitsa", "pathya", "apathya"]


def load_graphs(directory: Path) -> dict[str, dict]:
    graphs = {}
    for f in sorted(directory.glob("*.yaml")):
        g = yaml.safe_load(f.read_text(encoding="utf-8"))
        ids = {n["id"] for n in g["nodes"]}
        for n in g["nodes"]:
            if n["type"] not in ORDER:
                raise ValueError(f"{f.name}: node {n['id']} has unknown type {n['type']!r}")
        for e in g["edges"]:
            if e["from"] not in ids or e["to"] not in ids:
                raise ValueError(f"{f.name}: edge {e['from']} -> {e['to']} uses an unknown node")
        graphs[g["id"]] = g
    return graphs


def verify_graph(graph: dict, corpus: Corpus, scorer, threshold: float) -> dict:
    """Return the graph with each edge annotated: passage reference/text, score, status."""
    edges = []
    pairs = []
    for e in graph["edges"]:
        v = corpus.by_id.get(e["source"])
        evid = corpus.evidence(v) if v else []
        pairs.extend((e["claim"], t) for t in evid)
        edges.append((e, v, evid))
    batch = getattr(scorer, "score_batch", None)
    scores = dict(zip(pairs, batch(pairs))) if batch and pairs else {p: scorer.score(*p) for p in pairs}
    out_edges = []
    for e, v, evid in edges:
        score = max((scores[(e["claim"], t)] for t in evid), default=0.0)
        out_edges.append({
            **e,
            "status": "missing_source" if v is None else ("verified" if score >= threshold else "unverified"),
            "score": round(score, 3),
            "reference": v.reference() if v else "",
            "passage": v.translation if v else "",
            "sanskrit": v.sanskrit if v else "",
            "passage_verified": bool(v and v.verified),
        })
    return {**graph, "edges": out_edges, "order": ORDER,
            "verified_edges": sum(e["status"] == "verified" for e in out_edges)}
