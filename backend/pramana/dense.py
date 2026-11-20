"""Meaning-based (dense) retrieval with a multilingual embedding model, plus hybrid fusion.

The corpus is embedded once (on the GPU if available) and cached in models/index/, keyed by
the model and the exact passage texts, so a corpus change rebuilds the index automatically.
Queries are embedded on the CPU by default to leave GPU memory for AyurParam.
The model is multilingual, so Hindi questions match English passages directly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import Verse
from .retriever import BM25Retriever


@dataclass
class Retrieval:
    hits: list[tuple[Verse, float]]
    confident: bool
    detail: dict


class DenseRetriever:
    def __init__(self, verses: list[Verse], model_id: str, cache_dir: Path, index_dir: Path,
                 query_device: str = "cpu", contextual: bool = False) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.verses = verses
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(cache_dir))
        self.model = AutoModel.from_pretrained(model_id, cache_dir=str(cache_dir), use_safetensors=True).eval()
        self.query_device = query_device
        # Contextual indexing: the passage is embedded with its section + chapter title.
        texts = [f"passage: {v.context()}. {v.translation}" if contextual else f"passage: {v.translation}"
                 for v in verses]
        key = hashlib.sha256((model_id + "\0" + "\0".join(f"{v.id}\t{t}" for v, t in zip(verses, texts)))
                             .encode("utf-8")).hexdigest()[:16]
        path = index_dir / f"{model_id.replace('/', '__')}-{key}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            build_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.emb = self._encode(texts, build_device)
            index_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, self.emb)
        self.model.to(self.query_device)

    def _encode(self, texts: list[str], device: str, batch: int = 64) -> np.ndarray:
        self.model.to(device)
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=512,
                           return_tensors="pt").to(device)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1)          # mean pooling (E5 recipe)
            out.append(self.torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    def search(self, query: str, k: int = 5) -> list[tuple[Verse, float]]:
        q = self._encode([f"query: {query}"], self.query_device)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [(self.verses[i], float(scores[i])) for i in top]


class HybridRetriever:
    """Reciprocal-rank fusion of BM25 (exact terms, Sanskrit names) and dense (meaning, Hindi).

    Answerability ("is this question about the indexed texts?"): confident if the best dense
    similarity is high, or if it is moderately high AND there is real keyword evidence. Neither
    signal alone separated the pilot set once passages were indexed with their chapter titles:
    "Can a pregnant woman do heavy exercise…" (dense 0.836, BM25 16.3) vs "What is the dose of
    paracetamol for fever?" (dense 0.841, BM25 7.8). Margins are thin; recalibrate with
    scripts/evaluate.py whenever the gold set grows.
    """

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, bm25_min: float,
                 dense_min: float, rrf_k: int = 60, pool: int = 20, dense_weight: float = 1.0,
                 dense_soft_min: float | None = None, bm25_support: float = float("inf")) -> None:
        self.bm25, self.dense = bm25, dense
        self.dense_weight = dense_weight
        self.bm25_min, self.dense_min = bm25_min, dense_min
        self.dense_soft_min = dense_min if dense_soft_min is None else dense_soft_min
        self.bm25_support = bm25_support
        self.rrf_k, self.pool = rrf_k, pool

    def retrieve(self, query: str, k: int = 5) -> Retrieval:
        sparse = self.bm25.search(query, self.pool)
        dense = self.dense.search(query, self.pool)
        fused: dict[str, float] = {}
        verse_of: dict[str, Verse] = {}
        for ranked, weight in ((sparse, 1.0), (dense, self.dense_weight)):
            for rank, (v, _) in enumerate(ranked, start=1):
                fused[v.id] = fused.get(v.id, 0.0) + weight / (self.rrf_k + rank)
                verse_of[v.id] = v
        order = sorted(fused, key=fused.get, reverse=True)[:k]
        bm25_top = sparse[0][1] if sparse else 0.0
        dense_top = dense[0][1] if dense else 0.0
        return Retrieval(
            hits=[(verse_of[i], fused[i]) for i in order],
            confident=dense_top >= self.dense_min
            or (dense_top >= self.dense_soft_min and bm25_top >= self.bm25_support),
            detail={"bm25_top": round(bm25_top, 3), "dense_top": round(dense_top, 3)},
        )

    def search(self, query: str, k: int = 5) -> list[tuple[Verse, float]]:
        return self.retrieve(query, k).hits
