"""FastAPI application. Run: uvicorn pramana.main:app --reload (from backend/)."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import FRONTEND_DIR, Settings
from .models import QueryRequest, QueryResponse, Verse
from .pipeline import Pipeline


_pipeline: Pipeline | None = None
_lock = threading.Lock()


def get_pipeline() -> Pipeline:
    """Build the pipeline exactly once. The lock stops concurrent first requests from
    loading the model several times in parallel (which exhausts VRAM and crashes)."""
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = Pipeline(Settings.from_env())
    return _pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pipeline()  # load the model at startup, not on the first request
    yield


app = FastAPI(title="Pramana API", version=__version__, lifespan=lifespan,
              description="Source-verified Ayurveda copilot on AyurParam")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    p = get_pipeline()
    return {
        "status": "ok",
        "version": __version__,
        "llm_backend": p.llm.name,
        "support_scorer": p.scorer_name,
        "corpus_size": len(p.corpus.verses),
        "corpus_searchable": len(p.corpus.searchable),
        "corpus_files": p.corpus.files,
        "corpus_version": p.corpus.version,
        "corpus_all_verified": p.corpus.all_verified,
        "safety_rules": len(p.safety.rules),
        "safety_rules_unreviewed": p.safety.unreviewed_count,
    }


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    return get_pipeline().run(req)


_graphs: dict[str, dict] = {}


@app.get("/api/samprapti")
def list_samprapti() -> list[dict]:
    from .config import DATA_DIR
    from .samprapti import load_graphs

    return [{"id": g["id"], "title": g["title"]} for g in load_graphs(DATA_DIR / "samprapti").values()]


@app.get("/api/samprapti/{graph_id}")
def get_samprapti(graph_id: str) -> dict:
    """Graph with each edge verified (NLI) against its cited passage. Cached per process."""
    from .config import DATA_DIR
    from .samprapti import load_graphs, verify_graph

    if graph_id not in _graphs:
        graphs = load_graphs(DATA_DIR / "samprapti")
        if graph_id not in graphs:
            raise HTTPException(status_code=404, detail="graph not found")
        p = get_pipeline()
        _graphs[graph_id] = verify_graph(graphs[graph_id], p.corpus, p.verifier.scorer, p.verifier.threshold)
    return _graphs[graph_id]


@app.get("/api/verses/{verse_id}", response_model=Verse)
def get_verse(verse_id: str) -> Verse:
    verse = get_pipeline().corpus.by_id.get(verse_id)
    if verse is None:
        raise HTTPException(status_code=404, detail="verse not found")
    return verse


@app.get("/api/search")
def search(q: str = Query(min_length=2), k: int = Query(default=5, ge=1, le=50)) -> list[dict]:
    return [{"score": round(s, 3), "verse": v} for v, s in get_pipeline().retriever.search(q, k)]


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
