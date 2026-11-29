"""FastAPI application. Run: uvicorn pramana.main:app --reload (from backend/)."""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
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


_load_error: str | None = None
_warm = False


def _load_in_background() -> None:
    global _load_error, _warm
    try:
        p = get_pipeline()
        # One question end to end, so lazily loaded parts (and CPU caches) are ready before
        # /api/health reports "ok"; otherwise the first visitor's question takes ~40 s.
        try:
            p.run(QueryRequest(question="What are the causes of Prameha?"))
        except Exception:
            pass
        _warm = True
    except Exception as e:  # shown by /api/health instead of a hanging page
        _load_error = f"{type(e).__name__}: {e}"
        raise


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the models at startup, not on the first question. With BACKGROUND_LOAD=1 (cloud
    # deployment that starts on demand) the page is served at once and /api/health reports
    # "loading" until AyurParam is ready, so the first visitor sees a progress message.
    if os.getenv("BACKGROUND_LOAD", "0") == "1":
        threading.Thread(target=_load_in_background, daemon=True).start()
    else:
        get_pipeline()
    yield


app = FastAPI(title="Pramana API", version=__version__, lifespan=lifespan,
              description="Source-verified Ayurveda copilot on AyurParam")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    if (_pipeline is None or not _warm) and os.getenv("BACKGROUND_LOAD", "0") == "1":
        return {"status": "error", "error": _load_error} if _load_error else {"status": "loading"}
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
        "generation": p.s.generation,
        "precomputed_answers": len(p.cache) if p.cache is not None else 0,
        "live_max_new_tokens": p.s.live_max_new_tokens,
    }


@app.get("/api/examples")
def examples() -> list[str]:
    """Questions with a precomputed AyurParam answer (clinical mode, no patient context)."""
    p = get_pipeline()
    if p.cache is None:
        return []
    qs = {e["question"] for e in p.cache.entries.values()
          if e["mode"] == "clinical" and "Patient:" not in e["question"]}
    return sorted(qs)


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    return get_pipeline().run(req)


# ── Background jobs: a live AyurParam run on the CPU demo takes minutes, longer than a browser
# or proxy will hold one request open. The page submits a job and polls it. One worker, because
# the model generates one answer at a time anyway; the queue position is shown to the visitor.
_jobs: dict[str, dict] = {}
_queue: list[str] = []
_executor = ThreadPoolExecutor(max_workers=1)
MAX_JOBS = 200
MAX_QUEUE = 10


def _run_job(job_id: str) -> None:
    job = _jobs[job_id]
    job["status"] = "running"
    job["started"] = time.time()
    try:
        job["result"] = get_pipeline().run(job["request"]).model_dump()
        job["status"] = "done"
    except Exception as e:  # report it to the page instead of failing silently
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
    finally:
        with _lock:
            if job_id in _queue:
                _queue.remove(job_id)


@app.post("/api/jobs")
def submit_job(req: QueryRequest) -> dict:
    with _lock:
        if len(_queue) >= MAX_QUEUE:
            raise HTTPException(status_code=429, detail="Too many questions are waiting. Please try again in a few minutes.")
        while len(_jobs) >= MAX_JOBS:  # forget the oldest finished jobs
            old = next((k for k, j in _jobs.items() if j["status"] in ("done", "error")), None)
            if old is None:
                break
            del _jobs[old]
        job_id = uuid.uuid4().hex
        _jobs[job_id] = {"status": "queued", "request": req, "created": time.time()}
        _queue.append(job_id)
        position = len(_queue) - 1
    _executor.submit(_run_job, job_id)
    return {"id": job_id, "position": position}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    out = {"status": job["status"], "elapsed_s": round(time.time() - job.get("started", job["created"]), 1)}
    if job["status"] == "queued":
        with _lock:
            out["position"] = _queue.index(job_id) if job_id in _queue else 0
    if job["status"] == "done":
        out["result"] = job["result"]
    if job["status"] == "error":
        out["error"] = job["error"]
    return out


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
