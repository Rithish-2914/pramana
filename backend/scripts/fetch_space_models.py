"""Docker build steps for the hosted demo.

    python scripts/fetch_space_models.py download   # models only (no project code needed)
    python scripts/fetch_space_models.py index      # load the pipeline once: embeds the corpus

Baking the models into the image means a restarted Space does not download ~14 GB again.
`download` imports nothing from the project, so the Docker layer holding the models is reused
when code or data change. Keep the model IDs in step with pramana/config.py and language.py.
AyurParam is pinned to the revision used for the evaluation in the technical report.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AYURPARAM_REVISION = "27c69eeef492bbc9e2c0048fc1e95959ffc0820e"
HF_MODELS = ["intfloat/multilingual-e5-small", "cross-encoder/nli-deberta-v3-small",
             "cross-encoder/ms-marco-MiniLM-L-6-v2",
             "facebook/nllb-200-distilled-600M"]


def download() -> None:
    from huggingface_hub import snapshot_download

    # AyurParam is a gated repo: it needs an approved Hugging Face login. When the weights were
    # copied in already (e.g. `modal volume put` from a machine that has them), skip it.
    if not (ROOT / "models" / "AyurParam" / "config.json").exists():
        snapshot_download("bharatgenai/AyurParam", revision=AYURPARAM_REVISION,
                          local_dir=str(ROOT / "models" / "AyurParam"))
    for repo in HF_MODELS:
        snapshot_download(repo, cache_dir=str(ROOT / "models" / "hf"),
                          ignore_patterns=["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "rust_model*"])


def index() -> None:
    sys.path.insert(0, str(ROOT / "backend"))
    os.environ["LLM_BACKEND"] = "mock"  # AyurParam itself is loaded when the app starts
    from pramana.config import Settings
    from pramana.pipeline import Pipeline

    p = Pipeline(Settings.from_env())
    print(f"ready: {len(p.corpus.searchable)} passages indexed, retriever {p.retriever_name}, "
          f"scorer {p.scorer_name}, {len(p.cache or [])} precomputed answers")


if __name__ == "__main__":
    {"download": download, "index": index}[sys.argv[1]]()
