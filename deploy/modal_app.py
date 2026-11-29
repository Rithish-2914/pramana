"""Pramana on Modal (modal.com): the full app on a cloud GPU, with a permanent public link.

From the repo root, with the backend venv's Python (one-time login: `python -m modal setup`):

    python -m modal run deploy/modal_app.py::download   # once: models -> Modal storage (~15 min)
    python -m modal deploy deploy/modal_app.py          # prints https://<workspace>--pramana-web.modal.run

Runs exactly the evaluated configuration: AyurParam (pinned revision) in 4-bit NF4 with
bfloat16 compute on an NVIDIA L4, the NLI verifier, hybrid retrieval and NLLB Hindi.
The container shuts down after 10 idle minutes, so it only uses credit while people use it;
the first visitor after that waits ~1-2 minutes while the page shows a startup message.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = "/root/app"           # pramana/config.py: ROOT = this; models live in ROOT/models
MODELS_DIR = f"{APP_DIR}/models"
# Modal requires a payment method for any GPU, so the free deployment runs on CPU with the
# precomputed-answer mode (GENERATION=cache_first). PRAMANA_GPU=L4 runs the full GPU setup
# (L4 supports bfloat16, like the RTX 3050 used for evaluation) once a card is on the account.
GPU = os.getenv("PRAMANA_GPU", "cpu").strip()
ON_GPU = GPU.lower() not in ("", "cpu", "none")
CPU_CORES = 4  # Modal counts physical cores (2 threads each)

app = modal.App("pramana")
models = modal.Volume.from_name("pramana-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "fastapi>=0.115,<1", "uvicorn[standard]>=0.30", "pydantic>=2.7,<3", "pyyaml>=6.0", "httpx>=0.27",
        "transformers>=4.53,<4.54",  # the version AyurParam's custom model code targets
        "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors>=0.4", "sentencepiece",
        "huggingface_hub>=0.24", "numpy<2.3",
    )
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ROOT / "backend" / "pramana", f"{APP_DIR}/backend/pramana", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "backend" / "scripts" / "fetch_space_models.py",
                    f"{APP_DIR}/backend/scripts/fetch_space_models.py")
    .add_local_dir(ROOT / "data", f"{APP_DIR}/data", ignore=["raw/**", "eval/results/**"])
    .add_local_dir(ROOT / "frontend", f"{APP_DIR}/frontend")
)


@app.function(image=image, volumes={MODELS_DIR: models}, cpu=4, memory=16384, timeout=2 * 60 * 60)
def download() -> None:
    """Download the pinned AyurParam and the other models into the volume and build the
    search index there, so a starting container only reads them."""
    import subprocess

    script = f"{APP_DIR}/backend/scripts/fetch_space_models.py"
    subprocess.run(["python", script, "download"], check=True)
    subprocess.run(["python", script, "index"], check=True)
    models.commit()
    print("Models and index saved to the 'pramana-models' volume.")


@app.function(
    image=image,
    gpu=GPU if ON_GPU else None,
    cpu=CPU_CORES,
    memory=16384,
    volumes={MODELS_DIR: models},
    min_containers=0,       # no idle cost
    max_containers=1,       # one GPU at most: protects the free credit
    scaledown_window=600,   # stay up 10 minutes after the last request
    timeout=600,
)
@modal.concurrent(max_inputs=20)  # serve the page and status checks while an answer is being written
@modal.asgi_app()
def web():
    import sys

    os.environ.update({
        "LLM_BACKEND": "transformers", "AYURPARAM_LOAD_4BIT": "1",
        "BACKGROUND_LOAD": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    if not ON_GPU:
        threads = str(CPU_CORES * 2)
        os.environ.update({"GENERATION": "cache_first", "AYURPARAM_CPU_DTYPE": "bfloat16",
                           "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})
    else:
        os.environ["GENERATION"] = "always"
    sys.path.insert(0, f"{APP_DIR}/backend")
    from pramana.main import app as fastapi_app

    return fastapi_app
