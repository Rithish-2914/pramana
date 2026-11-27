"""Upload the committed repo to a Hugging Face Docker Space.

    huggingface-cli login            # once, with a write token from your own HF account
    .venv/Scripts/python scripts/deploy_space.py <user>/<space-name>

Uploads the files git tracks at HEAD (commit first), with space/README.md as the Space's
README (it holds the Space settings). The Space then builds the Dockerfile; the first build
downloads ~14 GB of models and takes a while.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
SKIP_PREFIXES = ("data/raw/", "space/", "docs/Pramana_Phase1_Proposal.pdf")


def main() -> int:
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        print(__doc__)
        return 2
    repo_id = sys.argv[1]
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print("Uncommitted changes: commit them first (the Space gets what git tracks at HEAD).")
        return 1
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f and not f.startswith(SKIP_PREFIXES) and f != "README.md"]
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "space" / "README.md")))

    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    api.create_commit(repo_id, repo_type="space", operations=ops, commit_message=f"Deploy {sha}")
    print(f"Uploaded {len(ops)} files. Build log: https://huggingface.co/spaces/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
