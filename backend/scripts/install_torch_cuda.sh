#!/usr/bin/env bash
# Resumable, checksum-verified install of CUDA PyTorch into backend/.venv.
# pip can't resume a broken multi-GB download; curl -C - can. Re-run safely after an interruption.
# Usage (Git Bash, from backend/):  bash scripts/install_torch_cuda.sh
set -euo pipefail

CU="${CU:-cu130}"
VER="${VER:-2.14.1}"
PY_TAG="cp312-cp312-win_amd64"
INDEX="https://download.pytorch.org/whl/${CU}/torch/"
WHEEL="torch-${VER}+${CU}-${PY_TAG}.whl"
DEST="$(cd "$(dirname "$0")/.." && pwd)/../models/wheels"
mkdir -p "$DEST"

# The index page lists each wheel as href="...whl#sha256=<hash>"
HREF=$(curl -sSf "$INDEX" | grep -oE "href=\"[^\"]*torch-${VER}%2B${CU}-${PY_TAG}\.whl#sha256=[0-9a-f]+\"" | head -1 | sed -E 's/^href="|"$//g')
[ -n "$HREF" ] || { echo "Wheel $WHEEL not found on $INDEX"; exit 1; }
SHA="${HREF##*#sha256=}"
URL="${HREF%%#*}"
case "$URL" in http*) ;; *) URL="https://download.pytorch.org${URL}" ;; esac

echo "Downloading $WHEEL (resumable)..."
until curl -fL -C - --retry 10 --retry-delay 5 -o "$DEST/$WHEEL" "$URL"; do
  echo "Interrupted; resuming in 5s..."; sleep 5
done

echo "Verifying sha256..."
GOT=$(sha256sum "$DEST/$WHEEL" | cut -d' ' -f1)
if [ "$GOT" != "$SHA" ]; then
  echo "Checksum mismatch (expected $SHA, got $GOT). Deleting the file; re-run the script."
  rm -f "$DEST/$WHEEL"; exit 1
fi

cd "$(dirname "$0")/.."
.venv/Scripts/python -m pip install --force-reinstall --no-deps "$DEST/$WHEEL"
.venv/Scripts/python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
