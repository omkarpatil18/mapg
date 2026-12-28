#!/usr/bin/env bash
# One-time setup for running MAPG-Bench (Linux, NVIDIA GPU, Docker with the NVIDIA container toolkit).
#   scripts/mapg_bench/setup.sh
# 1. Habitat/Hydra image: pulls $MAPG_BASE_IMAGE (default flux04/mapg_habitat:src, the image of README_SETUP.md) and
#    builds the run image mapg_pilot:habitat from scripts/Dockerfile.pilot (adds read access to /root so the
#    container runs as your user).
# 2. Caches the container needs: SigLIP weights (copied out of the image; runs are offline), wandb (installed with the
#    image's pip), a writable $HOME stand-in.
# 3. Checks the HM3D scenes with semantics at $MAPG_DATASETS/hm3d/train (see README_SETUP.md for the download).
# 4. Writes the run configs (src/cfg/mapg_bench/).
# API keys are not handled here: see scripts/mapg_bench/backends.sh.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
BASE="${MAPG_BASE_IMAGE:-flux04/mapg_habitat:src}"
DATASETS="${MAPG_DATASETS:-$REPO/../datasets}"
HF_CACHE="${MAPG_HF_CACHE:-$HOME/.cache/mapg_hf}"; PYLIB="${MAPG_PYLIB:-$HOME/.cache/mapg_pylib}"
echo "== 1. images"
docker image inspect "$BASE" >/dev/null 2>&1 || docker pull "$BASE"
docker build -f scripts/Dockerfile.pilot --build-arg BASE="$BASE" -t mapg_pilot:habitat scripts
echo "== 2. caches"
mkdir -p "$HF_CACHE" "$PYLIB" "$HOME/.cache/mapg_container_home/.config"
if [ -z "$(ls -A "$HF_CACHE" 2>/dev/null)" ]; then
  docker run --rm --user "$(id -u):$(id -g)" -v "$HF_CACHE:/out" --entrypoint bash mapg_pilot:habitat -c 'cp -r /root/.cache/huggingface/. /out/'
fi
if [ ! -d "$PYLIB/wandb" ]; then
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PYLIB:/pylib" --entrypoint bash mapg_pilot:habitat -c \
    'source /root/miniforge3/etc/profile.d/conda.sh && conda activate grapheqa && pip install --quiet --target /pylib wandb'
fi
echo "== 3. data"
if [ -d "$DATASETS/hm3d/train" ]; then echo "HM3D found at $DATASETS/hm3d/train"
else echo "HM3D not found at $DATASETS/hm3d/train: download it (README_SETUP.md) and set MAPG_DATASETS" >&2; fi
echo "MAPG-Bench questions: $REPO/benchmark/mapg_bench (also on https://huggingface.co/datasets/SwagatP/MAPG-Bench)"
echo "== 4. configs"
python3 scripts/mapg_bench/make_configs.py
echo "done. Next: export MAPG_DATASETS=$DATASETS; scripts/mapg_bench/run.sh mapg claude_opus46 main"
