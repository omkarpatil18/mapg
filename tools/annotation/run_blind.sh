#!/usr/bin/env bash
# Blind re-annotation (agreement + human baseline). Needs a display.
#   MAPG_ANNOTATOR=<your name> tools/annotation/run_blind.sh <blind.csv> [start_row]
# Environment: MAPG_DATASETS (folder with hm3d/train), MAPG_ANNOT_ENV (conda env, default hab_annot),
#              MAPG_ANNOT_MODE=robot_view (default; free flight only after the anchor is saved) or free
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
Q="${1:?blind.csv from make_blind_set.py}"; START="${2:-0}"
: "${MAPG_ANNOTATOR:?set MAPG_ANNOTATOR=<your name>}"
DATASETS="${MAPG_DATASETS:-$REPO/../datasets}"
unset PYTHONPATH
if command -v conda >/dev/null; then source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${MAPG_ANNOT_ENV:-hab_annot}"; fi
export DISPLAY="${DISPLAY:-:0}" MAPG_ANNOTATOR
cd "$HERE"
exec python blind_annotator.py --questions-csv "$(realpath "$Q")" --hm3d-root "$DATASETS/hm3d" --split train \
  --dataset "$DATASETS/hm3d/train/hm3d_annotated_train_basis.scene_dataset_config.json" \
  --param-file "${MAPG_ANNOT_PARAMS:-/tmp/mapg_annotator_params.json}" --start-index "$START"
