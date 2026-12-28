#!/usr/bin/env bash
# Launch the MAPG-Bench annotator (needs a display).
#   tools/annotation/run_annotator.sh <questions.csv> [poses.csv] [start_row]
# questions.csv  a MAPG-Bench split (benchmark/mapg_bench/<split>/questions.csv) or your own file with the same columns
# poses.csv      optional; only for question files without per-row spawn columns (scene_floor,init_x,init_y,init_z,init_angle)
# Environment: MAPG_DATASETS (folder with hm3d/train), MAPG_ANNOT_ENV (conda env, default hab_annot; see README.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
Q="${1:?questions.csv}"; P="${2:-}"; START="${3:-0}"
DATASETS="${MAPG_DATASETS:-$REPO/../datasets}"
unset PYTHONPATH
if [ -n "${MAPG_ANNOT_ENV:-hab_annot}" ] && command -v conda >/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${MAPG_ANNOT_ENV:-hab_annot}"
fi
export DISPLAY="${DISPLAY:-:0}"
cd "$HERE"
exec python mapg_annotator.py --questions-csv "$(realpath "$Q")" ${P:+--poses-csv "$(realpath "$P")"} \
  --hm3d-root "$DATASETS/hm3d" --split train \
  --dataset "$DATASETS/hm3d/train/hm3d_annotated_train_basis.scene_dataset_config.json" \
  --param-file "${MAPG_ANNOT_PARAMS:-/tmp/mapg_annotator_params.json}" --start-index "$START"
