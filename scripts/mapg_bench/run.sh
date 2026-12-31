#!/usr/bin/env bash
# Run one MAPG-Bench experiment in the Habitat container.
#
#   scripts/mapg_bench/run.sh <method> <backend> <split> [variant]
#     method   mapg | grapheqa
#     backend  claude_opus46 | gpt6luna | gemini25pro | qwen3vl235b | gemma4_31b      (scripts/mapg_bench/backends.sh)
#     split    main (100) | between (10) | occlusion (10) | commonsense (24 rows of main) | ablation20 (20 rows of main)| dir75 (74 directional rows of main)
#     variant  singlecot  (MAPG ablation: one chain-of-thought agent replaces the four agents; ablation20/occlusion)
#
# Config: src/cfg/mapg_bench/<method>_<backend>_<split>[_<variant>].yaml (scripts/mapg_bench/make_configs.py)
# Output: results/mapg_bench/<split>/<method>_<backend>[_<variant>]/ ; log: results/mapg_bench/logs/<same name>.log
# Re-running resumes: finished episodes are skipped.
#
# The final MAPG method is the code default (multi-anchor product of experts, group search for "between", look-around
# warm-up, no free-space mask, no axis snap); MAPG gets --max_steps 10, GraphEQA its upstream budget of 20 steps.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
METHOD="${1:?method}"; BACKEND="${2:?backend}"; SPLIT="${3:?split}"; VARIANT="${4:-}"
NAME="${METHOD}_${BACKEND}_${SPLIT}${VARIANT:+_$VARIANT}"
CFG="mapg_bench/$NAME"
[ -f "src/cfg/$CFG.yaml" ] || { echo "no config src/cfg/$CFG.yaml (run scripts/mapg_bench/make_configs.py)" >&2; exit 2; }
source scripts/mapg_bench/backends.sh; mapg_backend "$BACKEND"
export MAPG_MULTI_ANCHOR=1 MAPG_GROUP_SEARCH=1 MAPG_BETWEEN_WAIT=6 MAPG_FREE_MASK=0 MAPG_AXIS_SNAP_DEG=0
export MAPG_NO_RRD="${MAPG_NO_RRD:-1}"  # skip ~45 MB rerun .rrd per episode (debug only); set 0 to keep
case "$VARIANT" in
  ""|rep*) export MAPG_ABLATION= MAPG_FIXES= ;;  # rep2, ...: repeat of the unchanged planner (run-to-run noise)
  singlecot) export MAPG_ABLATION=single ;;
  fx-*) _v="${VARIANT#fx-}"; export MAPG_ABLATION= MAPG_FIXES="$(echo "${_v%%_rep*}" | tr '+' ',')" ;;  # _repN suffix = replicate  # structural fixes (src/multi_agent/fixes.py)
  *) echo "unknown variant '$VARIANT'" >&2; exit 2 ;;
esac
mkdir -p results/mapg_bench/logs
LOG="results/mapg_bench/logs/$NAME.log"
if [ "$METHOD" = mapg ]; then ARGS=(--max_steps 10); export MAPG_RUNNER=mapg; else ARGS=(); export MAPG_RUNNER=grapheqa; fi
echo "[mapg_bench] $NAME  backend=$MAPG_CLAUDE_BACKEND ${MAPG_OPENROUTER_MODEL:-${MAPG_OPENAI_MODEL:-}}  log=$LOG" >&2
echo "===== $(date) start =====" >> "$LOG"
scripts/run_pilot_docker.sh "$CFG" "${ARGS[@]}" >> "$LOG" 2>&1
echo "[mapg_bench] $NAME done: $(grep -ac Traceback "$LOG" || true) tracebacks" >&2
