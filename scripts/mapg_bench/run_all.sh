#!/usr/bin/env bash
# Every run behind the paper's tables, at most $MAPG_PARALLEL (default 3) containers at once.
#   scripts/mapg_bench/run_all.sh [main|between|occlusion|ablation|all]   (default all)
# Table I/II: main x 5 backends x {MAPG, GraphEQA}. Between and occlusion/ablation: Claude Opus 4.6.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
WHAT="${1:-all}"; PAR="${MAPG_PARALLEL:-3}"
JOBS=()
if [[ $WHAT == all || $WHAT == main ]]; then
  for b in claude_opus46 gpt6luna gemini25pro qwen3vl235b gemma4_31b; do JOBS+=("mapg $b main" "grapheqa $b main"); done; fi
if [[ $WHAT == all || $WHAT == between ]]; then JOBS+=("mapg claude_opus46 between" "grapheqa claude_opus46 between"); fi
if [[ $WHAT == all || $WHAT == occlusion || $WHAT == ablation ]]; then
  JOBS+=("mapg claude_opus46 occlusion" "mapg claude_opus46 occlusion singlecot" "grapheqa claude_opus46 occlusion"); fi
if [[ $WHAT == all || $WHAT == ablation ]]; then
  JOBS+=("mapg claude_opus46 ablation20" "mapg claude_opus46 ablation20 singlecot" "grapheqa claude_opus46 ablation20"); fi
for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  echo "$(date +%T) start $j"; scripts/mapg_bench/run.sh $j & sleep 30
done
wait; echo "$(date +%T) all runs finished; evaluate with: python src/evals/mapg_bench/evaluate.py"
