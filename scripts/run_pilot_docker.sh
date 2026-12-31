#!/usr/bin/env bash
# Run the MAPG benchmark (or, with MAPG_RUNNER=grapheqa, the GraphEQA baseline) inside the Habitat container.
#
#   scripts/run_pilot_docker.sh [cfg_name=mapg_pilot_claude] [extra args for the runner]
#
# Claude backend: if an API key is in $CLAUDE_API_KEY or in ~/.config/mapg/claude_api_key (one line, chmod 600,
# outside the repo), the agents call the Anthropic API with it; otherwise they are served by the local `claude`
# CLI (claude.ai subscription). Force either with MAPG_CLAUDE_BACKEND=api|cli.
#
# What it mounts: this repo at its host path (so Claude Code's trust for the folder applies), the
# datasets at /datasets, the `claude` binary, ~/.claude and ~/.claude.json (the subscription login),
# and a host copy of the SigLIP weights (HF cache). It runs as the host user so nothing in $HOME ends
# up root-owned. The container image is the Sept-2025 Habitat/Hydra image used for the paper runs;
# the repo is not baked into it, so whatever is on the current branch is what runs.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="${1:-mapg_pilot_claude}"; shift || true
IMAGE="${MAPG_IMAGE:-mapg_pilot:habitat}"  # grapheqa_habitat_swagat:20250909-2330 + chmod 755 /root (see scripts/Dockerfile.pilot)
DATASETS="${MAPG_DATASETS:-$REPO/../datasets}"  # must contain hm3d/train
HF_CACHE="${MAPG_HF_CACHE:-$HOME/.cache/mapg_hf}"
# Writable stand-in for $HOME inside the container (matplotlib/habitat caches); ~/.claude is mounted inside it.
CHOME="${MAPG_CONTAINER_HOME:-$HOME/.cache/mapg_container_home}"; mkdir -p "$CHOME/.config"
# Packages the Sept-2025 image lacks (wandb), installed with the image's pip:  pip install --target "$PYLIB" wandb
PYLIB="${MAPG_PYLIB:-$HOME/.cache/mapg_pylib}"
CLAUDE_BIN="$(command -v claude || true)"  # only needed for MAPG_CLAUDE_BACKEND=cli
NAME="mapg_pilot_$(date +%Y%m%d_%H%M%S)_$$"
KEY_FILE="${MAPG_CLAUDE_KEY_FILE:-$HOME/.config/mapg/claude_api_key}"
OPENAI_KEY_FILE="${MAPG_OPENAI_KEY_FILE:-$HOME/.config/mapg/openai_api_key}"
if [ "${MAPG_CLAUDE_BACKEND:-}" = "openai" ]; then
  # OpenAI model behind the same Claude agent / planner code (src/multi_agent/claude_client.py: OpenAIMessagesClient)
  if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$OPENAI_KEY_FILE" ]; then OPENAI_API_KEY="$(tr -d '[:space:]' < "$OPENAI_KEY_FILE")"; fi
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "MAPG_CLAUDE_BACKEND=openai needs OPENAI_API_KEY or $OPENAI_KEY_FILE" >&2; exit 2; }
  export OPENAI_API_KEY MAPG_OPENAI_MODEL="${MAPG_OPENAI_MODEL:-gpt-6-luna}"
  BACKEND=openai; KEY_ENV=(-e MAPG_OPENAI_MODEL -e MAPG_OPENAI_EFFORT -e MAPG_OPENAI_MAX_OUT)
elif [ "${MAPG_CLAUDE_BACKEND:-}" = "openrouter" ]; then
  # OpenRouter (OpenAI-compatible chat completions) behind the same agent / planner code: OpenRouterMessagesClient
  OR_KEY_FILE="${MAPG_OPENROUTER_KEY_FILE:-$HOME/.config/mapg/openrouter_api_key}"
  # an explicit MAPG_OPENROUTER_KEY_FILE (set by the *_asu backends) wins over an OPENROUTER_API_KEY already in the environment
  if [ -f "$OR_KEY_FILE" ] && { [ -z "${OPENROUTER_API_KEY:-}" ] || [ -n "${MAPG_OPENROUTER_KEY_FILE:-}" ]; }; then OPENROUTER_API_KEY="$(tr -d '[:space:]' < "$OR_KEY_FILE")"; fi
  [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "MAPG_CLAUDE_BACKEND=openrouter needs OPENROUTER_API_KEY or $OR_KEY_FILE" >&2; exit 2; }
  export OPENROUTER_API_KEY MAPG_OPENROUTER_MODEL="${MAPG_OPENROUTER_MODEL:-google/gemini-3.7-flash}"
  BACKEND=openrouter; KEY_ENV=(-e OPENROUTER_API_KEY -e MAPG_OPENROUTER_MODEL -e MAPG_OPENROUTER_MAX_OUT -e MAPG_OPENROUTER_PROVIDER_ORDER -e MAPG_OPENROUTER_QUANT -e MAPG_OPENROUTER_BASE_URL)
elif [ -z "${CLAUDE_API_KEY:-}" ] && [ -f "$KEY_FILE" ]; then CLAUDE_API_KEY="$(tr -d '[:space:]' < "$KEY_FILE")"; fi
if [ "${BACKEND:-}" = "openai" ] || [ "${BACKEND:-}" = "openrouter" ]; then :
elif [ -n "${CLAUDE_API_KEY:-}" ]; then
  export CLAUDE_API_KEY ANTHROPIC_API_KEY="$CLAUDE_API_KEY"; BACKEND="${MAPG_CLAUDE_BACKEND:-api}"; KEY_ENV=(-e CLAUDE_API_KEY -e ANTHROPIC_API_KEY)
else
  BACKEND="${MAPG_CLAUDE_BACKEND:-cli}"; KEY_ENV=()
fi
case "${MAPG_RUNNER:-mapg}" in
  mapg)     ENTRY='python src/scripts/run_multi_agent_benchmark.py -cf "$0" --dataset spatial "$@"' ;;
  grapheqa) ENTRY='python src/scripts/run_vlm_planner_eqa_habitat_benchmark.py -cf "$0" "$@"' ;;
  *) echo "MAPG_RUNNER must be mapg or grapheqa" >&2; exit 2 ;;
esac
export OPENAI_API_KEY="${OPENAI_API_KEY:-unused}"  # passed by name below, so the value never shows in `ps`
echo "[run_pilot_docker] runner=${MAPG_RUNNER:-mapg} cfg=$CFG claude backend=$BACKEND${MAPG_OPENAI_MODEL:+ model=$MAPG_OPENAI_MODEL}${MAPG_OPENROUTER_MODEL:+ model=$MAPG_OPENROUTER_MODEL}" >&2

CLI_MOUNTS=()  # the claude CLI and its login, only when present (subscription route, MAPG_CLAUDE_BACKEND=cli)
[ -n "$CLAUDE_BIN" ] && CLI_MOUNTS+=(-v "$CLAUDE_BIN:/usr/local/bin/claude:ro")
[ -d "$HOME/.claude" ] && CLI_MOUNTS+=(-v "$HOME/.claude:$HOME/.claude")
[ -f "$HOME/.claude.json" ] && CLI_MOUNTS+=(-v "$HOME/.claude.json:$HOME/.claude.json")
exec docker run --rm --gpus all --name "$NAME" \
  --user "$(id -u):$(id -g)" \
  -e HOME="$HOME" -e USER="$USER" \
  -e PYTHONPATH="$REPO:/pylib" -e PYTHONUNBUFFERED=1 -e MPLCONFIGDIR="$HOME/.config/matplotlib" -e WANDB_MODE=disabled \
  -e MAPG_CLAUDE_BACKEND="$BACKEND" "${KEY_ENV[@]}" -e MAPG_AXIS_SNAP_DEG -e MAPG_MULTI_ANCHOR -e MAPG_FREE_MARGIN -e MAPG_FREE_MASK -e MAPG_ABLATION -e MAPG_BETWEEN_WAIT -e MAPG_GROUP_SEARCH -e MAPG_GROUP_RADIUS -e MAPG_PLANNER_DUMP -e MAPG_OPENROUTER_REQUIRE_PARAMS -e MAPG_PLANNER_STRUCTURED -e MAPG_FIXES -e MAPG_LOCK_CONF -e MAPG_LOCK_WAIT -e MAPG_VIEW_AGREE_DEG -e MAPG_VIEW_RADIUS -e MAPG_VER2_A_BAN -e MAPG_TRACK_STEP -e MAPG_TRACK_R -e MAPG_BEV_MODE -e MAPG_BEV_MIN_CONF -e MAPG_AXIS_DEG -e MAPG_AXIS_MIN_R -e MAPG_COMP_GATE_DEG -e MAPG_NO_RRD -e MAPG_ORIENT_DEG -e MAPG_ORIENT_DIR -e MAPG_PROGRAM -e MAPG_TASK_NOTE -e MAPG_MAP_CUES -e MAPG_PROMPT_DUMP -e MAPG_OPENROUTER_EXTRA_BODY \
  -e OPENAI_API_KEY -e GOOGLE_API_KEY="${GOOGLE_API_KEY:-unused}" \
  -e DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-unused}" \
  -e HF_HOME=/hf_cache -e HF_HUB_OFFLINE=1 \
  -v "$CHOME:$HOME" \
  -v "$PYLIB:/pylib" \
  -v "$REPO:$REPO" \
  -v "$DATASETS:/datasets" \
  "${CLI_MOUNTS[@]}" \
  -v "$HF_CACHE:/hf_cache" \
  -w "$REPO" --entrypoint bash "$IMAGE" -c '
    source /root/miniforge3/etc/profile.d/conda.sh && conda activate grapheqa
    source /catkin_ws/devel/setup.bash
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
    exec '"$ENTRY" "$CFG" "$@"
