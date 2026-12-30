#!/usr/bin/env bash
# VLM backend settings for MAPG-Bench runs. Source it and call `mapg_backend <name>`; it exports the variables that
# scripts/run_pilot_docker.sh passes into the container. Every agent (MAPG) and the planner (GraphEQA) use the same
# backend adapter (src/multi_agent/claude_client.py), so a run differs only in the model that answers.
#   claude_opus46  Claude Opus 4.6 via OpenRouter (anthropic/claude-opus-4.6); set MAPG_CLAUDE_BACKEND=api to call the
#                  Anthropic API directly with CLAUDE_API_KEY instead
#   gpt6luna       gpt-6-luna via the OpenAI API (OPENAI_API_KEY)
#   gemini25pro    google/gemini-2.5-pro via OpenRouter
#   qwen3vl235b    qwen/qwen3-vl-235b-a22b-instruct via OpenRouter, providers pinned, fp8
#   gemma4_31b     google/gemma-4-31b-it via OpenRouter, providers pinned, bf16
#   gemma4_31b_asu gemma4-31b-it on the ASU RC gateway (free; key in ~/.config/mapg/asu_api_key)
#   qwen36_35b_asu qwen36-35b-a3b (Qwen 3.6, vision; non-thinking mode, as thinking took minutes per call) on the ASU RC gateway
#   qwen3vl32b_asu qwen3-vl-32b on the ASU RC gateway (retired there 2026-12-19)
# Keys: OPENROUTER_API_KEY / OPENAI_API_KEY / CLAUDE_API_KEY in the environment, or one line each in
# ~/.config/mapg/{openrouter,openai,claude}_api_key (chmod 600).
mapg_backend() {
  unset MAPG_OPENROUTER_EXTRA_BODY MAPG_OPENROUTER_MODEL MAPG_OPENROUTER_PROVIDER_ORDER MAPG_OPENROUTER_QUANT MAPG_OPENAI_MODEL MAPG_OPENROUTER_BASE_URL MAPG_OPENROUTER_KEY_FILE
  export MAPG_OPENROUTER_MAX_OUT=16000
  case "$1" in
    claude_opus46) export MAPG_CLAUDE_BACKEND="${MAPG_CLAUDE_BACKEND_OVERRIDE:-openrouter}" MAPG_OPENROUTER_MODEL=anthropic/claude-opus-4.6 ;;
    gpt6luna)      export MAPG_CLAUDE_BACKEND=openai MAPG_OPENAI_MODEL=gpt-6-luna ;;
    gemini25pro)   export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=google/gemini-2.5-pro ;;
    qwen3vl235b)   export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=qwen/qwen3-vl-235b-a22b-instruct \
                          MAPG_OPENROUTER_PROVIDER_ORDER=parasail,deepinfra,venice MAPG_OPENROUTER_QUANT=fp8 ;;
    gemma4_31b)    export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=google/gemma-4-31b-it \
                          MAPG_OPENROUTER_PROVIDER_ORDER=crusoe,novita MAPG_OPENROUTER_QUANT=bf16 ;;
    gemma4_31b_asu) export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=gemma4-31b-it \
                          MAPG_OPENROUTER_BASE_URL=https://openai.rc.asu.edu/v1 MAPG_OPENROUTER_KEY_FILE="$HOME/.config/mapg/asu_api_key" ;;
    qwen36_35b_asu) export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=qwen36-35b-a3b \
                          MAPG_OPENROUTER_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}' \
                          MAPG_OPENROUTER_BASE_URL=https://openai.rc.asu.edu/v1 MAPG_OPENROUTER_KEY_FILE="$HOME/.config/mapg/asu_api_key" ;;
    qwen3vl32b_asu) export MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=qwen3-vl-32b \
                          MAPG_OPENROUTER_BASE_URL=https://openai.rc.asu.edu/v1 MAPG_OPENROUTER_KEY_FILE="$HOME/.config/mapg/asu_api_key" ;;
    *) echo "unknown backend '$1' (claude_opus46 | gpt6luna | gemini25pro | qwen3vl235b | gemma4_31b | gemma4_31b_asu | qwen36_35b_asu | qwen3vl32b_asu)" >&2; return 2 ;;
  esac
}
