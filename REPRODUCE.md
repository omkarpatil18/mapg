# Reproducing the MAPG-Bench results

Three steps: set up, run, evaluate. Everything below runs from the repository root.

| What | Where |
|---|---|
| Benchmark (questions, goals, spawns) | `benchmark/mapg_bench/` and [huggingface.co/datasets/SwagatP/MAPG-Bench](https://huggingface.co/datasets/SwagatP/MAPG-Bench) |
| Run configs (one per method, backend and split) | `src/cfg/mapg_bench/`, written by `scripts/mapg_bench/make_configs.py` |
| Run scripts | `scripts/mapg_bench/{setup,run,run_all}.sh`, `backends.sh` |
| Evaluation | `src/evals/mapg_bench/evaluate.py` |
| Annotation tool | `tools/annotation/` |

## 1. Set up

Requirements: Linux, an NVIDIA GPU (the paper runs used 12 GB), Docker with the NVIDIA container toolkit, and
HM3D v0.2 train with semantic annotations (download: `README_SETUP.md`).

```bash
export MAPG_DATASETS=/path/to/datasets      # must contain hm3d/train
scripts/mapg_bench/setup.sh                # pulls the Habitat/Hydra image, builds mapg_pilot:habitat, fills caches, writes configs
```

API keys, as environment variables or one line each in `~/.config/mapg/<name>_api_key`:
`OPENROUTER_API_KEY` (Claude Opus 4.6, Gemini 2.5 Pro, Qwen3-VL-235B, Gemma-4-31B) and `OPENAI_API_KEY` (gpt-6-luna).
The model, provider and precision of each backend are fixed in `scripts/mapg_bench/backends.sh`.

## 2. Run

```bash
scripts/mapg_bench/run.sh mapg claude_opus46 main          # one run: <method> <backend> <split> [variant]
scripts/mapg_bench/run_all.sh                              # every run behind the paper's tables, 3 containers at a time
```

| Paper result | Runs |
|---|---|
| Table I (main), by-relation table, error analysis | `{mapg,grapheqa} x {claude_opus46, gpt6luna, gemini25pro, qwen3vl235b, gemma4_31b} x main` |
| Multi-object "between" set | `{mapg,grapheqa} claude_opus46 between` |
| Ablation (20 queries) | `mapg claude_opus46 ablation20`, `mapg claude_opus46 ablation20 singlecot`, `grapheqa claude_opus46 ablation20` |
| Occlusion | `mapg claude_opus46 occlusion`, `mapg claude_opus46 occlusion singlecot`, `grapheqa claude_opus46 occlusion` |
| Commonsense (multi-object) subset | scored from the `main` runs; or run on its own: `{mapg,grapheqa} <backend> commonsense` |

What is fixed:
- **MAPG** is the final method, which is the code default: multi-anchor composition (one distance and direction
  kernel set per grounded object, combined as a product), group search for "between" queries (up to 6 extra
  exploration steps for a missing object), look-around warm-up, no free-space mask, no axis snapping; at most 10
  decision steps (`--max_steps 10`). The variant `singlecot` (`MAPG_ABLATION=single`) replaces the four agents
  and the control logic with one chain-of-thought call per step.
- **GraphEQA** gets its upstream budget of 20 planning steps; only goals it commits to are scored.
- Both use the per-scene HM3D label space, the same scene-graph pipeline and the same backend adapter.

Outputs go to `results/mapg_bench/<split>/<method>_<backend>[_<variant>]/`, logs to `results/mapg_bench/logs/`.
A rerun skips finished episodes. A main run takes about 3.5 min per episode.

## 3. Evaluate

```bash
python src/evals/mapg_bench/evaluate.py                    # all splits
python src/evals/mapg_bench/evaluate.py --split main       # Table I, sign tests, by relation, multi-object subset
python src/evals/mapg_bench/evaluate.py --split ablation   # ablation table (20 queries + occlusion)
```

The evaluator needs only numpy. Metrics are defined in its docstring and in the dataset card
(`benchmark/mapg_bench/README.md`). The geometric-rule baseline reads `benchmark/mapg_bench/baselines/
geometric_rule_targets.json` (from the annotated anchor's box and the navmesh; `src/evals/mapg_bench/geometric_rule.py`).

VLM outputs vary between identical calls, so a rerun differs by a few queries; in our reruns of the same
configuration the number within 1 m moved by up to 7 of 98.
