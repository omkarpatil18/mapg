# Handoff: rerun the CoT / spatial-reasoner and occlusion ablations (paper Tables III and IV)

Written 5 Nov 2026. Branch `mapg/direction-fix`. Read this whole file before launching anything.

## Goal

The paper keeps two ablation tables to justify the agent decomposition (reviewer w1WH, and XhAY-W3 / tbrs-W4 asked for
their setup):

| Table | Rows | Old numbers (object-selection SR) |
|---|---|---|
| III: spatial reasoner vs chain-of-thought | GraphEQA (base) / MAPG with CoT instead of the spatial reasoner / full MAPG | 0.34 / 0.20 / 0.42 |
| IV: occlusion | same three rows, anchor hidden at the spawn | 0.30 / 0.30 / 0.50 |

The old numbers cannot be traced: no outputs of the CoT variant, no GraphEQA occlusion run and no scoring code for these
numbers exist on disk, and the subset / backend / n were never recorded. Rerun all three variants with the current code
and the current scorer, and record n, backend and scoring rule for each table.

## What exists

| Item | Path | Notes |
|---|---|---|
| CoT ablation ("w/o spatial reasoner") | `../Meanings-Measurements-Multi-Agent-Probabilistic-Grounding_old/src/ablations/ablation1/` (`planner_ablation1.py`, `orchestrator_fat.py`, `run_ablation1.py`) | One "fat" orchestrator with curated chain-of-thought replaces Orchestrator + Spatial Agent; grounding, verifier and the analytic kernel engine stay. The fat orchestrator calls **Gemini 2.5 Pro through google-genai** (`GOOGLE_API_KEY`), so the old Table III was most likely Gemini 2.5 Pro. |
| Single-VLM ablation | `..._old/src/ablations/ablation2/` | One VLM does everything. Not in the paper tables. |
| Fat planner in the current repo | `src/planners/multi_agent_fat_planner.py`, `src/scripts/msp_ablation.py` | From the initial release; not wired into `src/scripts/run_multi_agent_benchmark.py`. |
| Occlusion question set | `datasets/explore-eqa/questions_msp_eval_combined_100_ablation_occlusion.csv` + `scene_init_poses_semantic_only_occlusion.csv` | 10 queries = 5 questions x 2 spawns where the anchor starts out of view (floor ids `_8` / `_10` are spawn variants). |
| Old full-MAPG occlusion run | `graph_eqa_swagat/spatial_experiment/outputs_occlusion_ablation/` (3 Mar 2026) | Backend Alibaba (Qwen). Real exploration: up to 20 steps / 23 m. Scored against the old GT: 2/10 within 1 m. |
| Old single-VLM occlusion run | `graph_eqa_swagat/spatial_experiment/outputs_msp_multiagent_exp_bench_ablation2/` | Claude; 8 of 10 episodes recorded, none produced a goal. |

## Known problems to fix first

1. **Occlusion ground truth is bad** (same annotation-session error as the old benchmark): e.g. "2.5 m in front of the
   sofa" is annotated 4.2 m away, "1.5 m above the bed" 0.08 m away. Re-annotate the 10 rows with the v4 annotator
   (`habitat-sim/examples/run_annotator_v4.sh <questions.csv> <poses.csv>`, env `hab_annot`, DISPLAY :1) before scoring.
   The user does the annotation (about 15 min).
2. **The 360-degree warm-up look-around never runs**: `_warmup_like_eqa` in `src/scripts/run_multi_agent_benchmark.py`
   calls `run()` positionally in the wrong argument order. Every MAPG run so far has this bug. For the occlusion table it
   matters (the robot must search). Decide with the user: fix it for the ablations only (and say so), or leave it so all
   tables share the same code. Do not change it silently.
3. **Port the CoT variant to the current code**: the old ablation1 uses `google.generativeai` directly and the old
   agent classes. Rebuild it on the current agent stack (`src/multi_agent/claude_client.py` adapters, so it runs on any
   backend), behind a config switch in `run_multi_agent_benchmark.py` (e.g. `vlm.planner_variant: cot_no_spatial`). Keep
   grounding, verifier, label-space fix (`per_scene_label_space`) and the kernel engine identical to full MAPG; only the
   Orchestrator + Spatial step becomes one CoT prompt that must output anchor id, direction (camera-frame theta or
   front + predicate) and distance.

## Runs

Backend: Gemini 3.7 Flash via OpenRouter (cheapest, best MAPG backend). Add Claude Opus 4.6 only if the user asks.

| Variant | Occlusion set (10) | Full bench (98, both halves) |
|---|---|---|
| Full MAPG | new config `mapg_gemini37flash_occl` | existing run `src/outputs_mapg_gemini37flash_half{1,2}` (do not rerun) |
| MAPG, CoT without spatial reasoner | new | new, `only_rows` not set |
| GraphEQA | new `grapheqa_gemini37flash_occl` | existing run `src/outputs_grapheqa_gemini37flash_half{1,2}` |

Launch pattern (see `graph_eqa_swagat/spatial_experiment/evals/claude_opus46_h2h_20261104/openvlm_queue.sh` and
`between_queue.sh`): `MAPG_CLAUDE_BACKEND=openrouter MAPG_OPENROUTER_MODEL=google/gemini-3.7-flash MAPG_AXIS_SNAP_DEG=0
scripts/run_pilot_docker.sh <cfg> --max_steps 10` for MAPG; `MAPG_RUNNER=grapheqa` for GraphEQA. At most 3 containers and
>= 3.5 GB free RAM (15 GB machine, ~3.3 GB per container). Write every new config with its own `output_path`; never point
a new config at an existing output folder (the runner skips finished questions and appends).

Keep `MAPG_MULTI_ANCHOR` unset (=0) for the ablations unless the user decides the main table moves to the multi-anchor
version; then set it for every MAPG variant alike.

## Scoring

- Scorer: `graph_eqa_swagat/spatial_experiment/evals/claude_opus46_h2h_20261104/halves_score.py` (add flags for the new
  runs the way `--openvlm` was added). Metrics over all queries, failures counted: within 1 m, within 1.5 m, Goal SR,
  anchor pick (MAPG anchor within 0.5 m of the annotated anchor), correct side; GraphEQA confident answers only.
- The old tables used "object selection SR" (in practice a name-similarity check). Replace it with anchor pick and
  goal success; if object-to-object is evaluated by then, use exact-instance top-1.
- For the occlusion set also report steps, trajectory length and wall-clock per episode for each variant (reviewer
  R1-W8 / tbrs-W4; the user wants the occlusion / partial-observability comparison to be elaborate).
- Report n, backend and scoring rule in each caption. With n = 10, say that one query is 10 points.

## Context

- Reviewer responses: `~/Downloads/MAPG_reviewer_responses.html` (w1WH-W1 section shows how the tables are used).
- Appendix draft: `/home/artemis/project/MAPG_paper/appendix_draft_20261105.tex`.
- Main-table numbers and conventions: memory files `claude-h2h-results`, `open-vlm-runs`, `multi-anchor-and-expansion`.
