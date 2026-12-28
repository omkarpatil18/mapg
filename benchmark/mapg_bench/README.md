---
license: cc-by-4.0
task_categories:
- robotics
- visual-question-answering
language:
- en
tags:
- embodied-ai
- spatial-reasoning
- vision-language-navigation
- habitat
- hm3d
pretty_name: MAPG-Bench
size_categories:
- n<1K
configs:
- config_name: main
  data_files: main/questions.csv
- config_name: between
  data_files: between/questions.csv
- config_name: occlusion
  data_files: occlusion/questions.csv
- config_name: commonsense
  data_files: commonsense/questions.csv
---

# MAPG-Bench

MAPG-Bench evaluates **metric-semantic goal grounding during online exploration**: an agent is spawned in an
HM3D scene, receives a query such as *"Where is 1.7 meters above the fireplace?"* or *"Where is 0.5 meters to the
left of the cabinet with white drawers?"*, explores, and must return a 3D goal point. Every query has a
human-annotated goal point, the annotated anchor instance and a fixed spawn pose. It accompanies the paper
*Meanings and Measurements: Multi-Agent Probabilistic Grounding for Vision-Language Navigation*
([code](https://github.com/lakshya-asu/Meanings-Measurements-Multi-Agent-Probabilistic-Grounding)).

The scenes are not included. Download HM3D v0.2 (train split, with semantic annotations) from Matterport under
its own terms; each row names its scene by its HM3D id.

## Splits

| Split | Queries | Scenes | Content |
|---|---|---|---|
| `main` | 100 | 43 (66 scene-floors) | Single-anchor queries: front 35, behind 13, left 13, right 14, above 12, below 4, other 9 (between two objects, near, from). Distances 0.5 to 4 m. |
| `between` | 10 | 6 | Multi-object queries: "Where is between the two arm chairs and the white couch?" (2 or 3 named objects). |
| `occlusion` | 10 | 5 | Five `main`-style questions, each from two spawns where the anchor is out of view at the start. |
| `commonsense` | 24 | 19 | The `main` queries that need more than one object or a perspective: a second object selects the anchor instance ("the chair close to the door", 10), two-object "between" (6), a second object sets the direction ("in front of the door towards the room", 5), perspective or use ("1 meter from the foot of the bed", 2), a vague distance (1). A subset of `main`: same rows, same `qid` and `bench_row`. |

Subsets of `main` used in the paper, marked by columns:
- `subset_ablation20 = 1`: the 20-query ablation set, stratified by relation.
- `subset_multi_object`: the group of each `commonsense` query (`relational`, `between`, `second_object_direction`,
  `perspective`, `vague`); empty for the other 76.

The `commonsense` split can be run on its own, or scored from `main` runs (the evaluator reports it in both cases).

## Columns

| Column | Meaning |
|---|---|
| `qid` | Query id (`main_000` ... `main_099`, `between_00` ..., `occlusion_00` ...). |
| `bench_row` | Row number in `main` (as used in the paper and the evaluation code). |
| `scene`, `floor` | HM3D scene id (e.g. `00534-DBBESbk4Y3k`) and a floor index. In `occlusion`, `floor` 8 / 10 marks the first / second spawn. |
| `msp_question` | The query given to the agent. |
| `predicate`, `distance_m` | Relation label and requested distance in metres. The question text is authoritative: in 5 rows the label differs from the text. |
| `anchor_label`, `anchor_sid` | Anchor category and HM3D semantic instance id. For `between` rows the anchor is a placeholder (`n/a (between)`, centre at the spawn). |
| `anchor_center_x/y/z` | Centre of the anchor instance's semantic oriented bounding box. |
| `ann_pos_x/y/z` | **The annotated goal point.** |
| `init_x/y/z`, `init_angle` | **The spawn pose.** Position of the agent's feet; `init_angle` in radians about +Y, i.e. `rotation = quat_from_angle_axis(init_angle, [0, 1, 0])`. |
| `GT Object 1`, `GT Object 2` | Object categories next to the goal (for the object-to-object reading of an answer). |
| `ann_*` (rest) | Annotation record: marker shape, time stamp, where the annotator stood (`ann_agent_*`), horizontal and requested distance (`ann_dist_horiz`, `ann_dist_req`), whether the save was forced past the distance check (`ann_forced`), tool version. |

All coordinates are in the Habitat world frame of the scene (metres, y up).

## Scoring

The reference evaluator is `src/evals/mapg_bench/evaluate.py` in the code repository. A query without an answer
counts as a miss. Error is the horizontal distance between the predicted and annotated goal (3D for above/below).
The paper reports success within 0.5 m and 1 m (95% Wilson intervals), Goal SR (success within
`clip(0.5 * |goal - anchor centre|, 0.25, 1)` m), the median error, the anchor-to-goal angle error on
front/behind/left/right queries, and whether the goal lies on the annotated side of the anchor.

## How the annotations were made

MAPG-Bench was annotated by about ten members of the LOGOS Lab at Arizona State University, using the annotation
tool released with the code (`tools/annotation/`, with a step-by-step guide). The tool is a first-person
Habitat-Sim viewer that shows, for whatever is under the cursor, its HM3D semantic category and instance id.
For each query the annotator records three things:

1. **Spawn.** They walk to a starting position, face the starting direction and save the pose. Every run of the
   query starts from it.
2. **Anchor.** They point at the object the query refers to and save it. The tool stores the instance id and the
   centre of the instance's semantic bounding box; all distances are measured from this centre.
3. **Goal.** They move a small marker to the spot the query describes and save its 3D position.

While the marker moves, the tool shows its distance from the anchor next to the distance the query asks for
(horizontal, or vertical for above and below). It refuses to save a marker that is off by more than 0.5 m or 50%
of the requested distance, whichever is larger, or that lies on a different floor from the annotator. The check
can be overridden, but the override is recorded, and no query in the release was saved that way. 58 of the 100
`main` queries and all `between` and `occlusion` queries were annotated with this check; the other 42 were
annotated with an earlier version of the tool and checked against the requested distance afterwards.

Conventions:
- The goal marks where the instruction points, even when that spot cannot be reached (behind a sofa standing
  against a wall).
- For objects that have a front (a sofa, a cabinet, a bed), *left* and *right* mostly refer to the object's own
  sides, as seen by someone using it (about four in five of the clear cases). When the object faces the camera,
  its left is on the viewer's right.
- Where several spots satisfy a query, the annotator marks the one a person would most likely mean.

## Citation

```bibtex
@misc{mapg2026,
  title  = {Meanings and Measurements: Multi-Agent Probabilistic Grounding for Vision-Language Navigation},
  year   = {2026},
  eprint = {2603.19166},
  archivePrefix = {arXiv}
}
```
