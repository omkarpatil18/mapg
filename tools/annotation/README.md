# MAPG-Bench annotation tool

This is the tool the LOGOS Lab (Arizona State University) used to annotate MAPG-Bench. It is a first-person
Habitat-Sim viewer: you walk through an HM3D scene, the object under your cursor is labelled with its semantic
category and instance id, and three keys record a query's spawn pose, its anchor object and its goal point. Every
save is written straight into the question CSV, in the same columns as `benchmark/mapg_bench/<split>/questions.csv`.
Use it to review the benchmark, fix a query, or annotate new queries of your own.

![annotator](annotator_example.jpg)

*Query 99, "Where is 1.7 meters above the fireplace?", opened for review. White: the viewer's status (your position
and heading, the object under the cursor, the marker's distance to the anchor). Green: the query and the distance
check of the cyan goal marker (requested 1.7 m, measured 1.71 m vertically, OK). Yellow: spawn and anchor status
and the main keys.*

## 1. Install (once)

You need a Linux desktop session (the tool opens a window), conda, and HM3D v0.2 *train* with semantic
annotations (download instructions: `README_SETUP.md` in the repository root).

```bash
conda create -n hab_annot python=3.9 -y
conda activate hab_annot
conda install -c conda-forge -c aihabitat habitat-sim=0.3.3 withbullet -y
pip install numpy-quaternion pillow
```

The launcher activates the `hab_annot` environment itself; set `MAPG_ANNOT_ENV` if you named it differently.

## 2. Start the tool

```bash
export MAPG_DATASETS=/path/to/datasets            # the folder that contains hm3d/train
cp benchmark/mapg_bench/main/questions.csv /tmp/my_review.csv
tools/annotation/run_annotator.sh /tmp/my_review.csv              # opens at the first query
tools/annotation/run_annotator.sh /tmp/my_review.csv "" 42        # opens at query (row) 42
```

The second argument is an optional spawn file for older question files that keep spawns separately
(`scene_floor,init_x,init_y,init_z,init_angle`); leave it empty (`""`) for MAPG-Bench files.

**Always work on a copy.** The tool rewrites the whole CSV every time it saves, so do not open the same file in
another program at the same time.

## 3. Get around

| Action | Key / mouse |
|---|---|
| Walk forward / back / left / right | `W` `S` `A` `D` |
| Turn left / right, look up / down | arrow keys, or left-click and drag |
| Fly freely (to look at a marker from above) | `G` toggles free flight; then `Q` / `E` move up / down |
| Show the key help in the terminal | `H` |
| Quit | `Esc` |

The scene loads with you standing at the query's spawn pose. If the query has no spawn yet, you start near the
centre of its `start_region` (if given) or at a random navigable point.

## 4. Annotate a query

Each query takes three saves. The yellow status line shows which ones are done.

**Step 1: spawn.** Walk to where the robot should start and turn to the direction it should face. Press **F5**.
The pose of your feet and your heading are written to `init_x`, `init_y`, `init_z`, `init_angle`. **F7** jumps
back to the saved spawn at any time.

**Step 2: anchor.** Put the cursor on the object the query talks about (for "the cabinet with white drawers", the
right cabinet). The white status line shows the label and instance id of whatever is under the cursor. Press
**F6**. The instance id, its label and the centre of its semantic bounding box are saved (`anchor_sid`,
`anchor_label`, `anchor_center_*`); every distance check is measured from this centre.
For queries with several objects ("between the couch, the green door and the TV"), save the first object with
**F6** and add each further one with **SHIFT+F6** (stored in `anchor_extra`; **CTRL+F6** clears that list).

**Step 3: goal.**
1. Press **O** to bring the cyan marker to 1.5 m in front of you.
2. Move it with **SHIFT + I / K / J / L / U / O**: forward / back / left / right / up / down along your view, in
   6 cm steps; add **ALT** for 1.5 cm steps. It often helps to fly up (**G**) and look down on the marker.
3. Watch the green line: it shows the requested distance and the marker's measured distance from the anchor
   (horizontal; vertical for above / below) and says **OK** when they agree.
4. Press **P** to place the marker, then **ENTER** to save the query and move to the next one.

**If ENTER refuses to save**, the green line says why: the marker is more than 0.5 m or 50 % (whichever is
larger) away from the requested distance, or it is more than 2.5 m above or 0.5 m below your feet (probably on
another floor). Fix the marker and press **P** and **ENTER** again. If you are sure the marker is right,
**SHIFT+ENTER** saves anyway and marks the query with `ann_forced = 1`.

Other keys: **N** goes to the next query without saving; **F12** saves a screenshot (with the status lines) as
`annotator_<time>.png` in the current folder.

## 5. Review a query

A query that already has a goal opens with the cyan marker on it, and the green line shows its distance check.
Walk around to judge it. To change it, move the marker, press **P** and **ENTER**; to keep it, press **N**.

## 6. Annotate your own queries

Make a CSV with one row per query and at least these columns:

```csv
scene,floor,msp_question,predicate,distance_m
00534-DBBESbk4Y3k,0,Where is 1.7 meters above the fireplace?,above,1.7
00307-vDfkYo5VqEQ,0,Where is 4 meters behind the largest couch?,behind,4
```

`scene` is the HM3D scene folder name, `floor` any integer that tells two queries in the same scene apart if you
want, `predicate` one of `in front of`, `behind`, `left of`, `right of`, `above`, `below`, `near`, `between`
(above / below switch the distance check to vertical), and `distance_m` the requested distance in metres. An
optional `start_region` column (an HM3D region id) starts a query without a spawn near that region. Then run the
tool on the file and do steps 1 to 3 for every row. Each save also records where you stood (`ann_agent_*`), the
measured and requested distance (`ann_dist_horiz`, `ann_dist_req`), the time and the tool version.

## 7. Conventions we used for MAPG-Bench

- Distances are measured from the centre of the anchor's semantic bounding box.
- The goal marks where the instruction points, even when the spot cannot be reached (behind a sofa standing
  against a wall).
- For objects with a front (a sofa, a cabinet, a bed), left and right are the object's own sides, as seen by
  someone using it, so they are mirrored from your view when the object faces you.
- Where several spots fit a query, mark the one a person would most likely mean.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Scene GLB not found` | `MAPG_DATASETS` must point to the folder that contains `hm3d/train`. |
| No labels when hovering | The scene has no semantic annotation; use the HM3D v0.2 semantic download. |
| `No module named habitat_sim._ext...` | A different habitat-sim is on `PYTHONPATH`; the launcher unsets it, so start the tool through `run_annotator.sh`. |
| Window does not open | The tool needs a display; set `DISPLAY` (e.g. `:0`) when you run it over SSH with X forwarding. |

## Files

| File | Role |
|---|---|
| `run_annotator.sh` | Launcher (environment, dataset paths). |
| `mapg_annotator.py` | Spawn and anchor keys (F5 / F6 / F7), per-query spawns, review, screenshots. |
| `annotator_guarded.py` | Distance and floor checks, the green status line, the annotation record. |
| `annotator_base.py` | Goal marker, marker movement, reading and writing the CSV. |
| `viewer_hover.py`, `viewer.py` | Habitat-Sim's example viewer (MIT licence) with object labels on hover. |
| `fonts/ProggyClean.ttf` | Status-line font, from Habitat-Sim's `data/fonts`. |
