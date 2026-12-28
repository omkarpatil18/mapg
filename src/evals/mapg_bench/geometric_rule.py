"""Geometric (rule-based) target for every bench row, from the annotated anchor instance's semantic OBB + navmesh.
Rule, no learning, no GT target used:
  - horizontal OBB axes: the two OBB axes closest to the floor plane (projected to xz, normalised).
  - FRONT = the one of the 4 axis directions (+-a1, +-a2) with the most free floor in front of it
    (march out from the OBB face at floor height, 5 cm steps up to 3 m, until the navmesh ends) = "away from the wall".
  - behind = -front; object-centric right = front x up (Habitat y-up), left = -right.
  - target = anchor centre + d * dir (same convention as the annotator, which measures from the anchor centre);
    above/below = centre +- d * up. 'between'/other rows: no geometric target.
Writes benchmark/mapg_bench/baselines/geometric_rule_targets.json {qid: {...}}.
Needs habitat_sim (e.g. the annotation env of tools/annotation/README.md):
    MAPG_DATASETS=/path/to/datasets python src/evals/mapg_bench/geometric_rule.py [questions.csv] [out.json]"""
import os, sys, csv, json, math
os.environ.setdefault("MAGNUM_LOG", "quiet"); os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
import numpy as np, habitat_sim

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
QCSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "benchmark/mapg_bench/main/questions.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "benchmark/mapg_bench/baselines/geometric_rule_targets.json")
HM3D = os.path.join(os.environ.get("MAPG_DATASETS", os.path.join(REPO, "..", "datasets")), "hm3d/train")
REL = [("above", "above"), ("below", "below"), ("in front of", "front"), ("behind", "behind"),
       ("left of", "left"), ("to the left", "left"), ("right of", "right"), ("to the right", "right")]
def rel_of(q):
    q = q.lower(); hits = [(q.find(k), v) for k, v in REL if k in q]
    return min(hits)[1] if hits else "other"

rows = [(r["qid"], r) for r in csv.DictReader(open(QCSV))]
by_scene = {}
for b, r in rows: by_scene.setdefault(r["scene"], []).append((b, r))

def make_sim(sc):
    cfg = habitat_sim.SimulatorConfiguration(); cfg.scene_id = f"{HM3D}/{sc}/{sc.split('-')[1]}.basis.glb"
    cfg.scene_dataset_config_file = f"{HM3D}/hm3d_annotated_train_basis.scene_dataset_config.json"
    cfg.load_semantic_mesh = True; cfg.enable_physics = False
    ag = habitat_sim.agent.AgentConfiguration(); s = habitat_sim.sensor.CameraSensorSpec(); s.uuid = "rgb"; s.resolution = [16, 16]
    ag.sensor_specifications = [s]
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [ag]))
    if not sim.pathfinder.is_loaded:
        nm = habitat_sim.NavMeshSettings(); nm.set_defaults(); sim.recompute_navmesh(sim.pathfinder, nm)
    return sim

def free_len(pf, start, d, floor_y, max_len=3.0, step=0.05, gap=0.5):
    """Contiguous free floor along d from the OBB face (xz) at floor height. The first navigable cell may be up to
    0.5 m out (object footprint + agent radius are not navmesh); a direction into a wall never gets one."""
    first = None
    for k in range(0, int(max_len / step) + 1):
        p = np.array([start[0] + d[0] * k * step, floor_y, start[2] + d[2] * k * step], np.float32)
        q = pf.snap_point(p)
        ok = (not np.isnan(q).any()) and abs(q[1] - floor_y) < 0.5 and math.hypot(q[0] - p[0], q[2] - p[2]) < 0.1
        if first is None:
            if ok: first = k
            elif k * step > gap: return 0.0
        elif not ok:
            return (k - first) * step
    return (int(max_len / step) + 1 - (first or 0)) * step

out = {}
for sc, items in by_scene.items():
    sim = make_sim(sc); ss = sim.semantic_scene; pf = sim.pathfinder
    objs = {int(o.semantic_id): o for o in ss.objects if o is not None}
    for b, r in items:
        rel = rel_of(r["msp_question"]); d = float(r["distance_m"])
        c = np.array([float(r["anchor_center_x"]), float(r["anchor_center_y"]), float(r["anchor_center_z"])])
        rec = {"rel": rel, "scene": sc, "anchor_sid": r["anchor_sid"]}
        if rel == "other": out[b] = rec; continue
        if rel in ("above", "below"):
            rec["target"] = (c + d * np.array([0, 1 if rel == "above" else -1, 0])).tolist(); out[b] = rec; continue
        o = objs.get(int(float(r["anchor_sid"])))
        if o is None: rec["err"] = "sid not found"; out[b] = rec; continue
        obb = o.obb; M = np.array(obb.local_to_world)[:3, :3]; half = np.array(obb.half_extents)
        axes = [(M[:, k] / (np.linalg.norm(M[:, k]) + 1e-9), half[k]) for k in range(3)]
        axes = sorted(axes, key=lambda a: abs(a[0][1]))[:2]  # two most horizontal
        # floor height under the anchor: snap the centre to the navmesh
        fy = pf.snap_point(np.array([c[0], c[1], c[2]], np.float32))
        floor_y = float(fy[1]) if not np.isnan(fy).any() and fy[1] <= c[1] + 0.1 else float(c[1]) - 1.0
        for gap in (0.5, 1.5):
            cands = []
            for a, h in axes:
                v = np.array([a[0], 0, a[2]]); v /= (np.linalg.norm(v) + 1e-9)
                for s in (1, -1):
                    dv = s * v; face = np.array(obb.center) + dv * h
                    cands.append((free_len(pf, face, dv, floor_y, gap=gap), dv.tolist()))
            if max(t[0] for t in cands) > 0: break
        rec["gap"] = gap
        cands.sort(key=lambda t: -t[0])
        front = np.array(cands[0][1]); up = np.array([0, 1.0, 0]); right = np.cross(front, up)
        dirs = {"front": front, "behind": -front, "right": right, "left": -right}
        rec.update(front=front.tolist(), free=[round(t[0], 2) for t in cands],
                   front_ambiguous=bool(cands[0][0] - cands[1][0] < 0.3),
                   target=(c + d * dirs[rel]).tolist())
        out[b] = rec
    sim.close(); print(sc, "done", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print("rows", len(out), "with target", sum("target" in v for v in out.values()))
