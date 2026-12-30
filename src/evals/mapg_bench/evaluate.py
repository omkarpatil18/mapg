#!/usr/bin/env python3
"""Evaluate MAPG and GraphEQA runs on MAPG-Bench (the paper's tables).

Results layout written by scripts/mapg_bench/run.sh:
    <results>/<split>/<method>_<backend>/**/results_where_multi_agent.json   (MAPG)
    <results>/<split>/<method>_<backend>/**/claude_images_True.json          (GraphEQA)
Each file maps "<row>_<scene>_<floor>" -> {"metrics": {"final_pred": ...}}; <row> is the row of the split's questions.csv.

Scoring (all queries are the denominator; a query without a goal is a miss):
  error      horizontal distance to the annotated goal, 3D for above/below
  <=0.5 / <=1 m   success within the radius, 95% Wilson interval
  Goal SR    success within tau = clip(0.5 * |goal - anchor centre|, 0.25, 1) m
  median     median error, a miss counts as infinite
  angle      median angle between predicted and annotated anchor->goal direction on front/behind/left/right queries
             (a miss counts as 180 deg); Dir<45 = how many of those are within 45 deg
  side       goal on the annotated side of the anchor (within 90 deg horizontally; sign of dy for above/below);
             "between" and other relations excluded
  GraphEQA   only goals it committed to (final_pred); its last unconfirmed proposal is not used. Its target_point_xyz is
             in the Hydra z-up frame and is converted to Habitat (x, z, -y).
Usage:
    python src/evals/mapg_bench/evaluate.py --bench benchmark/mapg_bench --results results/mapg_bench [--split main]
"""
import argparse, csv, glob, json, math, os, sys
from collections import OrderedDict
import re
import numpy as np

MAPG_FILE, GEQA_FILE = "results_where_multi_agent.json", "claude_images_True.json"
BACKENDS = ["gemma4_31b", "qwen3vl235b", "gemini25pro", "gpt6luna", "claude_opus46"]  # table order: open-weight first
NAMES = {"gemma4_31b": "Gemma-4-31B", "qwen3vl235b": "Qwen3-VL-235B", "gemini25pro": "Gemini 2.5 Pro",
         "gpt6luna": "GPT-6 Luna", "claude_opus46": "Claude Opus 4.6", "claude_opus46_singlecot": "Claude Opus 4.6, single CoT agent"}
REL = [("above", "above"), ("below", "below"), ("in front of", "front"), ("behind", "behind"),
       ("left of", "left"), ("to the left", "left"), ("right of", "right"), ("to the right", "right")]
GROUP = {"front": "front/behind", "behind": "front/behind", "left": "left/right", "right": "left/right",
         "above": "above/below", "below": "above/below"}


def rel_of(q):
    q = q.lower(); hits = [(q.find(k), v) for k, v in REL if k in q]
    return min(hits)[1] if hits else "other"


def wilson(k, n, z=1.959964):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h)), round(100 * (c + h))


def sign_test(a, b):
    """exact two-sided binomial test, H0 p = 0.5"""
    n = a + b
    if n == 0: return 1.0
    k = min(a, b); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
yaw = lambda v: math.atan2(v[2], v[0])
H2H = lambda p: np.array([p[0], p[2], -p[1]], float)


class Split:
    def __init__(self, bench, name):
        self.name = name
        self.rows = list(csv.DictReader(open(os.path.join(bench, name, "questions.csv"))))
        v3 = lambda r, p: np.array([float(r[p + c]) for c in "xyz"])
        self.ann = np.array([v3(r, "ann_pos_") for r in self.rows]); self.anc = np.array([v3(r, "anchor_center_") for r in self.rows])
        self.dcmd = np.array([float(r["distance_m"]) if str(r.get("distance_m", "")).strip() else 0.0 for r in self.rows])
        self.rel = [rel_of(r["msp_question"]) for r in self.rows]
        self.grp = [GROUP.get(x, "other") for x in self.rel]
        self.vert = [g == "above/below" or str(r.get("score_3d", "")).strip() == "1" for g, r in zip(self.grp, self.rows)]   # v2: 'on/in' goals scored in 3D
        self.tau = np.clip(0.5 * np.linalg.norm(self.ann - self.anc, axis=1), 0.25, 1.0)
        # Fixes (MAPG_EVAL_LEGACY=1 restores the paper's scoring):
        #  - "between" rows: anchor_center is the spawn (between split) or an arbitrary object (main), so the
        #    anchor-relative tolerance is meaningless there; use a fixed 0.5 m.
        #  - "near" rows (no direction): score the distance from the anchor only, |r_pred - r_label|.
        legacy = os.environ.get("MAPG_EVAL_LEGACY", "0") == "1"
        q = [r["msp_question"].lower() for r in self.rows]
        # v2 files carry rel_group ('door between the two windows' is a left/right query, not a between query)
        self.between = [(not legacy) and (r["rel_group"] == "between" if r.get("rel_group") else "between" in x) for r, x in zip(self.rows, q)]
        self.near = [(not legacy) and self.rel[i] == "other" and re.search(r"\bnear\b", q[i]) is not None and not self.between[i]
                     for i in range(len(q))]
        self.tau = np.where(self.between, 0.5, self.tau)
        self.N = len(self.rows)
        self.dir_rows = [i for i, g in enumerate(self.grp) if g in ("front/behind", "left/right")]
        self.side_rows = [i for i, g in enumerate(self.grp) if g != "other"]

    def err(self, p, i):
        if self.near[i]:
            return abs(math.hypot(*(p - self.anc[i])[[0, 2]]) - math.hypot(*(self.ann[i] - self.anc[i])[[0, 2]]))
        d = p - self.ann[i]
        return float(np.linalg.norm(d)) if self.vert[i] else float(math.hypot(d[0], d[2]))

    def ang(self, p, i):
        a, b = p - self.anc[i], self.ann[i] - self.anc[i]
        if math.hypot(a[0], a[2]) < 1e-3 or math.hypot(b[0], b[2]) < 1e-3: return 180.0
        return math.degrees(abs(wrap(yaw(a) - yaw(b))))

    def side(self, p, i):
        a, b = p - self.anc[i], self.ann[i] - self.anc[i]
        if self.vert[i]: return bool(np.sign(a[1]) == np.sign(b[1]) and abs(a[1]) > 1e-3)
        return math.hypot(a[0], a[2]) >= 1e-3 and abs(wrap(yaw(a) - yaw(b))) < np.pi / 2

    def errors(self, P):
        return np.array([self.err(P[i], i) if i in P else np.inf for i in range(self.N)])

    def summary(self, P, sub=None):
        sub = list(range(self.N)) if sub is None else sub
        e = self.errors(P)[sub]; n = len(sub)
        dr = [i for i in self.dir_rows if i in sub]; sr = [i for i in self.side_rows if i in sub]
        a = np.array([self.ang(P[i], i) if i in P else 180.0 for i in dr])
        return OrderedDict(n=n, answered=int(sum(i in P for i in sub)), w05=int((e <= .5).sum()), w1=int((e <= 1).sum()),
                           gsr=int(sum(e[k] <= self.tau[i] for k, i in enumerate(sub))), median=float(np.median(e)) if n else np.nan,
                           angle=float(np.median(a)) if len(a) else np.nan, dir45=int((a < 45).sum()), n_dir=len(dr),
                           side=int(sum(self.side(P[i], i) for i in sr if i in P)), n_side=len(sr))


def load_preds(path_glob, method, split):
    P = {}
    for f in sorted(glob.glob(path_glob, recursive=True)):
        for k, v in json.load(open(f)).items():
            i = int(k.split("_", 1)[0])
            if i >= split.N: continue
            sc = k.split("_", 1)[1].rsplit("_", 1)[0]
            assert split.rows[i]["scene"] == sc, f"{f}: key {k} is not row {i} of {split.name} ({split.rows[i]['scene']})"
            fp = (v.get("metrics") or {}).get("final_pred") or {}
            if method == "mapg" and fp.get("target_location") is not None:
                P[i] = np.array(fp["target_location"], float)
            elif method == "grapheqa" and fp.get("target_point_xyz"):
                P[i] = H2H(fp["target_point_xyz"])
    return P


def discover(results, split, folder=None):
    folder = folder or split.name
    runs = OrderedDict()
    for b in BACKENDS + sorted({os.path.basename(d).split("_", 1)[1] for d in glob.glob(f"{results}/{folder}/*_*")} - set(BACKENDS)):
        for m, fn in (("grapheqa", GEQA_FILE), ("mapg", MAPG_FILE)):
            d = f"{results}/{folder}/{m}_{b}"
            if os.path.isdir(d):
                runs[(b, m)] = load_preds(f"{d}/**/{fn}", m, split)
    return runs


def baselines(split, bench):
    out = OrderedDict()
    out["Anchor centre"] = {i: split.anc[i].copy() for i in range(split.N) if split.grp[i] != "other" or True}
    gj = os.path.join(bench, "baselines", "geometric_rule_targets.json")
    if os.path.exists(gj):
        g = json.load(open(gj)); qid = {r["qid"]: i for i, r in enumerate(split.rows)}
        G = {qid[k]: np.array(v["target"], float) for k, v in g.items() if k in qid and "target" in v}
        if G: out["Geometric rule (box axis + free floor)"] = G
    return out


def random_direction(split, reps=500, seed=0):
    rng = np.random.default_rng(seed); acc = []
    for _ in range(reps):
        P = {}
        for i in range(split.N):
            if split.vert[i]: P[i] = split.anc[i] + split.dcmd[i] * np.array([0, rng.choice([-1, 1]), 0])
            else:
                a = rng.uniform(-np.pi, np.pi); P[i] = split.anc[i] + split.dcmd[i] * np.array([math.cos(a), 0, math.sin(a)])
        acc.append(list(split.summary(P).values()))
    return OrderedDict(zip(split.summary({}).keys(), np.mean(acc, 0)))


def fmt_row(label, s, ci=True):
    f = lambda x: "--" if not np.isfinite(x) else f"{x:.2f}"
    w05 = f"{s['w05']:.0f}" + (f" {list(wilson(int(s['w05']), int(s['n'])))}" if ci else "")
    w1 = f"{s['w1']:.0f}" + (f" {list(wilson(int(s['w1']), int(s['n'])))}" if ci else "")
    ang = "--" if not np.isfinite(s["angle"]) or s["angle"] >= 180 else f"{s['angle']:.1f}"
    return (f"{label:40s} {s['answered']:5.0f} | {w05:13s} | {w1:13s} | {s['gsr']:5.0f} | {f(s['median']):6s} | {ang:6s} | "
            f"{s['dir45']:3.0f}/{s['n_dir']:.0f} | {s['side']:3.0f}/{s['n_side']:.0f}")


HDR = f"{'system':40s} {'ans':>5s} | {'<=0.5 m [CI]':13s} | {'<=1 m [CI]':13s} | {'GSR':>5s} | {'median':6s} | {'angle':6s} | {'dir<45':6s} | side"


def report(split, runs, bench, latex=None):
    print(f"\n==================== split '{split.name}': {split.N} queries ====================")
    print(HDR)
    for (b, m), P in runs.items():
        print(fmt_row(f"{NAMES.get(b, b)} / {'MAPG' if m == 'mapg' else 'GraphEQA'}", split.summary(P)))
    for lab, P in baselines(split, bench).items():
        print(fmt_row(f"[given anchor] {lab}", split.summary(P), ci=False))
    print(fmt_row("[given anchor] Random direction (mean of 500)", random_direction(split), ci=False))
    print("\nPaired sign tests, MAPG vs GraphEQA (queries only one of them gets right):")
    for b in [b for b in dict.fromkeys(b for b, _ in runs)]:
        if (b, "mapg") in runs and (b, "grapheqa") in runs:
            em, eg = split.errors(runs[(b, "mapg")]), split.errors(runs[(b, "grapheqa")])
            for r in (1.0, 0.5):
                x, y = int(((em <= r) & (eg > r)).sum()), int(((eg <= r) & (em > r)).sum())
                print(f"  {NAMES.get(b, b):16s} within {r:.1f} m: {x} vs {y}, p = {sign_test(x, y):.3f}")
    print("\nWithin 1 m by relation, MAPG / GraphEQA:")
    for g in ("front/behind", "left/right", "above/below", "other"):
        sub = [i for i in range(split.N) if split.grp[i] == g]
        if not sub: continue
        cells = []
        for b in [b for b in BACKENDS if (b, "mapg") in runs or (b, "grapheqa") in runs]:
            c = [str(int((split.errors(runs[(b, m)])[sub] <= 1).sum())) if (b, m) in runs else "-" for m in ("mapg", "grapheqa")]
            cells.append(f"{NAMES[b]} {c[0]} / {c[1]}")
        print(f"  {g:13s} ({len(sub):3d}): " + " | ".join(cells))
    if split.name in ("main", "commonsense"):
        mo = OrderedDict()
        for i, r in enumerate(split.rows):
            if r.get("subset_multi_object"): mo.setdefault(r["subset_multi_object"], []).append(i)
        if mo:
            allmo = sum(mo.values(), [])
            print(f"\nMulti-object subset ({len(allmo)} queries), within 1 m: total | " + " | ".join(f"{k} ({len(v)})" for k, v in mo.items()))
            for (b, m), P in runs.items():
                e = split.errors(P)
                print(f"  {NAMES.get(b, b):16s} {m:9s} {int((e[allmo] <= 1).sum()):3d} | " + " | ".join(str(int((e[v] <= 1).sum())) for v in mo.values()))
    if split.name in ("between", "occlusion"):
        print("\nPer query error (m):")
        for i, r in enumerate(split.rows):
            print(f"  {i:2d} {r['msp_question'][:70]:70s} " + " ".join(f"{(split.errors(P)[i]):6.2f}" for P in runs.values()))


def report_ablation(main_split, runs, occl_split=None, occl_runs=None):
    """Ablation table: the 20-query subset of the main split (run with only_rows) and the occlusion split.
    Side: every query except "between" (18); Dir.: front, behind, left, right, and "1 meter from the foot of the bed" (14)."""
    sub = [i for i, r in enumerate(main_split.rows) if r.get("subset_ablation20") == "1"]
    q = lambda i: main_split.rows[i]["msp_question"].lower()
    side_rows = [i for i in sub if "between" not in q(i)]
    dir_rows = [i for i in sub if main_split.grp[i] in ("front/behind", "left/right") or " from the " in q(i)]
    print(f"\n==================== ablation: {len(sub)} queries of the main split + occlusion ====================")
    print(f"{'system':44s} <=1 m ({len(sub)}) | side ({len(side_rows)}) | dir <=1 m ({len(dir_rows)}) | occlusion <=1 m | occl. median")
    for key, P in runs.items():
        e = main_split.errors(P)
        sd = sum(main_split.side(P[i], i) for i in side_rows if i in P)
        oc = ""
        if occl_runs and key in occl_runs:
            eo = occl_split.errors(occl_runs[key]); oc = f"{int((eo <= 1).sum())}/{occl_split.N}         | {np.median(eo):.2f}"
        b, m = key
        print(f"{NAMES.get(b, b) + ' / ' + ('MAPG' if m == 'mapg' else 'GraphEQA'):44s} {int((e[sub] <= 1).sum()):5d}     | {sd:5d}     | {int((e[dir_rows] <= 1).sum()):5d}          | {oc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="benchmark/mapg_bench")
    ap.add_argument("--results", default="results/mapg_bench")
    ap.add_argument("--split", default="all", choices=["all", "main", "between", "occlusion", "commonsense", "ablation"])
    a = ap.parse_args()
    for name in (["main", "between", "occlusion", "commonsense"] if a.split == "all" else [a.split] if a.split != "ablation" else []):
        sp = Split(a.bench, name); runs = discover(a.results, sp)
        if not runs:
            print(f"\n[split {name}] no runs under {a.results}/{name}/"); continue
        report(sp, runs, a.bench)
    if a.split in ("all", "ablation"):
        sp = Split(a.bench, "main"); runs = discover(a.results, sp, folder="ablation20")
        so = Split(a.bench, "occlusion"); ro = discover(a.results, so)
        if runs: report_ablation(sp, runs, so, ro)
        else: print(f"\n[ablation] no runs under {a.results}/ablation20/")


if __name__ == "__main__":
    main()
