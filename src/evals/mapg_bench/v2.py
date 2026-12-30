#!/usr/bin/env python3
"""MAPG-Bench v2: export every run's predicted goals to one CSV, and score them against any set of labels.

The predictions do not depend on the labels, so a new annotation (a second annotator, corrected goals) only needs
a rescore, not a rerun. Rows are matched by item_id (stable), not by row number.

  python src/evals/mapg_bench/v2.py export [--results results/mapg_bench] [--out results/mapg_bench/v2_predictions.csv]
  python src/evals/mapg_bench/v2.py score  [--pred results/mapg_bench/v2_predictions.csv] [--labels LABELS.csv ...]
LABELS.csv: item_id, ann_pos_x, ann_pos_y, ann_pos_z (others optional); rows it lacks keep the v2 label. With several
--labels files, each is scored separately (e.g. annotator 1, annotator 2).
  python src/evals/mapg_bench/v2.py agree --labels A.csv --labels B.csv     human-human agreement with the same metrics
"""
import argparse, csv, glob, json, os, sys
from collections import OrderedDict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import Split, MAPG_FILE, GEQA_FILE, H2H, wilson

BENCH = "benchmark/mapg_bench_v2"
SPLITS = {"v2main": "main", "v2occlusion": "occlusion"}


def export(results, out):
    rows = []
    for folder, name in SPLITS.items():
        sp = Split(BENCH, name)
        for d in sorted(glob.glob(f"{results}/{folder}/*_*")):
            run = os.path.basename(d); method = run.split("_", 1)[0]
            fn = MAPG_FILE if method == "mapg" else GEQA_FILE
            for f in sorted(glob.glob(f"{d}/**/{fn}", recursive=True)):
                for k, v in json.load(open(f)).items():
                    i = int(k.split("_", 1)[0]); r = sp.rows[i]
                    assert r["scene"] == k.split("_", 1)[1].rsplit("_", 1)[0], (f, k)
                    m = v.get("metrics") or {}; fp = m.get("final_pred") or {}
                    p = None
                    if method == "mapg" and fp.get("target_location") is not None: p = np.array(fp["target_location"], float)
                    elif method != "mapg" and fp.get("target_point_xyz"): p = H2H(fp["target_point_xyz"])
                    rows.append(OrderedDict(run=run, method=method, split=name, row=i, item_id=r["item_id"], scene=r["scene"],
                                            question=r["msp_question"], answered=int(p is not None),
                                            pred_x="" if p is None else f"{p[0]:.4f}", pred_y="" if p is None else f"{p[1]:.4f}",
                                            pred_z="" if p is None else f"{p[2]:.4f}",
                                            steps=m.get("steps", m.get("num_steps", "")), vlm_calls=m.get("vlm_calls", ""),
                                            seconds=m.get("time_s", m.get("episode_time", "")), episode_dir=os.path.relpath(os.path.dirname(f), results) + "/" + k))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} predictions from {len({r['run'] + r['split'] for r in rows})} runs -> {out}")


def labelled(name, labels=None):
    sp = Split(BENCH, name)
    if labels:
        L = {r["item_id"]: r for r in csv.DictReader(open(labels)) if str(r.get("ann_pos_x", "")).strip()}
        n = 0
        for i, r in enumerate(sp.rows):
            if r["item_id"] in L: sp.ann[i] = [float(L[r["item_id"]][f"ann_pos_{c}"]) for c in "xyz"]; n += 1
        sp.tau = np.where(sp.between, 0.5, np.clip(0.5 * np.linalg.norm(sp.ann - sp.anc, axis=1), 0.25, 1.0))
        sp.label_note = f"{os.path.basename(labels)}: {n}/{sp.N} rows relabelled"
    else: sp.label_note = "v2 labels"
    return sp


def preds_by_run(pred_csv, name, sp):
    idx = {r["item_id"]: i for i, r in enumerate(sp.rows)}; P = OrderedDict()
    for r in csv.DictReader(open(pred_csv)):
        if r["split"] != name: continue
        P.setdefault(r["run"], {})
        if r["answered"] == "1": P[r["run"]][idx[r["item_id"]]] = np.array([float(r[f"pred_{c}"]) for c in "xyz"])
    return P


def table(sp, P):
    print(f"\n== {sp.name} ({sp.N} rows; {sp.label_note})")
    print(f"{'run':42s} {'ans':>4s} | {'<=0.5 m':>14s} | {'<=1 m':>14s} | {'GSR':>4s} | {'median':>6s} | {'dir<45':>7s} | side")
    for run, p in P.items():
        s = sp.summary(p)
        print(f"{run:42s} {s['answered']:4d} | {s['w05']:3d} {str(list(wilson(s['w05'], s['n']))):10s} | {s['w1']:3d} {str(list(wilson(s['w1'], s['n']))):10s} | "
              f"{s['gsr']:4d} | {s['median']:6.2f} | {s['dir45']:3d}/{s['n_dir']:<3d} | {s['side']}/{s['n_side']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "score", "agree"])
    ap.add_argument("--results", default="results/mapg_bench"); ap.add_argument("--out", default="results/mapg_bench/v2_predictions.csv")
    ap.add_argument("--pred", default="results/mapg_bench/v2_predictions.csv"); ap.add_argument("--labels", action="append", default=[])
    a = ap.parse_args()
    if a.cmd == "export": return export(a.results, a.out)
    if a.cmd == "agree":
        A, B = a.labels[:2]
        for name in SPLITS.values():
            sp = labelled(name, A); Lb = {r["item_id"]: r for r in csv.DictReader(open(B)) if str(r.get("ann_pos_x", "")).strip()}
            p = {i: np.array([float(Lb[r["item_id"]][f"ann_pos_{c}"]) for c in "xyz"]) for i, r in enumerate(sp.rows) if r["item_id"] in Lb}
            table(sp, OrderedDict([(f"{os.path.basename(B)} vs {os.path.basename(A)}", p)]))
        return
    for lab in (a.labels or [None]):
        for name in SPLITS.values():
            sp = labelled(name, lab); table(sp, preds_by_run(a.pred, name, sp))


if __name__ == "__main__":
    main()
