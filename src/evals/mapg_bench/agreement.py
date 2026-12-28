#!/usr/bin/env python3
"""Inter-annotator agreement and the human baseline for MAPG-Bench.

Each extra annotation file comes from tools/annotation/run_blind.sh (rows keyed by qid). The second annotator is scored
against the original labels with the same metrics as the models (so it can sit in the main table as a ceiling row),
plus anchor agreement and direction agreement. With several files, every pair of annotators is compared on the
queries they share. --rescore also re-scores model runs against either reference ("within tau of ANY annotator").

  python src/evals/mapg_bench/agreement.py --bench benchmark/mapg_bench --split main human_omkar.csv [human_b.csv ...]
        [--rescore results/mapg_bench]
"""
import os, sys, csv, math, glob, argparse, itertools, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E

V3 = lambda r, p: np.array([float(r[p + c]) for c in "xyz"])


def load_human(path, S):
    """-> {row: dict(goal, anchor, sid, label, secs, walk)} for rows the annotator saved."""
    qid2row = {r["qid"]: i for i, r in enumerate(S.rows)}
    out, who = {}, set()
    for r in csv.DictReader(open(path)):
        if r.get("qid") not in qid2row or not str(r.get("ann_pos_x", "")).strip(): continue
        i = qid2row[r["qid"]]
        out[i] = dict(goal=V3(r, "ann_pos_"), anchor=V3(r, "anchor_center_") if str(r.get("anchor_center_x", "")).strip() else None,
                      sid=str(r.get("anchor_sid", "")).split(".")[0], label=r.get("anchor_label", ""), seen=r.get("seen_before") == "1",
                      secs=float(r.get("ann_duration_s") or "nan"), walk=float(r.get("ann_walk_m") or "nan"))
        who.add(r.get("ann_annotator", ""))
    return out, ",".join(sorted(filter(None, who))) or os.path.basename(path)


def ci(k, n):
    lo, hi = E.wilson(k, n)
    return f"{k}/{n} ({100 * k / max(n, 1):.0f}%, CI {lo:.0f}-{hi:.0f})"


def compare(S, A, B, rows, ref_is_bench=False):
    """Agreement of B with A on `rows`. A, B: {row: dict(goal, anchor, sid)}; tau from A's own anchor-goal offset."""
    rows = [i for i in rows if i in A and i in B]; n = len(rows)
    if not n: return None
    err = {i: S.err(B[i]["goal"], i) if ref_is_bench else float(np.linalg.norm((B[i]["goal"] - A[i]["goal"])[[0, 2]]) if not S.vert[i]
                                                                  else np.linalg.norm(B[i]["goal"] - A[i]["goal"])) for i in rows}
    tau = {i: float(np.clip(0.5 * np.linalg.norm(A[i]["goal"] - A[i]["anchor"]), 0.25, 1.0)) if A[i]["anchor"] is not None else S.tau[i] for i in rows}
    same_inst = [i for i in rows if A[i]["sid"] and A[i]["sid"] == B[i]["sid"]]
    near_anc = [i for i in rows if A[i]["anchor"] is not None and B[i]["anchor"] is not None
                and np.linalg.norm((A[i]["anchor"] - B[i]["anchor"])[[0, 2]]) < 1.0]
    dr = [i for i in rows if i in S.dir_rows]
    def yaw(v): return math.atan2(v[2], v[0])
    ang = {i: math.degrees(abs(E.wrap(yaw(B[i]["goal"] - A[i]["anchor"]) - yaw(A[i]["goal"] - A[i]["anchor"])))) for i in dr if A[i]["anchor"] is not None}
    ang_own = {i: math.degrees(abs(E.wrap(yaw(B[i]["goal"] - B[i]["anchor"]) - yaw(A[i]["goal"] - A[i]["anchor"])))) for i in dr
               if A[i]["anchor"] is not None and B[i]["anchor"] is not None}
    e = np.array([err[i] for i in rows])
    return collections.OrderedDict(
        n=n, w05=ci(int((e <= .5).sum()), n), w1=ci(int((e <= 1).sum()), n), gsr=ci(sum(err[i] <= tau[i] for i in rows), n),
        median_m=f"{np.median(e):.2f}", same_anchor=ci(len(same_inst), n), anchor_within_1m=ci(len(near_anc), n),
        dir_within_45=ci(sum(a < 45 for a in ang.values()), len(ang)), same_side=ci(sum(a < 90 for a in ang.values()), len(ang)),
        dir_within_45_own_anchor=ci(sum(a < 45 for a in ang_own.values()), len(ang_own)),
        median_angle=f"{np.median(list(ang.values())):.0f} deg" if ang else "-")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+"); ap.add_argument("--bench", required=True); ap.add_argument("--split", default="main")
    ap.add_argument("--rescore", default="", help="results/mapg_bench folder: re-score runs against any annotator")
    ap.add_argument("--exclude-seen", action="store_true", help="drop rows the annotator flagged seen_before")
    a = ap.parse_args()
    S = E.Split(a.bench, a.split)
    ref = {i: dict(goal=S.ann[i], anchor=S.anc[i], sid=str(S.rows[i].get("anchor_sid", "")).split(".")[0]) for i in range(S.N)}
    H = []
    for f in a.files:
        h, who = load_human(f, S)
        if a.exclude_seen: h = {i: v for i, v in h.items() if not v["seen"]}
        H.append((who, h))
    groups = collections.OrderedDict([("all", list(range(S.N)))] + [(g, [i for i in range(S.N) if S.grp[i] == g]) for g in sorted(set(S.grp))])
    for who, h in H:
        print(f"\n=== {who} vs the original labels ({len(h)} queries annotated; median {np.nanmedian([v['secs'] for v in h.values()]):.0f} s, "
              f"walked {np.nanmedian([v['walk'] for v in h.values()]):.1f} m per query)")
        for g, rows in groups.items():
            r = compare(S, ref, h, rows, ref_is_bench=True)
            if r: print(f"  [{g}] " + " | ".join(f"{k} {v}" for k, v in r.items()))
        P = {i: v["goal"] for i, v in h.items()}
        s = S.summary(P, sorted(h))
        print(f"  as a method row (eval kit, n={s['n']}): w0.5 {s['w05']}  w1 {s['w1']}  GSR {s['gsr']}  median {s['median']:.2f} m  "
              f"angle {s['angle']:.0f}  dir45 {s['dir45']}/{s['n_dir']}  side {s['side']}/{s['n_side']}")
    for (wa, ha), (wb, hb) in itertools.combinations(H, 2):
        r = compare(S, ha, hb, list(range(S.N)))
        if r: print(f"\n=== {wb} vs {wa} (shared queries)\n  " + " | ".join(f"{k} {v}" for k, v in r.items()))
    if a.rescore:
        print("\n=== model runs: single reference vs any annotator (GSR / within 1 m)")
        refs = [ref] + [h for _, h in H]
        for d in sorted(glob.glob(f"{a.rescore}/{a.split}/*")):
            meth = "grapheqa" if os.path.basename(d).startswith("grapheqa") else "mapg"
            P = E.load_preds(f"{d}/**/" + ("claude_images_True.json" if meth == "grapheqa" else "results_where_multi_agent.json"), meth, S)
            rows = [i for i in range(S.N) if all(i in R for R in refs)]
            def ok(i, R, thr):
                if i not in P: return False
                v = P[i] - R[i]["goal"]; e = np.linalg.norm(v) if S.vert[i] else math.hypot(v[0], v[2])
                t = float(np.clip(0.5 * np.linalg.norm(R[i]["goal"] - R[i]["anchor"]), 0.25, 1.0)) if thr == "gsr" and R[i]["anchor"] is not None else (S.tau[i] if thr == "gsr" else 1.0)
                return e <= t
            single = [sum(ok(i, ref, t) for i in rows) for t in ("gsr", "w1")]
            anyr = [sum(any(ok(i, R, t) for R in refs) for i in rows) for t in ("gsr", "w1")]
            print(f"  {os.path.basename(d):28s} n={len(rows)}  GSR {single[0]:3d} -> {anyr[0]:3d}   w1 {single[1]:3d} -> {anyr[1]:3d}")


if __name__ == "__main__":
    main()
