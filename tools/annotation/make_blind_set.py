#!/usr/bin/env python3
"""Make a blind question file for re-annotation: keeps the query, spawn and requested distance, drops the original
anchor and goal, and shuffles the order (fixed seed per annotator) so neighbouring rows do not prime each other.

  python tools/annotation/make_blind_set.py benchmark/mapg_bench/main/questions.csv out.csv --annotator omkar
        [--rows 0-99] [--last 0,10,35]     # --last: rows you may have seen labelled; they go to the end, flagged
"""
import csv, random, argparse, zlib

KEEP = ["qid", "split", "bench_row", "scene", "floor", "msp_question", "predicate", "distance_m",
        "init_x", "init_y", "init_z", "init_angle", "start_region"]


def rows_arg(s, n):
    out = set()
    for part in filter(None, s.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return [i for i in sorted(out) if i < n]


ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--annotator", required=True)
ap.add_argument("--rows", default=""); ap.add_argument("--last", default="")
a = ap.parse_args()
R = list(csv.DictReader(open(a.src)))
idx = rows_arg(a.rows, len(R)) if a.rows else list(range(len(R)))
last = set(rows_arg(a.last, len(R)))
rng = random.Random(zlib.crc32(a.annotator.encode()))
first = [i for i in idx if i not in last]; rng.shuffle(first)
order = first + [i for i in idx if i in last]
with open(a.dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=KEEP + ["seen_before", "anchor_label"])
    w.writeheader()
    for i in order:
        w.writerow({**{k: R[i].get(k, "") for k in KEEP}, "seen_before": int(i in last), "anchor_label": ""})
print(f"{len(order)} queries -> {a.dst} ({len(last & set(idx))} flagged seen_before, at the end)")
