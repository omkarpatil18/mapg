"""Offline re-query of the direction step on a finished MAPG run.

For every episode of an old run that reached a final decision, re-ask the (fixed) spatial agent
using the photo the robot saved at that step, the logged heading, and the anchor it had grounded.
The target is then placed directly at  anchor + d0 * unit(theta, phi)  with the corrected
camera->world conversion (no density arg-max, so the direction is exactly the one chosen).

Everything except the direction is reused from the old run (anchor, parsed distance, trajectory),
so this isolates the direction step. It is not a rerun: a full rerun with several seeds is still
needed for a results table.

Output mirrors the run layout so the evaluators can read it unchanged:
    <out_dir>/mspwhere/results_where_multi_agent.json      (same schema as the source run)
    <out_dir>/mspwhere/<episode>  -> symlink to the source episode dir (dsg.json etc.)
    <out_dir>/requery_log.jsonl                            (raw model output per episode)
The script is resumable: episodes already in the output file are skipped.

Usage (from the repo root):
    python -m src.scripts.requery_direction --run-dir .../outputs_msp_multiagent_exp_claude \
        --out-dir .../outputs_msp_multiagent_requery_claude [--limit 5] [--dry-run] [--backend cli]
--backend api needs CLAUDE_API_KEY; --backend cli uses the local `claude` CLI login (subscription).
"""
import argparse
import ast
import copy
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from src.multi_agent.blackboard import Blackboard
from src.multi_agent.geometry import unit_dir

RJ = Path("mspwhere") / "results_where_multi_agent.json"
Q_RE = re.compile(r"Where is[^\"\\\n]{0,160}?\?")


def final_trace(ep_dir: Path):
    """Latest trace step that carries a final decision with kernel params."""
    steps = sorted(ep_dir.glob("trace_step_*.json"), key=lambda p: int(p.stem.split("_")[-1]), reverse=True)
    for f in steps:
        d = json.load(open(f))
        pp = ((d.get("final_decision") or {}).get("pdf_params")) or {}
        if pp.get("theta0") is not None and d.get("agent_yaw") is not None:
            return d
    return None


def load_questions(csv_path: Path):
    """Episode key 'id_scene_floor' -> question. Some floors were relabelled between question-file
    versions, so an 'id_scene' fallback is kept as well."""
    by_key, by_id_scene = {}, {}
    for r in csv.DictReader(open(csv_path)):
        by_key[f"{r['id']}_{r['scene']}_{r['floor']}"] = r["msp_question"]
        by_id_scene[f"{r['id']}_{r['scene']}"] = r["msp_question"]
    return by_key, by_id_scene


def question_of(key: str, ep_dir: Path, payload: dict, questions):
    by_key, by_id_scene = questions
    if key in by_key:
        return by_key[key]
    if key.rsplit("_", 1)[0] in by_id_scene:
        return by_id_scene[key.rsplit("_", 1)[0]]
    for k in ("question", "msp_question"):
        if payload.get(k):
            return payload[k]
    for f in sorted(ep_dir.glob("trace_step_*.json")) + list(ep_dir.glob("llm_outputs.json")):
        m = Q_RE.search(f.read_text(errors="ignore"))
        if m:
            return m.group(0)
    return None


def grounded_anchor(ep_dir: Path):
    """(label, node id) of the anchor the Grounding agent locked, from the latest ledger that has one."""
    steps = sorted(ep_dir.glob("trace_step_*.json"), key=lambda p: int(p.stem.split("_")[-1]), reverse=True)
    for f in steps:
        for e in json.load(open(f)).get("ledger", []):
            det = e.get("details") or {}
            if str(e.get("agent", "")).startswith("Grounding") and det.get("grounded_anchors"):
                ga = det["grounded_anchors"]
                ga = ast.literal_eval(ga) if isinstance(ga, str) else ga
                if ga:
                    return ga[0].get("anchor_label"), ga[0].get("matched_object_id")
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="claude-opus-4-6")
    ap.add_argument("--backend", choices=["api", "cli"], default="api",
                    help="api: Anthropic SDK with CLAUDE_API_KEY; cli: local `claude -p` (subscription login)")
    ap.add_argument("--questions-csv", type=Path,
                    default=Path("/home/artemis/project/datasets/explore-eqa/questions_msp_eval_combined_100.csv"),
                    help="question file the run was generated from (id, scene, floor, msp_question)")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N eligible episodes")
    ap.add_argument("--dry-run", action="store_true", help="list what would be queried; no API calls")
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between calls")
    args = ap.parse_args()

    src = json.load(open(args.run_dir / RJ))
    questions = load_questions(args.questions_csv)
    out_json = args.out_dir / RJ
    out_json.parent.mkdir(parents=True, exist_ok=True)
    done = json.load(open(out_json)) if out_json.exists() else {}
    log = open(args.out_dir / "requery_log.jsonl", "a")

    agent = None
    if not args.dry_run:
        from src.multi_agent.agents.claude_spatial_agent import ClaudeSpatialAgent, ClaudeCliSpatialAgent
        agent = (ClaudeCliSpatialAgent if args.backend == "cli" else ClaudeSpatialAgent)(model_name=args.model)

    counts = {"eligible": 0, "no_final_decision": 0, "no_image": 0, "no_question": 0, "no_anchor_label": 0,
              "skipped_done": 0, "queried": 0, "failed": 0}
    n_calls = 0
    for key, payload in src.items():
        ep_dir = args.run_dir / "mspwhere" / key
        fp = ((payload or {}).get("metrics") or {}).get("final_pred") or {}
        pp = fp.get("pdf_params") or {}
        tr = final_trace(ep_dir)
        if tr is None or pp.get("x0") is None or pp.get("d0") is None:
            counts["no_final_decision"] += 1
            continue
        img = ep_dir / "current_img.png"
        if not img.exists():
            counts["no_image"] += 1
            continue
        q = question_of(key, ep_dir, payload, questions)
        if not q:
            counts["no_question"] += 1
            continue
        a_label, a_id = grounded_anchor(ep_dir)
        if a_label is None:
            counts["no_anchor_label"] += 1
            continue
        counts["eligible"] += 1
        if key in done:
            counts["skipped_done"] += 1
            continue
        if args.limit is not None and n_calls >= args.limit:
            continue
        n_calls += 1

        anchor = [float(pp["x0"]), float(pp["y0"]), float(pp["z0"])]
        # top_k_objects are TARGET candidates, not the anchor; the anchor comes from the grounding ledger
        anchor_obj = {"name": a_label, "id": a_id, "position": anchor, "size": None}
        if args.dry_run:
            print(f"[dry] {key}: {q!r} anchor={anchor_obj['name']} yaw={float(tr['agent_yaw']):+.2f} img={img.name}")
            continue

        bb = Blackboard(q, "where")
        bb.update_state(t=0, pose=np.asarray(tr.get("agent_pose"), float), yaw=float(tr["agent_yaw"]),
                        img_path=str(img), sg_str="", agent_state="", objects=[], frontiers=[])
        res = agent.process(bb, anchor_obj)
        log.write(json.dumps({"episode": key, "question": q, "anchor": anchor_obj, "agent_yaw": bb.agent_yaw_rad, "result": res}) + "\n")
        log.flush()
        if not res.get("ok"):
            counts["failed"] += 1
            continue

        d0 = float(pp["d0"])
        target = (np.asarray(anchor) + d0 * np.asarray(unit_dir(res["theta"], res["phi"]))).tolist()
        new = copy.deepcopy(payload)
        new_fp = new.setdefault("metrics", {}).setdefault("final_pred", {})
        new_fp["target_location"] = target
        new_fp["pdf_params"] = {**pp, "theta0": res["theta"], "phi0": res["phi"],
                                "theta_cam": res["theta_cam"], "theta_front_cam": res["theta_front_cam"],
                                "front_direction": res["front_direction"], "predicate": res["predicate"],
                                "agent_yaw": res["agent_yaw"], "requery": True, "placement": "direct"}
        new_fp["chosen_id"] = "POINT_GUESS"
        done[key] = new
        link = out_json.parent / key
        if not link.exists():
            link.symlink_to(ep_dir.resolve(), target_is_directory=True)
        json.dump(done, open(out_json, "w"), indent=1)
        counts["queried"] += 1
        print(f"[{counts['queried']}] {key}: front={res['front_direction']} ({res['theta_front_cam']:+.2f}) "
              f"pred={res['predicate']} -> theta_world={res['theta']:.2f}")
        time.sleep(args.sleep)

    print(json.dumps(counts, indent=1))
    if args.dry_run:
        print(f"Would make {min(counts['eligible'] - counts['skipped_done'], args.limit or 10**9)} API calls "
              f"({args.model}, one image each).")


if __name__ == "__main__":
    sys.exit(main())
