"""Run the Orchestrator alone on every benchmark question and check the spatial programs it writes (no simulator).

  python tools/program/dryrun_orchestrator.py --out results/program_dryrun/<backend>.jsonl [--splits main,between,occlusion]

Backend from the usual MAPG env (scripts/mapg_bench/backends.sh). Reports per question: clauses, problems found by
program.normalize, relation/frame chosen for left/right/front/behind clauses.
"""
import argparse, csv, json, os, sys, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src.multi_agent.blackboard import Blackboard
from src.multi_agent.agents.claude_orchestrator_agent import ClaudeOrchestratorAgent
from src.multi_agent.program import normalize, expand_counts
from src.utils.task_note import with_task_note

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--splits", default="main,between,occlusion")
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
rows = []
for sp in a.splits.split(","):
    for i, r in enumerate(csv.DictReader(open(f"benchmark/mapg_bench/{sp}/questions.csv"))):
        rows.append((sp, i, r))
if a.limit: rows = rows[:a.limit]
agent = ClaudeOrchestratorAgent(model_name=os.environ.get("MAPG_OPENROUTER_MODEL", "claude-opus-4-6"))


def one(item):
    sp, i, r = item
    bb = Blackboard(with_task_note(r["msp_question"]), "where")
    bb.agent_pose_hab = np.array([float(r["init_x"]), float(r["init_y"]), float(r["init_z"])]); bb.agent_yaw_rad = float(r["init_angle"])
    bb.start_pose_hab = bb.agent_pose_hab.round(3).tolist()
    out = agent.process(bb)
    cl, probs = normalize(expand_counts(out)) if isinstance(out, dict) and "error" not in out else ([], [out.get("error", "?")])
    return {"split": sp, "row": i, "question": r["msp_question"], "orch": out, "clauses": cl, "problems": probs}


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with ThreadPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
    res = list(ex.map(one, rows))
    for x in res: f.write(json.dumps(x, default=str) + "\n")
ok = sum(1 for x in res if x["clauses"] and not x["problems"])
frames = collections.Counter((c["relation"], c["frame"], c.get("viewpoint") if c["frame"] == "viewer" else c.get("frame_object"))
                             for x in res for c in x["clauses"] if c["type"] == "dir")
types = collections.Counter(c["type"] for x in res for c in x["clauses"])
print(f"{len(res)} questions; clean programs {ok}; with problems {sum(1 for x in res if x['problems'])}")
print("clause types:", dict(types)); print("dir (relation, frame, viewpoint/frame_object):", frames.most_common(20))
for x in res:
    if x["problems"]: print("PROBLEM", x["split"], x["row"], x["question"][:70], x["problems"][:3])
