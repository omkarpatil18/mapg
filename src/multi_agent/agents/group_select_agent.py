"""Group instance selection for multi-object queries ("between the couch, the fireplace and the arm chair").

The Grounding Agent matches each named object on its own. When a label has several instances (three couches in one
house), it can pick one that belongs to a different arrangement. This agent sees every label-matching candidate of every
named object at once, with positions and distances to the other named objects' candidates, plus the current image, and
chooses the instances that together form the arrangement the query describes. It may answer NONE for an object whose
true instance is not among the candidates yet; the planner then explores the frontiers around the objects already found.
"""
import json
import mimetypes
import os
import re
from typing import Any, Dict, List

import numpy as np

from src.multi_agent.agents.claude_spatial_agent import encode_image
from src.multi_agent.blackboard import Blackboard
from src.multi_agent.claude_client import make_claude_client

SYS = """
You are the Group Grounding Agent of a robot. A query names several objects together (for example "between the couch,
the fireplace and the arm chair"). A person who says this is looking at one arrangement: the named objects are the ones
that belong together in that place, normally a few metres apart in the same room, not instances scattered over the house.
For every named object you get its candidates from the robot's scene graph (id, label, position in metres, horizontal
distance to the closest candidate of each other named object) and the robot's current camera image(s).
Choose one candidate per named object so that together they match the query, its descriptions (colour, "white",
"opposite the tv", ...) and the image. Two mentions of the same label ("the two couches") need two different ids.
If the right instance of a named object is not among its candidates (not mapped yet, or every candidate clearly belongs
to another part of the house), answer "NONE" for that object: the robot will then explore around the objects already
found and ask again. Do not force a far-away candidate just to fill the slot.
Also name in "search_around" the candidate you are most sure belongs to the arrangement (best matched in the image and
the description): the robot walks there and looks around once before answering, because the other named objects are
next to it, and you will be asked again with what it maps there.
Output exactly ONE JSON object and nothing else:
{"reasoning": "short", "assignment": [{"slot": 0, "object_id": "object_12 or NONE"}, ...], "search_around": "object_12 or NONE"}
"""


class GroupSelectAgent:
    def __init__(self, model_name: str = "claude-opus-4-6"):
        self.model_name = model_name
        self.client = make_claude_client()

    @staticmethod
    def _json(text: str) -> Dict[str, Any]:
        t = text.strip()
        if "```" in t:
            t = t.split("```json")[-1] if "```json" in t else t.split("```")[1]
            t = t.split("```")[0]
        s, e = t.find("{"), t.rfind("}")
        return json.loads(t[s:e + 1])

    def process(self, blackboard: Blackboard, ents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """ents: from compose.between_entries. Returns {"ok", "assignment": [id or "NONE" per slot], "reasoning"}."""
        P = lambda o: np.asarray(o["position"], float)
        slots = []
        for k, e in enumerate(ents):
            cands = []
            for o in e["cands"]:
                near = {}
                for j, f in enumerate(ents):
                    if j == k or not f["cands"]:
                        continue
                    d = min(float(np.hypot(*(P(o) - P(c))[[0, 2]])) for c in f["cands"] if c["id"] != o["id"]) if any(
                        c["id"] != o["id"] for c in f["cands"]) else None
                    if d is not None:
                        near[f"slot{j} {f['label']}"] = round(d, 2)
                cands.append({"id": o["id"], "label": o["name"], "pos": [round(float(v), 2) for v in o["position"]],
                              "closest_other_named_object_m": near})
            slots.append({"slot": k, "named_object": e["label"], "description": e.get("mod", ""),
                          "grounding_agent_pick": e.get("vlm_pick"), "candidates": cands})
        prompt = f"""Query: {blackboard.question}
Robot position (Habitat, y up): {blackboard.agent_pose_hab}
Named objects and their candidates:
{json.dumps(slots, indent=1)}
"""
        content = [{"type": "text", "text": prompt}]
        ip = blackboard.current_image_path
        if ip and os.path.exists(ip):
            content.append({"type": "image", "source": {"type": "base64", "media_type": mimetypes.guess_type(ip)[0] or "image/png",
                                                         "data": encode_image(ip)}})
        try:
            parsed = None
            for _ in range(2):
                try:
                    r = self.client.messages.create(model=self.model_name, max_tokens=4096, system=SYS,
                                                    messages=[{"role": "user", "content": content}])
                    parsed = self._json(r.content[0].text)
                    break
                except (ValueError, json.JSONDecodeError):
                    continue
            if parsed is None:
                raise ValueError("no JSON from the group agent")
            got = {int(a.get("slot", -1)): str(a.get("object_id", "NONE") or "NONE") for a in parsed.get("assignment", [])
                   if isinstance(a, dict)}
            out = []
            for k, e in enumerate(ents):
                oid = re.sub(r"[^A-Za-z0-9_]", "", got.get(k, "NONE")) or "NONE"
                if oid != "NONE" and not any(c["id"] == oid for c in e["cands"]):
                    oid = "NONE"                          # only label-matching candidates are accepted
                out.append(oid)
            seen = set()
            for k, o in enumerate(out):                   # the same object for two slots: keep the first
                if o != "NONE" and o in seen:
                    out[k] = "NONE"
                seen.add(o)
            sa = re.sub(r"[^A-Za-z0-9_]", "", str(parsed.get("search_around", "NONE") or "NONE")) or "NONE"
            if not any(c["id"] == sa for e in ents for c in e["cands"]):
                sa = "NONE"
            blackboard.append_event("GroupSelect", "Assign", {"assignment": out, "search_around": sa, "reasoning": str(parsed.get("reasoning", ""))[:1200]}, "PASS")
            return {"ok": True, "assignment": out, "search_around": sa, "reasoning": str(parsed.get("reasoning", ""))}
        except Exception as e:
            blackboard.append_event("GroupSelect", "Error", str(e), "FAIL")
            return {"ok": False, "error": str(e)}
