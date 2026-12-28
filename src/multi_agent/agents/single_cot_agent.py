"""Ablation "single chain-of-thought agent" (MAPG_ABLATION=single), paper Table III / IV.

One VLM call per step does everything the four MAPG agents and the planner's control logic do, sequentially in one
chain of thought: parse the query, find the named objects, decide whether to explore / move / look around / answer,
and for an answer give the anchor(s) and the TARGET direction (camera-frame angle) and distance. Nothing from MAPG's
reasoning is reused: no Orchestrator, Grounding Agent, Spatial Agent, Verifier, no predicate rule (front + offset), no
anchor locking or room logic. Shared with every method: simulator, scene graph, navigation, step budget, and the
geometry back end that turns (anchor, direction, distance) into a 3D point.
"""
import json
import mimetypes
import os
import re
from typing import Any, Dict, List, Optional

from src.multi_agent.agents.claude_spatial_agent import encode_image
from src.multi_agent.claude_client import make_claude_client

SYS = """
You control a robot that answers spatial questions in a house ("Where is 1 meter left of the couch?", "Where is between
the bed and the dresser?"). Each step you get the question, the robot's current camera image, the objects mapped so far
(scene graph: id, label, position), the unexplored frontiers, the robot pose and your own previous steps.
Think step by step in "reasoning" and do everything yourself:
1. Parse the question: which object(s) it names (the anchors), the relation, and the distance.
2. Find the anchors among the mapped objects and in the image.
3. Decide the action:
   - "explore": go to a frontier (target_id = a frontier id) when an anchor is not mapped yet,
   - "goto_object": walk to a mapped object (target_id = its id), e.g. to see an anchor better,
   - "lookaround": turn 360 degrees on the spot to map the surroundings,
   - "answer": when you can place the target.
4. For "answer" give:
   - anchor_ids: the mapped id(s) of the anchor object(s) (all of them for "between"),
   - relation: one of "directional" (in front of / behind / left of / right of / next to, near), "above", "below",
     "between",
   - target_angle_deg: the horizontal direction from the (first) anchor to the target point, as an angle in the CURRENT
     CAMERA IMAGE: 0 = straight ahead, away from the camera; +90 = towards the left side of the image; -90 = towards the
     right side of the image; 180 = back towards the camera. Not used for above / below / between (give 0),
   - distance_m: the distance from the anchor to the target point in metres,
   - confidence: 0-1.
Output exactly ONE JSON object and nothing else:
{"reasoning": "...", "action": "explore|goto_object|lookaround|answer", "target_id": "id or NONE",
 "anchor_ids": [], "relation": "directional", "target_angle_deg": 0, "distance_m": 0, "confidence": 0}
"""


class SingleCotAgent:
    def __init__(self, model_name: str = "claude-opus-4-6"):
        self.model_name = model_name
        self.client = make_claude_client()
        self.history: List[str] = []

    @staticmethod
    def _json(text: str) -> Dict[str, Any]:
        t = text.strip()
        if "```" in t:
            t = t.split("```json")[-1] if "```json" in t else t.split("```")[1]
            t = t.split("```")[0]
        s, e = t.find("{"), t.rfind("}")
        return json.loads(t[s:e + 1])

    def step(self, question: str, image_path: Optional[str], objects: List[Dict], frontiers: List[Dict],
             agent_pos, agent_yaw: float, steps_left: int) -> Dict[str, Any]:
        objs = [{"id": o["id"], "label": o.get("name", ""), "pos": [round(float(v), 2) for v in o["position"]]} for o in objects]
        frs = [{"id": f["id"], "pos": [round(float(v), 2) for v in f["position"]]} for f in frontiers]
        prompt = f"""Question: {question}
Robot position (Habitat world, metres, y up): {[round(float(v), 2) for v in agent_pos]}   Robot yaw (rad): {agent_yaw:.3f}
Steps left before you must answer: {steps_left}
Mapped objects:
{json.dumps(objs)}
Unexplored frontiers:
{json.dumps(frs)}
Your previous steps:
{chr(10).join(self.history[-12:]) or "(none)"}
"""
        content = [{"type": "text", "text": prompt}]
        if image_path and os.path.exists(image_path):
            content.append({"type": "image", "source": {"type": "base64", "media_type": mimetypes.guess_type(image_path)[0] or "image/png",
                                                         "data": encode_image(image_path)}})
        parsed, err = None, None
        for _ in range(2):
            try:
                r = self.client.messages.create(model=self.model_name, max_tokens=4096, system=SYS,
                                                messages=[{"role": "user", "content": content}])
                parsed = self._json(r.content[0].text)
                break
            except Exception as e:  # malformed JSON / transient API error: ask once more
                err = e
        if parsed is None:
            self.history.append(f"- step failed: {err!r}"[:300])
            return {"ok": False, "error": repr(err)}
        act = str(parsed.get("action", "")).strip().lower()
        tid = re.sub(r"[^A-Za-z0-9_]", "", str(parsed.get("target_id", "NONE") or "NONE")) or "NONE"
        self.history.append(f"- action={act} target={tid} anchors={parsed.get('anchor_ids')} relation={parsed.get('relation')} "
                            f"angle={parsed.get('target_angle_deg')} dist={parsed.get('distance_m')} | {str(parsed.get('reasoning', ''))[:200]}")
        return {"ok": True, **parsed, "action": act, "target_id": tid}
