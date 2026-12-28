"""Ablation "MAPG, CoT without the spatial reasoner" (MAPG_ABLATION=cot), ported from the old
src/ablations/ablation1/orchestrator_fat.py onto the current backend adapters.

One "fat" VLM call does the Orchestrator's job (parse anchors / relation / metric) AND the Spatial Agent's job (the
anchor's front in the camera frame), with plain step-by-step chain-of-thought. Removed relative to full MAPG: the
Spatial Agent's structured USE -> COMPANIONS -> FRONT reasoning, its worked examples, the anchor-relative scene-graph
neighbourhood, and the 3-sample vote. Unchanged: grounding, verifier, the predicate rule, the camera->world
conversion and the kernel engine, so the comparison isolates the explicit spatial reasoner.
"""
import json
import math
import mimetypes
import os
from typing import Any, Dict, Optional

from src.multi_agent.agents.claude_spatial_agent import encode_image
from src.multi_agent.blackboard import Blackboard
from src.multi_agent.claude_client import make_claude_client
from src.multi_agent.geometry import (FRONT_DIRECTION_THETA, camera_theta_to_world, phi_from_predicate,
                                      predicate_from_question, target_theta_cam, wrap)

SCHEMA = {
    "reasoning": "string: think step by step about the query, the scene and the anchor's front",
    "target_entity": "string",
    "anchors": [{"label": "single base noun", "modifiers": "adjectives / hints", "metric": "explicit distance or ''"}],
    "composition_logic": "one of none, near, between, intrinsic_front, intrinsic_back, intrinsic_left, intrinsic_right",
    "requires_logical_reasoning": "boolean",
    "front_direction": "one of toward_camera, away_from_camera, left_of_image, right_of_image (front of the FIRST anchor)",
    "front_theta_cam_radians": "number: 0 = away from camera, +1.57 = left of image, -1.57 = right of image, 3.14 = toward camera",
    "confidence": "number 0-1",
}

SYS = f"""
You are the single planner of an ablated robotic spatial-reasoning pipeline. You do the work of the query parser AND the
spatial reasoner in one step. Think step by step (chain of thought) about the grammar of the query, the spatial layout
implied by it, the scene-graph objects, and the image, then:
1. Parse the query into a target and its anchors. Anchor 'label' is a single base noun; adjectives and hints go into
   'modifiers'; explicit distances go ONLY into 'metric'.
2. Decide which way the FRONT of the first (primary) anchor faces in the current image (camera frame).
3. Check GLOBAL FAILURE HISTORY and do not repeat a rejected interpretation.
Output exactly ONE JSON object with these keys and nothing else:
{json.dumps(SCHEMA, indent=2)}
"""


class CotFatAgent:
    def __init__(self, model_name: str = "claude-opus-4-6"):
        self.model_name = model_name
        self.client = make_claude_client()
        self.last: Optional[Dict[str, Any]] = None

    def _ask(self, prompt: str, image_path: Optional[str]) -> str:
        content = [{"type": "text", "text": prompt}]
        if image_path and os.path.exists(image_path):
            content.append({"type": "image", "source": {"type": "base64", "media_type": mimetypes.guess_type(image_path)[0] or "image/png",
                                                         "data": encode_image(image_path)}})
        r = self.client.messages.create(model=self.model_name, max_tokens=4096, system=SYS, messages=[{"role": "user", "content": content}])
        return r.content[0].text

    @staticmethod
    def _json(text: str) -> Dict[str, Any]:
        t = text.strip()
        if "```" in t:
            t = t.split("```json")[-1] if "```json" in t else t.split("```")[1]
            t = t.split("```")[0]
        s, e = t.find("{"), t.rfind("}")
        return json.loads(t[s:e + 1])

    def process(self, blackboard: Blackboard) -> Dict[str, Any]:
        """Returns an Orchestrator-shaped dict (anchors, composition_logic, ...) and keeps the front for spatial()."""
        single = os.path.join(os.path.dirname(blackboard.current_image_path or ""), "current_img.png")
        image_path = single if os.path.exists(single) else blackboard.current_image_path
        objs = [{"id": o.get("id"), "name": o.get("name", ""), "position": [round(float(v), 2) for v in o.get("position", [])]}
                for o in (blackboard.available_objects or []) if isinstance(o, dict)]
        prompt = f"""
Current Question: {blackboard.question}
Mode: {blackboard.mode}
Agent position (Habitat, y up): {blackboard.agent_pose_hab}   Agent yaw (rad): {blackboard.agent_yaw_rad}
Scene graph objects (id, name, centre):
{json.dumps(objs)}
GLOBAL FAILURE HISTORY:
{blackboard.global_history}
"""
        try:
            parsed = None
            for _ in range(2):
                try:
                    parsed = self._json(self._ask(prompt, image_path)); break
                except (ValueError, json.JSONDecodeError):
                    continue
            if parsed is None:
                raise ValueError("no JSON from the fat planner")
            self.last = parsed
            blackboard.append_event("CotFat", "ParseAndFront", {k: (str(v)[:1200] if k == "reasoning" else v) for k, v in parsed.items()}, "PASS")
            return {k: parsed.get(k) for k in ("reasoning", "target_entity", "anchors", "composition_logic", "requires_logical_reasoning")}
        except Exception as e:
            self.last = None
            blackboard.append_event("CotFat", "Error", str(e), "FAIL")
            return {"error": str(e), "anchors": [], "composition_logic": "none"}

    def spatial(self, blackboard: Blackboard, anchor_obj: Dict[str, Any]) -> Dict[str, Any]:
        """Same output contract as the Spatial Agent, built from the fat call's front (no extra VLM call)."""
        p = self.last or {}
        coarse = FRONT_DIRECTION_THETA.get(str(p.get("front_direction", "")).strip().lower())
        fine = p.get("front_theta_cam_radians")
        try:
            fine = float(fine) if fine is not None else None
        except (TypeError, ValueError):
            fine = None
        if coarse is None and fine is None:
            return {"ok": False, "error": "fat planner gave no front"}
        theta_front_cam = fine if coarse is None else (coarse if fine is None or abs(wrap(fine - coarse)) > math.pi / 2 else fine)
        predicate = predicate_from_question(blackboard.question)
        theta_cam = target_theta_cam(predicate, theta_front_cam)
        out = {"ok": True, "theta": camera_theta_to_world(theta_cam, blackboard.agent_yaw_rad), "theta_cam": theta_cam,
               "theta_front_cam": theta_front_cam, "front_direction": p.get("front_direction"), "predicate": predicate,
               "agent_yaw": blackboard.agent_yaw_rad, "phi": phi_from_predicate(predicate), "kappa": 0.0,
               "front_confidence": float(p.get("confidence", 0.0) or 0.0), "target_frontier_id": "NONE",
               "reasoning": str(p.get("reasoning", ""))[:1500], "ablation": "cot_no_spatial_reasoner"}
        blackboard.append_event("CotFat", "KernelParams", {k: v for k, v in out.items() if k != "reasoning"}, "PASS")
        return out
