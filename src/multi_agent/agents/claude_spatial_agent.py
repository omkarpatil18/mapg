import os
import json
from src.multi_agent.jsonutil import loads_lenient
import math
import base64
import mimetypes
import anthropic
from typing import Dict, Any

from pydantic import BaseModel, Field
from src.multi_agent.blackboard import Blackboard
from src.multi_agent import fixes as FX
from src.multi_agent.claude_client import make_claude_client, ClaudeCliClient
from src.multi_agent.geometry import (
    FRONT_DIRECTION_THETA, camera_theta_to_world, predicate_from_question,
    target_theta_cam, phi_from_predicate, wrap, world_vector_to_camera_theta, bearing_words,
)

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

class SpatialOutput(BaseModel):
    reasoning: str = Field(description="USE -> COMPANIONS -> FRONT -> CHECK -> CONSEQUENCE, written out.")
    used_for: str = Field(description="What the object is for and where its user stands, sits or looks.")
    companion_objects: list = Field(default_factory=list, description="Names of the objects that use involves or faces.")
    front_direction: str = Field(description="Which way the object's FRONT faces in this image: one of "
                                             "'toward_camera', 'away_from_camera', 'left_of_image', 'right_of_image'.")
    front_theta_cam_radians: float = Field(description="Finer azimuth of the object's front, camera frame: "
                                                       "0 = away from camera (straight ahead), +1.57 = left of image, "
                                                       "-1.57 = right of image, 3.14 = toward the camera.")
    confidence: float = Field(description="0-1 confidence that the front was identified correctly.")
    target_frontier_id: str = Field(description="If the object is visible but not grounded, output a frontier id towards the object. Otherwise 'NONE'.")

class SchemaEcho(ValueError):
    """The model returned the JSON schema itself (seen with gemini-2.5-pro) instead of an instance of it."""

ECHO_FIX = ("\n\nYour previous reply repeated the JSON SCHEMA instead of answering. Reply with ONE JSON object that has "
            "these keys filled in with your answer: reasoning, used_for, companion_objects, front_direction, "
            "front_theta_cam_radians, confidence, target_frontier_id. No 'properties', 'type' or 'title' keys.")

class ClaudeSpatialAgent:
    """Asks the VLM ONLY for the object's front direction; the predicate (in front of / behind /
    left of / right of) is resolved in code, in the object's frame (src/multi_agent/geometry.py).
    Earlier versions asked for the target direction directly with "0 = straight ahead"; the model
    then answered "straight ahead" for most predicates, i.e. from its own viewpoint, not the object's."""

    def __init__(self, model_name="claude-opus-4-6"):
        self.model_name = model_name
        # Anthropic SDK with CLAUDE_API_KEY, or the local `claude` CLI on a subscription (see claude_client.py)
        self.client = make_claude_client()

    def _ask(self, sys_prompt: str, prompt: str, image_path: str) -> str:
        """One vision request (Anthropic API). Returns the raw model text."""
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": encode_image(image_path)}},
        ]
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=2048,
            system=sys_prompt,
            messages=[{"role": "user", "content": content}],
        )
        return response.content[0].text

    @staticmethod
    def neighbour_list(blackboard: Blackboard, anchor_obj: Dict[str, Any], radius: float = 4.0, maxn: int = 14) -> list:
        """The scene graph MAPG has built so far (blackboard.available_objects, Habitat frame), relative to the anchor:
        [(distance, name, camera-frame bearing from the anchor, height difference)], nearest first. This is the robot's own
        perception, the same list the grounding agent reads and the same graph GraphEQA's planner receives in full."""
        try:
            anc = [float(v) for v in anchor_obj["position"]]
        except Exception:
            return []
        out = []
        for o in blackboard.available_objects or []:
            if not isinstance(o, dict) or o.get("id") == anchor_obj.get("id"): continue
            try: p = [float(v) for v in o["position"]]
            except Exception: continue
            v = [p[0] - anc[0], p[1] - anc[1], p[2] - anc[2]]
            r = math.hypot(v[0], v[2])
            # walls/floors/ceilings are extended surfaces; their single mapped centre can sit on either side of the object
            if r < 0.15 or r > radius or str(o.get("name", "")).lower() in ("floor", "ceiling", "frontier", "wall"): continue
            th = world_vector_to_camera_theta(v, blackboard.agent_yaw_rad)
            out.append((r, str(o.get("name", "object")), th, v[1]))
        out.sort(key=lambda t: t[0])
        return out[:maxn]

    @staticmethod
    def open_floor_text(blackboard: Blackboard, anchor_obj: Dict[str, Any], name: str, r_min: float = 0.3, r_max: float = 2.5) -> str:
        """Which side of the anchor the robot's mapped free space (Hydra place nodes, blackboard.free_discs) lies on: the
        clearance-weighted mean bearing of free-space discs 0.3-2.5 m away. Empty when unknown or not clearly one-sided."""
        discs = getattr(blackboard, "free_discs", None) or []
        try:
            ax, az = float(anchor_obj["position"][0]), float(anchor_obj["position"][2])
        except Exception:
            return ""
        sx = sz = wsum = 0.0
        for x, z, c in discs:
            dx, dz = x - ax, z - az; r = math.hypot(dx, dz)
            if r_min <= r <= r_max:
                sx += c * dx / r; sz += c * dz / r; wsum += c
        if wsum <= 0 or math.hypot(sx, sz) / wsum < 0.35:
            return ""
        th = world_vector_to_camera_theta([sx, 0.0, sz], blackboard.agent_yaw_rad)
        return f"  - open floor (free space the robot has mapped within 2.5 m): mostly {bearing_words(th)} of the {name}"

    @staticmethod
    def format_neighbours(nb: list, name: str) -> str:
        lines = [f"  - {n}: {r:.1f} m from the {name}, direction {bearing_words(th)}" + (f", {dy:+.1f} m higher" if abs(dy) > 0.6 else "")
                 for r, n, th, dy in nb]
        return "\n".join(lines) if lines else "  (nothing else mapped within 4 m yet)"

    @staticmethod
    def neighbourhood_text(blackboard: Blackboard, anchor_obj: Dict[str, Any], radius: float = 4.0, maxn: int = 14) -> str:
        if "position" not in anchor_obj:
            return "  (anchor position unknown)"
        return ClaudeSpatialAgent.format_neighbours(ClaudeSpatialAgent.neighbour_list(blackboard, anchor_obj, radius, maxn),
                                                    anchor_obj.get("name", "object"))

    @staticmethod
    def _parse_front(text: str) -> Dict[str, Any]:
        """One model answer -> {theta (camera frame), front_direction, confidence, parsed}. The coarse label is the
        primary answer; the fine angle refines it only when the two agree (within 90 deg), otherwise it is ignored."""
        text = text.strip()
        if "```json" in text:
            text = text.split("```json")[-1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[-1].split("```")[0].strip()
        parsed = loads_lenient(text)
        if isinstance(parsed, dict) and "properties" in parsed and "front_direction" not in parsed:
            raise SchemaEcho("reply repeated the JSON schema instead of filling it in")
        front_dir = str(parsed.get("front_direction", "")).strip().lower()
        coarse = FRONT_DIRECTION_THETA.get(front_dir)
        fine = parsed.get("front_theta_cam_radians")
        fine = float(fine) if fine is not None else None
        if coarse is None and fine is None:
            raise ValueError(f"no usable front direction in {parsed}")
        if coarse is None:
            theta = fine
        elif fine is None or abs(wrap(fine - coarse)) > math.pi / 2:
            theta = coarse
        else:
            theta = fine
        return {"theta": float(theta), "front_direction": front_dir, "confidence": float(parsed.get("confidence", 0.0) or 0.0), "parsed": parsed}

    def process(self, blackboard: Blackboard, anchor_obj: Dict[str, Any]) -> Dict[str, Any]:
        if not blackboard.current_image_path or not os.path.exists(blackboard.current_image_path):
            blackboard.append_event("Spatial(Claude)", "Error", "No image for spatial kernel", "FAIL")
            return {"ok": False, "error": "No image available."}

        # get_latest_image returns a 3-view keyframe composite (current_img_N.png) in which the object is shrunken; the front
        # is judged on the full-resolution current view (current_img.png, same pose as agent_yaw_rad) when it exists
        single = os.path.join(os.path.dirname(blackboard.current_image_path), "current_img.png")
        image_path = single if os.path.exists(single) else blackboard.current_image_path

        name = anchor_obj.get("name", "object")
        nb = self.neighbour_list(blackboard, anchor_obj)
        neighbours = self.format_neighbours(nb, name) if "position" in anchor_obj else "  (anchor position unknown)"
        of = self.open_floor_text(blackboard, anchor_obj, name)
        if of:
            neighbours += "\n" + of
        if getattr(blackboard, "wall_axis", None):   # MAPG_MAP_CUES=1 (src/scene_graph/map_cues.py; GraphEQA gets the same)
            from src.scene_graph import map_cues as MC
            neighbours += "\n" + MC.wall_text_camera_frame(blackboard.wall_axis, blackboard.agent_yaw_rad)
        # MAPG_FIXES=mark: ring the grounded anchor in the photo (projected from the robot's pose), so the front is judged
        # on the object the robot grounded, not on another instance in view
        marked = False
        if FX.on("mark"):
            mpath = os.path.join(os.path.dirname(image_path), "current_img_marked.png")
            try:
                marked = FX.mark_anchor(image_path, mpath, anchor_obj.get("position"), getattr(blackboard, "agent_pose_hab", None),
                                        blackboard.agent_yaw_rad)
            except Exception:
                marked = False
            if marked:
                image_path = mpath
        mark_line = (f"The {name} the robot grounded is circled in RED in the photo; judge THAT object (the ring is a robot overlay, not part of the scene).\n        "
                     if marked else "")
        # MAPG_FIXES=companion: the model names the listed object the front faces; its bearing comes from the scene graph
        comp_line = ("COMPANION BEARING: if the front faces one of the objects in the scene-graph list (the user's companion object, e.g. the\n"
                     "        screen a sofa faces, the desk a chair is pushed under), put its exact name from the list in 'front_faces_object';\n"
                     "        the robot then takes the front direction from that object's mapped position. Otherwise put 'none'.\n"
                     if FX.on("companion") else "")
        schema = SpatialOutput.model_json_schema()
        if FX.on("companion"):
            schema["properties"]["front_faces_object"] = {"type": "string", "description": "Exact name of the listed object the front faces, or 'none'."}
        sys_prompt = f"""
        SYSTEM: You are the spatial-reasoning engine of a robot. You get a photo of the Reference Object and a text list of
        what the robot's own 3-D scene graph has discovered around it so far (names, distances, directions in the camera frame).
        YOUR GOAL: decide which way the FRONT of the Reference Object faces.

        Think about the object's purpose, not about where you are standing. Follow this pattern and write the steps in 'reasoning':
          USE         -> what is this object for, and where does its user stand, sit or look while using it?
          COMPANIONS  -> which other objects does that use involve or face? Find them in the photo or in the scene-graph list and note their direction.
          FRONT       -> therefore the front faces <direction>. If the object has no user-defined front, say so and fall back to the side
                         that faces the open room rather than a wall, with low confidence.
          CHECK       -> is that consistent with what the photo shows (which side of the object is visible)?

        Four worked examples, deliberately on objects you will not be asked about:
          * lectern.      USE: a speaker stands behind it facing an audience. COMPANIONS: rows of chairs are 'to the LEFT (+80 deg)'.
            FRONT: faces the audience -> LEFT (+1.57).
          * barber chair. USE: a customer sits facing a mirror. COMPANIONS: the mirror is 'straight ahead (-5 deg)' on a wall 0.8 m away.
            FRONT: faces the mirror -> away from the camera (0.0).
          * bookshelf.    USE: a reader stands in front of the shelves to take a book. COMPANIONS: a wall is 'toward the camera (closer to you) (+175 deg)' 0.2 m away,
            so the shelves open toward the camera. FRONT: toward the camera (3.14).
          * coat rack (free-standing pole). USE: coats hang on it from any side; no user-defined front. COMPANIONS: none that matter.
            FRONT: no intrinsic front -> the side facing the room, away from the nearest wall ('to the LEFT (+85 deg)') -> RIGHT (-1.57), low confidence.

        Do not assume the front faces you; 'toward_camera' is right only when the use-side is the one you see.
        The scene-graph list is a noisy map: positions are object centres, it does not say which wall anything stands against
        or hangs on, and it may be incomplete. The PHOTO is the authority on what you can actually see; use the list to locate
        companions and to resolve what the photo leaves ambiguous, never to overrule a side you can clearly see.
        {comp_line}IGNORE the distance in the question: only the object's FRONT matters here. Words in the question that name another
        object or room the object faces or opens onto ("the door towards the room") are evidence for the front.
        Check GLOBAL FAILURE HISTORY: if a previous front direction was rejected, reconsider it.
        If the object is visible but the grounding agent could not ground it, give a frontier id towards it in 'target_frontier_id', else 'NONE'.

        CAMERA FRAME for 'front_theta_cam_radians' (top-down azimuth of the direction the object's FRONT faces):
          3.14 = toward the camera (the front faces you), 0.00 = away from the camera (you see its back),
          +1.57 = the front faces the LEFT side of the image, -1.57 = the RIGHT side.

        CRITICAL INSTRUCTION: You MUST output exactly ONE valid JSON object matching the schema below. Do not include any other text.
        Schema:
        {json.dumps(schema, indent=2)}
        """

        prompt = f"""
        {mark_line}Reference Object: {name} (ID: {anchor_obj.get("id")})
        Question the robot must answer later: "{blackboard.question}" (ignore the distance; only the object's FRONT matters now).

        Objects discovered so far in the robot's scene graph, with distance from the {name} and the direction FROM the {name} TO each object,
        in the camera frame (0 deg = farther from the camera, +90 = left of image, -90 = right, +-180 = back toward the camera):
        {neighbours}

        Available Frontiers: {blackboard.available_frontiers}

        GLOBAL FAILURE HISTORY (VERIFIER FEEDBACK):
        {blackboard.global_history}
        """

        try:
            # Self-consistency: the front answer flips between identical calls often enough to move a small benchmark,
            # so sample it k times (MAPG_SPATIAL_VOTES, default 3) and combine with a confidence-weighted circular mean.
            k = max(1, int(os.environ.get("MAPG_SPATIAL_VOTES", "3")))
            samples, errors = [], []
            for _ in range(k):
                try:
                    try:
                        samples.append(self._parse_front(self._ask(sys_prompt, prompt, image_path)))
                    except SchemaEcho:  # only on a schema echo: ask once more with an explicit correction
                        samples.append(self._parse_front(self._ask(sys_prompt, prompt + ECHO_FIX, image_path)))
                except Exception as e:  # one bad sample must not sink the step
                    errors.append(str(e)[:200])
            if FX.on("companion"):
                for s_ in samples:
                    t = FX.companion_theta(s_["parsed"].get("front_faces_object"), nb)
                    s_["companion"] = s_["parsed"].get("front_faces_object")
                    if t is not None and abs(wrap(t - s_["theta"])) <= math.radians(FX.COMP_GATE_DEG):
                        s_["theta_model"], s_["theta"] = s_["theta"], float(t)
            if not samples:
                raise ValueError(f"no usable front direction in {k} samples: {errors}")
            w = [max(s_["confidence"], 0.05) for s_ in samples]
            theta_front_cam = math.atan2(sum(wi * math.sin(s_["theta"]) for wi, s_ in zip(w, samples)),
                                         sum(wi * math.cos(s_["theta"]) for wi, s_ in zip(w, samples)))
            agreement = math.hypot(sum(wi * math.sin(s_["theta"]) for wi, s_ in zip(w, samples)),
                                   sum(wi * math.cos(s_["theta"]) for wi, s_ in zip(w, samples))) / sum(w)  # 1 = unanimous
            best = min(samples, key=lambda s_: abs(wrap(s_["theta"] - theta_front_cam)))  # the sample nearest the consensus
            parsed = best["parsed"]
            front_dir = min(FRONT_DIRECTION_THETA, key=lambda d: abs(wrap(FRONT_DIRECTION_THETA[d] - theta_front_cam)))

            # Predicate resolved in the object's frame, then camera -> world with the corrected formula.
            predicate = predicate_from_question(blackboard.question)
            theta_cam = target_theta_cam(predicate, theta_front_cam)
            theta_world = camera_theta_to_world(theta_cam, blackboard.agent_yaw_rad)
            phi_val = phi_from_predicate(predicate)  # keyword rule for above/below, level otherwise
            # Optional axis snap (MAPG_AXIS_SNAP_DEG, default 0 = off): Hydra keeps axis-aligned boxes and HM3D houses are
            # built square to the world x/z grid, so for front/behind/left/right round the world direction to the nearest
            # grid axis when it is within the window; outside it (angled furniture) the model's angle is kept.
            theta_world_raw = theta_world
            snap_deg = float(os.environ.get("MAPG_AXIS_SNAP_DEG", "0") or 0)
            if snap_deg > 0 and predicate in ("front", "behind", "left", "right"):
                s = round(theta_world / (math.pi / 2)) * (math.pi / 2)
                if abs(wrap(theta_world - s)) <= math.radians(snap_deg):
                    theta_world = s % (2 * math.pi)

            out = {
                "ok": True,
                "theta": theta_world,
                "theta_world_raw": theta_world_raw,
                "axis_snap_deg": snap_deg,
                "theta_cam": theta_cam,
                "theta_front_cam": theta_front_cam,
                "front_direction": front_dir,
                "predicate": predicate,
                "agent_yaw": blackboard.agent_yaw_rad,
                "phi": phi_val,
                "kappa": 0.0,
                "front_confidence": float(sum(w) / len(w)) * agreement,
                "front_votes": [{"front_direction": s_["front_direction"], "theta": round(s_["theta"], 3), "confidence": s_["confidence"],
                                 **({"companion": s_.get("companion"), "theta_model": s_.get("theta_model")} if "companion" in s_ else {})} for s_ in samples],
                "marked": marked,
                "front_agreement": round(agreement, 3),
                "target_frontier_id": parsed.get("target_frontier_id", "NONE"),
                "used_for": parsed.get("used_for", ""),
                "companion_objects": parsed.get("companion_objects", []),
                "reasoning": parsed["reasoning"]
            }
            # keep the written-out reasoning and the neighbourhood in the trace (truncated) so a wrong front can be diagnosed
            blackboard.append_event("Spatial(Claude)", "KernelParams",
                                    {**{k_: v for k_, v in out.items() if k_ != "reasoning"},
                                     "reasoning": str(out["reasoning"])[:1500], "neighbourhood": neighbours[:1200]}, "PASS")
            return out
        except Exception as e:
            blackboard.append_event("Spatial(Claude)", "Error", str(e), "FAIL")
            return {"ok": False, "error": str(e)}


class ClaudeCliSpatialAgent(ClaudeSpatialAgent):
    """Same agent, forced onto the local `claude` CLI (Claude Code print mode) so it runs on a claude.ai
    subscription login instead of an API key. Kept for `requery_direction.py --backend cli`; inside the
    benchmark the same switch is MAPG_CLAUDE_BACKEND=cli (see src/multi_agent/claude_client.py)."""

    def __init__(self, model_name="claude-opus-4-6", claude_bin="claude", timeout_s=300):
        self.model_name = model_name
        self.client = ClaudeCliClient(claude_bin=claude_bin, timeout_s=timeout_s)
