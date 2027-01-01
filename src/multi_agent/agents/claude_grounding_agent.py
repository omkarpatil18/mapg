import os
import json
from src.multi_agent.jsonutil import loads_lenient
import re
import base64
import mimetypes
import anthropic
from typing import Dict, Any, List

from pydantic import BaseModel, Field
from src.multi_agent.blackboard import Blackboard
from src.multi_agent.claude_client import make_claude_client

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

class GroundedAnchor(BaseModel):
    anchor_label: str
    matched_object_id: str = Field(description="The exact ID from the scene graph. Use 'NONE' if not found.")
    confidence: float

class GroundingOutput(BaseModel):
    reasoning: str = Field(description="Explain your visual verification of the modifiers.")
    grounded_anchors: List[GroundedAnchor]
    needs_exploration: bool = Field(description="True if a required anchor is missing from the scene graph AND the image.")

class ClaudeGroundingAgent:
    def __init__(self, model_name="claude-opus-4-6"):
        self.model_name = model_name
        # Anthropic SDK with CLAUDE_API_KEY, or the local `claude` CLI on a subscription (see claude_client.py)
        self.client = make_claude_client()

    def process(self, blackboard: Blackboard, orchestrator_output: Dict[str, Any], _retry: bool = True) -> Dict[str, Any]:
        available_objs = [{"id": o.get("id"), "name": o.get("name", ""), "pos": o.get("position")} for o in blackboard.available_objects if isinstance(o, dict)]
        
        sys_prompt = f"""
        SYSTEM: You are the Visual Grounding Agent.
        YOUR GOAL: Link semantic anchor descriptions to specific object IDs in the robot's current scene graph by looking at the image.
        
        CRITICAL INSTRUCTION: You MUST output exactly ONE valid JSON object matching the schema below. Do not include any other text.
        Schema:
        {json.dumps(GroundingOutput.model_json_schema(), indent=2)}
        """
        
        prompt = f"""
        Target Entity to find: {orchestrator_output.get("target_entity")}
        Anchors to map: {json.dumps(orchestrator_output.get("anchors", []))}
        
        Current Scene Graph Candidates:
        {json.dumps(available_objs, indent=2)}
        
        Agent Exact Position: {blackboard.agent_pose_hab}
        Agent Yaw (rad): {blackboard.agent_yaw_rad}
        
        Agent Current Semantic State: {blackboard.agent_semantic_state}
        
        GLOBAL FAILURE HISTORY:
        {blackboard.global_history}
        
        Task: 
        1. Find the best matching object ID for each anchor.
        2. Look at the provided image. If an anchor has a modifier (e.g., '2 seater', 'next to the wall'), you MUST use the image to verify which scene graph candidate visually matches that description.
        3. CRITICAL: Read the GLOBAL FAILURE HISTORY carefully. If the Verifier explicitly rejected a specific object_id for an anchor, you MUST BLACKLIST it and choose the next best candidate. Never return a previously failed ID.
        4. If an anchor is completely missing from the scene graph, set matched_object_id to 'NONE' and needs_exploration to true.
        5. CRITICAL: Be highly flexible with object labels. A 'couch' is a 'sofa', a 'tv' is a 'monitor', a 'desk' is a 'table'. Match based on visual function and synonyms rather than strictly requiring the exact string.
        """
        
        # Set-of-marks (with the spatial program on): a second image, the robot's current single view with every mapped object
        # in view labelled by its id number at its projected centre (robot pose + its own map; no extra information).
        marked_path, marked_ids = None, []
        if os.environ.get("MAPG_PROGRAM", "1") == "1" and blackboard.current_image_path:
            single = os.path.join(os.path.dirname(blackboard.current_image_path), "current_img.png")
            if os.path.exists(single) and getattr(blackboard, "agent_pose_hab", None) is not None:
                try:
                    from src.multi_agent import fixes as FX
                    marked_path = os.path.join(os.path.dirname(single), "sg_id_tags.png")
                    objs = [o for o in blackboard.available_objects if isinstance(o, dict) and o.get("position") is not None
                            and str(o.get("name", "")).lower() not in ("wall", "floor", "ceiling")]
                    marked_ids = FX.mark_ids(single, marked_path, objs, blackboard.agent_pose_hab, blackboard.agent_yaw_rad)
                except Exception:
                    marked_ids = []
                if not marked_ids:
                    marked_path = None
        if marked_path:
            prompt += ("\n        6. The LAST image is the robot's current view with each mapped object in view labelled by its id number "
                       "(yellow tag at the object's mapped centre, e.g. '13' = object_13; tags are a robot overlay, not part of the scene, "
                       "and an object hidden behind a wall can still be tagged). Use the tags to tie what you see to scene-graph ids.\n")
        content = [{"type": "text", "text": prompt}]
        
        if blackboard.current_image_path and os.path.exists(blackboard.current_image_path):
            mime = mimetypes.guess_type(blackboard.current_image_path)[0] or "image/png"
            b64_img = encode_image(blackboard.current_image_path)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": b64_img
                }
            })
            
        if marked_path:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_image(marked_path)}})

        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=2048,
                system=sys_prompt,
                messages=[
                    {"role": "user", "content": content}
                ]
            )
            text = response.content[0].text.strip()
            if "```json" in text:
                text = text.split("```json")[-1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[-1].split("```")[0].strip()
                
            parsed = loads_lenient(text)
            blackboard.append_event("Grounding(Claude)", "MatchObjects", parsed, "PASS")
            self.last_tags = (marked_path, list(marked_ids))   # for confirm() (MAPG_FIXES=gconfirm)
            return parsed
        except Exception as e:
            if _retry and isinstance(e, json.JSONDecodeError):   # one re-ask on an unparseable reply
                return self.process(blackboard, orchestrator_output, _retry=False)
            error_msg = f"Visual grounding failed (Claude): {e}"
            blackboard.append_event("Grounding(Claude)", "Error", error_msg, "FAIL")
            return {"error": error_msg, "needs_exploration": True}


CONFIRM_SYS = """You check one object match made by a robot. Output exactly ONE JSON object and nothing else:
{"reasoning": "short", "same_object": true or false, "better_id": "object_N or NONE"}"""


def confirm(agent, blackboard, anchor: Dict[str, Any], chosen_id: str) -> Dict[str, Any]:
    """MAPG_FIXES=gconfirm: a second, narrow look at the id-tagged view. The robot matched the anchor description to
    chosen_id; is that tag on the described object? If not, name the tag that is, or NONE when the described object has
    no tag (not mapped yet). Returns {} when there is nothing to check (no tagged view, or chosen_id is not tagged)."""
    marked_path, ids = getattr(agent, "last_tags", (None, []))
    if not marked_path or chosen_id not in ids or not os.path.exists(marked_path):
        return {}
    desc = " ".join(x for x in [str(anchor.get("modifiers", "")).strip(), str(anchor.get("label", "")).strip()] if x)
    prompt = (f"Query: {blackboard.question}\nObject described: {desc}\n"
              f"The robot matched it to tag {chosen_id.replace('object_', '')} ({chosen_id}).\n"
              "The image is the robot's current view; each mapped object in view has a yellow tag with its id number at its "
              "mapped centre (a robot overlay, not part of the scene). Tags in view: "
              + ", ".join(i.replace("object_", "") for i in ids) + ".\n"
              "Is the tagged object the one the query describes, including its description? If not, give the id of the tag "
              "that is on the described object in 'better_id', or NONE if the described object carries no tag.")
    content = [{"type": "text", "text": prompt},
               {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_image(marked_path)}}]
    try:
        r = agent.client.messages.create(model=agent.model_name, max_tokens=1024, system=CONFIRM_SYS,
                                         messages=[{"role": "user", "content": content}])
        t = r.content[0].text.strip()
        if "```" in t:
            t = t.split("```json")[-1] if "```json" in t else t.split("```")[1]
            t = t.split("```")[0]
        out = loads_lenient(t)
        blackboard.append_event("Grounding(Claude)", "Confirm", out, "PASS")
        return out if isinstance(out, dict) else {}
    except Exception as e:
        blackboard.append_event("Grounding(Claude)", "ConfirmError", str(e)[:200], "ERROR")
        return {}
