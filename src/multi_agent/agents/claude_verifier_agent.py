import os
import json
from src.multi_agent.jsonutil import loads_lenient
import base64
import mimetypes
import anthropic
from typing import Dict, Any, Literal
from pydantic import BaseModel, Field

from src.multi_agent.blackboard import Blackboard
from src.multi_agent.claude_client import make_claude_client

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

class VerifierOutput(BaseModel):
    reasoning: str
    status: Literal["PASS", "FAIL"]
    component: Literal["none", "program", "grounding", "front"] = Field(default="none", description=(
        "If FAIL, which step is wrong: 'program' (the query was parsed into the wrong objects, relations, distances or "
        "frame), 'grounding' (the robot picked the wrong object or instance), 'front' (the stated front of the object "
        "does not match the image). 'none' if PASS."))
    feedback: str = Field(description="If FAIL, explain what went wrong so the system can recover.")

class ClaudeVerifierAgent:
    def __init__(self, model_name="claude-opus-4-6"):
        self.model_name = model_name
        # Anthropic SDK with CLAUDE_API_KEY, or the local `claude` CLI on a subscription (see claude_client.py)
        self.client = make_claude_client()

    def process(self, blackboard: Blackboard) -> Dict[str, Any]:
        sys_prompt = f"""
        SYSTEM: You are the Verifier Critic for a robotic spatial reasoning system.
        
        CRITICAL INSTRUCTION: You MUST output exactly ONE valid JSON object matching the schema below. Do not include any other text.
        Schema:
        {json.dumps(VerifierOutput.model_json_schema(), indent=2)}
        """
        
        prompt = f"""
        Review the current execution ledger and the provided image.
        
        Current Question: {blackboard.question}
        Agent current global yaw: {blackboard.agent_yaw_rad:.3f} rad.
        
        Ledger of actions taken so far in this step:
        {blackboard.get_ledger_str()}
        
        Task:
        1. Program: does every Orchestrator clause come from words in the question, with the right objects, relation,
           distance and frame of reference ('object' = the object's own sides, 'viewer' = as seen by a person looking at it)?
        2. Grounding: is the grounded object the one the question describes (including modifiers)? For questions naming
           several objects, GroupSelect may replace the Grounding agent's first match with another instance so that the
           chosen objects are near each other; GroupSelect's assignment is the final one, so judge that one and do not fail
           because it differs from the first match. NONE means the object has not been found yet and the robot keeps
           searching; that is not an error.
        3. Front: look at the image. Does the Spatial Agent's stated FRONT of the object ('front_direction' and
           'theta_front_cam': the direction the object's front faces in the camera frame, 0 = away from the camera,
           +1.57 = left of the image, -1.57 = right, 3.14 = toward the camera) match the side its user faces?
           Note: 'theta_cam' / 'theta' in the ledger are the GOAL direction derived from the front, not the front itself.
        4. CRITICAL RULE: Be lenient on exact label nomenclature. If the Orchestrator/Grounding agents selected a 'sofa' instead of a 'couch', or a 'monitor' instead of a 'tv', DO NOT fail them. Accept synonymous or functionally equivalent object labels.
        5. If one of these is clearly wrong, output FAIL, name it in 'component', and explain in 'feedback'. Otherwise, output PASS.
        """
        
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
            blackboard.append_event("Verifier(Claude)", "Critique", parsed, parsed["status"])
            return parsed
        except Exception as e:
            # no verdict: the planner proceeds, but the ledger does not record a PASS that never happened
            out = {"status": "ERROR", "component": "none", "feedback": f"Verifier error (Claude): {e}", "reasoning": ""}
            blackboard.append_event("Verifier(Claude)", "Error", out, "ERROR")
            return out


V2_SYS = """You are the Verifier of a robot that grounds spatial queries. Make two checks and output exactly ONE JSON object:
{"check_a_reasoning": str, "check_a": "PASS"|"FAIL", "check_b_reasoning": str, "check_b": "PASS"|"FAIL", "feedback": str}
Check A (object): is the object the robot grounded an instance of the object the query names, including any modifier
(colour, "the one near the door", ...)? Synonyms are fine (sofa/couch). FAIL only if it is a different kind of object or clearly the wrong instance.
Check B (front): look at the image. Does the stated FRONT direction of the object match the side its user faces (where a person sits,
stands or looks while using it)? FAIL only if the image clearly shows the front faces a different way; say which way in 'feedback'.
You do not check distances or any computed numbers."""

PRED_WORDS = {"front": "in front of", "behind": "behind", "left": "to the object's own left of", "right": "to the object's own right of"}


def verify_v2(agent, blackboard: Blackboard, anchor_obj: Dict[str, Any], spatial_out: Dict[str, Any]) -> Dict[str, Any]:
    """MAPG_FIXES=ver2: two checks with the front in words (Swagat's changes 4 and 5). No default PASS: on an API or
    parse error the result is {'status': 'ERROR'} and the planner proceeds without a verdict."""
    from src.multi_agent.geometry import bearing_words
    name = anchor_obj.get("name", "object")
    prompt = (f"Query: \"{blackboard.question}\"\nGrounded object: {name}\n"
              f"Stated front direction of the {name}, in this image: its front faces {bearing_words(float(spatial_out['theta_front_cam']))} "
              f"(coarse: {spatial_out.get('front_direction')}).\n"
              f"The goal will be placed {PRED_WORDS.get(spatial_out.get('predicate'), spatial_out.get('predicate'))} the object, in the object's own frame.\n"
              f"What the Spatial Agent says the object is for: {spatial_out.get('used_for', '')}")
    img = os.path.join(os.path.dirname(blackboard.current_image_path or ""), "current_img.png")
    if not os.path.exists(img):
        img = blackboard.current_image_path
    content = [{"type": "text", "text": prompt}]
    if img and os.path.exists(img):
        content.append({"type": "image", "source": {"type": "base64", "media_type": mimetypes.guess_type(img)[0] or "image/png", "data": encode_image(img)}})
    try:
        r = agent.client.messages.create(model=agent.model_name, max_tokens=2048, system=V2_SYS, messages=[{"role": "user", "content": content}])
        text = r.content[0].text.strip()
        parsed = json.loads(text[text.find("{"): text.rfind("}") + 1])
        a, b = str(parsed.get("check_a", "PASS")).upper(), str(parsed.get("check_b", "PASS")).upper()
        out = {"status": "FAIL" if "FAIL" in (a, b) else "PASS", "check_a": a, "check_b": b, "feedback": str(parsed.get("feedback", "")),
               "reasoning": f"A: {parsed.get('check_a_reasoning', '')} | B: {parsed.get('check_b_reasoning', '')}"}
    except Exception as e:
        out = {"status": "ERROR", "check_a": "ERROR", "check_b": "ERROR", "feedback": f"verifier error: {e}", "reasoning": ""}
    blackboard.append_event("Verifier(Claude)", "CritiqueV2", out, out["status"])
    return out
