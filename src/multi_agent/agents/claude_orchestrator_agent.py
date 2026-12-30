import os
import json
from src.multi_agent.jsonutil import loads_lenient
import re
import anthropic
from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from src.multi_agent.blackboard import Blackboard
from src.multi_agent.claude_client import make_claude_client
from src.multi_agent.program import PROGRAM_GUIDE

class CompositionLogicEnum(str, Enum):
    # Only "between" changes control flow (instance search for every named object). The relation itself, its distance
    # and its frame of reference are in 'clauses' (src/multi_agent/program.py); no frame is implied by these names.
    none = "none"
    single = "single"
    between = "between"

class AnchorSchema(BaseModel):
    label: str = Field(description="CRITICAL: The base noun ONLY (e.g., 'sofa', 'chair', 'table'). NO ADJECTIVES.")
    modifiers: str = Field(description="All adjectives, sizes, colors, and spatial hints (e.g., '2 seater', 'next to the wall', 'wooden'). DO NOT put explicit distances here.")
    metric: str = Field(description="Explicit distances or metrics (e.g., '3.0 meters'). Leave empty if none.")
    count: int = Field(default=1, description="How many instances of this object the query means (2 for 'the two beds'; 1 for 'the two-seater sofa').")

class ClauseSchema(BaseModel):
    type: str = Field(description="dist | dir | vert | near | between | toward | away")
    anchor: int = Field(description="Index into 'anchors' of the object this clause is relative to.")
    phrase: str = Field(description="The exact words of the query this clause comes from.")
    distance_m: Optional[float] = Field(default=None, description="Distance in metres (dist, vert, optional for near).")
    relation: Optional[str] = Field(default=None, description="dir: front|behind|left|right|front-left|front-right|behind-left|behind-right; vert: above|below.")
    frame: Optional[str] = Field(default=None, description="dir only: 'object' (the sides of an object as it faces) or 'viewer' (as seen by a person looking at the anchor).")
    viewpoint: Optional[str] = Field(default=None, description="dir with frame 'viewer': facing_front | robot_start | robot_now.")
    frame_object: Optional[int] = Field(default=None, description="dir with frame 'object': index of the object whose sides are meant (default: the anchor).")
    frame_confidence: Optional[float] = Field(default=None, description="dir: 0-1, how sure you are of the frame.")
    other: Optional[List[int]] = Field(default=None, description="between / toward / away: indices of the other anchors.")

class OrchestratorOutput(BaseModel):
    reasoning: str = Field(description="Think step-by-step about the grammar and spatial layout implied by the query.")
    target_entity: str = Field(description="The main object or area the user wants to find or answer a question about.")
    anchors: List[AnchorSchema] = Field(description="List of reference objects used to locate the target.")
    composition_logic: CompositionLogicEnum = Field(description="'between' if the goal lies between several named objects, 'single' if it is placed relative to one object (possibly with extra clauses), 'none' otherwise.")
    clauses: List[ClauseSchema] = Field(default_factory=list, description="The spatial program: one clause per constraint stated in the query.")
    answer_type: str = Field(default="point", description="point (a location to go to) | object (an object to find) | fact (a factual answer).")
    requires_logical_reasoning: bool = Field(description="Set to true if the question asks for a specific factual answer/complex deduction beyond just a target navigation location.")

class ClaudeOrchestratorAgent:
    def __init__(self, model_name="claude-opus-4-6"):
        self.model_name = model_name
        # Anthropic SDK with CLAUDE_API_KEY, or the local `claude` CLI on a subscription (see claude_client.py)
        self.client = make_claude_client()

    def process(self, blackboard: Blackboard, _retry: bool = True) -> Dict[str, Any]:
        sys_prompt = f"""
        You are the Semantic Orchestrator for a robotic spatial reasoning pipeline.
        Your job is to deconstruct a user's query into a structured execution graph.
        
        CRITICAL RULES:
        1. The 'label' MUST be a single base noun that matches standard indoor scene graph categories (e.g., 'sofa', 'chair', 'bed', 'table').
        2. Any descriptive words (e.g., '2 seater', 'leather') or spatial hints (e.g., 'next to the wall', 'near the window') MUST go into the 'modifiers' field.
        3. Any explicit distances (e.g., '3.0 meters', '5 feet') MUST go ONLY in the 'metric' field.
        4. If the question demands an intelligent factual response or deduction rather than just a navigation coordinate, set `requires_logical_reasoning` to true.
        5. CRITICAL: Review the GLOBAL FAILURE HISTORY. If your exact previous parsing resulted in a failure downstream, CHOOSE A DIFFERENT INTERPRETATION (different anchor, modifier, or logic).
        6. Write the spatial program in 'clauses' (below). Keep the same anchors and clauses from step to step unless the failure history says the parse was wrong.
        {PROGRAM_GUIDE}
        
        Example 1: "Find the apple between the chair next to the wall and the 2 seater sofa."
        Target: apple. Anchors: [{{"label": "chair", "modifiers": "next to the wall", "metric": ""}}, {{"label": "sofa", "modifiers": "2 seater", "metric": ""}}]. Logic: between.
        Clauses: [{{"type": "between", "anchor": 0, "other": [1], "phrase": "between the chair next to the wall and the 2 seater sofa"}}]. Logical Reasoning: false.
        
        Example 2: "Where is the location 3.0 meters in front of the large TV?"
        Target: location. Anchors: [{{"label": "tv", "modifiers": "large", "metric": "3.0 meters"}}]. Logic: single.
        Clauses: [{{"type": "dist", "anchor": 0, "distance_m": 3.0, "phrase": "3.0 meters"}}, {{"type": "dir", "anchor": 0, "relation": "front", "frame": "object", "frame_confidence": 0.9, "phrase": "in front of the large TV"}}]. Logical Reasoning: false.
        
        Example 3: "Based on the items on the table, what room am I in? A) Kitchen B) Bathroom"
        Target: room identity. Anchors: [{{"label": "table", "modifiers": "", "metric": ""}}]. Logic: none. Logical Reasoning: true.
        
        CRITICAL INSTRUCTION: You MUST output exactly ONE valid JSON object matching the schema below. Do not include any other text.
        Schema:
        {json.dumps(OrchestratorOutput.model_json_schema(), indent=2)}
        """
        
        prompt = f"""
        Current Question: {blackboard.question}
        Mode: {blackboard.mode}
        
        Agent Exact Position: {blackboard.agent_pose_hab}
        Agent Yaw (rad): {blackboard.agent_yaw_rad}
        
        GLOBAL FAILURE HISTORY (VERIFIER FEEDBACK):
        {blackboard.global_history}
        
        Previous Execution Ledger (Use this to fix your parsing if the pipeline failed previously):
        {blackboard.get_ledger_str()}
        """
        
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=2048,
                system=sys_prompt,
                messages=[
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ]
            )
            text = response.content[0].text.strip()
            if "```json" in text:
                text = text.split("```json")[-1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[-1].split("```")[0].strip()
                
            parsed = loads_lenient(text)
            
            if isinstance(parsed.get('composition_logic'), Enum):
                 parsed['composition_logic'] = parsed['composition_logic'].value
                 
            blackboard.append_event("Orchestrator(Claude)", "ParseQuery", parsed, "PASS")
            return parsed
        except Exception as e:
            if _retry and isinstance(e, json.JSONDecodeError):   # one re-ask on an unparseable reply
                return self.process(blackboard, _retry=False)
            error_msg = f"Failed to orchestrate query (Claude): {e}"
            blackboard.append_event("Orchestrator(Claude)", "Error", error_msg, "FAIL")
            return {"error": error_msg}
