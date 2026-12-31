"""GraphEQA planner served by Claude: the Gemini benchmark planner (vlm_planner_benchmark_gemini.py) with only the
model call swapped. Same role prompt, question, scene-graph state, image, history and response fields; the Gemini
response schema is rewritten as a JSON schema and enforced by forcing Claude to call a single tool with it."""
import json
import mimetypes
import os
import re
import time

from src.multi_agent.claude_client import make_claude_client
from src.planners.vlm_planner_benchmark_gemini import VLMPlannerEQAGemini, encode_image
from src.utils.data_utils import get_latest_image



def _enum(values, **extra):
    """String field restricted to `values`; an empty enum is not valid JSON schema (no rooms/objects seen yet)."""
    return {"type": "string", **({"enum": values} if values else {}), **extra}


def _steps_schema(frontier_node_list, room_node_list, object_node_list):
    frontier_step = {
        "type": "object",
        "properties": {
            "explanation_frontier": {"type": "string", "description": "Explain the reason for selecting this frontier as part of the plan."},
            "frontier_id": _enum([m.value for m in frontier_node_list]),
        },
        "required": ["explanation_frontier", "frontier_id"],
    }
    object_step = {
        "type": "object",
        "properties": {
            "explanation_room": {"type": "string", "description": "Very brief reasoning for selecting this room."},
            "room_id": _enum([m.name for m in room_node_list]),
            "room_name": {"type": "string", "description": "Room name corresponding to room_id."},
            "explanation_obj": {"type": "string", "description": "Very brief reasoning for selecting this object."},
            "object_id": _enum([m.name for m in object_node_list]),
            "object_name": {"type": "string", "description": "Object name corresponding to object_id."},
        },
        "required": ["explanation_room", "explanation_obj", "room_id", "room_name", "object_id", "object_name"],
    }
    step = {
        "type": "object",
        "properties": {"Goto_frontier_node_step": frontier_step, "Goto_object_node_step": object_step},
        "description": "Choose only one of 'Goto_frontier_node_step', 'Goto_object_node_step'.",
    }
    return {"type": "array", "items": step, "minItems": 1}


def _answer_schema(mode, object_node_list, Answer_options):
    conf = {
        "explanation_conf": {"type": "string", "description": "Explain confidence."},
        "confidence_level": {"type": "number", "description": "0..1"},
        "is_confident": {"type": "boolean", "description": "TRUE only with visual confirmation + SG grounding. FALSE if uncertain."},
    }
    if mode == "eqa":
        props = {
            "explanation_ans": {"type": "string", "description": "Select the correct answer from the options."},
            "answer": {"type": "string", "enum": [m.name for m in Answer_options]},
            "value": {"type": "string", "enum": [m.value for m in Answer_options]},
            **conf,
        }
    elif mode == "msp_object":
        props = {
            "explanation_ans": {"type": "string", "description": "Explain why this selected object best corresponds to the MSP target location."},
            "anchor_object_id": {"type": "string", "description": "Anchor object id from the MSP question (e.g., Plant_526)."},
            "selected_object_id": _enum([m.name for m in object_node_list],
                                         description="Pick the object whose center best matches the MSP query target location."),
            "selected_object_name": {"type": "string", "description": "Object name corresponding to selected_object_id."},
            **conf,
        }
    elif mode == "msp_point":
        props = {
            "explanation_ans": {"type": "string", "description": "Explain why this [x,y,z] corresponds to the MSP target location."},
            "anchor_object_id": {"type": "string", "description": "Anchor object id from the MSP question (e.g., Plant_526)."},
            "target_point_xyz": {"type": "array", "items": {"type": "number"},
                                 "description": "Return [x, y, z] in meters, in the same coordinate frame as the object positions in the scene graph."},
            **conf,
        }
    else:
        raise ValueError(f"Unknown answer_mode: {mode}")
    return {"type": "object", "properties": props, "required": list(props)}


_ANS_KEYS = ("explanation_ans", "anchor_object_id", "target_point_xyz", "selected_object_id", "selected_object_name",
             "answer", "value", "explanation_conf", "confidence_level", "is_confident")


def _repair_leaked_params(d):
    """Format repair only. Claude Opus 4.8 (every OpenRouter host, Nov 2026) often serialises the nested `steps` array
    of this tool as a string with leaked `<parameter name="...">` markup, and hoists the step's fields (frontier_id,
    object_id, ...) and sometimes the answer's fields to the top level. Rebuild the intended structure from what the
    model wrote; the chosen ids and values are the model's own, nothing is inferred."""
    st = d.get("steps")
    if not isinstance(st, str) or "<parameter" not in st:
        return d
    d = dict(d)
    txt = st + " " + json.dumps({k: v for k, v in d.items() if k != "steps"})
    def grab(key):
        m = re.search(r'%s\\?"?\s*[:>]\s*\\?"?([A-Za-z0-9_]+)' % key, txt)
        return m.group(1) if m else None
    fid, oid = grab("frontier_id"), grab("object_id")
    fpos = min([i for i in (st.find("Goto_frontier_node_step"), st.find("frontier_id"), txt.find("frontier_id")) if i >= 0], default=None)
    opos = min([i for i in (st.find("Goto_object_node_step"), st.find("object_id"), txt.find("object_id"), txt.find("explanation_obj")) if i >= 0], default=None)
    use_obj = oid is not None and (fid is None or (opos is not None and (fpos is None or opos < fpos)))
    if use_obj:
        d["steps"] = [{"Goto_object_node_step": {"object_id": oid, "object_name": grab("object_name") or d.get("object_name"),
                                                  "room_id": grab("room_id"), "room_name": d.get("room_name"),
                                                  "explanation_obj": d.get("explanation_obj", ""), "explanation_room": d.get("explanation_room", "")}}]
    elif fid is not None:
        d["steps"] = [{"Goto_frontier_node_step": {"frontier_id": fid, "explanation_frontier": d.get("explanation_frontier", "")}}]
    else:
        d["steps"] = []
    if not isinstance(d.get("answer"), (dict, str)) and any(k in d for k in _ANS_KEYS if k != "answer"):
        d["answer"] = {k: d[k] for k in _ANS_KEYS if k in d and k != "answer"}
    print(f"[planner] repaired leaked tool-parameter markup -> {d['steps'][:1]}")
    return d


class VLMPlannerEQAClaude(VLMPlannerEQAGemini):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._vlm_type = cfg.name  # e.g. "claude-opus-4-6"
        self._client = make_claude_client()

    def _response_schema(self):
        frontier_node_list, room_node_list, _, object_node_list, Answer_options = self.get_actions()
        props = {
            "steps": _steps_schema(frontier_node_list, room_node_list, object_node_list),
            "image_description": {"type": "string", "description": "Describe the CURRENT IMAGE. Focus on cues that help answer MSP question or select actions."},
            "scene_graph_description": {"type": "string", "description": "Describe the SCENE GRAPH. Focus on cues that help answer MSP question or select actions."},
            "question_type": {"type": "string", "enum": ["Identification", "Counting", "Existence", "State", "Location"], "description": "Type of question."},
            "answer": _answer_schema(self._answer_mode, object_node_list, Answer_options),
        }
        return {"type": "object", "properties": props, "required": list(props)}

    def get_gemini_output(self, current_state_prompt, max_tries: int = 3):
        """The schema's id enums are not hard-enforced by every backend (gpt-6-luna once returned the label
        'painting' as object_id). An id that is not a node is re-asked, like an enum violation; after max_tries the
        step is dropped, which ends the episode with the current answer (same as 'no more frontiers')."""
        frontier_node_list, _, _, object_node_list, _ = self.get_actions()
        valid = {m.name for m in object_node_list} | {m.value for m in frontier_node_list}
        for k in range(max_tries):
            step, img_desc, sg_desc, question_type, answer = self._query_once(current_state_prompt)
            if step is None or step.get("choice") in valid:
                return step, img_desc, sg_desc, question_type, answer
            print(f"[planner] invalid step choice {step.get('choice')!r} (not a node id); re-asking ({k + 1}/{max_tries})")
        return None, img_desc, sg_desc, question_type, answer

    def _query_once(self, current_state_prompt):
        content = [{"type": "text", "text": f"QUESTION: {self._question}"},
                   {"type": "text", "text": f"CURRENT STATE: {current_state_prompt}."}]
        if self._use_image:
            image_path = get_latest_image(self._output_path)
            content += [{"type": "text", "text": "CURRENT IMAGE: This image represents the current view of the agent. Use this as additional information."},
                        {"type": "image", "source": {"type": "base64", "media_type": mimetypes.guess_type(image_path)[0],
                                                     "data": encode_image(image_path)}}]
            from src.scene_graph import map_cues as MC   # MAPG_MAP_CUES=1: the id-tagged view, as MAPG's Grounding agent gets it
            tagged = MC.tagged_image_for(self.sg_sim, self._output_path) if MC.on() else None
            if tagged:
                content += [{"type": "text", "text": MC.TAG_NOTE},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_image(tagged)}}]
        tool = {"name": "planner_response", "description": "Report the plan, descriptions and answer.",
                "input_schema": self._response_schema()}

        # MAPG_PLANNER_STRUCTURED=1 (OpenRouter backend): Claude Opus 4.8 garbles this nested schema as a forced tool
        # call (leaked <parameter> markup, answer dropped; Nov 2026), so the schema is sent as a strict json_schema
        # response format instead -- the same constraint, as upstream GraphEQA's Gemini response_schema.
        structured = os.environ.get("MAPG_PLANNER_STRUCTURED", "0") == "1"
        response_dict = None; tries = 0
        while response_dict is None:
            tries += 1
            if tries > 6:   # the model keeps returning unusable output: no step (ends the episode with the current answer)
                print("[planner] 6 unusable replies in a row; giving up on this step"); response_dict = {}; break
            try:
                start = time.time()
                if structured:  # same schema as a structured output instead of a forced tool call (see below)
                    resp = self._client.messages.create(
                        model=self._vlm_type, max_tokens=8192, temperature=0.2,
                        system=f"AGENT ROLE: {self.agent_role_prompt}",
                        messages=[{"role": "user", "content": content}],
                        response_format={"type": "json_schema", "json_schema": {"name": "planner_response", "strict": True,
                                                                                "schema": tool["input_schema"]}},
                    )
                    print(f"Time taken for planning next step: {time.time() - start}s")
                    response_dict = json.loads(next(b.text for b in resp.content if b.type == "text"))
                else:
                    resp = self._client.messages.create(
                        model=self._vlm_type, max_tokens=8192, temperature=0.2,
                        system=f"AGENT ROLE: {self.agent_role_prompt}",
                        messages=[{"role": "user", "content": content}],
                        tools=[tool], tool_choice={"type": "tool", "name": "planner_response"},
                    )
                    print(f"Time taken for planning next step: {time.time() - start}s")
                    response_dict = next(b.input for b in resp.content if b.type == "tool_use")
                for _ in range(3):  # some open models return the tool input JSON-encoded, sometimes twice
                    if not isinstance(response_dict, str):
                        break
                    response_dict = json.loads(response_dict)
                if not isinstance(response_dict, dict):
                    raise ValueError(f"tool input is {type(response_dict).__name__}, not an object")
                if os.environ.get("MAPG_PLANNER_DUMP"):  # debug: raw tool input + stop reason per call
                    with open(os.environ["MAPG_PLANNER_DUMP"], "a") as fh:
                        fh.write(json.dumps({"stop": getattr(resp, "stop_reason", None), "input": response_dict}, default=str) + "\n")
            except Exception as e:
                response_dict = None   # a reply that failed to parse must be re-asked, not used
                print(f"An error occurred: {e!r} (cause: {e.__cause__!r}). Sleeping for 45s")
                time.sleep(45)

        def _as_obj(x):  # Claude occasionally returns a nested field as a JSON-encoded string
            if isinstance(x, str):
                try:
                    return json.loads(x)
                except (json.JSONDecodeError, ValueError):
                    return None
            return x

        response_dict = _repair_leaked_params(response_dict)
        steps = _as_obj(response_dict.get("steps")) or []
        if isinstance(steps, dict):
            steps = [steps]
        steps = [s for s in (_as_obj(s) for s in steps) if isinstance(s, dict)] if isinstance(steps, list) else []
        sg_desc = response_dict.get("scene_graph_description", "")
        img_desc = response_dict.get("image_description", " ") if self._use_image else " "
        question_type = response_dict.get("question_type", "Location")
        answer = _as_obj(response_dict.get("answer"))
        answer = answer if isinstance(answer, dict) else {}

        if self._answer_mode.startswith("msp") and self._anchor_object_id is not None:
            answer["anchor_object_id"] = self._anchor_object_id

        step = None
        step_out = steps[0] if steps else None
        if step_out:
            step_type = next((k for k, v in step_out.items() if v), None)
            body = _as_obj(step_out.get(step_type)) or {}
            body = body if isinstance(body, dict) else {}
            if step_type == "Goto_object_node_step":
                step = {"step_type": step_type, "choice": body.get("object_id"), "value": body.get("object_name"),
                        "explanation": body.get("explanation_obj"), "room": body.get("room_name"),
                        "explanation_room": body.get("explanation_room")}
            elif step_type == "Goto_frontier_node_step":
                step = {"step_type": step_type, "choice": body.get("frontier_id"), "explanation": body.get("explanation_frontier")}
        return step, img_desc, sg_desc, question_type, answer
