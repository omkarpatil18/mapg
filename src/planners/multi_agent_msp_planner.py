import os
import re
import numpy as np
import json
import click
from pathlib import Path
from typing import Optional, Dict, Any

from src.utils.data_utils import get_latest_image

# Import your existing MSP Engine
from src.planners.vlm_planner_msp_debug import MSPEngineSmart, _parse_q_dist

# Import the new Multi-Agent components
from src.multi_agent.blackboard import Blackboard
from src.multi_agent import fixes as FX
from src.multi_agent.bev_verifier import verify_bev, dominant_axis
from src.multi_agent.agents.claude_verifier_agent import verify_v2
from src.multi_agent.geometry import target_theta_cam, wrap
import math
from src.envs.utils import pos_habitat_to_normal
from src.multi_agent.agents.orchestrator_agent import OrchestratorAgent
from src.multi_agent.agents.grounding_agent import GroundingAgent
from src.multi_agent.agents.spatial_agent import SpatialAgent
from src.multi_agent.agents.verifier_agent import VerifierAgent
from src.multi_agent.agents.logical_agent import LogicalAgent
from src.multi_agent.agents.qa_agent import QaAgent
from src.multi_agent.agent_setup import AgentFactory

def _write_json(path: Path, obj: Any) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
    except Exception as e:
        print(f"[MSP] Failed to write json {path}: {e}")

def _program_on() -> bool:
    return os.environ.get("MAPG_PROGRAM", "1") == "1"


class MultiAgentMSPPlanner:
    def __init__(self, cfg, sg_sim, question, out_path=".", answer_mode="where", **kwargs):
        self.cfg = cfg
        self.sg_sim = sg_sim
        self.out_path = Path(out_path)
        
        click.secho(f"\n{'='*40}\nINITIALIZING MULTI-AGENT PLANNER\n{'='*40}", fg="magenta", bold=True)
        click.secho(f"Question: {question}", fg="magenta")
        click.secho(f"Mode: {answer_mode}", fg="magenta")
        
        self.blackboard = Blackboard(question=question, mode=answer_mode)
        
        # Determine providers
        providers = kwargs.get("agent_providers", {})
        o_prov = providers.get("orchestrator", "claude")
        g_prov = providers.get("grounding", "claude")
        s_prov = providers.get("spatial", "claude")
        v_prov = providers.get("verifier", "claude")
        l_prov = providers.get("logical", "claude")
        q_prov = providers.get("qa", "claude")
        
        click.secho(f"Providers: Orch={o_prov}, Ground={g_prov}, Spatial={s_prov}, Verif={v_prov}, Logic={l_prov}, QA={q_prov}", fg="yellow")
        
        # Initialize Agents dynamically
        self.orchestrator = AgentFactory.create_agent("orchestrator", provider=o_prov)
        self.grounder = AgentFactory.create_agent("grounding", provider=g_prov)
        self.spatial = AgentFactory.create_agent("spatial", provider=s_prov)
        # Ablation (MAPG_ABLATION=cot): one chain-of-thought call replaces Orchestrator + Spatial Agent (paper Table III)
        self.cot = None
        if os.environ.get("MAPG_ABLATION", "") == "cot":
            from src.multi_agent.agents.cot_fat_agent import CotFatAgent
            self.cot = CotFatAgent()
            click.secho("[Ablation] CoT fat planner replaces Orchestrator + Spatial Agent", fg="magenta", bold=True)
        self.verifier = AgentFactory.create_agent("verifier", provider=v_prov)
        self.logical = AgentFactory.create_agent("logical", provider=l_prov)
        self.qa = AgentFactory.create_agent("qa", provider=q_prov)
        
        if "choices" in kwargs:
            self.blackboard.choices = kwargs["choices"]
        
        # Keep your existing robust math engine
        self.msp_engine = MSPEngineSmart(
            sigma_s_factor=float(getattr(self.cfg, "sigma_s_factor", 0.5)),
            sigma_m_factor=float(getattr(self.cfg, "sigma_m_factor", 0.3)),
            kappa_factor=float(getattr(self.cfg, "kappa_factor", 10.0)),
        )
        
        # New configurable top_k parameter for returning best objects
        self.top_k = int(getattr(self.cfg, "top_k_objects", 2))
        
        # Persistent context
        self.locked_anchor_id = None
        # MAPG_FIXES state (src/multi_agent/fixes.py)
        self.fx_banned, self.fx_switch, self.fx_best, self.fx_wait = set(), None, None, 0
        self.fx_views, self.fx_view_tries, self.fx_faced, self.fx_anchor_hab, self.fx_anchor_name = [], 0, 0, None, None
        self.fx_info = {"fixes": sorted(FX.FIXES)} if FX.FIXES else {}

    def _get_room_for_node(self, node_id: str) -> Optional[str]:
        """Traverse the Habitat scene graph hierarchy (Node -> Region -> Room)."""
        try:
            graph = getattr(self.sg_sim, "filtered_netx_graph", None)
            if not graph or not graph.has_node(node_id):
                return None
            
            # Walk up the edges to find the parent region or room
            for neighbor in graph.neighbors(node_id):
                neighbor_str = str(neighbor).lower()
                if "room" in neighbor_str:
                    return str(neighbor)
                if "region" in neighbor_str:
                    for room_candidate in graph.neighbors(neighbor):
                        if "room" in str(room_candidate).lower():
                            return str(room_candidate)
        except Exception:
            pass
        return None

    def _run_program(self, orch_out, ground_out, objects, primary_anchor_id, anchor_pos, spatial_out, agent_pos_hab, point_xyz):
        """Evaluate the Orchestrator's spatial program (src/multi_agent/program.py) on the grounded anchors.
        Anchor 0 is the locked primary anchor; other anchors are matched to grounded objects by label, in order.
        Fronts come from the Spatial Agent (anchor 0: this step's call, after any Orient/axis fix; other objects that a
        clause's frame refers to: one extra Spatial call each)."""
        from src.multi_agent.program import normalize, evaluate, needs_front, expand_counts
        orch_out = expand_counts(orch_out)
        clauses, problems = normalize(orch_out)
        info = {"problems": problems, "clauses": clauses, "goal": None}
        if not clauses:
            return info
        anchors = orch_out.get("anchors") or []
        obj_by_id = {o["id"]: o for o in objects}
        ga = [g for g in (ground_out.get("grounded_anchors") or []) if str(g.get("matched_object_id")) in obj_by_id]
        label = lambda i: str((anchors[i] or {}).get("label", "") if isinstance(anchors[i], dict) else "").strip().lower()
        idmap, used = {}, set()
        first = primary_anchor_id
        if str(orch_out.get("composition_logic", "")).lower() == "between" and anchors:
            g0 = next((g for g in ga if str(g.get("anchor_label", "")).strip().lower() == label(0)), None)
            if g0 is not None:
                first = str(g0["matched_object_id"])
        idmap[0] = first; used.add(first)
        for i in range(1, len(anchors)):
            g = next((g for g in ga if str(g.get("anchor_label", "")).strip().lower() == label(i)
                      and str(g["matched_object_id"]) not in used), None)
            if g is None and isinstance(anchors[i], dict) and anchors[i].get("copy_of") is not None and anchors[i]["copy_of"] in idmap:
                # another instance of a plural anchor: the nearest unused scene-graph object with the same name
                src_id = idmap[anchors[i]["copy_of"]]
                if src_id in obj_by_id:
                    ref = np.asarray(obj_by_id[src_id]["position"], float)
                    cands = [o for o in objects if o["name"] == obj_by_id[src_id]["name"] and o["id"] not in used]
                    if cands:
                        o = min(cands, key=lambda c_: float(np.hypot(*(np.asarray(c_["position"], float) - ref)[[0, 2]])))
                        g = {"matched_object_id": o["id"]}
            if g is not None:
                idmap[i] = str(g["matched_object_id"]); used.add(idmap[i])
        pos = {i: (np.asarray(anchor_pos, float) if oid == primary_anchor_id else np.asarray(obj_by_id[oid]["position"], float))
               for i, oid in idmap.items() if oid == primary_anchor_id or oid in obj_by_id}
        fronts = {}
        for i in needs_front(clauses):
            if i not in idmap:
                continue
            if idmap[i] == primary_anchor_id and spatial_out.get("ok") and "theta_front_cam" in spatial_out:
                fronts[i] = float(FX.front_world(spatial_out))
            elif idmap[i] in obj_by_id:
                so = self.spatial.process(self.blackboard, obj_by_id[idmap[i]])
                if so.get("ok") and "theta_front_cam" in so:
                    fronts[i] = float(FX.front_world(so))
        viewer = {"robot_start": getattr(self.blackboard, "start_pose_hab", None), "robot_now": np.asarray(agent_pos_hab, float)}
        goal, ev = evaluate(clauses, pos, fronts, viewer, y_default=float(point_xyz[1]))
        info.update(goal=goal, anchor_ids={str(k): v for k, v in idmap.items()}, fronts_world={str(k): round(v, 4) for k, v in fronts.items()},
                    n_used=len(ev.get("used", [])), skipped=ev.get("skipped", []),
                    **{k: v for k, v in ev.items() if k not in ("used", "skipped")})
        info["clauses"] = [{k: v for k, v in c.items() if not k.startswith("_")} for c in clauses]
        return info

    def _free_space_balls(self, max_dy: float = 1.0):
        """Free-space discs (x, z, clearance) in the Habitat frame from Hydra place nodes (the robot's own map, not the
        simulator navmesh), kept near the agent's height. Empty list if unavailable."""
        from src.envs.utils import pos_normal_to_habitat
        out = []
        try:
            agent = getattr(self.sg_sim, "curr_agent_pos", None)
            ay = float(pos_normal_to_habitat(np.asarray(agent, dtype=np.float32))[1]) if agent is not None else None
            for node in self.sg_sim.pipeline.graph.nodes:
                if "p" not in node.id.category.lower():
                    continue
                r = float(getattr(node.attributes, "distance", 0.0) or 0.0)
                if r <= 0.05:
                    continue
                p = pos_normal_to_habitat(np.asarray(node.attributes.position, dtype=np.float32))
                if ay is not None and abs(float(p[1]) - ay) > max_dy:
                    continue
                # +margin (MAPG_FREE_MARGIN, default 0.25 m): place discs are sparse; offline, +0.25 m covers the human goal
                # on 74/83 horizontal rows (vs 61 unenlarged) at no accuracy cost.
                import os as _os
                out.append((float(p[0]), float(p[2]), r + float(_os.environ.get("MAPG_FREE_MARGIN", "0.25"))))
        except Exception as e:
            click.secho(f"[MSP] free-space discs unavailable: {e!r}", fg="yellow")
        return out

    def _single_cot_step(self, objects, frontiers, agent_pos_hab, agent_yaw_rad, img_path, finalize_step):
        """MAPG_ABLATION=single: the single chain-of-thought agent decides; only the shared geometry back end is reused
        (camera->world conversion, the kernel point estimate and the multi-anchor composition for "between")."""
        import math
        from src.multi_agent.geometry import camera_theta_to_world
        if getattr(self, "single_agent", None) is None:
            from src.multi_agent.agents.single_cot_agent import SingleCotAgent
            self.single_agent = SingleCotAgent()
            self.single_steps = 0
        self.single_steps += 1
        budget = int(os.environ.get("MAPG_SINGLE_STEPS", "20"))
        single = os.path.join(os.path.dirname(img_path or ""), "current_img.png")
        image = single if os.path.exists(single) else img_path
        out = self.single_agent.step(self.blackboard.question, image, objects, frontiers, agent_pos_hab, agent_yaw_rad,
                                     max(0, budget - self.single_steps))
        self.blackboard.append_event("SingleCoT", "Step", {k: (str(v)[:1500] if k == "reasoning" else v) for k, v in out.items()},
                                     "PASS" if out.get("ok") else "FAIL")
        pos = {o["id"]: o for o in objects}
        fpos = {str(f["id"]): f for f in frontiers}

        def explore(thought):
            fid = str(frontiers[0]["id"]) if frontiers else ""
            return finalize_step(self.sg_sim.get_position_from_id(fid) if fid else None, fid, False, 0.0,
                                 {"action_type": "goto_frontier" if fid else "lookaround", "chosen_id": fid, "thought": thought})

        if not out.get("ok"):
            return explore(f"Single CoT step failed ({out.get('error')}); default exploration.")
        act, tid, why = out["action"], out["target_id"], str(out.get("reasoning", ""))[:400]
        if act == "lookaround":
            return finalize_step(None, "", False, 0.0, {"action_type": "lookaround", "chosen_id": "", "thought": why})
        if act == "explore":
            if tid in fpos:
                return finalize_step(np.asarray(fpos[tid]["position"], np.float32), tid, False, 0.0,
                                     {"action_type": "goto_frontier", "chosen_id": tid, "thought": why})
            return explore(f"Single CoT chose an unknown frontier {tid}; default exploration.")
        if act == "goto_object":
            if tid in pos:
                return finalize_step(np.asarray(pos[tid]["position"], np.float32), tid, False, 0.0,
                                     {"action_type": "goto_frontier", "chosen_id": tid, "thought": why})
            return explore(f"Single CoT chose an unknown object {tid}; default exploration.")
        if act != "answer":
            return explore(f"Single CoT gave no valid action ({act}); default exploration.")

        # ---- answer: (anchor ids, relation, camera-frame target angle, distance) -> 3D point via the shared back end
        ids = [re.sub(r"[^A-Za-z0-9_]", "", str(a)) for a in (out.get("anchor_ids") or [])]
        ids = [a for a in ids if a in pos]
        if not ids:
            return explore("Single CoT answered without a mapped anchor id; default exploration.")
        rel = str(out.get("relation", "directional")).strip().lower()
        try:
            ang = math.radians(float(out.get("target_angle_deg", 0.0) or 0.0))
            dist = max(0.0, float(out.get("distance_m", 0.0) or 0.0))
            conf = float(out.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            return explore("Single CoT gave a non-numeric angle / distance; default exploration.")
        anchor = pos[ids[0]]; anchor_pos = np.asarray(anchor["position"], np.float32)
        phi = 0.0 if rel == "above" else (math.pi if rel == "below" else math.pi / 2)
        kp = {"theta": camera_theta_to_world(ang, agent_yaw_rad), "phi": phi, "kappa": 0.0}
        pe = self.msp_engine.estimate_point_from_pdf(anchor_pos_hab=anchor_pos, kernel_params=kp, question_dist=dist,
                                                     anchor_size=anchor.get("size", [0.5, 0.5, 0.5]), planar=True, use_map=True)
        point = np.asarray(pe["xyz_chosen_hab"], np.float32)
        info = None
        if rel not in ("above", "below"):
            from src.multi_agent.compose import build_clauses, compose_mode
            btw = rel == "between" and len(ids) >= 2
            anchors = [{"pos": pos[a]["position"], "metric": None} for a in (ids[:6] if btw else ids[:1])]
            clauses = build_clauses("between" if btw else "compound", anchors, None if btw else float(kp["theta"]), float(dist),
                                    primary_kappa=float(pe.get("kappa_used", 20.0)), primary_sigma=float(pe.get("sigma_m_used", 0.15)))
            xyz, ci = compose_mode(clauses, y=float(point[1]), free_balls=[])
            point = np.asarray(xyz, np.float32)
            info = {"logic": "between" if btw else "single", "n_clauses": len(clauses), "anchor_ids": ids[:6] if btw else ids[:1], **ci}
        click.secho(f"[SingleCoT] answer rel={rel} anchors={ids} angle={out.get('target_angle_deg')} dist={dist} -> {np.round(point, 2).tolist()}", fg="cyan")
        return finalize_step(point, "POINT_GUESS", True, 0.95, {
            "action_type": "goto_object", "chosen_id": "POINT_GUESS", "confidence": conf, "thought": why,
            "target_location": point.tolist(), "pdf_params": {"x0": float(anchor_pos[0]), "y0": float(anchor_pos[1]), "z0": float(anchor_pos[2])},
            "single_cot": {k: out.get(k) for k in ("anchor_ids", "relation", "target_angle_deg", "distance_m", "confidence")},
            **({"multi_anchor": info} if info else {})})

    def _get_scene_data(self):
        from src.envs.utils import pos_normal_to_habitat
        objects, frontiers = [], []
        for oid, name in zip(self.sg_sim.object_node_ids, self.sg_sim.object_node_names):
            pos_norm = self.sg_sim.get_position_from_id(oid)
            if pos_norm is not None:
                pos_hab = np.asarray(pos_normal_to_habitat(np.asarray(pos_norm, dtype=np.float32)), dtype=np.float32)
                objects.append({"id": str(oid), "name": str(name).lower(), "position": pos_hab.tolist(), "size": [0.5, 0.5, 0.5]})
        
        for fid in getattr(self.sg_sim, "frontier_node_ids", []) or []:
            pos_norm = self.sg_sim.get_position_from_id(fid)
            if pos_norm is not None:
                pos_hab = np.asarray(pos_normal_to_habitat(np.asarray(pos_norm, dtype=np.float32)), dtype=np.float32)
                frontiers.append({"id": str(fid), "name": "frontier", "position": pos_hab.tolist(), "size": [0.5, 0.5, 0.5]})
        return objects, frontiers

    def _explore_step(self, frontiers, objects, finalize_step, thought):
        """Go to a frontier; with none left, walk to the known object farthest from everywhere the robot has been
        (a door, a far piece of furniture), which opens new space. Only with no objects either: look around."""
        if frontiers:
            fid = str(frontiers[0]["id"])
            return finalize_step(self.sg_sim.get_position_from_id(fid), fid, False, 0.0, {"action_type": "goto_frontier", "chosen_id": fid, "thought": thought})
        tried = getattr(self, "fallback_tried", set()); self.fallback_tried = tried
        V = np.array(getattr(self, "visited", []) or [[0, 0, 0]], float)
        cands = [(float(np.min(np.hypot(V[:, 0] - o["position"][0], V[:, 2] - o["position"][2]))), o) for o in objects
                 if o["id"] not in tried and o.get("position") is not None]
        cands = [c for c in cands if c[0] > 1.5]
        if cands:
            d, o = max(cands, key=lambda c: c[0]); tried.add(o["id"])
            return finalize_step(self.sg_sim.get_position_from_id(o["id"]), o["id"], False, 0.0, {"action_type": "goto_object", "chosen_id": o["id"],
                                 "thought": f"{thought} No frontiers left: walking to {o.get('name', o['id'])}, {d:.1f} m from anywhere visited, to open new space."})
        return finalize_step(None, "", False, 0.0, {"action_type": "lookaround", "chosen_id": "", "thought": thought})

    def get_next_action(self, agent_yaw_rad: float = 0.0, agent_pos_hab: Optional[np.ndarray] = None):
        if agent_pos_hab is None:
            agent_pos_hab = np.array([0, 0, 0], dtype=np.float32)
            
        objects, frontiers = self._get_scene_data()
        self.visited = getattr(self, "visited", []) + [np.asarray(agent_pos_hab, float)]
        img_path = get_latest_image(self.out_path)
        if img_path:
            img_path = str(img_path)
            
        agent_state_str = self.sg_sim.get_current_semantic_state_str()
        # The scene graph reports the agent node in Hydra's z-up frame; the agents see every object position in the
        # Habitat y-up frame. Restate the agent position in that same frame so the prompt has one coordinate system.
        agent_state_str = re.sub(r"at position \[[^\]]*\]", "at position " + str([round(float(v), 2) for v in agent_pos_hab]),
                                 agent_state_str, count=1)
        
        # --- Step Header Logging ---
        step_num = self.blackboard.step_t + 1
        click.secho(f"\n{'='*20} MULTI-AGENT STEP {step_num} {'='*20}", fg="magenta", bold=True)
        click.secho(f"[Env] Pose: {agent_pos_hab.tolist()} | Yaw: {agent_yaw_rad:.3f} rad", fg="white")
        click.secho(f"[Env] Semantic State: {agent_state_str}", fg="white")
        click.secho(f"[Env] Found {len(objects)} Objects, {len(frontiers)} Frontiers", fg="white")
        click.secho(f"[Scene Graph]\n{self.sg_sim.scene_graph_str}", fg="blue")
        click.secho("-" * 60, fg="white")
        
        # 1. Update Blackboard
        if getattr(self.blackboard, "start_pose_hab", None) is None:
            self.blackboard.start_pose_hab = [round(float(v), 3) for v in agent_pos_hab]   # where the robot started (viewer frame 'robot_start')
        self.blackboard.free_discs = self._free_space_balls() if os.environ.get("MAPG_PROGRAM", "1") == "1" else []
        from src.scene_graph import map_cues as MC   # MAPG_MAP_CUES=1: room wall directions (GraphEQA gets the same)
        self.blackboard.wall_axis = MC.wall_axis_for_agent(self.sg_sim) if MC.on() else None
        self.blackboard.update_state(
            t=step_num,
            pose=agent_pos_hab,
            yaw=agent_yaw_rad,
            img_path=img_path,
            sg_str=self.sg_sim.scene_graph_str,
            agent_state=agent_state_str,
            objects=objects,
            frontiers=frontiers
        )
        
        def finalize_step(target_pose, target_id, is_conf, conf, extra):
            """Helper to log trace and print final decision before returning."""
            click.secho(f"\n[DECISION] Action: {extra.get('action_type')} | Target ID: {extra.get('chosen_id')} | Conf: {conf:.2f}", fg="yellow", bold=True)
            if extra.get("thought"):
                click.secho(f"[DECISION] Thought: {extra.get('thought')}", fg="yellow")
            
            trace_dump = {
                "t": step_num,
                "agent_pose": agent_pos_hab.tolist(),
                "agent_yaw": agent_yaw_rad,
                "ledger": self.blackboard.event_ledger,
                "final_decision": extra
            }
            _write_json(self.out_path / f"trace_step_{step_num:03d}.json", trace_dump)
            return target_pose, target_id, is_conf, conf, extra

        # =====================================================================
        # MCQ FAST PATH OVERRIDE
        # =====================================================================
        if self.blackboard.choices:
            click.secho(f"[Planner] Multiple Choice Query detected. Executing QA Fast Path.", fg="cyan")
            qa_out = self.qa.process(self.blackboard)
            if qa_out.get("ok", False):
                action_type = qa_out.get("action_type", "lookaround")
                chosen_id = qa_out.get("chosen_id", "NONE")
                ans = qa_out.get("answer", "")
                conf_val = qa_out.get("confidence", 0.0)
                
                # Resolve target pose
                target_pose = None
                if action_type in ["goto_object", "goto_frontier"] and chosen_id != "NONE":
                    target_pose = self.sg_sim.get_position_from_id(chosen_id)
                
                # If action is answer, we don't set a target
                if action_type == "answer":
                    target_id = ans
                    is_conf = (conf_val >= float(getattr(self.cfg, "pre_answer_conf_thresh", 0.8)))
                else:
                    target_id = chosen_id
                    is_conf = False
                    
                extra = {
                    "action_type": action_type,
                    "chosen_id": target_id,
                    "thought": qa_out.get("reasoning", "")
                }
                
                def fallback_step():
                    fid = str(frontiers[0]["id"]) if frontiers else ""
                    fallback_action = "goto_frontier" if fid else "lookaround"
                    return finalize_step(self.sg_sim.get_position_from_id(fid) if fid else None, fid, False, 0.0, {"action_type": fallback_action, "chosen_id": fid, "thought": "QA Fast Path failed geometry. Fallback exploring."})
                
                if action_type in ["goto_object", "goto_frontier"] and target_pose is None:
                    return fallback_step()
                    
                return finalize_step(target_pose, target_id, is_conf, conf_val, extra)
            else:
                click.secho(f"[Planner] QA Fast Path crashed. Proceeding with standard fallback.", fg="red")
        
        # Ablation MAPG_ABLATION=single: one chain-of-thought call per step replaces all agents and the control logic.
        if os.environ.get("MAPG_ABLATION", "") == "single":
            return self._single_cot_step(objects, frontiers, agent_pos_hab, agent_yaw_rad, img_path, finalize_step)

        # 2. Agent 1: Orchestrate
        orch_out =self.cot.process(self.blackboard) if self.cot is not None else self.orchestrator.process(self.blackboard)
        if os.environ.get("MAPG_MULTI_ANCHOR", "1") == "1" and isinstance(orch_out, dict) and not _program_on():
            # "the two arm chairs" -> two anchors (multi-anchor mode only; earlier runs unchanged)
            from src.multi_agent.compose import expand_plural_anchors
            _exp = expand_plural_anchors(orch_out.get("anchors") or [])
            if len(_exp) != len(orch_out.get("anchors") or []):
                click.secho(f"[MSP] plural anchors expanded: {len(orch_out.get('anchors') or [])} -> {len(_exp)}", fg="cyan")
                orch_out = {**orch_out, "anchors": _exp}
        
        # 3. Agent 2: Ground
        ground_out = self.grounder.process(self.blackboard, orch_out)
        # Weaker backends (e.g. Gemma-4-31B) sometimes omit matched_object_id or return a non-dict entry; treat it as NONE.
        if isinstance(ground_out.get("grounded_anchors"), list):
            ground_out["grounded_anchors"] = [{**g, "matched_object_id": str(g.get("matched_object_id") or "NONE")}
                                            for g in ground_out["grounded_anchors"] if isinstance(g, dict)]

        # "between" (multi-anchor mode only): pick which instances the question means and keep exploring while a named
        # object is missing, for at most BETWEEN_WAIT exploration steps (then go on with the ones found, if >= 2).
        if (os.environ.get("MAPG_MULTI_ANCHOR", "1") == "1" and isinstance(orch_out, dict)
                and str(orch_out.get("composition_logic", "") or "").lower() == "between"
                and len(ground_out.get("grounded_anchors") or []) >= 2):
            from src.multi_agent.compose import select_between_instances, between_entries
            _group = os.environ.get("MAPG_GROUP_SEARCH", "1") == "1"
            _sel, _search_around = None, "NONE"
            if _group:
                # Group search: one VLM call chooses all named instances together (or NONE when the right one is not
                # mapped yet); missing ones are searched for at the frontiers around the objects already found.
                if getattr(self, "group_agent", None) is None:
                    from src.multi_agent.agents.group_select_agent import GroupSelectAgent
                    self.group_agent = GroupSelectAgent()
                _ents = between_entries(ground_out["grounded_anchors"], orch_out.get("anchors") or [], objects)
                _ga = self.group_agent.process(self.blackboard, _ents)
                if _ga.get("ok"):
                    _sel = []
                    for _e, _oid in zip(_ents, _ga["assignment"]):
                        _g = {**_e["g"], "matched_object_id": _oid}
                        if _oid != _e["vlm_pick"]:
                            _g["between_select_from"] = _e["vlm_pick"]
                        _sel.append(_g)
                    _search_around = _ga.get("search_around", "NONE")
                    click.secho(f"[MSP] group select: {[(e['label'], o) for e, o in zip(_ents, _ga['assignment'])]} search_around={_search_around} | {_ga['reasoning'][:300]}", fg="cyan")
            if _sel is None:
                _sel, _notes = select_between_instances(ground_out["grounded_anchors"], orch_out.get("anchors") or [], objects)
                for _n in _notes:
                    click.secho(f"[MSP] between select: {_n}", fg="cyan")
            _found = [g for g in _sel if g["matched_object_id"] != "NONE"]
            _missing = len(_sel) - len(_found)
            self.between_wait = getattr(self, "between_wait", 0)
            _budget = int(os.environ.get("MAPG_BETWEEN_WAIT", "6"))
            # Group search: the named objects stand close together. Before answering, walk once to the found object the
            # group agent is surest of and look around there (also when nothing seems missing: a far instance can stand in
            # for one that is not mapped yet); while something is still missing, explore the frontiers nearest to it.
            _hub, _fp = None, {o["id"]: np.asarray(o["position"], float) for o in objects}
            if _group and _found:
                self.searched_objects = getattr(self, "searched_objects", set())
                self.visited_frontiers = getattr(self, "visited_frontiers", [])
                _order = ([_search_around] if _search_around in _fp else []) + [g["matched_object_id"] for g in _found]
                _hub = next((o for o in _order if o in _fp), None)
            _visit = _hub if _hub is not None and _hub not in self.searched_objects else None
            if (_visit is not None and self.between_wait < _budget) or (
                    _missing and frontiers and (len(_found) < 2 or self.between_wait < _budget)):
                self.between_wait += 1
                fid, _why, _look, _tgt = (str(frontiers[0]["id"]) if frontiers else ""), "Exploring.", False, None
                if _visit is not None:
                    self.searched_objects.add(_visit)
                    fid, _tgt, _look = _visit, self.sg_sim.get_position_from_id(_visit), True
                    _why = f"Walking to {_visit} and looking around for the named objects."
                elif _hub is not None:
                    _h = _fp[_hub]
                    _d = lambda f: float(np.hypot(*(np.asarray(f["position"], float) - _h)[[0, 2]]))
                    _fresh = lambda f: all(float(np.hypot(*(np.asarray(f["position"], float) - v)[[0, 2]])) > 0.75 for v in self.visited_frontiers)
                    _near = sorted([f for f in frontiers if _d(f) <= float(os.environ.get("MAPG_GROUP_RADIUS", "5.0")) and _fresh(f)], key=_d)
                    if _near:
                        fid, _look = str(_near[0]["id"]), True
                        self.visited_frontiers.append(np.asarray(_near[0]["position"], float))
                        _why = f"Exploring the frontier {_d(_near[0]):.1f} m from {_hub}."
                if fid:
                    return finalize_step(_tgt if _tgt is not None else self.sg_sim.get_position_from_id(fid), fid, False, 0.0, {
                        "action_type": "goto_frontier", "chosen_id": fid, "look_after": _look,
                        "thought": f"Between: {_missing} named object(s) not found yet (search step {self.between_wait}). {_why}"})
            if _missing:
                click.secho(f"[MSP] between: {_missing} named object(s) still missing, composing with the {len(_found)} found", fg="yellow")
            ground_out = {**ground_out, "grounded_anchors": _found, "needs_exploration": False if len(_found) >= 2 else ground_out.get("needs_exploration")}



        if ground_out.get("needs_exploration", False) or not ground_out.get("grounded_anchors"):
            anchor_in_view = False
        else:
            anchor_in_view = ground_out["grounded_anchors"][0]["matched_object_id"] != "NONE"

        if not hasattr(self, "steps_since_anchor_seen"):
            self.steps_since_anchor_seen = 0

        if FX.FIXES - FX.SOLO:
            # ---- MAPG_FIXES: anchor lock / release, cached anchor, facing, two-view front, two-check Verifier (src/multi_agent/fixes.py)
            obj_by_id = {o["id"]: o for o in objects}
            ga0 = (ground_out.get("grounded_anchors") or [{}])[0] if anchor_in_view else {}
            cand_id = str(ga0.get("matched_object_id", "NONE")) if ga0 else "NONE"
            try: cand_conf = float(ga0.get("confidence", 1.0)) if ga0 else 0.0
            except (TypeError, ValueError): cand_conf = 1.0
            if cand_id in self.fx_banned or cand_id not in obj_by_id:
                cand_id = "NONE"

            def _explore(thought):
                return self._explore_step(frontiers, objects, finalize_step, thought)

            def _lock(aid, why):
                o = obj_by_id[aid]
                self.locked_anchor_id, self.locked_anchor_pos = aid, self.sg_sim.get_position_from_id(aid)
                self.fx_anchor_hab, self.fx_anchor_name = list(o["position"]), o.get("name")
                self.fx_anchor_size = o.get("size", [0.5, 0.5, 0.5])
                self.steps_since_anchor_seen, self.fx_views, self.fx_view_tries, self.fx_faced, self.fx_switch = 0, [], 0, 0, None
                self.fx_info.setdefault("locks", []).append({"step": step_num, "id": aid, "name": o.get("name"), "conf": cand_conf, "why": why})
                click.secho(f"[Anchor Locked] ID: {aid} ({why})", fg="green", bold=True)
                return finalize_step(self.locked_anchor_pos, aid, False, 0.0, {"action_type": "goto_object", "chosen_id": aid,
                                     "thought": f"Anchor locked ({why}). Navigating to anchor to cross-reference visual with scene graph."})

            def _release(why):
                self.fx_info.setdefault("releases", []).append({"step": step_num, "id": self.locked_anchor_id, "why": why})
                self.blackboard.global_history += f"Step {step_num}: anchor {self.locked_anchor_id} released: {why}\n"
                click.secho(f"[Anchor Released] {self.locked_anchor_id}: {why}", fg="red", bold=True)
                self.locked_anchor_id, self.fx_best, self.fx_wait = None, None, 0

            if self.locked_anchor_id and FX.on("lock"):
                if cand_id not in ("NONE", self.locked_anchor_id):
                    if self.fx_switch == cand_id:
                        _release(f"grounding chose {cand_id} in two consecutive steps")
                    else:
                        self.fx_switch = cand_id
                else:
                    self.fx_switch = None

            if not self.locked_anchor_id:
                if cand_id == "NONE":
                    if self.fx_best and self.fx_best[0] in obj_by_id and (self.fx_wait >= FX.LOCK_WAIT or not frontiers):
                        return _lock(self.fx_best[0], f"best candidate after {self.fx_wait} exploration steps")
                    if self.fx_best: self.fx_wait += 1
                    return _explore("Missing anchors. Exploring.")
                if FX.on("lock") and cand_conf < FX.LOCK_CONF and frontiers and self.fx_wait < FX.LOCK_WAIT:
                    self.fx_wait += 1
                    if self.fx_best is None or cand_conf > self.fx_best[1]:
                        self.fx_best = (cand_id, cand_conf)
                    return _explore(f"Candidate anchor {cand_id} at confidence {cand_conf:.2f} < {FX.LOCK_CONF}; exploring before locking.")
                return _lock(cand_id, f"grounding confidence {cand_conf:.2f}")

            primary_anchor_id = self.locked_anchor_id
            seen = cand_id == primary_anchor_id
            self.steps_since_anchor_seen = 0 if seen else self.steps_since_anchor_seen + 1
            if FX.on("track") and self.fx_anchor_hab is not None:
                _o, _how = FX.track_anchor(objects, primary_anchor_id, self.fx_anchor_hab, self.fx_anchor_name)
                if _how != "same id":
                    self.fx_info.setdefault("track", []).append({"step": step_num, "how": _how})
                if _o is not None:
                    primary_anchor_obj = _o
                    if _o["id"] != primary_anchor_id:
                        primary_anchor_id = self.locked_anchor_id = _o["id"]
                    self.fx_anchor_hab = list(_o["position"])
                else:
                    primary_anchor_obj = {"id": primary_anchor_id, "name": self.fx_anchor_name or "object", "position": self.fx_anchor_hab,
                                          "size": getattr(self, "fx_anchor_size", None) or [0.5, 0.5, 0.5]}
                self.fx_anchor_size = primary_anchor_obj.get("size", [0.5, 0.5, 0.5])
                seen = cand_id == primary_anchor_id
            elif primary_anchor_id in obj_by_id:
                primary_anchor_obj = obj_by_id[primary_anchor_id]
                self.fx_anchor_hab = list(primary_anchor_obj["position"])
            elif FX.on("anchorpos") and self.fx_anchor_hab is not None:
                primary_anchor_obj = {"id": primary_anchor_id, "name": self.fx_anchor_name or "object", "position": self.fx_anchor_hab, "size": [0.5, 0.5, 0.5]}
            else:
                primary_anchor_obj = next((o for o in objects if o["id"] == primary_anchor_id), objects[0])
            anchor_hab = np.asarray(primary_anchor_obj["position"], dtype=np.float32)

            if FX.on("face") and not seen and self.fx_faced < 2:
                self.fx_faced += 1
                return finalize_step(None, primary_anchor_id, False, 0.0, {"action_type": "face", "chosen_id": primary_anchor_id, "face_hab": anchor_hab.tolist(),
                                     "thought": "Anchor not in the current view; turning to face it before estimating its front."})
            if seen:
                self.fx_faced = 0

            spatial_out = (self.cot.spatial(self.blackboard, primary_anchor_obj) if self.cot is not None
                           else self.spatial.process(self.blackboard, primary_anchor_obj))
            if not spatial_out.get("ok", False):
                _apos = pos_habitat_to_normal(anchor_hab)
                return finalize_step(_apos, primary_anchor_id, False, 0.0, {"action_type": "goto_object", "chosen_id": primary_anchor_id, "thought": "Spatial failed (likely occluded). Moving closer to object."})
            predicate = spatial_out.get("predicate")
            directional = predicate in ("front", "behind", "left", "right")

            b_fail = False
            if FX.on("ver2"):
                ver = verify_v2(self.verifier, self.blackboard, primary_anchor_obj, spatial_out)
                self.fx_info.setdefault("verifier", []).append({"step": step_num, **{k: ver.get(k) for k in ("check_a", "check_b", "feedback")}})
                if ver.get("check_a") == "FAIL" and FX.VER2_A_BAN:
                    self.fx_banned.add(primary_anchor_id)
                    self.blackboard.global_history += f"Step {step_num} object check FAIL: {ver.get('feedback')}\n"
                    _release(f"Verifier object check failed: {ver.get('feedback')}")
                    return _explore("Verifier rejected the anchor; searching for another instance.")
                b_fail = directional and ver.get("check_b") == "FAIL"
                if b_fail:
                    self.blackboard.global_history += f"Step {step_num} front check FAIL: {ver.get('feedback')}\n"
            elif not FX.on("bev"):
                verification = self.verifier.process(self.blackboard)
                if verification.get("status") == "FAIL":
                    self.blackboard.global_history += f"Step {step_num} FAIL: {verification.get('feedback')}\n"
                    b_fail = True
                    if not FX.on("twoview"):
                        return finalize_step(None, "", False, 0.0, {"action_type": "lookaround", "chosen_id": "", "thought": f"Verifier rejected logic: {verification.get('feedback')}"})

            if FX.on("twoview") and directional:
                split = float(spatial_out.get("front_agreement", 1.0)) < 0.5
                rec = {"step": step_num, "front_w": FX.front_world(spatial_out), "conf": float(spatial_out.get("front_confidence", 0.5)),
                       "agreement": spatial_out.get("front_agreement"), "rejected": bool(b_fail or split)}
                self.fx_info.setdefault("views", []).append(rec)
                if not rec["rejected"]:
                    self.fx_views.append(rec)
                fused, agreed = FX.fuse_views(self.fx_views)
                if not agreed and self.fx_view_tries < 3:
                    self.fx_view_tries += 1
                    vp = FX.next_viewpoint(anchor_hab, agent_pos_hab, self.fx_view_tries)
                    return finalize_step(pos_habitat_to_normal(vp), primary_anchor_id, False, 0.0, {
                        "action_type": "goto_object", "chosen_id": primary_anchor_id, "face_hab": anchor_hab.tolist(),
                        "thought": f"Front estimates: {len(self.fx_views)} accepted, agreed={agreed}; moving to view {self.fx_view_tries + 1} of the anchor."})
                if fused is None and self.fx_views:
                    fused = self.fx_views[-1]["front_w"]
                if fused is not None:
                    spatial_out = FX.retarget(spatial_out, fused, target_theta_cam, predicate)
                self.fx_info["fused"] = {"front_w": fused, "agreed": agreed, "n_views": len(self.fx_views)}
            elif b_fail:
                return finalize_step(None, "", False, 0.0, {"action_type": "lookaround", "chosen_id": "", "thought": "Verifier front check failed; looking around."})

            if FX.on("bev") and directional:
                bev = verify_bev(self.verifier, self.blackboard, getattr(self, "tsdf_planner", None), primary_anchor_obj, spatial_out, objects,
                                 agent_pos_hab, _parse_q_dist(self.blackboard.question), target_theta_cam, self.out_path, step_num)
                rec = {"step": step_num, "mode": FX.BEV_MODE, "proposal_front_w": bev["fronts"][0], "fronts_w": bev["fronts"],
                       "choice_k": bev.get("choice_k"), "confidence": bev.get("confidence"), "reasoning": bev.get("reasoning"),
                       "error": bev.get("error"), "bev": os.path.basename(bev["bev"]), "order": bev.get("order"), "letter": bev.get("choice_letter"), "applied": False}
                k = bev.get("choice_k")
                if FX.BEV_MODE == "override" and bev.get("ok") and k not in (None, 0) and float(bev.get("confidence") or 0) >= FX.BEV_MIN_CONF:
                    spatial_out = FX.retarget(spatial_out, bev["fronts"][k], target_theta_cam, predicate)
                    rec["applied"] = True
                    self.blackboard.global_history += f"Step {step_num}: bird's-eye Verifier moved the front by {k * 90} deg: {bev.get('reasoning', '')[:200]}\n"
                self.fx_info.setdefault("bev", []).append(rec)
        else:
            if not self.locked_anchor_id:
                if not anchor_in_view:
                    return self._explore_step(frontiers, objects, finalize_step, "Missing anchors. Exploring.")

                # Check primary anchor
                primary_anchor_id = ground_out["grounded_anchors"][0]["matched_object_id"]
                if primary_anchor_id == "NONE":
                     return self._explore_step(frontiers, objects, finalize_step, "Anchor is NONE. Exploring.")
                if primary_anchor_id not in {o["id"] for o in objects}:   # model returned an id that is not in the map
                     click.secho(f"[Grounding] unknown id {primary_anchor_id!r}; treating as not found", fg="yellow")
                     return self._explore_step(frontiers, objects, finalize_step, "Anchor id not in the scene graph. Exploring.")
            
                # MAPG_FIXES=gconfirm: confirm the match on the id-tagged view before locking it
                if FX.on("gconfirm"):
                    from src.multi_agent.agents.claude_grounding_agent import confirm as _gconfirm
                    _c = _gconfirm(self.grounder, self.blackboard, (orch_out.get("anchors") or [{}])[0], primary_anchor_id)
                    _rec = {"step": step_num, "chosen": primary_anchor_id, "same": _c.get("same_object"), "better": _c.get("better_id"), "action": "none"}
                    if _c and _c.get("same_object") is False:
                        _b = str(_c.get("better_id") or "NONE")
                        if _b in {o["id"] for o in objects} and _b != primary_anchor_id:
                            _rec["action"] = "swap"; primary_anchor_id = _b
                        elif _b == "NONE" and getattr(self, "n_gconfirm_reject", 0) < 2:
                            self.n_gconfirm_reject = getattr(self, "n_gconfirm_reject", 0) + 1
                            _rec["action"] = "reject"
                            self.fx_info.setdefault("gconfirm", []).append(_rec)
                            self.blackboard.global_history += f"Step {step_num}: {primary_anchor_id} is not the described object ({_c.get('reasoning', '')[:150]})\n"
                            return self._explore_step(frontiers, objects, finalize_step, "Grounding check: the described object has no tag yet. Exploring.")
                    self.fx_info.setdefault("gconfirm", []).append(_rec)
                # Lock the anchor once found
                self.locked_anchor_id = primary_anchor_id
                self.locked_anchor_pos = self.sg_sim.get_position_from_id(self.locked_anchor_id)
                self.steps_since_anchor_seen = 0
                click.secho(f"[Anchor Locked] ID: {self.locked_anchor_id}", fg="green", bold=True)
                # After locking, we navigate near it to verify
                return finalize_step(self.sg_sim.get_position_from_id(self.locked_anchor_id), self.locked_anchor_id, False, 0.0, {"action_type": "goto_object", "chosen_id": self.locked_anchor_id, "thought": "Anchor locked. Navigating to anchor to cross-reference visual with scene graph."})
            
            else:
                primary_anchor_id = self.locked_anchor_id
                cur = ground_out["grounded_anchors"][0]["matched_object_id"] if anchor_in_view else "NONE"
                # Re-ground (program mode): the lock is set at the first sighting, often from far away. If the Grounding
                # Agent, now closer, picks another instance in view, the newer judgement wins (at most twice per episode,
                # so two instances cannot alternate forever); the robot then goes to it and verifies again.
                if (_program_on() and cur not in ("NONE", self.locked_anchor_id) and getattr(self, "n_relocks", 0) < 2
                        and any(o["id"] == cur for o in objects)):
                    self.n_relocks = getattr(self, "n_relocks", 0) + 1
                    self.fx_info.setdefault("relocks", []).append({"step": step_num, "from": self.locked_anchor_id, "to": cur})
                    self.blackboard.global_history += f"Step {step_num}: anchor re-grounded {self.locked_anchor_id} -> {cur} (closer view)\n"
                    click.secho(f"[Anchor Re-grounded] {self.locked_anchor_id} -> {cur}", fg="yellow", bold=True)
                    self.locked_anchor_id = cur
                    self.locked_anchor_pos = self.sg_sim.get_position_from_id(cur)
                    self.steps_since_anchor_seen = 0
                    return finalize_step(self.locked_anchor_pos, cur, False, 0.0, {"action_type": "goto_object", "chosen_id": cur,
                                         "thought": "Grounding now prefers another instance seen from closer; re-locking and verifying it."})
                if anchor_in_view and ground_out["grounded_anchors"][0]["matched_object_id"] == self.locked_anchor_id:
                    self.steps_since_anchor_seen = 0
                else:
                    self.steps_since_anchor_seen += 1
                
                if self.steps_since_anchor_seen > 5:
                    # We haven't seen the anchor in 5 steps. Navigate back to it.
                    self.steps_since_anchor_seen = 0
                    return finalize_step(self.locked_anchor_pos, primary_anchor_id, False, 0.0, {"action_type": "goto_object", "chosen_id": primary_anchor_id, "thought": "Lost sight of anchor for 5 steps. Navigating back to its last known position."})
            
            primary_anchor_obj = next((o for o in objects if o["id"] == primary_anchor_id), objects[0])

            # 4. Agent 3: Spatial Geometry
            spatial_out = (self.cot.spatial(self.blackboard, primary_anchor_obj) if self.cot is not None
                           else self.spatial.process(self.blackboard, primary_anchor_obj))
            if not spatial_out.get("ok", False):
                # the locked anchor node can be merged away by Hydra between steps -> fall back to its cached position
                try: _apos = self.sg_sim.get_position_from_id(primary_anchor_id)
                except KeyError: _apos = getattr(self, "locked_anchor_pos", None) if getattr(self, "locked_anchor_pos", None) is not None else primary_anchor_obj.get("position")
                return finalize_step(_apos, primary_anchor_id, False, 0.0, {"action_type": "goto_object", "chosen_id": primary_anchor_id, "thought": "Spatial failed (likely occluded). Moving closer to object."})

            # 5. Agent 4: Verify
            verification = self.verifier.process(self.blackboard)
            if verification.get("status") == "FAIL":
                comp = str(verification.get("component", "none"))
                self.blackboard.global_history += f"Step {step_num} FAIL ({comp}): {verification.get('feedback')}\n"
                if _program_on() and comp == "grounding" and self.locked_anchor_id:
                    # wrong object: release the lock so the Grounding Agent picks again (it is told to blacklist the rejected id)
                    self.fx_info.setdefault("verifier_released", []).append({"step": step_num, "id": self.locked_anchor_id})
                    self.locked_anchor_id = None
                # 'program': the Orchestrator re-parses next step with the feedback in its history; 'front': another view
                fid = str(frontiers[0]["id"]) if frontiers else ""
                return finalize_step(self.sg_sim.get_position_from_id(fid) if fid else None, fid, False, 0.0, {"action_type": "lookaround", "chosen_id": "", "thought": f"Verifier rejected ({comp}): {verification.get('feedback')}"})

        # (QA Agent call has been moved to the MCQ Fast Path above)

        # =====================================================================
        # 6. Run MSP Math (Probabilistic Scoring & Point Estimation)
        # =====================================================================
        dist_m = _parse_q_dist(self.blackboard.question)
        anchor_pos = np.asarray(primary_anchor_obj["position"], dtype=np.float32)
        # MAPG_FIXES=orient: a specialist orientation model checks the Spatial Agent's front on the same image and
        # replaces it when they differ by more than MAPG_ORIENT_DEG (src/multi_agent/orient.py).
        if FX.on("orient") and spatial_out.get("predicate") in ("front", "behind", "left", "right") and "agent_yaw" in spatial_out:
            _rec = {"step": step_num, "front_w": FX.front_world(spatial_out), "applied": False}
            try:
                from src.multi_agent.orient import front_world as _oa_front
                # the single current view (640x480, the pose of agent_yaw_rad), not the 3-view composite current_image_path
                _single = os.path.join(os.path.dirname(self.blackboard.current_image_path or ""), "current_img.png")
                _o = _oa_front(_single if os.path.exists(_single) else self.blackboard.current_image_path, anchor_pos, agent_pos_hab, agent_yaw_rad)
            except Exception as _e:
                _o = None
                click.secho(f"[orient] {_e!r}", fg="red")
            if _o is not None:
                _rec.update(orient_w=_o["front_w"], conf=round(_o["conf"], 3), az=round(_o["az"], 1),
                            diff_deg=round(math.degrees(abs(wrap(_o["front_w"] - _rec["front_w"]))), 1))
                if _rec["diff_deg"] > FX.ORIENT_DEG:
                    spatial_out = FX.retarget(spatial_out, _o["front_w"], target_theta_cam, spatial_out.get("predicate"))
                    _rec["applied"] = True
                click.secho(f"[orient] VLM front vs Orient differ {_rec['diff_deg']} deg -> {'Orient' if _rec['applied'] else 'keep VLM'}", fg="cyan")
            self.fx_info.setdefault("orient", []).append(_rec)
        # MAPG_FIXES=axis: Manhattan prior. Rooms and the furniture in them are built square to the walls, so the front is
        # snapped to the nearest axis of the dominant wall orientation of the robot's own map around the anchor.
        if FX.on("axis") and spatial_out.get("predicate") in ("front", "behind", "left", "right") and "agent_yaw" in spatial_out:
            try:
                _ax, _R = dominant_axis(getattr(self, "tsdf_planner", None), anchor_pos)
            except Exception as _e:
                _ax, _R = None, 0.0
                click.secho(f"[axis] {_e!r}", fg="red")
            _rec = {"step": step_num, "axis_w": _ax, "R": round(float(_R), 3), "front_w": FX.front_world(spatial_out), "applied": False}
            if _ax is not None and _R >= FX.AXIS_MIN_R:
                _s = FX.snap_to_axis(_rec["front_w"], _ax)
                if abs(wrap(_s - _rec["front_w"])) <= math.radians(FX.AXIS_DEG):
                    spatial_out = FX.retarget(spatial_out, _s, target_theta_cam, spatial_out.get("predicate"))
                    _rec.update(applied=True, snapped_w=_s)
            self.fx_info.setdefault("axis", []).append(_rec)
        
        msp_objects, msp_frontiers = self.msp_engine.score_candidates(
            objects=objects,
            frontiers=frontiers,
            anchor_pos_hab=anchor_pos,
            anchor_size=primary_anchor_obj.get("size", [0.5, 0.5, 0.5]),
            kernel_params=spatial_out,
            question_dist=dist_m,
            planar=True,
            flatten_semantic=bool(getattr(self.cfg, "flatten_semantic", False))
        )

        point_estimate = self.msp_engine.estimate_point_from_pdf(
            anchor_pos_hab=anchor_pos,
            kernel_params=spatial_out,
            question_dist=dist_m,
            anchor_size=primary_anchor_obj.get("size", [0.5, 0.5, 0.5]),
            planar=True,
            use_map=True
        )
        point_xyz = np.asarray(point_estimate["xyz_chosen_hab"], dtype=np.float32)

        # Multi-anchor product of experts (final method, on by default; MAPG_MULTI_ANCHOR=0 reproduces the single-anchor runs):
        # one kernel set per grounded anchor, goal = mode of the product (src/multi_agent/compose.py).
        multi_anchor_info = None
        import os as _os
        if _os.environ.get("MAPG_MULTI_ANCHOR", "1") == "1":
            try:
                from src.multi_agent.compose import build_clauses, compose_mode
                pos_by_id = {o["id"]: o["position"] for o in objects}
                orch_anchors = orch_out.get("anchors") or []
                from src.multi_agent.compose import distinct_instances
                ga = [g for g in (ground_out.get("grounded_anchors") or []) if g.get("matched_object_id") not in (None, "NONE")]
                ga = distinct_instances(ga, objects, primary_anchor_id)  # same object matched twice -> nearest other instance
                extra = [g for g in ga if g["matched_object_id"] != primary_anchor_id and g["matched_object_id"] in pos_by_id]
                if FX.on("oneanchor") and len(orch_out.get("anchors") or []) <= 1 and str(orch_out.get("composition_logic", "")).lower() != "between":
                    if extra:
                        self.fx_info.setdefault("oneanchor_dropped", []).append([g["matched_object_id"] for g in extra])
                    extra = []

                def _metric(label):
                    for a in orch_anchors:
                        if isinstance(a, dict) and a.get("label") == label:
                            return a.get("metric")
                    return None
                anchors = [{"pos": anchor_pos.tolist(), "metric": None}] + [
                    {"pos": pos_by_id[g["matched_object_id"]], "metric": _metric(g.get("anchor_label"))} for g in extra[:5]]
                logic = str(orch_out.get("composition_logic", "") or "")
                ga_ok = [g for g in ga if g["matched_object_id"] in pos_by_id]
                if logic.lower() == "between" and len(ga_ok) >= 2 and primary_anchor_id not in {g["matched_object_id"] for g in ga_ok}:
                    # "between": the anchors are exactly the objects the question names. The locked primary anchor (the first
                    # object the robot walked to) is not one of them here, so it must not be added as an extra clause.
                    anchors = [{"pos": pos_by_id[g["matched_object_id"]], "metric": _metric(g.get("anchor_label"))} for g in ga_ok[:6]]
                vertical = spatial_out.get("predicate") in ("above", "below")
                if not vertical:
                    # With the switch on, every horizontal goal (1 clause or several) goes through the same composition:
                    # free-space mask from the robot's own map + a satisfaction score for the chosen point.
                    btw = logic.lower() == "between" and len(anchors) >= 2
                    clauses = build_clauses(logic if btw else "compound", anchors, None if btw else float(spatial_out["theta"]), float(dist_m),
                                            primary_kappa=float(point_estimate.get("kappa_used", 20.0)),
                                            primary_sigma=float(point_estimate.get("sigma_m_used", 0.15)))
                    # Free-space mask OFF by default (user decision 5 Nov 2026): the goal represents the person's intent;
                    # reachability is the motion planner's job. MAPG_FREE_MASK=1 re-enables it for experiments.
                    free = self._free_space_balls() if _os.environ.get("MAPG_FREE_MASK", "0") == "1" else []
                    xyz, info = compose_mode(clauses, y=float(point_xyz[1]), free_balls=free)
                    multi_anchor_info = {"logic": logic, "n_clauses": len(clauses),
                                         "anchor_ids": [primary_anchor_id] + [g["matched_object_id"] for g in extra[:5]],
                                         "clauses": clauses, "single_anchor_point": point_xyz.tolist(), "n_free_balls": len(free), **info}
                    point_xyz = np.asarray(xyz, dtype=np.float32)
                    click.secho(f"[MSP] composed ({logic}, {len(clauses)} clauses, mask={info['free_space_mask']}) -> "
                                f"{np.round(point_xyz, 2).tolist()} satisfaction={info['satisfaction']['overall']}", fg="cyan")
            except Exception as e:  # never let the optional path break an episode
                click.secho(f"[MSP] multi-anchor composition failed, keeping single-anchor point: {e!r}", fg="red")

        # Spatial program (MAPG_PROGRAM=1, default on this branch): the Orchestrator's clauses decide relation, distance and
        # frame; code evaluates them (src/multi_agent/program.py). The legacy point above is kept in the trace.
        program_info = None
        if _program_on() and isinstance(orch_out, dict) and orch_out.get("clauses"):
            try:
                program_info = self._run_program(orch_out, ground_out, objects, primary_anchor_id, anchor_pos, spatial_out,
                                                 agent_pos_hab, point_xyz)
                if program_info.get("goal") is not None:
                    point_xyz = np.asarray(program_info["goal"], dtype=np.float32)
                    click.secho(f"[Program] goal {np.round(point_xyz, 2).tolist()} from {program_info['n_used']} clauses "
                                f"(skipped {program_info['skipped']})", fg="cyan")
                else:
                    click.secho(f"[Program] no goal ({program_info.get('problems') or program_info.get('skipped')}); keeping the legacy point", fg="yellow")
            except Exception as e:
                click.secho(f"[Program] failed, keeping the legacy point: {e!r}", fg="red")
                program_info = {"error": repr(e)}

        # Extract the continuous PDF parameters from the shared debug trace 
        # (All candidates share the same anchor-centric pdf params)
        extracted_pdf_params = {}
        if msp_objects:
            extracted_pdf_params = msp_objects[0].get("_msp_debug", {}).get("metric_semantic_params", {})
            predicates = msp_objects[0].get("_msp_debug", {}).get("predicate_params", {})
            extracted_pdf_params.update(predicates)

        # Build output structure with PDF, point, and top K objects
        
        # --- NEW: Top-Down 2D Matplotlib Heatmap Export ---
        if extracted_pdf_params:
            try:
                import matplotlib.pyplot as plt
                from src.msp.pdf import combined_logpdf as _combined_logpdf
                
                # Create a 10x10m grid centered around the anchor object
                grid_res = 0.2
                x_min, x_max = anchor_pos[0] - 5.0, anchor_pos[0] + 5.0
                z_min, z_max = anchor_pos[2] - 5.0, anchor_pos[2] + 5.0
                
                xx, zz = np.meshgrid(
                    np.arange(x_min, x_max, grid_res),
                    np.arange(z_min, z_max, grid_res)
                )
                yy = np.full_like(xx, anchor_pos[1]) # Keep Y (elevation) constant
                
                # Flatten the grid for logpdf evaluation
                grid_logps = _combined_logpdf(xx.ravel(), yy.ravel(), zz.ravel(), extracted_pdf_params)
                grid_logps = grid_logps.reshape(xx.shape)
                
                # Plot the heat map
                fig, ax = plt.subplots(figsize=(8, 8))
                
                # We use origin='lower' to match array indexing with Cartesian Y-up (which is Z visually in Habitat topdown)
                c = ax.pcolormesh(xx, zz, np.exp(grid_logps), shading='auto', cmap='viridis', alpha=0.8)
                plt.colorbar(c, ax=ax, label='Probability Density')
                
                ax.plot(anchor_pos[0], anchor_pos[2], 'r*', markersize=15, label='Anchor Object')
                ax.plot(agent_pos_hab[0], agent_pos_hab[2], 'b^', markersize=12, label='Agent')
                ax.plot(point_xyz[0], point_xyz[2], 'gx', markersize=12, label='MSP Target Guess')
                
                ax.set_title(f"Step {step_num} Point-Estimation Heatmap")
                ax.set_xlabel("X (World)")
                ax.set_ylabel("Z (World) [Top-down Depth]")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.5)
                
                plt.tight_layout()
                heatmap_file = self.out_path / f"heatmap_step_{step_num:03d}.png"
                plt.savefig(heatmap_file, dpi=150)
                plt.close(fig)
                click.secho(f"[MSP] Exported 2D heatmap to {heatmap_file.name}", fg="cyan")
            except Exception as e:
                click.secho(f"[MSP] Failed to generate 2D heatmap: {e}", fg="red")

        top_k_objects = []
        top_k_objects = []
        for obj in msp_objects[:self.top_k]:
             top_k_objects.append({
                 "id": obj["id"],
                 "name": obj.get("name", ""),
                 "position": obj["position"],
                 "confidence": float(np.exp(obj.get("msp_score", -100.0))) # Convert logpdf roughly to score
             })

        # =====================================================================
        # 7. Final Action Decision (Topological Bounding + PDF Ranking)
        # =====================================================================
        anchor_room_id = self._get_room_for_node(primary_anchor_id)
        
        same_room_objects = []
        same_room_frontiers = []
        
        for obj in msp_objects:
            if obj["id"] == primary_anchor_id:
                continue
            obj_room_id = self._get_room_for_node(obj["id"])
            if anchor_room_id and obj_room_id:
                if anchor_room_id == obj_room_id:
                    same_room_objects.append(obj)
            elif np.linalg.norm(np.array(obj["position"]) - anchor_pos) < 6.0:
                same_room_objects.append(obj)

        for f in msp_frontiers:
            f_room_id = self._get_room_for_node(f["id"])
            if anchor_room_id and f_room_id:
                if anchor_room_id == f_room_id:
                    same_room_frontiers.append(f)
            elif np.linalg.norm(np.array(f["position"]) - anchor_pos) < 6.0:
                same_room_frontiers.append(f)

        room_fully_explored = (len(same_room_frontiers) == 0)
        global_map_exhausted = (len(frontiers) == 0)
        
        # Format the comprehensive output
        def build_answer(action_type, chosen_id, conf_score, target_hab, thought):
             return finalize_step(target_hab, chosen_id, True if conf_score > 0.9 else False, conf_score, {
                 "action_type": action_type,
                 "chosen_id": chosen_id,
                 "confidence": conf_score,
                 "thought": thought,
                 "pdf_params": extracted_pdf_params,
                 "target_location": point_xyz.tolist(),
                 "top_k_objects": top_k_objects,
                 **({"multi_anchor": multi_anchor_info} if multi_anchor_info else {}),
                 **({"program": program_info} if program_info else {}),
                 **({"fixes": self.fx_info} if self.fx_info else {})
             })
             
        is_location_target = (str(orch_out.get("answer_type", "")).lower() == "point") or any(
            w in orch_out.get("target_entity", "").lower() for w in ["location", "region", "point", "place", "area"])

        # LOGIC A: If the target is explicitly a location, and we calculated the geometry successfully, go there directly!
        if is_location_target and self.locked_anchor_id:
             return build_answer("goto_object", "POINT_GUESS", 0.95, point_xyz, "Anchor is locked and spatial geometry is calculated. Navigating directly to the requested continuous location.")

        # LOGIC B: If the room is fully explored, trust the PDF rankings.
        if room_fully_explored or global_map_exhausted:
            if same_room_objects:
                best_obj = same_room_objects[0]
                conf_score = 0.95 
                thought = f"Room {anchor_room_id} fully explored. Selected highest PDF-scoring object."
                return build_answer("answer", best_obj["id"], conf_score, None, thought)
            else:
                return build_answer("goto_object", "POINT_GUESS", 0.0, point_xyz, "Room explored but target missing. Navigating to raw PDF median target location.")

        # LOGIC C: Room is NOT fully explored, but we found a fantastic match early.
        if same_room_objects and float(same_room_objects[0].get("msp_score", -100.0)) > -1.5:
             best_obj = same_room_objects[0]
             return build_answer("answer", best_obj["id"], 0.95, None, f"Extremely high PDF match found.")

        # LOGIC D: Keep exploring the remaining frontiers in this room.
        if same_room_frontiers:
            fid = same_room_frontiers[0]["id"]
            return finalize_step(self.sg_sim.get_position_from_id(fid), fid, False, 0.0, {
                "action_type": "goto_frontier", 
                "chosen_id": fid, 
                "thought": f"Exploring remaining frontiers inside the anchor's room ({anchor_room_id})."
            })
            
        # Fallback
        fid = str(frontiers[0]["id"]) if frontiers else ""
        return finalize_step(self.sg_sim.get_position_from_id(fid) if fid else None, fid, False, 0.0, {
            "action_type": "lookaround" if not fid else "goto_frontier", 
            "chosen_id": fid, 
            "thought": "Fallback exploration triggered."
        })
