"""Map-derived cues given to BOTH methods (GraphEQA and MAPG) when MAPG_MAP_CUES=1 (default on this branch).
Everything here is computed from the robot's own mapping (Hydra place nodes, the TSDF built from its depth images,
its pose); nothing comes from the simulator's ground truth. Inventory of what each agent sees:
analysis/runs_v2/agent_inputs.md (paper dir).

  wall_axis      : dominant orientation of the walls around a point, from TSDF surface voxels 1.2-2.0 m above the
                   floor (above most furniture), as an angle in [0, 90) deg in the Hydra x-y plane (z up).
  open_floor_dir : direction from an object to the robot's mapped free floor within 0.3-2.5 m (clearance-weighted mean
                   of Hydra place-node discs), when it lies clearly on one side.
  tagged image   : the current view with each mapped object's id number drawn at its projected centre.
"""
import math
import os

import numpy as np


def on() -> bool:
    return os.environ.get("MAPG_MAP_CUES", "1") == "1"


# ---------------------------------------------------------------- free space (Hydra place nodes)
def free_discs_normal(sg_sim, agent_z_normal=None, max_dz: float = 1.0, margin: float = 0.25):
    """[(x, y, clearance)] in the Hydra frame from place nodes near the agent's height."""
    out = []
    try:
        for node in sg_sim.pipeline.graph.nodes:
            if "p" not in node.id.category.lower():
                continue
            r = float(getattr(node.attributes, "distance", 0.0) or 0.0)
            if r <= 0.05:
                continue
            p = np.asarray(node.attributes.position, float)
            if agent_z_normal is not None and abs(p[2] - agent_z_normal) > max_dz:
                continue
            out.append((float(p[0]), float(p[1]), r + margin))
    except Exception:
        return []
    return out


def open_floor_angle(discs, x: float, y: float, r_min: float = 0.3, r_max: float = 2.5, min_res: float = 0.35):
    """Clearance-weighted mean bearing (rad, from +x toward +y) of free-space discs 0.3-2.5 m from (x, y); None when
    there are none or they are not clearly on one side. Same rule as the MAPG Spatial agent's open-floor line."""
    sx = sy = w = 0.0
    for dx_, dy_, c in ((d[0] - x, d[1] - y, d[2]) for d in discs):
        r = math.hypot(dx_, dy_)
        if r_min <= r <= r_max:
            sx += c * dx_ / r; sy += c * dy_ / r; w += c
    if w <= 0 or math.hypot(sx, sy) / w < min_res:
        return None
    return math.atan2(sy, sx)


# ---------------------------------------------------------------- wall orientation (TSDF)
def wall_axis_normal(tsdf, center_xy, feet_z: float, radius: float = 6.0, z_lo: float = 1.2, z_hi: float = 2.0,
                     min_px: int = 30, min_strength: float = 0.3):
    """Dominant wall orientation around center_xy (Hydra frame) -> (angle rad in [0, pi/2), strength 0-1) or None.
    Surface voxels (|tsdf| < 0.5, observed) between feet_z+z_lo and feet_z+z_hi are projected to 2-D; the 4-fold
    structure-tensor orientation of the smoothed map's gradients gives the wall direction modulo 90 deg."""
    try:
        from scipy import ndimage
        vs = float(tsdf._voxel_size); o = np.asarray(tsdf._vol_origin, float)
        vol, wt = tsdf._tsdf_vol_cpu, tsdf._weight_vol_cpu
        k0 = max(0, int((feet_z + z_lo - o[2]) / vs)); k1 = min(vol.shape[2], int((feet_z + z_hi - o[2]) / vs) + 1)
        if k1 <= k0:
            return None
        surf = ((np.abs(vol[:, :, k0:k1]) < 0.5) & (wt[:, :, k0:k1] > 0)).any(axis=2).astype(float)
        ii, jj = np.meshgrid(np.arange(surf.shape[0]), np.arange(surf.shape[1]), indexing="ij")
        near = np.hypot(o[0] + ii * vs - center_xy[0], o[1] + jj * vs - center_xy[1]) <= radius
        surf = surf * near
        if surf.sum() < min_px:
            return None
        s = ndimage.gaussian_filter(surf, 1.0)
        gx, gy = ndimage.sobel(s, axis=0), ndimage.sobel(s, axis=1)   # axis 0 = x, axis 1 = y
        m = (gx ** 2 + gy ** 2) * near
        th = np.arctan2(gy, gx)
        C, S, W = float((m * np.cos(4 * th)).sum()), float((m * np.sin(4 * th)).sum()), float(m.sum())
        if W <= 0:
            return None
        strength = math.hypot(C, S) / W
        if strength < min_strength:
            return None
        return (math.atan2(S, C) / 4) % (math.pi / 2), strength
    except Exception:
        return None


def wall_axis_for_agent(sg_sim):
    """Wall orientation around the robot's current position, or None."""
    tsdf = getattr(sg_sim, "tsdf_planner", None)
    vp = getattr(sg_sim, "view_pose", None)
    if tsdf is None or vp is None:
        return None
    from src.envs.utils import pos_habitat_to_normal
    p = pos_habitat_to_normal(np.asarray(vp[0], float))
    return wall_axis_normal(tsdf, (float(p[0]), float(p[1])), float(p[2]))


SQUARE_NOTE = ("Objects that stand square to the walls face one of these four directions; "
               "an object that stands at an angle to the walls does not.")


def wall_text_scene_frame(axis) -> str:
    """For GraphEQA (positions in the Hydra scene-graph frame, z up)."""
    a = math.degrees(axis[0])
    dirs = ", ".join(f"{(a + 90 * k) % 360:.0f}" for k in range(4))
    return (f"ROOM WALL DIRECTIONS (from the robot's depth map, within 6 m of the agent): the walls run along the "
            f"directions {dirs} deg, measured in the x-y plane of the scene-graph frame from +x toward +y. {SQUARE_NOTE}")


def wall_text_camera_frame(axis, agent_yaw: float) -> str:
    """For the MAPG Spatial agent (directions in its camera frame: 0 = away from camera, +90 = left of image)."""
    from src.multi_agent.geometry import world_vector_to_camera_theta
    ths = []
    for k in range(4):
        a = axis[0] + k * math.pi / 2
        v_hab = [math.cos(a), 0.0, -math.sin(a)]   # Hydra (x, y, z-up) -> Habitat (x, z-up -> y, -y -> z)
        ths.append(world_vector_to_camera_theta(v_hab, agent_yaw))
    ths.sort()
    dirs = ", ".join(f"{math.degrees(t):+.0f} deg ({t:+.2f} rad)" for t in ths)
    return (f"  - room walls (from the robot's depth map, within 6 m of the robot): the walls run along these camera-frame "
            f"directions: {dirs}. {SQUARE_NOTE}")


# ---------------------------------------------------------------- GraphEQA scene-graph text with the open-floor field
OPEN_FLOOR_NOTE = ("Object nodes may carry 'open_floor_dir_deg': the direction (deg in the x-y plane of the scene-graph "
                   "frame, from +x toward +y) in which the robot's mapped free floor lies within 2.5 m of the object, "
                   "given only when it lies clearly on one side.")


def scene_graph_str_with_cues(sg_sim) -> str:
    import json
    import networkx as nx
    g = sg_sim.filtered_netx_graph.copy()
    agent = getattr(sg_sim, "curr_agent_pos", None)
    discs = free_discs_normal(sg_sim, float(agent[2]) if agent is not None else None)
    if discs:
        for nid in g.nodes:
            if str(nid).startswith("object_"):
                p = g.nodes[nid].get("position")
                if p is None or str(g.nodes[nid].get("name", "")).lower() in ("wall", "floor", "ceiling"):
                    continue
                a = open_floor_angle(discs, float(p[0]), float(p[1]))
                if a is not None:
                    g.nodes[nid]["open_floor_dir_deg"] = int(round(math.degrees(a) % 360))
    return json.dumps(nx.node_link_data(g))


def tagged_image_for(sg_sim, out_dir):
    """Write sg_id_tags.png (current view with mapped object ids) for GraphEQA; return its path or None."""
    vp = getattr(sg_sim, "view_pose", None)
    single = os.path.join(str(out_dir), "current_img.png")
    if vp is None or not os.path.exists(single):
        return None
    from src.envs.utils import pos_normal_to_habitat
    from src.multi_agent import fixes as FX
    objs = []
    for oid, name in zip(sg_sim.object_node_ids, sg_sim.object_node_names):
        if str(name).lower() in ("wall", "floor", "ceiling"):
            continue
        p = sg_sim.get_position_from_id(oid)
        if p is not None:
            objs.append({"id": str(oid), "position": pos_normal_to_habitat(np.asarray(p, np.float32)).tolist()})
    out = os.path.join(str(out_dir), "sg_id_tags.png")
    try:
        ids = FX.mark_ids(single, out, objs, np.asarray(vp[0], float), float(vp[1]))
    except Exception:
        ids = []
    return out if ids else None


TAG_NOTE = ("The LAST image is the robot's current view with each mapped object in view labelled by its id number "
            "(yellow tag at the object's mapped centre, e.g. '13' = object_13; tags are a robot overlay, not part of the "
            "scene, and an object hidden behind a wall can still be tagged). Use the tags to tie what you see to "
            "scene-graph ids.")
