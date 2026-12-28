"""Bird's-eye forced-choice Verifier (MAPG_FIXES=bev).

The Spatial Agent judges an object's front from one perspective image, where a 45-90 deg error is hard to see. This
Verifier gets what the image hides: a top-down occupancy map of the robot's own TSDF around the anchor (walls and
furniture, nearby labelled objects, the robot and its view cone) with four candidate goals at the requested distance:
the proposal, its mirror and the two perpendiculars, in shuffled order. It picks the one that satisfies the query in the
object's own frame. Forced choice instead of PASS/FAIL: it cannot rubber-stamp, and a disagreement says where to go.
"""
import json
import math
import os
import random
import zlib
from typing import Dict, List, Optional

import numpy as np

from src.multi_agent.geometry import camera_theta_to_world, wrap

HALF = 3.5          # map half-width (m) around the anchor
SKIP = ("wall", "floor", "ceiling", "door frame", "window frame", "unknown", "object")

BEV_SYS = """You verify where a robot should place a goal relative to an object. You get two images.
Image 1, a top-down map of the robot's own 3D map (north is up, 1 grid square = 1 m):
  white = free floor, black = walls and furniture (occupied), light grey = not yet observed;
  RED square = the object named in the query; BLUE triangle = the robot, with its camera view cone;
  small grey dots with names = other objects; GREEN letters A, B, C, D = four candidate goal points, all at the requested
  distance from the red object.
Image 2: the robot's current camera view.
The query uses the object's OWN frame. Its FRONT is the side a person faces when using it: the image side of a picture
or mirror, the seat side of a chair or sofa, the door of an appliance, the screen of a TV, the side of a sink or toilet
a person stands at. An object's front faces into the room: it never faces the wall it hangs on or is pushed against.
BEHIND is the side opposite the front. LEFT and RIGHT are the object's own: stand at the object, looking out of its front;
your left hand is its left.
First decide which way the object's front faces on the map, using the walls, the free floor and the nearby objects, and
the camera image. Then pick the candidate that satisfies the query.
Output exactly ONE JSON object: {"front_reasoning": str, "choice": "A"|"B"|"C"|"D", "confidence": number between 0 and 1}"""

PRED_WORDS = {"front": "in front of", "behind": "behind", "left": "to the left of (its own left)", "right": "to the right of (its own right)"}


def occupancy(tsdf, z_lo: float = 0.3, z_hi: float = 1.3):
    """(free, occupied, unknown) 2D boolean grids over the TSDF's x-y (normal frame), and the grid's origin and voxel size."""
    vol = tsdf._tsdf_vol_cpu
    vs = float(tsdf._voxel_size)
    h0 = max(int(z_lo / vs) + int(tsdf.min_height_voxel), 1)
    h1 = min(int(z_hi / vs) + int(tsdf.min_height_voxel), vol.shape[2])
    # per voxel: observed = fused at least once (weight > 0); unobserved voxels keep the initial -1 and must not count
    obs_vox = tsdf._weight_vol_cpu[:, :, h0:h1] > 0
    surf_vox = obs_vox & (vol[:, :, h0:h1] < 0)          # at or just behind an observed surface
    observed = np.any(obs_vox, axis=2)
    occupied = np.any(surf_vox, axis=2)
    free = observed & ~occupied
    return free, occupied, ~observed, np.asarray(tsdf._vol_origin[:2], float), vs


def front_candidates(front_w: float) -> List[float]:
    return [wrap(front_w + k * math.pi / 2) for k in range(4)]   # k = 0 is the proposal


def target_world(front_w: float, predicate: str, yaw: float, target_theta_cam) -> float:
    f_cam = wrap(-math.pi / 2 - yaw - front_w)
    return camera_theta_to_world(target_theta_cam(predicate, f_cam), yaw)


def render(path: str, tsdf, anchor_hab, anchor_name: str, agent_hab, agent_yaw: float, objects: List[Dict],
           goals_hab: List, letters: List[str], hfov_deg: float = 120.0) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    a = np.asarray(anchor_hab, float)
    ax_c, ay_c = a[0], -a[2]                                  # plot coordinates: (x, -z) = top-down, north up
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    if tsdf is not None:
        free, occ, unk, origin, vs = occupancy(tsdf)
        img = np.full(free.shape + (3,), 0.82)
        img[free] = 1.0
        img[occ] = 0.08
        # grid index (i, j) -> normal (x, y) = origin + (i, j) * vs; normal y = -z_hab = plot y
        ext = [origin[0] - vs / 2, origin[0] + (free.shape[0] - 0.5) * vs, origin[1] - vs / 2, origin[1] + (free.shape[1] - 0.5) * vs]
        ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")
    else:
        ax.set_facecolor((0.82, 0.82, 0.82))
    for o in objects:
        p = np.asarray(o["position"], float)
        nm = str(o.get("name", ""))
        if abs(p[0] - a[0]) > HALF or abs(p[2] - a[2]) > HALF or nm.lower() in SKIP or o.get("_is_anchor"):
            continue
        ax.plot(p[0], -p[2], "o", color="0.45", ms=4, zorder=3)
        ax.text(p[0] + 0.06, -p[2] + 0.06, nm[:18], fontsize=7, color="0.25", zorder=3)
    s = 0.25
    ax.add_patch(Rectangle((ax_c - s, ay_c - s), 2 * s, 2 * s, color="red", zorder=4))
    ax.text(ax_c, ay_c - s - 0.22, anchor_name[:22], color="red", fontsize=9, ha="center", va="top", zorder=5, weight="bold")
    if agent_hab is not None:
        g = np.asarray(agent_hab, float)
        w = camera_theta_to_world(0.0, agent_yaw)              # camera-forward world yaw atan2(z, x)
        dx, dy = math.cos(w), -math.sin(w)                      # plot direction (x, -z)
        hf = math.radians(hfov_deg) / 2
        cone = [(g[0], -g[2])] + [(g[0] + 1.6 * math.cos(w + t), -g[2] - 1.6 * math.sin(w + t)) for t in (-hf, hf)]
        ax.add_patch(Polygon(cone, closed=True, color=(0.2, 0.4, 1.0, 0.18), zorder=2))
        tri = [(g[0] + 0.45 * dx, -g[2] + 0.45 * dy), (g[0] - 0.2 * dx - 0.22 * dy, -g[2] - 0.2 * dy + 0.22 * dx),
               (g[0] - 0.2 * dx + 0.22 * dy, -g[2] - 0.2 * dy - 0.22 * dx)]
        ax.add_patch(Polygon(tri, closed=True, color="blue", zorder=5))
    for L, q in zip(letters, goals_hab):
        q = np.asarray(q, float)
        ax.plot([ax_c, q[0]], [ay_c, -q[2]], color="green", lw=0.8, ls=":", zorder=4)
        ax.text(q[0], -q[2], L, color="white", fontsize=12, ha="center", va="center", weight="bold", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.25", fc="green", ec="none"))
    ax.set_xlim(ax_c - HALF, ax_c + HALF)
    ax.set_ylim(ay_c - HALF, ay_c + HALF)
    ax.set_xticks(np.arange(math.floor(ax_c - HALF), ax_c + HALF + 1e-6, 1.0))
    ax.set_yticks(np.arange(math.floor(ay_c - HALF), ay_c + HALF + 1e-6, 1.0))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.grid(color="0.6", lw=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def verify_bev(agent, blackboard, tsdf, anchor_obj: Dict, spatial_out: Dict, objects: List[Dict], agent_hab,
               dist_m: float, target_theta_cam, out_dir: str, step_num: int) -> Dict:
    """Returns {'ok', 'choice_k' (0 = proposal), 'fronts' (4 world fronts), 'confidence', 'reasoning', 'bev'}."""
    pred = spatial_out.get("predicate")
    yaw = float(spatial_out["agent_yaw"])
    f0 = camera_theta_to_world(float(spatial_out["theta_front_cam"]), yaw)
    fronts = front_candidates(f0)
    a = np.asarray(anchor_obj["position"], float)
    d = max(float(dist_m or 1.0), 0.8)
    goals = []
    for f in fronts:
        t = target_world(f, pred, yaw, target_theta_cam)
        goals.append(a + d * np.array([math.cos(t), 0.0, math.sin(t)]))
    order = list(range(4))
    random.Random(zlib.crc32(f"{blackboard.question}|{step_num}".encode())).shuffle(order)   # order[slot] = candidate k
    letters = "ABCD"
    path = os.path.join(out_dir, f"bev_step_{step_num:03d}.png")
    objs = [dict(o, _is_anchor=(o.get("id") == anchor_obj.get("id"))) for o in objects]
    out = {"ok": False, "fronts": fronts, "order": order, "bev": path}
    try:
        render(path, tsdf, a, str(anchor_obj.get("name", "object")), agent_hab, yaw, objs, [goals[k] for k in order], list(letters))
    except Exception as e:
        out["error"] = f"render: {e!r}"
        return out
    from src.multi_agent.agents.claude_verifier_agent import encode_image
    prompt = (f"Query: \"{blackboard.question}\"\nThe red object is: {anchor_obj.get('name', 'object')}.\n"
              f"The goal must be {PRED_WORDS.get(pred, pred)} the {anchor_obj.get('name', 'object')}, {d:.1f} m from it.\n"
              f"Which candidate, A, B, C or D, is the right goal?")
    content = [{"type": "text", "text": prompt},
               {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_image(path)}}]
    cam = os.path.join(os.path.dirname(blackboard.current_image_path or ""), "current_img.png")
    cam = cam if os.path.exists(cam) else blackboard.current_image_path
    if cam and os.path.exists(cam):
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_image(cam)}})
    try:
        r = agent.client.messages.create(model=agent.model_name, max_tokens=2048, system=BEV_SYS, messages=[{"role": "user", "content": content}])
        text = r.content[0].text.strip()
        j = json.loads(text[text.find("{"): text.rfind("}") + 1])
        slot = letters.index(str(j.get("choice", "")).strip().upper()[:1])
        out.update(ok=True, choice_k=order[slot], choice_letter=letters[slot], confidence=float(j.get("confidence", 0.5)),
                   reasoning=str(j.get("front_reasoning", ""))[:600])
    except Exception as e:
        out["error"] = f"call/parse: {e!r}"
    blackboard.append_event("Verifier(BEV)", "ForcedChoice", {k: v for k, v in out.items() if k != "fronts"}, "PASS" if out.get("choice_k") == 0 else "FAIL")
    return out


def dominant_axis_grid(occ: np.ndarray, sigma_vox: float = 2.0):
    """Dominant wall orientation of a 2-D occupancy grid (Manhattan-world prior): the magnitude-weighted circular mean of
    4x the edge-gradient angle. Smoothing over ~2 voxels removes the voxel staircase, so angled walls are not pulled onto
    the grid axes. Returns (alpha, R): alpha in grid (i, j) axes, in [-pi/4, pi/4); R in [0, 1] = how Manhattan it is."""
    from scipy import ndimage
    g = ndimage.gaussian_filter(occ.astype(float), sigma_vox)
    gi, gj = ndimage.sobel(g, 0), ndimage.sobel(g, 1)
    m = np.hypot(gi, gj)
    if m.max() <= 0:
        return None, 0.0
    k = m > 0.1 * m.max()
    a = np.arctan2(gj[k], gi[k])
    c, s = float((m[k] * np.cos(4 * a)).sum()), float((m[k] * np.sin(4 * a)).sum())
    return math.atan2(s, c) / 4, math.hypot(c, s) / float(m[k].sum())


def dominant_axis(tsdf, center_hab, radius: float = 4.0):
    """World yaw (atan2(z, x)) of the dominant wall axis within `radius` of a Habitat point, from the robot's own TSDF;
    (None, 0) without a map. Axes repeat every 90 deg."""
    if tsdf is None:
        return None, 0.0
    free, occ, unk, origin, vs = occupancy(tsdf)
    c = np.asarray(center_hab, float)
    ci, cj = int(round((c[0] - origin[0]) / vs)), int(round((-c[2] - origin[1]) / vs))   # normal frame (x, -z)
    r = int(radius / vs)
    sub = occ[max(ci - r, 0):ci + r + 1, max(cj - r, 0):cj + r + 1]
    if sub.size == 0 or sub.sum() < 10:
        return None, 0.0
    alpha, R = dominant_axis_grid(sub)
    if alpha is None:
        return None, 0.0
    # grid i = normal x, j = normal y = -z_hab: a direction at angle alpha in (x, -z) has world yaw atan2(z, x) = -alpha
    return wrap(-alpha), R
