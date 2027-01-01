"""Structural fixes to the MAPG planner loop, switched on by MAPG_FIXES (comma list; empty = the paper's planner).

  lock      lock an anchor only at grounding confidence >= MAPG_LOCK_CONF (0.8) while frontiers remain (at most
            MAPG_LOCK_WAIT exploration steps, then the best candidate is locked); release the lock when the Grounding
            Agent picks the same other object twice in a row, or when the Verifier's object check fails (that id is banned)
  anchorpos when Hydra merges the locked node away, keep the anchor's cached position and name (never objects[0])
  face      when the locked anchor is not in the current view, turn to face it before asking for its front
  twoview   estimate the front from two viewpoints around the anchor (world frame) and commit only when they agree
            within MAPG_VIEW_AGREE_DEG (45); otherwise take a third view and use the closest pair; a split vote
            (agreement < 0.5) counts as disagreement
  ver2      the Verifier makes two checks: A object (vs the query and its modifier) and B front (vs the image), with
            the front given in words and no computed numbers; B fail -> another view; A is logged
            only (MAPG_VER2_A_BAN=1 restores: A fail -> ban the id and release the anchor)
  track     follow the locked anchor by label and position, not by Hydra id: a node that moved more than
            MAPG_TRACK_STEP (0.5 m) since the last step is re-associated to the nearest node with the same label within
            MAPG_TRACK_R (1.0 m) of the anchor's tracked position, else the tracked position is kept
  oneanchor no extra anchor clauses (other grounded objects) when the query names a single anchor
  orient    Orient Anything (specialist orientation model, src/multi_agent/orient.py) checks the Spatial Agent's front on the
            same image; when the two differ by more than MAPG_ORIENT_DEG (45), Orient's front is used
  bev       bird's-eye forced-choice Verifier (src/multi_agent/bev_verifier.py): a top-down occupancy map with four candidate
            goals (proposal, mirror, two perpendiculars); MAPG_BEV_MODE=log records the choice only, override uses it
"""
import math
import os
from typing import Dict, List, Optional

import numpy as np

from src.multi_agent.geometry import camera_theta_to_world, wrap

FIXES = {f.strip() for f in os.environ.get("MAPG_FIXES", "").split(",") if f.strip()}
if "all" in FIXES:
    FIXES = {"lock", "anchorpos", "face", "twoview", "ver2"}
if "anchor" in FIXES:  # shorthand: anchor tracking + single-anchor composition
    FIXES = (FIXES - {"anchor"}) | {"track", "oneanchor"}
LOCK_CONF = float(os.environ.get("MAPG_LOCK_CONF", "0.8"))
LOCK_WAIT = int(os.environ.get("MAPG_LOCK_WAIT", "3"))
AGREE = math.radians(float(os.environ.get("MAPG_VIEW_AGREE_DEG", "45")))
VIEW_R = float(os.environ.get("MAPG_VIEW_RADIUS", "1.6"))
TRACK_STEP = float(os.environ.get("MAPG_TRACK_STEP", "0.5"))
TRACK_R = float(os.environ.get("MAPG_TRACK_R", "1.0"))
BEV_MODE = os.environ.get("MAPG_BEV_MODE", "log")       # log | override
if "bevo" in FIXES:  # shorthand: bird's-eye Verifier in override mode
    FIXES = (FIXES - {"bevo"}) | {"bev"}
    BEV_MODE = "override"
BEV_MIN_CONF = float(os.environ.get("MAPG_BEV_MIN_CONF", "0.0"))
VER2_A_BAN = os.environ.get("MAPG_VER2_A_BAN", "0") == "1"   # off: check A is logged only (offline replay: false alarms, no catches)


def on(name: str) -> bool:
    return name in FIXES


def heading_to_face(from_hab, to_hab) -> float:
    """Habitat heading psi that points the camera from one point at another (camera-forward world yaw = -pi/2 - psi)."""
    v = np.asarray(to_hab, float) - np.asarray(from_hab, float)
    return wrap(-math.pi / 2 - math.atan2(v[2], v[0]))


def front_world(spatial_out: Dict) -> float:
    return camera_theta_to_world(spatial_out["theta_front_cam"], spatial_out["agent_yaw"])


def circ_mean(angles: List[float], weights: Optional[List[float]] = None) -> float:
    w = weights or [1.0] * len(angles)
    return math.atan2(sum(wi * math.sin(a) for wi, a in zip(w, angles)), sum(wi * math.cos(a) for wi, a in zip(w, angles)))


def fuse_views(views: List[Dict]):
    """views: [{'front_w', 'conf'}]. Returns (fused front, agreed?) using the closest pair when there are 3+."""
    if len(views) < 2:
        return None, False
    best = None
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            d = abs(wrap(views[i]["front_w"] - views[j]["front_w"]))
            if best is None or d < best[0]:
                best = (d, i, j)
    d, i, j = best
    pair = [views[i], views[j]]
    return circ_mean([v["front_w"] for v in pair], [max(v["conf"], 0.05) for v in pair]), d <= AGREE


def next_viewpoint(anchor_hab, agent_hab, n_done: int):
    """A viewpoint VIEW_R from the anchor, rotated +-70 deg (around the anchor) from the robot's current bearing."""
    a, p = np.asarray(anchor_hab, float), np.asarray(agent_hab, float)
    b = math.atan2(p[2] - a[2], p[0] - a[0])
    off = math.radians(70) * (1 if n_done % 2 else -1)
    q = a + VIEW_R * np.array([math.cos(b + off), 0.0, math.sin(b + off)])
    q[1] = p[1]
    return q


def retarget(spatial_out: Dict, fused_front_w: float, target_theta_cam, predicate: str) -> Dict:
    """Rewrite the Spatial Agent's output so the kernels use the fused front (expressed in the current camera frame)."""
    yaw = spatial_out["agent_yaw"]
    f_cam = wrap(-math.pi / 2 - yaw - fused_front_w)
    th_cam = target_theta_cam(predicate, f_cam)
    out = dict(spatial_out)
    out.update(theta_front_cam=f_cam, theta_cam=th_cam, theta=camera_theta_to_world(th_cam, yaw), theta_world_raw=camera_theta_to_world(th_cam, yaw))
    return out


def hdist(a, b) -> float:
    """Horizontal (x, z) distance between two Habitat-frame points."""
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[2]) - float(b[2])))


def same_label(a, b) -> bool:
    a, b = str(a or "").lower().strip(), str(b or "").lower().strip()
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    return bool(set(a.replace("_", " ").split()) & set(b.replace("_", " ").split()) - {"the", "a", "of", "small", "large"})


def track_anchor(objects, locked_id, ref_pos, name):
    """(object, how) for the locked anchor, followed by label + position. ref_pos: the tracked Habitat position."""
    by_id = {o["id"]: o for o in objects}
    cur = by_id.get(locked_id)
    if cur is not None and hdist(cur["position"], ref_pos) <= TRACK_STEP:
        return cur, "same id"
    cands = [o for o in objects if same_label(o.get("name"), name) and hdist(o["position"], ref_pos) <= TRACK_R]
    if cands:
        o = min(cands, key=lambda o: hdist(o["position"], ref_pos))
        return o, ("same id (within TRACK_R)" if o["id"] == locked_id else f"re-associated {locked_id} -> {o['id']}")
    return None, ("id moved %.2f m, no same-label node near the tracked position" % hdist(cur["position"], ref_pos)
                  if cur is not None else "id gone, no same-label node near the tracked position")


def mark_anchor(img_path: str, out_path: str, anchor_hab, agent_hab, agent_yaw: float, cam_h: float = 1.5,
                hfov_deg: float = 120.0) -> bool:
    """Project the grounded anchor's centre into the current view (pinhole: robot pose + fixed camera height/hfov, the
    same quantities the planner already uses) and draw a red ring on it, so the Spatial Agent judges the object the
    robot grounded rather than another instance in view. Returns False (no image written) when it is outside the view."""
    from PIL import Image, ImageDraw
    if anchor_hab is None or agent_hab is None:
        return False
    a = np.asarray(anchor_hab, float); c = np.asarray(agent_hab, float)
    w = camera_theta_to_world(0.0, agent_yaw)                      # camera-forward world yaw atan2(z, x)
    f = np.array([math.cos(w), 0.0, math.sin(w)]); l = np.array([math.cos(w - math.pi / 2), 0.0, math.sin(w - math.pi / 2)])
    v = a - np.array([c[0], c[1] + cam_h, c[2]])
    depth = float(v @ f)
    if depth < 0.2:
        return False
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    fx = (W / 2) / math.tan(math.radians(hfov_deg) / 2)
    u = W / 2 - fx * float(v @ l) / depth
    y = H / 2 - fx * float(v[1]) / depth
    if not (0 <= u < W and 0 <= y < H):
        return False
    r = max(10.0, min(60.0, fx * 0.35 / depth))                     # ~0.35 m radius at the object's distance
    d = ImageDraw.Draw(im)
    for k in range(3):
        d.ellipse([u - r - k, y - r - k, u + r + k, y + r + k], outline=(255, 0, 0))
    im.save(out_path)
    return True


def companion_theta(name: str, neighbours) -> Optional[float]:
    """Camera-frame bearing (from the anchor) of the listed scene-graph object the Spatial Agent says the front faces;
    the nearest one when several share the name. neighbours = [(dist, name, theta_cam, dy), ...]."""
    n = str(name or "").strip().lower()
    if not n or n in ("none", "null", "n/a"):
        return None
    hits = [t for t in neighbours if t[1].lower() == n] or [t for t in neighbours if same_label(t[1].lower(), n)]
    return min(hits, key=lambda t: t[0])[2] if hits else None
COMP_GATE_DEG = float(os.environ.get("MAPG_COMP_GATE_DEG", "180"))   # companion bearing replaces the model's angle within this window
ORIENT_DEG = float(os.environ.get("MAPG_ORIENT_DEG", "45"))      # orient: take Orient Anything's front when the VLM's differs by more
AXIS_DEG = float(os.environ.get("MAPG_AXIS_DEG", "45"))           # snap the front to the nearest wall axis within this window
AXIS_MIN_R = float(os.environ.get("MAPG_AXIS_MIN_R", "0.05"))     # ... unless the local map has no dominant orientation (R ~ 0 for random edges)
SOLO = {"axis", "mark", "companion", "orient", "gconfirm"}                              # fixes that act inside one step, without the fixes planner loop


def snap_to_axis(front_w: float, axis_w: float) -> float:
    """Nearest of axis_w + k * 90 deg to front_w."""
    k = round(wrap(front_w - axis_w) / (math.pi / 2))
    return wrap(axis_w + k * math.pi / 2)


def project_to_image(p_hab, agent_hab, agent_yaw: float, W: int, H: int, cam_h: float = 1.5, hfov_deg: float = 120.0):
    """Pinhole projection of a Habitat-frame point into the robot's current view (same camera model as mark_anchor).
    -> (u, v, depth) or None when it is behind the camera or outside the image."""
    a = np.asarray(p_hab, float); c = np.asarray(agent_hab, float)
    w = camera_theta_to_world(0.0, agent_yaw)
    f = np.array([math.cos(w), 0.0, math.sin(w)]); l = np.array([math.cos(w - math.pi / 2), 0.0, math.sin(w - math.pi / 2)])
    v = a - np.array([c[0], c[1] + cam_h, c[2]])
    depth = float(v @ f)
    if depth < 0.3:
        return None
    fx = (W / 2) / math.tan(math.radians(hfov_deg) / 2)
    u = W / 2 - fx * float(v @ l) / depth
    y = H / 2 - fx * float(v[1]) / depth
    if not (0 <= u < W and 0 <= y < H):
        return None
    return u, y, depth


def mark_ids(img_path: str, out_path: str, objects, agent_hab, agent_yaw: float, max_depth: float = 7.0, max_n: int = 24) -> list:
    """Set-of-marks overlay: write each mapped object's id number at its projected centre in the current view, so the
    Grounding Agent can tie what it sees to scene-graph ids instead of doing the 3-D projection in its head. Uses only the
    robot's own map and pose. Returns the ids drawn (empty list: nothing drawn, no image written)."""
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    pts = []
    for o in objects:
        pr = project_to_image(o["position"], agent_hab, agent_yaw, W, H)
        if pr and pr[2] <= max_depth:
            pts.append((pr[2], o["id"], pr[0], pr[1]))
    pts = sorted(pts)[:max_n]
    if not pts:
        return []
    d = ImageDraw.Draw(im)
    for _, oid, u, y in pts:
        t = str(oid).replace("object_", "")
        tw = 7 * len(t) + 6
        d.rectangle([u - tw / 2, y - 8, u + tw / 2, y + 8], fill=(255, 255, 0), outline=(0, 0, 0))
        d.text((u - tw / 2 + 3, y - 6), t, fill=(0, 0, 0))
    im.save(out_path)
    return [p[1] for p in pts]
