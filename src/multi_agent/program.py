"""Spatial programs: the Orchestrator writes a query as clauses over a small library of distribution primitives, and
this module evaluates them exactly on a horizontal grid (MAPG_PROGRAM=1, the default on this branch).

Why: the relation, the distance and the frame of reference used to come from keyword lists, a regex and a fixed angle
table in code. Here the model decides all three per clause; code only turns each clause into a log-density and adds
them (AND) or log-sum-exps them (OR, used for an uncertain frame of reference).

Program (written by the Orchestrator, see PROGRAM_GUIDE):
    anchors: [{label, modifiers, count}]            objects the query names (count = how many instances it means)
    clauses: [{type, anchor, other, distance_m, relation, frame, viewpoint, frame_object, frame_confidence, phrase}]

Clause types (each returns a log-density over horizontal positions x, plus optional height):
    dist     about distance_m from the anchor                                    radial Gaussian
    dir      on one side of the anchor (relation front/behind/left/right or a diagonal), in a frame:
               frame=object : the sides of `frame_object` (default the anchor itself) as that object faces
               frame=viewer : the sides as seen by a viewer looking at the anchor; viewpoint =
                              facing_front (viewer stands in front of the anchor) | robot_start | robot_now
             frame_confidence < 1 adds the other frame as an OR alternative with weight 1 - confidence
    vert     above / below the anchor by distance_m (sets the goal height; horizontal support = the anchor)
    near     close to the anchor, no direction (wide ring at distance_m or 1 m)
    between  between the anchor and `other` (a list of anchor indices)
    toward   on the side of the anchor that points to `other` (e.g. "towards the kitchen")
    away     on the side of the anchor that points away from `other`

World frame: Habitat (y up). A world yaw t means the direction (cos t, 0, sin t) in (x, z). An entity facing yaw F has
its own left at F - pi/2 and its right at F + pi/2 (same convention as geometry.camera_theta_to_world).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

CLAUSE_TYPES = ("dist", "dir", "vert", "near", "between", "toward", "away")
RELATION_OFFSETS = {  # angle from the facing direction, positive = toward the entity's own left
    "front": 0.0, "behind": 180.0, "back": 180.0, "left": 90.0, "right": -90.0,
    "front-left": 45.0, "front-right": -45.0, "behind-left": 135.0, "behind-right": -135.0,
    "back-left": 135.0, "back-right": -135.0,
}
VIEWPOINTS = ("facing_front", "robot_start", "robot_now")

PROGRAM_GUIDE = """
SPATIAL PROGRAM. Write the query as a list of clauses over the anchors. Every clause quotes the words of the query it
comes from in 'phrase'. Do not add constraints the query does not state.
  dist    : the goal is about distance_m (metres) from anchor.                       {"type":"dist","anchor":0,"distance_m":1.0}
  dir     : the goal is on one side of anchor. relation in front|behind|left|right|front-left|front-right|behind-left|behind-right.
            frame says whose sides these are:
              "object": the sides of an object as that object faces (its own front/back/left/right). frame_object = index of
                        that object (default: the anchor itself; e.g. 'for someone sitting on the sofa' -> the sofa).
              "viewer": the sides as seen by a person looking at the anchor. viewpoint = "facing_front" (standing in front of
                        the anchor, looking at it), "robot_start" (from where the robot started) or "robot_now".
            frame_confidence (0-1): how sure you are of the frame; below 1 the other frame is kept as an alternative.
                                                                                     {"type":"dir","anchor":0,"relation":"left","frame":"viewer","viewpoint":"facing_front","frame_confidence":0.7}
  vert    : the goal is above|below anchor by distance_m.                            {"type":"vert","anchor":0,"relation":"above","distance_m":1.0}
  near    : the goal is near anchor, no direction (distance_m optional).             {"type":"near","anchor":0}
  between : the goal is between anchor and the anchors listed in other.              {"type":"between","anchor":0,"other":[1]}
  toward  : the goal is on the side of anchor that faces other ("towards the kitchen"). {"type":"toward","anchor":0,"other":[1]}
  away    : the goal is on the side of anchor that faces away from other.            {"type":"away","anchor":0,"other":[1]}
            (anchor = the object the goal is placed next to; other = the object or room it points toward / away from.)
Plural anchors ("the two couches") are ONE anchor with count 2; "between the two couches" is {"type":"between","anchor":0}.
Distances are numbers in metres (convert cm, feet and number words). A metric relation like "1 m to the left of the TV"
is two clauses: dist (1.0) and dir (left). The first anchor is the one the goal is placed relative to.
"""


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def _num(v) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def expand_counts(orch_out: Dict) -> Dict:
    """An anchor with count k >= 2 ('the two couches') becomes k anchors with the same label; clauses that refer to it
    refer to the first copy, and a 'between' on it lists the other copies. Returns a new dict (input unchanged)."""
    anchors = [dict(a) if isinstance(a, dict) else {"label": str(a)} for a in (orch_out.get("anchors") or [])]
    clauses = [dict(c) for c in (orch_out.get("clauses") or []) if isinstance(c, dict)]
    copies = {}
    for i, a in enumerate(list(anchors)):
        k = int(_num(a.get("count")) or 1)
        if k >= 2:
            copies[i] = []
            for _ in range(min(k, 6) - 1):
                anchors.append({**a, "count": 1, "copy_of": i}); copies[i].append(len(anchors) - 1)
            a["count"] = 1
    for c in clauses:
        a = c.get("anchor", 0)
        a = int(a) if _num(a) is not None else 0
        if str(c.get("type", "")).lower() == "between" and a in copies:
            o = c.get("other")
            o = [i for i in (o if isinstance(o, list) else [o]) if _num(i) is not None and int(i) != a and 0 <= int(i) < len(anchors)]
            # the model sometimes lists a non-existent index for the second instance: replace with the copies
            c["other"] = sorted(set(int(i) for i in o if anchors[int(i)].get("label") != anchors[a].get("label")) | set(copies[a]))
    return {**orch_out, "anchors": anchors, "clauses": clauses}


def normalize(orch_out: Dict) -> Tuple[List[Dict], List[str]]:
    """Clean the Orchestrator's clauses. Returns (clauses, problems). Unknown types/relations are dropped and reported,
    never mapped to a default (the old keyword parser silently turned unknown relations into 'front').
    Call on expand_counts(orch_out) so plural anchors are separate instances."""
    anchors = orch_out.get("anchors") or []
    n = len(anchors)
    out, problems = [], []
    for k, c in enumerate(orch_out.get("clauses") or []):
        if not isinstance(c, dict):
            problems.append(f"clause {k}: not an object"); continue
        t = str(c.get("type", "")).strip().lower()
        if t not in CLAUSE_TYPES:
            problems.append(f"clause {k}: unknown type {t!r}"); continue
        a = c.get("anchor", 0)
        a = int(a) if _num(a) is not None else 0
        if not 0 <= a < max(n, 1):
            problems.append(f"clause {k}: anchor index {a} out of range"); continue
        cc = {"type": t, "anchor": a, "phrase": str(c.get("phrase", ""))}
        d = _num(c.get("distance_m"))
        if d is not None and d >= 0:
            cc["distance_m"] = d
        if t == "dist" and "distance_m" not in cc:
            problems.append(f"clause {k}: dist without distance_m"); continue
        if t in ("dir", "vert"):
            rel = str(c.get("relation", "")).strip().lower().replace(" ", "-").replace("_", "-")
            ok = rel in RELATION_OFFSETS if t == "dir" else rel in ("above", "below")
            if not ok:
                problems.append(f"clause {k}: unknown relation {rel!r} for {t}"); continue
            cc["relation"] = rel
        if t == "vert" and "distance_m" not in cc:
            cc["distance_m"] = 0.0
        if t == "dir":
            fr = str(c.get("frame", "object")).strip().lower()
            cc["frame"] = fr if fr in ("object", "viewer") else "object"
            vp = str(c.get("viewpoint", "") or "").strip().lower()
            cc["viewpoint"] = vp if vp in VIEWPOINTS else "facing_front"
            fo = c.get("frame_object")
            cc["frame_object"] = int(fo) if _num(fo) is not None and 0 <= int(fo) < n else a
            conf = _num(c.get("frame_confidence"))
            cc["frame_confidence"] = 1.0 if conf is None else min(1.0, max(0.0, conf))
        if t == "between" and not c.get("other") and (anchors[a] or {}).get("count", 1) not in (None, 1):
            problems.append(f"clause {k}: call expand_counts first"); continue
        if t in ("between", "toward", "away"):
            o = c.get("other")
            lst = o if isinstance(o, list) else [o]
            lst = [int(i) for i in lst if _num(i) is not None and 0 <= int(i) < n and int(i) != a]
            if not lst:
                problems.append(f"clause {k}: {t} needs 'other' anchor index"); continue
            cc["other"] = lst
        out.append(cc)
    if not out:
        problems.append("no usable clauses")
    return out, problems


def needs_front(clauses: List[Dict]) -> List[int]:
    """Anchor indices whose front direction the program needs (asked from the Spatial Agent / Orient)."""
    idx = set()
    for c in clauses:
        if c["type"] != "dir":
            continue
        frames = [c["frame"]] + (["viewer" if c["frame"] == "object" else "object"] if c["frame_confidence"] < 1.0 else [])
        for fr in frames:
            if fr == "object":
                idx.add(c["frame_object"])
            elif c["viewpoint"] == "facing_front":
                idx.add(c["anchor"])
    return sorted(idx)


# ----------------------------------------------------------------------------------------------------------------------
# directions
# ----------------------------------------------------------------------------------------------------------------------
def _wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def _yaw(v) -> float:
    return math.atan2(float(v[2]), float(v[0]))


def direction_yaw(c: Dict, frame: str, pos: Dict[int, np.ndarray], fronts: Dict[int, Optional[float]],
                  viewer_pos: Dict[str, Optional[np.ndarray]]) -> Optional[float]:
    """World yaw of the requested side for a dir clause in the given frame, or None if the needed input is missing."""
    off = math.radians(RELATION_OFFSETS[c["relation"]])
    a = pos[c["anchor"]]
    if frame == "object":
        F = fronts.get(c["frame_object"])
        return None if F is None else F - off
    # viewer frame: V = direction the viewer looks (viewer -> anchor). The anchor's front side is the side toward the
    # viewer (V + pi), its back is V; left/right are the viewer's own left/right (V - pi/2, V + pi/2): English mirrors
    # front/behind in this frame but not left/right.
    if c["viewpoint"] == "facing_front":
        F = fronts.get(c["anchor"])
        if F is None:
            return None
        V = F + math.pi
    else:
        p = viewer_pos.get(c["viewpoint"])
        if p is None:
            return None
        v = np.asarray(a, float) - np.asarray(p, float)
        if math.hypot(v[0], v[2]) < 1e-3:
            return None
        V = _yaw(v)
    rel = c["relation"]
    lat = {"left": -math.pi / 2, "right": math.pi / 2}
    if rel in ("front", "behind", "back"):
        return V + (math.pi if rel == "front" else 0.0)
    if rel in lat:
        return V + lat[rel]
    # diagonals: unit-vector sum of the two parts
    fb, lr = rel.split("-")
    t1 = V + (math.pi if fb == "front" else 0.0); t2 = V + lat[lr]
    return math.atan2(math.sin(t1) + math.sin(t2), math.cos(t1) + math.cos(t2))


# ----------------------------------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------------------------------
def _ring(X, Z, a, d, sigma):
    r = np.hypot(X - a[0], Z - a[2])
    return -((r - d) ** 2) / (2 * sigma ** 2)


def _lobe(X, Z, a, theta, kappa):
    return kappa * (np.cos(np.arctan2(Z - a[2], X - a[0]) - theta) - 1.0)


def evaluate(clauses: List[Dict], pos: Dict[int, np.ndarray], fronts: Dict[int, Optional[float]],
             viewer_pos: Dict[str, Optional[np.ndarray]], *, kappa: float = 20.0, sigma: float = 0.15,
             res: float = 0.05, pad: float = 1.5, y_default: Optional[float] = None) -> Tuple[Optional[List[float]], Dict]:
    """pos: anchor index -> xyz (only grounded anchors). fronts: anchor index -> world yaw of its front (or None).
    Returns (goal xyz or None, info). Clauses whose anchors are not grounded, or whose frame input is missing, are
    skipped and listed in info['skipped'] (with the reason), so a missing input never becomes a silent default."""
    terms, skipped, used = [], [], []
    vert = None
    for k, c in enumerate(clauses):
        a = pos.get(c["anchor"])
        if a is None:
            skipped.append((k, "anchor not grounded")); continue
        a = np.asarray(a, float)
        t = c["type"]
        if t == "dist":
            terms.append(("and", lambda X, Z, a=a, d=c["distance_m"]: _ring(X, Z, a, d, sigma))); used.append(k)
        elif t == "near":
            d = c.get("distance_m", 1.0)
            terms.append(("and", lambda X, Z, a=a, d=d: _ring(X, Z, a, d, max(0.5, 0.5 * d)))); used.append(k)
        elif t == "vert":
            vert = (c["relation"], c["distance_m"], a)
            terms.append(("and", lambda X, Z, a=a: _ring(X, Z, a, 0.0, 0.3))); used.append(k)
        elif t == "dir":
            alts = [(c["frame"], c["frame_confidence"])]
            if c["frame_confidence"] < 1.0:
                alts.append(("viewer" if c["frame"] == "object" else "object", 1.0 - c["frame_confidence"]))
            comps = []
            for fr, w in alts:
                th = direction_yaw(c, fr, pos, fronts, viewer_pos)
                if th is not None and w > 0:
                    comps.append((math.log(w), th, fr))
            if not comps:
                skipped.append((k, "no front / viewpoint for the requested frame")); continue
            # A toward/away clause on the same anchor fixes the side from two measured positions; a direction that
            # rests on an estimated front and points more than 90 deg away from it is dropped ("behind the counter
            # towards the table": the table says which side is meant).
            geo = [_yaw(np.mean([np.asarray(pos[i], float) for i in g["other"] if i in pos], 0) - a) + (0.0 if g["type"] == "toward" else math.pi)
                   for g in clauses if g["type"] in ("toward", "away") and g["anchor"] == c["anchor"] and any(i in pos for i in g["other"])]
            if geo:
                kept = [cp for cp in comps if all(abs(_wrap(cp[1] - g)) <= math.pi / 2 for g in geo)]
                if not kept:
                    skipped.append((k, "direction conflicts with a toward/away clause on the same anchor")); continue
                comps = kept
            if len(comps) == 1:
                th = comps[0][1]
                terms.append(("and", lambda X, Z, a=a, th=th: _lobe(X, Z, a, th, kappa)))
            else:
                def mix(X, Z, a=a, comps=comps):
                    L = np.stack([lw + _lobe(X, Z, a, th, kappa) for lw, th, _ in comps])
                    m = L.max(0)
                    return m + np.log(np.exp(L - m).sum(0))
                terms.append(("and", mix))
            c["_resolved"] = [{"frame": fr, "weight": round(math.exp(lw), 3), "theta_world": round(th, 4)} for lw, th, fr in comps]
            used.append(k)
        elif t == "between":
            pts = [a] + [np.asarray(pos[i], float) for i in c["other"] if i in pos]
            if len(pts) < 2:
                skipped.append((k, "between: other anchors not grounded")); continue
            cen = np.mean(pts, 0)
            for p in pts:
                d = float(np.hypot(*(cen - p)[[0, 2]])); th = math.atan2(cen[2] - p[2], cen[0] - p[0])
                terms.append(("and", lambda X, Z, p=p, d=d, th=th: _ring(X, Z, p, d, max(0.25, 0.3 * d)) + _lobe(X, Z, p, th, 4.0)))
            used.append(k)
        elif t in ("toward", "away"):
            o = [np.asarray(pos[i], float) for i in c["other"] if i in pos]
            if not o:
                skipped.append((k, f"{t}: other anchor not grounded")); continue
            th = _yaw(np.mean(o, 0) - a) + (0.0 if t == "toward" else math.pi)
            terms.append(("and", lambda X, Z, a=a, th=th: _lobe(X, Z, a, th, kappa / 2))); used.append(k)
    if not terms:
        return None, {"skipped": skipped, "used": used, "n_terms": 0}
    A = np.array([np.asarray(v, float) for v in pos.values()])
    reach = max([c.get("distance_m", 1.0) for c in clauses] + [1.0]) + pad
    xs = np.arange(A[:, 0].min() - reach, A[:, 0].max() + reach, res)
    zs = np.arange(A[:, 2].min() - reach, A[:, 2].max() + reach, res)
    X, Z = np.meshgrid(xs, zs)
    logp = np.zeros_like(X)
    for _, f in terms:
        logp = logp + f(X, Z)
    i, j = np.unravel_index(int(np.argmax(logp)), logp.shape)
    p = np.exp(logp - logp.max()); p /= p.sum()
    near = (X - X[i, j]) ** 2 + (Z - Z[i, j]) ** 2 <= 0.25
    # a second, separated mode (e.g. an uncertain frame) is reported so the planner can take another view
    far = (X - X[i, j]) ** 2 + (Z - Z[i, j]) ** 2 > 1.0
    second = float(p[far].max() / p.max()) if far.any() else 0.0
    y = float(y_default) if y_default is not None else float(np.asarray(pos.get(0, A[0]))[1])
    if vert is not None:
        rel, d, va = vert
        y = float(va[1] + (d if rel == "above" else -d))
    xyz = [float(X[i, j]), y, float(Z[i, j])]
    return xyz, {"skipped": skipped, "used": used, "n_terms": len(terms), "mass_within_0p5m": round(float(p[near].sum()), 4),
                 "second_mode_ratio": round(second, 4), "vertical": vert is not None,
                 "resolved": {k: clauses[k].get("_resolved") for k in used if clauses[k].get("_resolved")}}
