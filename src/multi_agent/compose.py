"""Multi-anchor product-of-experts composition (MAPG_MULTI_ANCHOR=1; off by default).

Each clause is one anchor with its own kernels:
    log p_i(x) = -(|x - a_i| - d_i)^2 / (2 sigma_i^2)            radial (metric) term
               + kappa_i * cos(angle(x - a_i) - theta_i)         direction term (vMF on the horizontal plane)
The goal density is the product over clauses (sum of logs); the goal is its mode on a horizontal grid.

Clause construction (build_clauses):
  - "between A, B (, C, ...)": any number of anchors; each anchor's ring has radius = its distance to the anchors'
    centroid and its direction points toward it, so the product peaks between them (2 anchors: half the separation,
    pointing at the other). An explicit metric on one of them adds a radial clause that pulls the mode.
  - otherwise (compound): the primary anchor keeps MAPG's direction (theta from the Spatial Agent, kappa as in the
    single-anchor engine) and its metric; every extra grounded anchor adds a radial term at its own metric
    (explicit number only; anchors named without a distance, e.g. 'away from the door', are skipped), no direction.
World frame: Habitat (y up). theta is the MSP engine's world yaw: direction (cos theta, 0, sin theta) in (x, z).
"""
import math
import re
from typing import Dict, List, Optional

import numpy as np

_UNITS = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "cm": 0.01, "centimeter": 0.01,
          "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01, "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
          "inch": 0.0254, "inches": 0.0254}
_WORDS = {"half a": 0.5, "half": 0.5, "a": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
          "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0, "a couple of": 2.0}
_UNIT_RE = "|".join(sorted(_UNITS, key=len, reverse=True))
_NUM = re.compile(r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, _WORDS), key=len, reverse=True)) + r")\s*-?\s*(" + _UNIT_RE + r")\b")


def parse_metric(text: str) -> Optional[float]:
    """First distance in the text, in metres: '1.5m', '50 cm', 'two meters', '3 feet', 'half a meter'. None if absent
    (a fallback only: the Orchestrator's program states distances in metres)."""
    m = _NUM.search((text or "").lower())
    if not m:
        return None
    v = _WORDS.get(m.group(1))
    v = float(m.group(1)) if v is None else v
    return v * _UNITS[m.group(2)]


def _clause_terms(c: Dict, X, Z):
    dx, dz = X - c["a"][0], Z - c["a"][2]
    r = np.hypot(dx, dz)
    rad = -((r - c["d"]) ** 2) / (2 * c["sigma"] ** 2)
    ang = np.zeros_like(X)
    if c.get("theta") is not None and c.get("kappa", 0) > 0:
        ang = c["kappa"] * (np.cos(np.arctan2(dz, dx) - c["theta"]) - 1.0)  # <= 0, 0 on the requested ray
    return r, rad, ang


def satisfaction(clauses: List[Dict], xyz) -> Dict:
    """How well a point meets each clause. Per clause: radial miss (m), direction miss (deg), score in [0, 1]
    = exp(log-kernel) normalised so a point exactly on the request scores 1. Overall = product over clauses."""
    X, Z = np.array([[float(xyz[0])]]), np.array([[float(xyz[2])]])
    per, total = [], 0.0
    for c in clauses:
        r, rad, ang = _clause_terms(c, X, Z)
        dirmiss = None
        if c.get("theta") is not None and c.get("kappa", 0) > 0:
            dirmiss = abs(math.degrees((math.atan2(Z[0, 0] - c["a"][2], X[0, 0] - c["a"][0]) - c["theta"] + math.pi) % (2 * math.pi) - math.pi))
        lp = float(rad[0, 0] + ang[0, 0]); total += lp
        per.append({"radial_miss_m": round(abs(float(r[0, 0]) - c["d"]), 3),
                    "direction_miss_deg": None if dirmiss is None else round(dirmiss, 1), "score": round(math.exp(lp), 4)})
    return {"overall": round(math.exp(total), 4), "per_clause": per}


def compose_mode(clauses: List[Dict], y: float, res: float = 0.05, pad: float = 1.5,
                 free_balls: Optional[List] = None):
    """clauses: dicts with a (xyz), d, sigma, kappa, theta (world yaw or None).
    free_balls: optional [(x, z, radius), ...] free-space discs from the robot's own map (Hydra places + clearance);
    cells outside every disc are excluded, so the goal is the best point the robot can stand on.
    Returns (xyz, info) with the satisfaction of the chosen point and of the unconstrained mode."""
    A = np.array([c["a"] for c in clauses], float)
    reach = max(c["d"] + 3 * c["sigma"] for c in clauses) + pad
    xs = np.arange(A[:, 0].min() - reach, A[:, 0].max() + reach, res)
    zs = np.arange(A[:, 2].min() - reach, A[:, 2].max() + reach, res)
    X, Z = np.meshgrid(xs, zs)
    logp = np.zeros_like(X)
    for c in clauses:
        _, rad, ang = _clause_terms(c, X, Z)
        logp += rad + ang
    i0, j0 = np.unravel_index(int(np.argmax(logp)), logp.shape)
    free_used = False
    masked = logp
    if free_balls:
        fb = np.asarray(free_balls, float)
        inside = np.zeros(X.shape, bool)
        for bx, bz, br in fb:
            inside |= (X - bx) ** 2 + (Z - bz) ** 2 <= br ** 2
        if inside.any():
            masked = np.where(inside, logp, -np.inf); free_used = True
    i, j = np.unravel_index(int(np.argmax(masked)), masked.shape)
    xyz = [float(X[i, j]), float(y), float(Z[i, j])]
    free_vals = masked[np.isfinite(masked)]
    p = np.exp(free_vals - free_vals.max()); p /= p.sum()
    near = ((X - xyz[0]) ** 2 + (Z - xyz[2]) ** 2 <= 0.5 ** 2) & np.isfinite(masked)
    mass_05 = float(np.exp(masked[near] - free_vals.max()).sum() / np.exp(free_vals - free_vals.max()).sum())
    return xyz, {"res": res, "n_cells": int(free_vals.size), "free_space_mask": free_used,
                 "mass_within_0p5m": round(mass_05, 4),
                 "moved_by_mask_m": round(float(np.hypot(X[i, j] - X[i0, j0], Z[i, j] - Z[i0, j0])), 3),
                 "satisfaction": satisfaction(clauses, xyz),
                 "satisfaction_unmasked_mode": satisfaction(clauses, [float(X[i0, j0]), y, float(Z[i0, j0])])}


def build_clauses(logic: str, anchors: List[Dict], primary_theta: Optional[float], primary_dist: float,
                  primary_kappa: float = 20.0, primary_sigma: float = 0.15) -> List[Dict]:
    """anchors: [{'pos': xyz, 'metric': str|None}, ...], primary first (len >= 2)."""
    P = [np.asarray(a["pos"], float) for a in anchors]
    if (logic or "").lower() == "between":
        # N anchors (2, 3, ...): each anchor gets a ring at its distance to the anchors' centroid and a soft direction
        # toward it. All clauses peak at the centroid when widths are equal; with 2 anchors this is "half the
        # separation, pointing at the other one". Other clauses (a metric to one anchor) can still pull the mode.
        c = np.mean(P, axis=0)
        out = []
        for a in P:
            d = float(np.hypot(*(c - a)[[0, 2]]))
            out.append(dict(a=a.tolist(), d=d, sigma=max(0.25, 0.3 * d), kappa=4.0,
                            theta=math.atan2(c[2] - a[2], c[0] - a[0])))
        for an, a in zip(anchors, P):  # an explicit distance to one of them ("between A and B, 1 m from A")
            dm = parse_metric(an.get("metric") or "")
            if dm is not None:
                out.append(dict(a=a.tolist(), d=dm, sigma=0.15, kappa=0.0, theta=None))
        return out
    out = [dict(a=P[0].tolist(), d=float(primary_dist), sigma=primary_sigma,
                kappa=primary_kappa if primary_theta is not None else 0.0, theta=primary_theta)]
    for a, p in zip(anchors[1:], P[1:]):
        d = parse_metric(a.get("metric") or "")
        if d is None:  # e.g. 'away from the door', 'towards the kitchen': a direction hint, not a distance constraint
            continue
        out.append(dict(a=p.tolist(), d=d, sigma=0.15, kappa=0.0, theta=None))
    return out


_COUNT = {"two": 2, "both": 2, "pair of": 2, "three": 3, "four": 4}


def expand_plural_anchors(anchors: List[Dict]) -> List[Dict]:
    """'between the two arm chairs and the couch': the Orchestrator returns ONE anchor 'chair' with modifier 'two arm'.
    Split it into one anchor per object (count words removed, 'instance k of n' added so grounding picks distinct ones)."""
    out = []
    for a in anchors or []:
        if not isinstance(a, dict):
            out.append(a); continue
        mod = str(a.get("modifiers") or "")
        n, word = 1, None
        for w, k in _COUNT.items():
            if re.search(r"\b" + re.escape(w) + r"\b", mod.lower()):
                n, word = k, w; break
        if n == 1:
            out.append(a); continue
        base = re.sub(r"\b" + re.escape(word) + r"\b", "", mod, flags=re.I).strip()
        for k in range(n):
            out.append({**a, "modifiers": (base + " " if base else "") + f"(instance {k + 1} of {n}; a different object from the other {a.get('label')})"})
    return out


def distinct_instances(grounded: List[Dict], objects: List[Dict], primary_id: str) -> List[Dict]:
    """Grounding sometimes maps two anchors of the same kind ('the two couches') to the same object. Keep the first and
    move each repeat to the nearest unused object with the same scene-graph label; drop it if there is none."""
    by_id = {o["id"]: o for o in objects}
    used, out = {primary_id}, []
    for g in grounded:
        oid = g.get("matched_object_id")
        if oid not in by_id:
            continue
        if oid in used and oid != primary_id or (oid == primary_id and any(x.get("matched_object_id") == primary_id for x in out)):
            name = by_id[oid]["name"]
            ref = np.asarray(by_id[oid]["position"], float)
            cands = [o for o in objects if o["name"] == name and o["id"] not in used]
            if not cands:
                continue
            o = min(cands, key=lambda c: float(np.hypot(*(np.asarray(c["position"], float) - ref)[[0, 2]])))
            g = {**g, "matched_object_id": o["id"], "dedup_from": oid}
            oid = o["id"]
        used.add(oid)
        out.append(g)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# "between": choose which instances the question means (6 Nov 2026).
# Failure analysis of the user-annotated between set: with the true objects the centroid rule is within 0.5 m in 9/10
# queries; the misses came from grounding. Kept: (1) a match must carry the anchor's label ("arm chair" -> an
# "armchair" node when the graph has one); (2) a missing / wrong-label match is filled with the label-matching instance
# that keeps the named objects tightest, else it stays missing and the robot keeps exploring (planner: MAPG_BETWEEN_WAIT
# steps, then it composes with the >= 2 found, e.g. a double vanity merged into one "sink" node).
# Tried and removed: overriding valid VLM picks with the most compact set, and dropping an "outlier" wider than 4.5 m.
# Once the 360-degree look-around works they made Q2 and Q4 worse (tri3 replay).
# ---------------------------------------------------------------------------------------------------------------------
_SYN = [{"couch", "sofa"}, {"tv", "television"}, {"bathtub", "tub", "bath"}, {"dresser", "chest"}, {"fridge", "refrigerator"}]


def _tok(s: str) -> List[str]:
    return [t for t in re.split(r"[\s/_\-]+", (s or "").lower().strip()) if t]


def _names_match(name: str, label: str) -> bool:
    n, l = _tok(name), _tok(label)
    if not n or not l:
        return False
    if "".join(n) == "".join(l):
        return True
    h, lh = n[-1], l[-1]
    return h == lh or h.endswith(lh) or any(h in s and lh in s for s in _SYN)


def _spread(P) -> float:
    P = [np.asarray(p, float) for p in P]
    return max((float(np.hypot(*(a - b)[[0, 2]])) for i, a in enumerate(P) for b in P[i + 1:]), default=0.0)


def between_entries(grounded: List[Dict], orch_anchors: List[Dict], objects: List[Dict]) -> List[Dict]:
    """One entry per grounded anchor: label, modifiers, label-matching candidates, the VLM pick if its label is valid."""
    by_id = {o["id"]: o for o in objects}
    ents = []
    for i, g in enumerate(grounded):
        label = re.sub(r"\(.*", "", str(g.get("anchor_label") or "")).strip()
        oa = orch_anchors[i] if len(orch_anchors) == len(grounded) else next(
            (a for a in orch_anchors if isinstance(a, dict) and str(a.get("label", "")).lower() == label.lower()), {})
        mod = re.sub(r"\(.*?\)", "", str((oa or {}).get("modifiers") or "")).lower().strip()
        cands = [o for o in objects if _names_match(o["name"], label)]
        words = _tok(mod)
        comp = [o for o in objects if any("".join(_tok(o["name"])) == w + "".join(_tok(label)) for w in words)]
        if comp:                                   # "arm" + "chair" and the graph has an "armchair": only armchairs
            cands = comp
        pick = g.get("matched_object_id")
        valid = pick in by_id and any(o["id"] == pick for o in cands)
        ents.append(dict(g=g, label=label, mod=mod, cands=cands, pick=pick if valid else None, vlm_pick=pick))
    return ents


def select_between_instances(grounded: List[Dict], orch_anchors: List[Dict], objects: List[Dict],
                             max_cands: int = 6):
    """Returns (grounded', notes). grounded' has one entry per input entry; matched_object_id may become "NONE"."""
    import itertools
    by_id = {o["id"]: o for o in objects}
    ents = between_entries(grounded, orch_anchors, objects)
    notes = []
    for e in ents:
        if e["vlm_pick"] not in (None, "NONE") and e["pick"] is None:
            notes.append(f"{e['label']}: VLM match {e['vlm_pick']} ({by_id.get(e['vlm_pick'], {}).get('name')}) has the wrong label")
    # Keep every valid VLM match (with the 360-degree look-around working, the VLM's own picks beat a compactness
    # override: tri3 replay 6 Nov 2026). Only an anchor whose match is missing or has the wrong label is filled, with the
    # label-matching instance that keeps the named objects tightest; it stays missing if no such instance exists.
    ref = [np.asarray(by_id[e["pick"]]["position"], float) for e in ents if e["pick"]]
    c0 = np.mean(ref, axis=0) if ref else None
    n_open = max(1, sum(1 for e in ents if not e["pick"]))
    cap = max(n_open, min(max_cands, int(round(5000 ** (1.0 / n_open))) - 1))  # small search, but enough for n distinct
    opts = []
    for e in ents:
        if e["pick"]:
            opts.append([e["pick"]]); continue
        cs = e["cands"] if c0 is None else sorted(e["cands"], key=lambda o: float(np.hypot(*(np.asarray(o["position"], float) - c0)[[0, 2]])))
        opts.append([o["id"] for o in cs[:cap]])
    best = None
    for combo in itertools.product(*[o + [None] for o in opts]):
        got = [c for c in combo if c is not None]
        if len(set(got)) < len(got):
            continue
        key = (-len(got), _spread([by_id[c]["position"] for c in got]))
        if best is None or key < best[0]:
            best = (key, {k: c for k, c in enumerate(combo) if c is not None})
    chosen = dict(best[1]) if best is not None else {}
    for k, e in enumerate(ents):
        if chosen.get(k) and chosen[k] != e["pick"]:
            notes.append(f"{e['label']}: filled with {chosen[k]} ({by_id[chosen[k]]['name']})")
    out = []
    for k, e in enumerate(ents):
        oid = chosen.get(k, "NONE")
        g = {**e["g"], "matched_object_id": oid}
        if oid != e["vlm_pick"]:
            g["between_select_from"] = e["vlm_pick"]
        out.append(g)
    return out, notes
