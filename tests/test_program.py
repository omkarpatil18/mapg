"""Geometry checks for src/multi_agent/program.py (run: python -m pytest tests/test_program.py, or python tests/test_program.py)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.multi_agent.program import normalize, evaluate, needs_front, expand_counts

# Scene: anchor at the origin whose front faces +x (world yaw 0). Its own left is then -z (yaw -pi/2), its right +z.
A = np.array([0.0, 0.0, 0.0])
FRONT = {0: 0.0}


def run(clauses, anchors=1, pos=None, fronts=FRONT, viewer=None):
    cl, probs = normalize({"anchors": [{"label": f"o{i}"} for i in range(anchors)], "clauses": clauses})
    assert not probs, probs
    xyz, info = evaluate(cl, pos or {0: A}, fronts, viewer or {})
    return np.array(xyz), info


def close(p, q, tol=0.1):
    return float(np.hypot(p[0] - q[0], p[2] - q[2])) < tol


def test_object_frame_sides():
    for rel, want in (("front", (1, 0, 0)), ("behind", (-1, 0, 0)), ("left", (0, 0, -1)), ("right", (0, 0, 1))):
        p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0}, {"type": "dir", "anchor": 0, "relation": rel, "frame": "object"}])
        assert close(p, want), (rel, p)


def test_viewer_frame_facing_front_mirrors_left_right_only():
    # a viewer standing in front of the anchor (at +x) looking at it: front/behind as in the object frame,
    # left/right swapped (the viewer's left is the object's right).
    for rel, want in (("front", (1, 0, 0)), ("behind", (-1, 0, 0)), ("left", (0, 0, 1)), ("right", (0, 0, -1))):
        p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0},
                    {"type": "dir", "anchor": 0, "relation": rel, "frame": "viewer", "viewpoint": "facing_front"}])
        assert close(p, want), (rel, p)


def test_viewer_frame_from_robot_start_needs_no_front():
    # robot started at (0, 0, 3) (on the anchor's right side), looking at the anchor along -z.
    # Looking along -z (yaw -pi/2), the viewer's left is yaw -pi = -x; in front of the anchor = toward the viewer = +z.
    v = {"robot_start": np.array([0.0, 0.0, 3.0])}
    p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0},
                {"type": "dir", "anchor": 0, "relation": "left", "frame": "viewer", "viewpoint": "robot_start"}], fronts={}, viewer=v)
    assert close(p, (-1, 0, 0)), p
    p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0},
                {"type": "dir", "anchor": 0, "relation": "front", "frame": "viewer", "viewpoint": "robot_start"}], fronts={}, viewer=v)
    assert close(p, (0, 0, 1)), p


def test_frame_of_another_object():
    # 'left of the lamp for someone sitting on the sofa': directions from the sofa's front (sofa faces +z), placed at the lamp.
    pos = {0: np.array([0.0, 0, 0]), 1: np.array([5.0, 0, 5.0])}
    p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0},
                {"type": "dir", "anchor": 0, "relation": "left", "frame": "object", "frame_object": 1}],
               anchors=2, pos=pos, fronts={1: math.pi / 2})
    # facing +z (yaw pi/2), own left = yaw 0 = +x
    assert close(p, (1, 0, 0)), p


def test_uncertain_frame_is_two_peaked():
    p, info = run([{"type": "dist", "anchor": 0, "distance_m": 1.0},
                   {"type": "dir", "anchor": 0, "relation": "left", "frame": "viewer", "viewpoint": "facing_front", "frame_confidence": 0.6}])
    assert close(p, (0, 0, 1)), p                    # the more likely (viewer) side wins
    assert info["second_mode_ratio"] > 0.3, info     # and the object-frame side remains as a second mode


def test_toward_and_between_and_near_and_vert():
    pos = {0: np.array([0.0, 0, 0]), 1: np.array([4.0, 0, 0])}
    p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 2.0}, {"type": "toward", "anchor": 0, "other": 1}], anchors=2, pos=pos)
    assert close(p, (2, 0, 0)), p
    p, _ = run([{"type": "dist", "anchor": 0, "distance_m": 1.0}, {"type": "away", "anchor": 0, "other": 1}], anchors=2, pos=pos)
    assert close(p, (-1, 0, 0)), p
    p, _ = run([{"type": "between", "anchor": 0, "other": [1]}], anchors=2, pos=pos)
    assert close(p, (2, 0, 0), 0.2), p
    p, info = run([{"type": "near", "anchor": 0, "distance_m": 1.0}])
    assert abs(math.hypot(p[0], p[2]) - 1.0) < 0.15, p
    p, info = run([{"type": "vert", "anchor": 0, "relation": "above", "distance_m": 1.5}])
    assert close(p, (0, 0, 0), 0.1) and abs(p[1] - 1.5) < 1e-6, p


def test_bad_clauses_are_reported_not_defaulted():
    cl, probs = normalize({"anchors": [{"label": "sofa"}], "clauses": [{"type": "dir", "anchor": 0, "relation": "beside"},
                                                                      {"type": "teleport", "anchor": 0}]})
    assert not cl and len(probs) == 3, probs


def test_missing_front_skips_clause():
    xyz, info = evaluate(normalize({"anchors": [{"label": "x"}], "clauses": [
        {"type": "dist", "anchor": 0, "distance_m": 1.0}, {"type": "dir", "anchor": 0, "relation": "left", "frame": "object"}]})[0],
        {0: A}, {}, {})
    assert info["skipped"] and info["skipped"][0][0] == 1


def test_needs_front():
    cl, _ = normalize({"anchors": [{"label": "a"}, {"label": "b"}], "clauses": [
        {"type": "dir", "anchor": 0, "relation": "left", "frame": "viewer", "viewpoint": "robot_start"},
        {"type": "dir", "anchor": 0, "relation": "front", "frame": "object", "frame_object": 1}]})
    assert needs_front(cl) == [1]


def test_plural_between():
    for orch in ({"anchors": [{"label": "couch", "count": 2}], "clauses": [{"type": "between", "anchor": 0, "other": []}]},
                 {"anchors": [{"label": "chair", "count": 2}], "clauses": [{"type": "between", "anchor": 0, "other": [1]}]}):
        e = expand_counts(orch)
        cl, probs = normalize(e)
        assert not probs and cl[0]["other"] == [1] and len(e["anchors"]) == 2, (cl, probs)
    p, _ = evaluate(cl, {0: np.array([0.0, 0, 0]), 1: np.array([2.0, 0, 0])}, {}, {})
    assert close(np.array(p), (1, 0, 0), 0.2), p


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)


def test_toward_overrides_conflicting_dir():
    import numpy as np, math
    from src.multi_agent.program import evaluate
    pos = {0: np.array([0.0, 0.0, 0.0]), 1: np.array([5.0, 0.0, 0.0])}   # table at +x
    cl = [{"type": "dist", "anchor": 0, "distance_m": 2.0},
          {"type": "dir", "anchor": 0, "relation": "behind", "frame": "object", "frame_object": 0, "frame_confidence": 1.0, "viewpoint": "facing_front"},
          {"type": "toward", "anchor": 0, "other": [1]}]
    g, info = evaluate(cl, pos, {0: 0.0}, {})   # front faces +x -> 'behind' points to -x, against the table
    assert g[0] > 1.5 and any("conflicts" in r for _, r in info["skipped"])
