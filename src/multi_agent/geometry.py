"""Angle conventions shared by the spatial agents.

Camera frame (what the VLM is asked about), looking down from above:
    theta_cam = 0        straight ahead (centre of image)
    theta_cam = +pi/2    left of image
    theta_cam = -pi/2    right of image
    theta_cam = pi       toward the camera

World frame (what the MSP engine consumes): a yaw theta whose direction is
(cos theta, ., sin theta) in Habitat x/z, i.e. theta = atan2(z, x).

Habitat's heading psi (habitat_interface.get_heading_angle) is a rotation about +y
with psi = 0 facing -z. Camera-forward therefore has world yaw -pi/2 - psi, and
image-left is forward - pi/2, so

    theta_world = -pi/2 - psi - theta_cam

The agents previously used psi + theta_cam. Checked on the Feb-Mar 2026 runs: after
the robot walks up to its anchor, the anchor lies within 45 deg of camera-forward in
83-87% of episodes under this formula, 33% under the old one.

Predicates are resolved in the OBJECT's frame: given the direction the object's front
faces (theta_front, camera frame), "in front of" is theta_front, "behind" is the
opposite, and "left of" / "right of" are the object's own left and right. The
annotations in MAPG-Bench were made this way (object front = usable side).
"""
import math
import re
from typing import Optional

TWO_PI = 2.0 * math.pi

# canonical camera angles for the coarse front-direction answer
FRONT_DIRECTION_THETA = {
    "toward_camera": math.pi,
    "away_from_camera": 0.0,
    "left_of_image": math.pi / 2,
    "right_of_image": -math.pi / 2,
}

# (phrase, predicate key); longer phrases first so "in front of" wins over "front"
_PREDICATE_PHRASES = [
    ("in front of", "front"), ("front of", "front"),
    ("behind", "behind"), ("back of", "behind"),
    ("left of", "left"), ("right of", "right"),
    ("on top of", "above"), ("above", "above"),
    ("below", "below"), ("under", "below"), ("beneath", "below"),
    ("between", "between"), ("next to", "near"), ("near", "near"),
]


def wrap(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return (a + math.pi) % TWO_PI - math.pi


def camera_theta_to_world(theta_cam: float, agent_yaw: float) -> float:
    """Camera-frame azimuth -> world yaw consumed by the MSP engine (see module docstring)."""
    return (-math.pi / 2 - float(agent_yaw) - float(theta_cam)) % TWO_PI


def world_vector_to_camera_theta(v_world, agent_yaw: float) -> float:
    """Inverse of camera_theta_to_world for a Habitat world vector (x, y, z): camera-frame azimuth,
    0 = straight ahead, +pi/2 = left of image, -pi/2 = right, pi = behind the camera."""
    return wrap(-math.pi / 2 - float(agent_yaw) - math.atan2(float(v_world[2]), float(v_world[0])))


def bearing_words(theta_cam: float) -> str:
    """Camera-frame azimuth -> short phrase with the angle, e.g. 'to the RIGHT (-78 deg)'."""
    # Wording is from the reference object's position: 0 deg = farther from the camera (deeper into the image),
    # +-180 deg = back toward the camera. Avoids "behind", which the model reads as "behind the object".
    d = math.degrees(theta_cam)
    if abs(d) < 20: s = "farther from the camera (straight ahead in the image)"
    elif 20 <= d < 70: s = "farther and to the LEFT"
    elif 70 <= d < 110: s = "to the LEFT"
    elif 110 <= d < 160: s = "toward the camera and to the LEFT"
    elif -70 < d <= -20: s = "farther and to the RIGHT"
    elif -110 < d <= -70: s = "to the RIGHT"
    elif -160 < d <= -110: s = "toward the camera and to the RIGHT"
    else: s = "toward the camera (closer to you)"
    return f"{s} ({d:+.0f} deg)"


def predicate_from_question(question: str) -> Optional[str]:
    """The relation word that comes FIRST in the question (longest phrase on ties). The relation precedes its anchors,
    so a word inside an anchor's description ("between the cabinet under the tv and the sofa") is not taken as the
    predicate. Before 5 Nov 2026 the first phrase in list order won, which read bench row 94 as "below"."""
    q = (question or "").lower()
    best = None
    for phrase, key in _PREDICATE_PHRASES:
        m = re.search(r"\b" + re.escape(phrase) + r"\b", q)
        if m and (best is None or m.start() < best[0] or (m.start() == best[0] and len(phrase) > best[2])):
            best = (m.start(), key, len(phrase))
    return best[1] if best else None


def target_theta_cam(predicate: Optional[str], theta_front_cam: float) -> float:
    """Direction from the anchor to the target, camera frame, given the object's front."""
    f = float(theta_front_cam)
    if predicate == "behind":
        return wrap(f + math.pi)
    if predicate == "left":
        return wrap(f + math.pi / 2)
    if predicate == "right":
        return wrap(f - math.pi / 2)
    return wrap(f)  # front, above/below (azimuth irrelevant), near, between, unknown


def phi_from_predicate(predicate: Optional[str]) -> float:
    """Elevation: 0 = up, pi/2 = level, pi = down. A keyword rule, not a model output."""
    if predicate == "above":
        return 0.0
    if predicate == "below":
        return math.pi
    return math.pi / 2


def unit_dir(theta: float, phi: float):
    """Spherical -> unit vector in Habitat/world: x = cos(theta) sin(phi), y = cos(phi), z = sin(theta) sin(phi)."""
    st = math.sin(phi)
    return [math.cos(theta) * st, math.cos(phi), math.sin(theta) * st]
