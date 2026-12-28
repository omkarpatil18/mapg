"""Orient Anything (Wang et al., ICML 2025, arXiv 2412.18605) as a specialist front estimator for MAPG_FIXES=orient.

Single current image only (the same view the Spatial Agent sees): the anchor centre is projected into the image,
three square crops of fixed metric size (1.0, 1.6, 2.4 m; the scene graph has no reliable extent) are passed to
Orient Anything, and the confidence-weighted circular mean of the predicted azimuths gives the front.
Orient's azimuth is 0 when the object faces the camera and grows as its front turns toward image-left, so the
front in the camera frame is ray + pi - azimuth, where ray is the bearing of the object (left positive).

Weights and code: third_party/orient_anything (MAPG_ORIENT_DIR), loaded once, on the GPU when available.
"""
import math
import os
import sys
import types

import numpy as np

from src.multi_agent.geometry import camera_theta_to_world, wrap

ODIR = os.environ.get("MAPG_ORIENT_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "orient_anything")
W, H, HFOV, CAM_H = 640, 480, 120.0, 1.5
_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        os.environ["MAPG_ORIENT_DIR"] = ODIR
        os.environ.setdefault("MAPG_DINO_LARGE", os.path.join(ODIR, "dinov2-large"))   # local copy (no hub access in runs)
        sys.path.insert(0, ODIR)
        sys.modules.setdefault("rembg", types.ModuleType("rembg"))  # background removal is not used
        import torch
        from transformers import AutoImageProcessor
        from vision_tower import DINOv2_MLP
        from inference import get_3angle
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DINOv2_MLP(dino_mode="large", in_dim=1024, out_dim=360 + 180 + 360 + 2, evaluate=True, mask_dino=False, frozen_back=False)
        m.load_state_dict(torch.load(os.path.join(ODIR, "dino_weight.pt"), map_location="cpu"))
        m.eval().to(dev)
        _MODEL = (m, AutoImageProcessor.from_pretrained(os.environ["MAPG_DINO_LARGE"]), get_3angle, dev)
    return _MODEL


def _project(p, agent, yaw, w=W, h=H):
    fx = (w / 2) / math.tan(math.radians(HFOV) / 2)
    f0 = camera_theta_to_world(0.0, yaw)
    fwd = np.array([math.cos(f0), 0.0, math.sin(f0)]); left = np.array([math.cos(f0 - math.pi / 2), 0.0, math.sin(f0 - math.pi / 2)])
    v = np.asarray(p, float) - np.array([agent[0], agent[1] + CAM_H, agent[2]])
    d = float(v @ fwd)
    if d < 0.2:
        return None
    return w / 2 - fx * float(v @ left) / d, h / 2 - fx * float(v[1]) / d, d, fx


def front_world(img_path, anchor_xyz, agent_xyz, yaw):
    """-> dict(front_w, conf, az, crops) or None when the anchor is not in view / the image is missing."""
    from PIL import Image
    if not img_path or not os.path.exists(img_path):
        return None
    im = Image.open(img_path).convert("RGB")
    pr = _project(anchor_xyz, agent_xyz, yaw, *im.size)
    if pr is None or not (-40 < pr[0] < im.size[0] + 40 and -40 < pr[1] < im.size[1] + 40):
        return None
    u, v, d, fx = pr
    m, pp, get_3angle, dev = _load()
    crops = []
    for ext in (1.0, 1.6, 2.4):
        s = max(80.0, fx * ext / d)
        box = [max(0, int(u - s / 2)), max(0, int(v - s / 2)), min(im.size[0], int(u + s / 2)), min(im.size[1], int(v + s / 2))]
        if box[2] - box[0] < 40 or box[3] - box[1] < 40:
            continue
        a = get_3angle(im.crop(box), m, pp, dev)
        crops.append((float(a[0]), float(a[3])))
    if not crops:
        return None
    z = sum(c * np.exp(1j * math.radians(az)) for az, c in crops)
    az = math.degrees(float(np.angle(z))) % 360
    ray = math.atan((im.size[0] / 2 - u) / fx)
    return dict(front_w=camera_theta_to_world(wrap(ray + math.pi - math.radians(az)), yaw), conf=float(np.mean([c for _, c in crops])),
                az=az, crops=crops)
