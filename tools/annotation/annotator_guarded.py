#!/usr/bin/env python3
"""
MSP target-spot annotator v4 = v3 + guardrails.

Why: the Feb-2026 sessions produced 17/49 first-half markers 4-16 m from the object (session 1) and a
second session that marked the object instead of the target spot. v3 accepted anything (ann_ok=1 always,
no distance readout against the question, ghost does not follow the annotator, nothing records where
the annotator stood). v4 keeps v3's controls and adds:

  * the row's anchor_center (if present in the CSV) is loaded as the anchor, so the HUD distance works
    from the first frame and anchors stay identical to the benchmark; Y still re-captures it
  * HUD line:  Req 1.50 m | ghost->anchor horiz 1.42 m (3D 1.55) | height +0.1 m | OK / OFF BY 2.3 m
  * the ghost->anchor readout updates while nudging (v3 only updated it on snap)
  * P re-snaps a stale ghost (more than 4 m from the camera) before placing, so a marker cannot land
    where the annotator stood three rooms ago
  * ENTER refuses to save when: no anchor; horizontal distance is off by more than
    max(0.5 m, 50 %) of the requested distance (vertical distance for above/below); marker is more
    than 2.5 m above or 0.5 m below the agent's feet (other floor).  SHIFT+ENTER saves anyway and
    writes ann_forced=1.
  * every save records ann_agent_x/y/z/yaw, ann_dist_horiz, ann_dist_req, ann_tool=v4

Run (see run_annotator_v4.sh):
  python msp_superquadric_annotator_v4.py --questions-csv ... --poses-csv ... --hm3d-root ... --dataset ...
"""
import os
import sys
import math
import time
import logging
from typing import Optional

import numpy as np
import magnum as mn

VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))
if VIEWER_DIR not in sys.path:
    sys.path.insert(0, VIEWER_DIR)

import annotator_base as v3  # noqa: E402
from annotator_base import MSPSuperquadricAnnotatorV2, AnchorSelection, DEFAULT_PARAM_FILE  # noqa: E402
from habitat_sim.logging import logger  # noqa: E402

VERTICAL_PREDICATES = ("above", "below", "on top of", "under", "beneath")


class MSPSuperquadricAnnotatorV4(MSPSuperquadricAnnotatorV2):
    TOL_ABS = 0.5      # m
    TOL_REL = 0.5      # fraction of requested distance
    MAX_UP = 2.5       # m above the agent's feet
    MAX_DOWN = 0.5     # m below the agent's feet
    STALE_GHOST = 4.0  # m from camera -> re-snap on P

    def __init__(self, *a, **k):
        self._force_next = False
        self.active_annotation_world = None
        super().__init__(*a, **k)

    # ---------- per-question context ----------
    def _row(self):
        return self.questions[self.idx]

    def _requested(self) -> Optional[float]:
        try:
            return float(self._row().get("distance_m", ""))
        except Exception:
            return None

    def _is_vertical(self) -> bool:
        p = str(self._row().get("predicate", "")).lower()
        q = str(self._row().get("msp_question", "")).lower()
        return any(v in p for v in VERTICAL_PREDICATES) or any(f" {v} " in f" {q} " for v in VERTICAL_PREDICATES)

    def _load_question_into_scene(self, idx: int, first_time: bool = False) -> None:
        super()._load_question_into_scene(idx, first_time)
        self.active_annotation_world = None
        self._force_next = False
        row = self._row()
        try:
            cx, cy, cz = (float(row[f"anchor_center_{c}"]) for c in "xyz")
            self.current_anchor = AnchorSelection(sid=int(float(row.get("anchor_sid") or -1)),
                                                  label=str(row.get("anchor_label", "")), center=mn.Vector3(cx, cy, cz))
            self.active_anchor_world = self.current_anchor.center
            logger.info(f"[v4] anchor loaded from CSV: '{self.current_anchor.label}' at ({cx:.2f},{cy:.2f},{cz:.2f}). Press Y to re-capture.")
        except Exception:
            logger.info("[v4] no anchor in CSV for this row: hover the object and press Y.")
        req = self._requested()
        logger.info(f"[v4] requested distance {req} m, predicate '{row.get('predicate','')}', vertical={self._is_vertical()}")

    # ---------- live readout ----------
    def _nudge_ghost(self, delta_world: mn.Vector3) -> None:
        super()._nudge_ghost(delta_world)
        if self.ghost is not None:
            self.active_ghost_center_world = self.ghost.center

    def _check(self, center: mn.Vector3):
        """Return (ok, message) for a marker at `center`."""
        req = self._requested()
        if self.current_anchor is None:
            return False, "NO ANCHOR (hover object, press Y)"
        a = self.current_anchor.center
        dh = math.hypot(center.x - a.x, center.z - a.z)
        d3 = (center - a).length()
        dv = abs(center.y - a.y)
        d = (dv if self._is_vertical() else dh)
        msgs = []
        ok = True
        if req is not None:
            tol = max(self.TOL_ABS, self.TOL_REL * req)
            if abs(d - req) > tol:
                ok = False
                msgs.append(f"OFF BY {d - req:+.2f} m")
        ap = self._agent_world_pos()
        if ap:
            h = center.y - ap[1]
            if h > self.MAX_UP or h < -self.MAX_DOWN:
                ok = False
                msgs.append(f"HEIGHT {h:+.1f} m vs agent (other floor?)")
        return ok, (f"Req {req if req is not None else '?'} m | {'vert' if self._is_vertical() else 'horiz'} {d:.2f} m (3D {d3:.2f}) | "
                    + ("OK" if ok else " / ".join(msgs)))

    def draw_text(self, sensor_spec) -> None:
        super().draw_text(sensor_spec)
        # second text block below the standard HUD: guardrail status
        try:
            tgt = self.ghost.center if self.ghost is not None else None
            if self.current_annotation is not None:
                tgt = self.current_annotation.center
            ok, msg = self._check(tgt) if tgt is not None else (False, "no ghost")
            mn.gl.Renderer.enable(mn.gl.Renderer.Feature.BLENDING)
            self.shader.bind_vector_texture(self.glyph_cache.texture)
            self.shader.transformation_projection_matrix = self.window_text_transform
            self.shader.color = [0.3, 1.0, 0.3] if ok else [1.0, 0.35, 0.35]
            row = self._row()
            self.window_text.render(
                " \n" * 8 +  # padding lines must not be empty, or the text renderer drops them
                f"[{self.idx + 1}/{len(self.questions)}] {row.get('msp_question', '')[:70]}\n"
                f"{'PLACED' if self.current_annotation is not None else 'ghost'}: {msg}\n"
                f"{'ENTER saves' if ok else 'ENTER refuses; SHIFT+ENTER forces'}"
            )
            self.shader.draw(self.window_text.mesh)
            mn.gl.Renderer.disable(mn.gl.Renderer.Feature.BLENDING)
        except Exception as e:  # never let the HUD kill the viewer
            logging.getLogger(__name__).debug(f"hud: {e}")

    # ---------- keys ----------
    def key_press_event(self, event):
        K = self.Key
        key = event.key
        shift = bool(event.modifiers & self.Modifier.SHIFT)
        if key == K.P and self.ghost is not None:
            cam_pos, _f, _r, _u, _T = self._camera_basis()
            if (self.ghost.center - cam_pos).length() > self.STALE_GHOST:
                logger.warning("[v4] ghost was far from you (stale) -> re-snapped in front of the camera before placing")
                self._snap_ghost_in_front(dist=1.5, up_offset=0.1)
        if (hasattr(K, "ENTER") and key == K.ENTER) or (hasattr(K, "RETURN") and key == K.RETURN):
            self._force_next = shift
        super().key_press_event(event)
        if key == K.P and self.current_annotation is not None:
            self.active_annotation_world = self.current_annotation.center
            ok, msg = self._check(self.current_annotation.center)
            (logger.info if ok else logger.warning)(f"[v4] placed: {msg}")

    # ---------- save ----------
    def _submit_current_annotation(self) -> bool:
        if self.current_annotation is None:
            return False
        ok, msg = self._check(self.current_annotation.center)
        if not ok and not self._force_next:
            logger.warning(f"[v4] NOT SAVED: {msg}.  Fix the marker (or SHIFT+ENTER to force).")
            return False
        row = self._row()
        ap = self._agent_world_pos()
        if ap:
            row["ann_agent_x"], row["ann_agent_y"], row["ann_agent_z"] = (f"{ap[0]:.6f}", f"{ap[1]:.6f}", f"{ap[2]:.6f}")
            row["ann_agent_yaw"] = f"{ap[3]:.6f}" if ap[3] is not None else ""
        a = self.current_anchor.center
        c = self.current_annotation.center
        row["ann_dist_horiz"] = f"{math.hypot(c.x - a.x, c.z - a.z):.4f}"
        row["ann_dist_req"] = f"{self._requested() if self._requested() is not None else ''}"
        row["ann_forced"] = "1" if (not ok) else "0"
        row["ann_tool"] = "v4"
        saved = super()._submit_current_annotation()
        if saved:
            logger.info(f"[v4] saved with check: {msg}" + ("  (FORCED)" if not ok else ""))
        self._force_next = False
        return saved


def main():
    import argparse
    from habitat_sim.utils.settings import default_sim_settings
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions-csv", required=True)
    parser.add_argument("--poses-csv", required=True)
    parser.add_argument("--hm3d-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset", required=True, help="hm3d_annotated_*_basis.scene_dataset_config.json")
    parser.add_argument("--param-file", default=DEFAULT_PARAM_FILE)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--disable-physics", action="store_true")
    parser.add_argument("--use-default-lighting", action="store_true")
    args = parser.parse_args()
    if not os.path.exists(args.param_file):
        with open(args.param_file, "w") as f:
            f.write('{"m": 2.0, "n": 2.0, "scale": 0.15}\n')
    s = dict(default_sim_settings)
    s.update(scene_dataset_config_file=args.dataset, enable_physics=not args.disable_physics,
             use_default_lighting=args.use_default_lighting, enable_batch_renderer=False, num_environments=1,
             composite_files=None, window_width=args.width, window_height=args.height,
             default_agent_navmesh=False, enable_hbao=False)
    v = MSPSuperquadricAnnotatorV4(sim_settings=s, questions_csv=args.questions_csv, poses_csv=args.poses_csv,
                                   hm3d_root=args.hm3d_root, split=args.split, param_file=args.param_file,
                                   start_index=args.start_index)
    v.exec()


if __name__ == "__main__":
    main()
