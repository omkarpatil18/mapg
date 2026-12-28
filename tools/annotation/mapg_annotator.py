#!/usr/bin/env python3
"""
MSP annotator v5 = v4 + keys to save the spawn pose and the anchor straight to disk.

Use it to set up new benchmark rows before the questions exist: walk to where the episode should start,
face the way it should start, press F5; hover the anchor object, press F6. Both are written at once
(no target marker needed). Target marking afterwards works exactly as in v4 (P, ENTER).

Spawns: a row's spawn is read from its own init_x/init_y/init_z/init_angle columns (MAPG-Bench release format);
rows without them fall back to --poses-csv, keyed by scene_floor = "<scene>_<floor>".

New keys
  F5        save the current agent pose as this row's spawn: writes init_x/y/z/init_angle into the question row
            and, if --poses-csv is given, updates its scene_floor entry
            (init_x/y/z = agent feet, init_angle = yaw in the same convention the runs use)
  F7        jump back to the saved spawn of this row (check the alignment)
  F12       save a screenshot of the view with the HUD (annotator_<time>.png in the working directory)
  (review)  a row that already has a target opens with the ghost marker on it
  F6        save the hovered object as this row's anchor (anchor_sid, anchor_label, anchor_center_x/y/z)
  SHIFT+F6  add the hovered object to anchor_extra ("label@x,y,z;..."), e.g. the other objects of a
            "between" query. CTRL+F6 clears anchor_extra.

When a row's scene_floor has no spawn yet, the agent starts on the navmesh near the centre of the
row's `start_region` (HM3D semantic region id, optional column), otherwise at a navigable point.

Launch: tools/annotation/run_annotator.sh questions.csv [poses.csv] [start_index]
"""
import os
import sys
import csv
import math
import logging

import numpy as np
import magnum as mn

VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))
if VIEWER_DIR not in sys.path:
    sys.path.insert(0, VIEWER_DIR)

from annotator_guarded import MSPSuperquadricAnnotatorV4  # noqa: E402
from annotator_base import DEFAULT_PARAM_FILE  # noqa: E402
from habitat_sim.logging import logger  # noqa: E402

POSE_FIELDS = ["scene_floor", "init_x", "init_y", "init_z", "init_angle"]


class MSPSuperquadricAnnotatorV5(MSPSuperquadricAnnotatorV4):

    # ---------- helpers ----------
    def _key(self) -> str:
        row = self._row()
        return f"{row['scene'].strip()}_{int(float(row.get('floor', 0) or 0))}"

    def _agent_pose_run_convention(self):
        """(x, y, z, angle) with angle such that rotation = quat_from_angle_axis(angle, +Y), as in the runs."""
        st = self.sim.get_agent(0).get_state()
        p = st.position
        r = st.rotation
        try:
            w, x, y, z = float(r.w), float(r.x), float(r.y), float(r.z)
        except AttributeError:
            x, y, z, w = (float(v) for v in r)
        # forward = R * (0,0,-1); for a pure yaw a, forward = (-sin a, 0, -cos a)
        fx = -2.0 * (x * z + w * y)
        fz = -(1.0 - 2.0 * (x * x + y * y))
        ang = math.atan2(-fx, -fz)
        return float(p[0]), float(p[1]), float(p[2]), ang

    def _save_questions(self) -> None:
        fields = []
        for r in self.questions:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
        self._write_csv_dicts(self.questions_csv, self.questions, fieldnames=fields)

    # ---------- spawn ----------
    def _row_spawn(self, row):
        try:
            return {k: float(row[c]) for k, c in (("x", "init_x"), ("y", "init_y"), ("z", "init_z"), ("angle", "init_angle"))}
        except (KeyError, TypeError, ValueError):
            return None

    def _save_spawn(self) -> None:
        x, y, z, ang = self._agent_pose_run_convention()
        key = self._key()
        row = self._row()
        row["init_x"], row["init_y"], row["init_z"], row["init_angle"] = (f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", f"{ang:.6f}")
        self._save_questions()
        if not self.poses_csv:
            self.pose_map[key] = {"x": x, "y": y, "z": z, "angle": ang}
            logger.info(f"[v5] SPAWN SAVED in the question row {key}: ({x:.3f}, {y:.3f}, {z:.3f}) angle {ang:.3f} rad")
            self._v5_msg = f"spawn saved ({x:.2f},{y:.2f},{z:.2f}) {math.degrees(ang):.0f} deg"
            return
        rows = []
        if os.path.exists(self.poses_csv):
            with open(self.poses_csv, newline="") as f:
                rows = [dict(r) for r in csv.DictReader(f)]
        new = {"scene_floor": key, "init_x": f"{x:.6f}", "init_y": f"{y:.6f}", "init_z": f"{z:.6f}", "init_angle": f"{ang:.6f}"}
        for i, r in enumerate(rows):
            if r.get("scene_floor", "").strip() == key:
                rows[i] = new
                break
        else:
            rows.append(new)
        self._write_csv_dicts(self.poses_csv, rows, fieldnames=POSE_FIELDS)
        self.pose_map[key] = {"x": x, "y": y, "z": z, "angle": ang}
        logger.info(f"[v5] SPAWN SAVED {key}: ({x:.3f}, {y:.3f}, {z:.3f}) angle {ang:.3f} rad ({math.degrees(ang):.0f} deg) -> {self.poses_csv}")
        self._v5_msg = f"spawn saved ({x:.2f},{y:.2f},{z:.2f}) {math.degrees(ang):.0f} deg"

    def _goto_spawn(self) -> None:
        p = self._row_spawn(self._row()) or self.pose_map.get(self._key())
        if p is None:
            logger.warning("[v5] no spawn saved for this row yet (F5)")
            return
        self._set_agent_pose(p["x"], p["y"], p["z"], p["angle"])
        self._v5_msg = "back at saved spawn"

    def _default_start(self) -> None:
        pf = self.sim.pathfinder
        if not pf.is_loaded:
            return
        target = None
        reg = str(self._row().get("start_region", "") or "").strip()
        if reg:
            pts = []
            for o in self.sim.semantic_scene.objects:
                try:
                    rid = "".join(ch for ch in str(o.region.id) if ch.isdigit())
                    if rid == reg:
                        pts.append(np.array(o.obb.center, dtype=np.float32))
                except Exception:
                    continue
            if pts and float(np.abs(np.mean(pts, axis=0)).sum()) > 1e-6:  # all-zero = semantic boxes not loaded
                target = np.mean(pts, axis=0)
                logger.info(f"[v5] start near region {reg} centre {target} ({len(pts)} objects)")
        if target is None:
            pf.seed(0)
            p = pf.get_random_navigable_point()
        else:
            p = pf.snap_point(target)
            if not np.all(np.isfinite(p)):
                p = pf.get_random_navigable_point()
        self._set_agent_pose(float(p[0]), float(p[1]), float(p[2]), 0.0)
        logger.info("[v5] no spawn for this row yet: walk to the start, face the start direction, press F5")

    def _load_question_into_scene(self, idx: int, first_time: bool = False) -> None:
        self._v5_msg = ""
        row = self.questions[max(0, min(idx, len(self.questions) - 1))]
        sp = self._row_spawn(row)
        if sp is not None:  # the row's own spawn wins over the scene_floor pose file
            self.pose_map[f"{row['scene'].strip()}_{int(float(row.get('floor', 0) or 0))}"] = sp
        super()._load_question_into_scene(idx, first_time)
        self._show_saved_target(row)
        if self._key() not in self.pose_map:
            try:
                self._default_start()
            except Exception as e:
                logger.warning(f"[v5] default start failed: {e}")

    def _show_saved_target(self, row) -> None:
        """Review: a row that already has a target (ann_pos_*) opens with the ghost marker on it, so the HUD shows
        its distance check; move it and press P / ENTER to re-annotate, or N to go on without saving."""
        try:
            c = mn.Vector3(float(row["ann_pos_x"]), float(row["ann_pos_y"]), float(row["ann_pos_z"]))
        except (KeyError, TypeError, ValueError):
            return
        self._snap_ghost_in_front()
        if self.ghost is not None:
            self.ghost.center = c
            self.active_ghost_center_world = c
            self._v5_msg = "saved target shown (ghost)"

    # ---------- anchor ----------
    def _save_anchor(self, extra: bool) -> None:
        prev = self.current_anchor
        self._capture_anchor_from_hover()
        a = self.current_anchor
        if a is None or a is prev:
            logger.warning("[v5] nothing captured (hover an object first)")
            return
        row = self._row()
        if extra:
            item = f"{a.label}@{a.center.x:.3f},{a.center.y:.3f},{a.center.z:.3f}"
            row["anchor_extra"] = ";".join(s for s in [row.get("anchor_extra", ""), item] if s)
            self.current_anchor = prev if prev is not None else a  # keep the main anchor for the HUD distance
            self._v5_msg = f"extra anchor added: {a.label}"
        else:
            row["anchor_sid"] = str(a.sid)
            row["anchor_label"] = a.label
            row["anchor_center_x"], row["anchor_center_y"], row["anchor_center_z"] = (f"{a.center.x:.6f}", f"{a.center.y:.6f}", f"{a.center.z:.6f}")
            self._v5_msg = f"anchor saved: {a.label} ({a.center.x:.2f},{a.center.y:.2f},{a.center.z:.2f})"
        self._save_questions()
        logger.info(f"[v5] {self._v5_msg} -> {self.questions_csv}")

    # ---------- HUD + keys ----------
    def draw_text(self, sensor_spec) -> None:
        super().draw_text(sensor_spec)
        try:
            has_spawn = self._key() in self.pose_map or self._row_spawn(self._row()) is not None
            row = self._row()
            mn.gl.Renderer.enable(mn.gl.Renderer.Feature.BLENDING)
            self.shader.bind_vector_texture(self.glyph_cache.texture)
            self.shader.transformation_projection_matrix = self.window_text_transform
            self.shader.color = [1.0, 0.85, 0.3]
            self.window_text.render(
                " \n" * 12
                + f"{self._key()} | spawn: {'saved' if has_spawn else 'NOT SAVED'} | anchor: {row.get('anchor_label') or '-'}"
                + (f" | extra: {row.get('anchor_extra')}"[:60] if row.get("anchor_extra") else "")
                + "\nF5 save spawn  F7 go to spawn  F6 save anchor  SHIFT+F6 add extra  N next row"
                + (f"\n{self._v5_msg}" if getattr(self, "_v5_msg", "") else "")
            )
            self.shader.draw(self.window_text.mesh)
            mn.gl.Renderer.disable(mn.gl.Renderer.Feature.BLENDING)
        except Exception as e:
            logging.getLogger(__name__).debug(f"hud v5: {e}")
        self._maybe_screenshot()

    # ---------- screenshots (F12, or MAPG_ANNOT_SCREENSHOT=<file.png> after the scene has settled) ----------
    def _maybe_screenshot(self) -> None:
        self._frames = getattr(self, "_frames", 0) + 1
        auto = os.environ.get("MAPG_ANNOT_SCREENSHOT", "")
        if auto and not getattr(self, "_auto_shot_done", False) and self._frames >= int(os.environ.get("MAPG_ANNOT_SCREENSHOT_FRAMES", "60")):
            self._auto_shot_done = True
            self._shot_path = auto
        path = getattr(self, "_shot_path", None)
        if not path:
            return
        self._shot_path = None
        try:
            from PIL import Image
            fb = mn.gl.default_framebuffer
            vp = fb.viewport
            img = mn.Image2D(mn.PixelFormat.RGBA8_UNORM)
            fb.read(vp, img)
            arr = np.array(img.pixels, copy=True)[::-1]  # OpenGL rows run bottom-up
            Image.fromarray(arr[..., :3]).save(path)
            logger.info(f"[v5] screenshot saved: {path}")
            self._v5_msg = f"screenshot: {os.path.basename(path)}"
        except Exception as e:
            logger.warning(f"[v5] screenshot failed: {e}")

    def key_press_event(self, event):
        K = self.Key
        key = event.key
        mods = event.modifiers
        shift = bool(mods & self.Modifier.SHIFT)
        ctrl = bool(mods & self.Modifier.CTRL)
        if key == K.F5:
            self._save_spawn()
        elif key == K.F7:
            self._goto_spawn()
        elif key == K.F12:
            import time as _t
            self._shot_path = os.path.abspath(f"annotator_{_t.strftime('%Y%m%d_%H%M%S')}.png")
        elif key == K.F6 and ctrl:
            self._row()["anchor_extra"] = ""
            self._save_questions()
            self._v5_msg = "anchor_extra cleared"
        elif key == K.F6:
            self._save_anchor(extra=shift)
        else:
            super().key_press_event(event)
            return
        event.accepted = True
        self.redraw()


def main():
    import argparse
    from habitat_sim.utils.settings import default_sim_settings
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions-csv", required=True)
    parser.add_argument("--poses-csv", default="", help="optional scene_floor spawn file (older question files)")
    parser.add_argument("--hm3d-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset", required=True)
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
    if args.poses_csv and not os.path.exists(args.poses_csv):
        with open(args.poses_csv, "w", newline="") as f:
            csv.writer(f).writerow(POSE_FIELDS)
    s = dict(default_sim_settings)
    s.update(scene_dataset_config_file=args.dataset, enable_physics=not args.disable_physics,
             use_default_lighting=args.use_default_lighting, enable_batch_renderer=False, num_environments=1,
             composite_files=None, window_width=args.width, window_height=args.height,
             default_agent_navmesh=False, enable_hbao=False)
    v = MSPSuperquadricAnnotatorV5(sim_settings=s, questions_csv=args.questions_csv, poses_csv=args.poses_csv,
                                   hm3d_root=args.hm3d_root, split=args.split, param_file=args.param_file,
                                   start_index=args.start_index)
    v.exec()


if __name__ == "__main__":
    main()
