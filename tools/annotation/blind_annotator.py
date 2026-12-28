#!/usr/bin/env python3
"""
Blind re-annotation for inter-annotator agreement and the human baseline (MAPG-Bench).

Run on a question file made by make_blind_set.py (anchor and goal columns removed), so nothing of the original
label can leak:
  * no anchor is pre-loaded: you pick it yourself (hover + F6); the distance check measures from YOUR anchor
  * no saved goal is shown (the blind file has none)
  * the spawn is fixed: F5 is disabled, you start at the robot's spawn pose (F7 returns there)
  * robot view: free flight (G) is locked until you have saved an anchor for this query, so you explore on foot
    as the robot does; after that you may fly to place the marker precisely
Every save also records ann_annotator (MAPG_ANNOTATOR), ann_mode, ann_duration_s (from load to save),
ann_walk_m (distance walked on foot) and ann_tool=v6-blind.

Launch: tools/annotation/run_blind.sh <blind.csv> [start_row]
"""
import os
import sys
import math
import time
import logging

VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))
if VIEWER_DIR not in sys.path:
    sys.path.insert(0, VIEWER_DIR)

import mapg_annotator as v5  # noqa: E402
from habitat_sim.logging import logger  # noqa: E402


class BlindAnnotator(v5.MSPSuperquadricAnnotatorV5):
    MODE = os.environ.get("MAPG_ANNOT_MODE", "robot_view")      # robot_view | free (free = G always allowed)

    def __init__(self, *a, **k):
        self._t_load, self._walk, self._last_pos, self._anchor_saved = time.time(), 0.0, None, False
        super().__init__(*a, **k)
        if self.questions and "seen_before" not in self.questions[0]:   # refuse files that may carry the original labels
            raise SystemExit(f"[blind] {self.questions_csv} was not made by make_blind_set.py (it may contain the original labels)")

    def _load_question_into_scene(self, idx, first_time=False):
        super()._load_question_into_scene(idx, first_time)
        self._t_load, self._walk, self._last_pos = time.time(), 0.0, None
        self._anchor_saved = bool(str(self._row().get("anchor_label", "")).strip())   # resuming a half-done row
        self.god_mode = False

    def _show_saved_target(self, row):     # never show a previous goal
        return

    def _save_anchor(self, extra):
        super()._save_anchor(extra)
        if not extra and self.current_anchor is not None:
            self._anchor_saved = True

    def draw_text(self, sensor_spec):
        p = self._agent_world_pos()
        if p and not self.god_mode:
            if self._last_pos is not None:
                d = math.dist(p[:3:2], self._last_pos)
                if d < 1.0:                     # ignore teleports (F7, scene load)
                    self._walk += d
            self._last_pos = p[:3:2]
        super().draw_text(sensor_spec)

    def _submit_current_annotation(self):
        row = self._row()
        if not self._anchor_saved:
            logger.warning("[blind] save the anchor first: hover the object the query means and press F6")
            return False
        row["ann_annotator"] = os.environ.get("MAPG_ANNOTATOR", "")
        row["ann_mode"] = self.MODE
        row["ann_duration_s"] = f"{time.time() - self._t_load:.1f}"
        row["ann_walk_m"] = f"{self._walk:.2f}"
        ok = super()._submit_current_annotation()
        if ok:
            row["ann_tool"] = "v6-blind"
            self._save_questions()
        return ok

    def key_press_event(self, event):
        K = self.Key
        if event.key == K.F5:
            self._v5_msg = "spawn is fixed in blind mode (F7 goes back to it)"
            event.accepted = True; self.redraw(); return
        if event.key == K.G and self.MODE == "robot_view" and not self._anchor_saved and not self.god_mode:
            self._v5_msg = "free flight unlocks after you save the anchor (F6): explore on foot first"
            event.accepted = True; self.redraw(); return
        if event.key == K.Y:                    # Y re-captures without writing the row: route it through F6
            self._save_anchor(extra=False)
            event.accepted = True; self.redraw(); return
        super().key_press_event(event)


def main():
    import argparse
    from habitat_sim.utils.settings import default_sim_settings
    from annotator_base import DEFAULT_PARAM_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions-csv", required=True)
    ap.add_argument("--hm3d-root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--param-file", default=DEFAULT_PARAM_FILE)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    if not os.path.exists(a.param_file):
        with open(a.param_file, "w") as f:
            f.write('{"m": 2.0, "n": 2.0, "scale": 0.15}\n')
    s = dict(default_sim_settings)
    s.update(scene_dataset_config_file=a.dataset, enable_physics=True, use_default_lighting=False, enable_batch_renderer=False,
             num_environments=1, composite_files=None, window_width=a.width, window_height=a.height,
             default_agent_navmesh=False, enable_hbao=False)
    BlindAnnotator(sim_settings=s, questions_csv=a.questions_csv, poses_csv="", hm3d_root=a.hm3d_root, split=a.split,
                   param_file=a.param_file, start_index=a.start_index).exec()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
