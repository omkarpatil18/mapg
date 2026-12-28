"""Spawn pose of a benchmark episode.

The MAPG-Bench release stores the spawn in every question row (columns init_x, init_y, init_z, init_angle; angle in
radians about +Y, i.e. rotation = quat_from_angle_axis(init_angle, +Y)). Older question files keep spawns in a separate
pose CSV keyed by scene_floor = "<scene>_<floor>"; that lookup is used when a row has no spawn of its own."""
import numpy as np


def has_row_spawn(q) -> bool:
    return all(str(q.get(k, "") or "").strip() != "" for k in ("init_x", "init_y", "init_z", "init_angle"))


def spawn_for(q, init_pose_data, scene_floor):
    """-> {"init_pts": float32[3], "init_angle": float} for question row q."""
    if has_row_spawn(q):
        return {"init_pts": np.array([float(q["init_x"]), float(q["init_y"]), float(q["init_z"])], dtype=np.float32),
                "init_angle": float(q["init_angle"])}
    return init_pose_data[scene_floor]
