#!/usr/bin/env python3
"""
viewer_hover_v6.py

Hover-to-label HUD + (NEW) world-space object center estimation.

What this solves:
- HM3D semantic object ids are often strings like "sofa_10" and your map builder
  tried int("sofa_10") -> fail -> map size 0.
- semantic_scene.objects AABB centers are often not in agent WORLD frame in your build.
- This file adds a robust WORLD center computed from semantic+depth by unprojecting
  a sample of pixels belonging to the hovered instance.

Core idea for WORLD center:
- mask = (semantic == sid)
- sample pixels from mask
- for each pixel: depth[y,x] -> unproject to world
- robust centroid (median + trim + mean)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import math
import re
import time

import quaternion  # pip package "numpy-quaternion"
from habitat_sim.utils.common import quat_rotate_vector
import magnum as mn
import numpy as np
from magnum.platform.glfw import Application
import habitat_sim
from habitat_sim.logging import logger
from viewer import HabitatSimInteractiveViewer


class HabitatSimInteractiveViewerHoverV7(HabitatSimInteractiveViewer):
    def __init__(self, sim_settings: Dict[str, Any]) -> None:
        sim_settings = dict(sim_settings)

        # Ensure semantic + depth sensors exist
        sim_settings["semantic_sensor"] = True
        sim_settings["depth_sensor"] = True  # REQUIRED for WORLD center estimation

        super().__init__(sim_settings)

        self.hover_enabled: bool = True
        self._hover_label: str = "Hover: (move mouse)"
        self._hover_sid: int = -1

        # sid(int) -> semantic object
        self._sem_obj_by_id: Dict[int, Any] = {}
        self._build_semantic_object_map()

        # cache for world center estimate for current hovered sid
        self._hover_center_world: Optional[mn.Vector3] = None
        self._hover_center_sid: int = -1
        # --- Annotator debug overlays (fed by annotator subclass) ---
        self.active_anchor_world: Optional[mn.Vector3] = None
        self.active_ghost_center_world: Optional[mn.Vector3] = None
        self.active_annotation_world: Optional[mn.Vector3] = None

        logger.info("[hover_v6] Hover labels enabled (HUD).")

    # -----------------------------
    # Rebuild map on scene reload
    # -----------------------------
    def reconfigure_sim(self) -> None:
        super().reconfigure_sim()
        self._build_semantic_object_map()
        # reset cached center on reconfigure
        self._hover_center_world = None
        self._hover_center_sid = -1

    def _build_semantic_object_map(self) -> None:
        """
        Build map: numeric sid -> semantic object.

        HM3D obj.id often strings like "sofa_10".
        Semantic buffer usually stores numeric suffix 10.
        """
        self._sem_obj_by_id = {}
        if self.sim is None:
            return

        scene = getattr(self.sim, "semantic_scene", None)
        objects = getattr(scene, "objects", None) if scene is not None else None
        if not objects:
            logger.warning("[hover_v6] semantic_scene.objects empty (no semantic annotations loaded).")
            return

        n_ok = 0
        for obj in objects:
            oid = getattr(obj, "id", None)
            if oid is None:
                continue

            sid_num = None

            # numeric id
            if isinstance(oid, (int, np.integer)):
                sid_num = int(oid)

            # HM3D-style string id: "sofa_10"
            elif isinstance(oid, str):
                m = re.search(r"(\d+)$", oid)
                if m:
                    sid_num = int(m.group(1))

            if sid_num is None:
                continue

            self._sem_obj_by_id[sid_num] = obj
            n_ok += 1

        logger.info(f"[hover_v6] Built semantic id→object map: {n_ok} objects (from {len(objects)} semantic objects)")

    # -----------------------------
    # Public helpers for hover info
    # -----------------------------
    def get_current_hover_sid(self) -> int:
        return int(self._hover_sid) if self._hover_sid is not None else -1

    def get_current_hover_label(self) -> str:
        return str(self._hover_label)

    # -----------------------------
    # Read semantic + depth frames
    # -----------------------------
    def _get_semantic_frame(self) -> Optional[np.ndarray]:
        if self.sim is None:
            return None
        obs = self.sim.get_sensor_observations()
        if not isinstance(obs, dict):
            return None
        if "semantic_sensor" in obs:
            return obs["semantic_sensor"]
        if "semantic" in obs:
            return obs["semantic"]
        if "sem" in obs:
            return obs["sem"]
        return None

    def _get_depth_frame(self) -> Optional[np.ndarray]:
        if self.sim is None:
            return None
        obs = self.sim.get_sensor_observations()
        if not isinstance(obs, dict):
            return None
        if "depth_sensor" in obs:
            return obs["depth_sensor"]
        if "depth" in obs:
            return obs["depth"]
        return None

    def _semantic_at_pixel(self, px: mn.Vector2i) -> Optional[int]:
        sem = self._get_semantic_frame()
        if sem is None:
            return None

        h, w = sem.shape[0], sem.shape[1]
        x, y = int(px.x), int(px.y)
        if x < 0 or y < 0 or x >= w or y >= h:
            return None

        v = sem[y, x]
        if isinstance(v, np.ndarray):
            v = v.item() if v.size == 1 else v.flat[0]
        try:
            return int(v)
        except Exception:
            return None

    # -----------------------------
    # Convert semantic id → label
    # -----------------------------
    def _cat_name(self, cat: Any) -> str:
        if cat is None:
            return ""
        n = getattr(cat, "name", None)
        if callable(n):
            try:
                return str(n())
            except Exception:
                return ""
        if isinstance(n, str):
            return n
        return str(cat)

    def _sid_to_label(self, sid: int) -> str:
        if sid is None or sid <= 0:
            return "None"

        # Strategy 1: sid matches numeric suffix of obj.id ("sofa_10" -> 10)
        obj = self._sem_obj_by_id.get(int(sid), None)
        if obj is not None:
            cat = getattr(obj, "category", None)
            cat_name = self._cat_name(cat) or "object"
            oid = getattr(obj, "id", sid)
            return f"{cat_name}  (obj.id={oid}, sid={sid})"

        scene = getattr(self.sim, "semantic_scene", None)
        objects = getattr(scene, "objects", None) if scene is not None else None

        # Strategy 2: sid is an index into objects list
        if objects and 0 <= sid < len(objects):
            obj2 = objects[sid]
            cat = getattr(obj2, "category", None)
            cat_name = self._cat_name(cat) or "object"
            oid = getattr(obj2, "id", sid)
            return f"{cat_name}  (obj.id={oid}, sid={sid})"

        # Strategy 3: sid is a category index (rare)
        cats = getattr(scene, "categories", None) if scene is not None else None
        if cats and 0 <= sid < len(cats):
            return f"{self._cat_name(cats[sid])}  (category_id={sid})"

        return f"(unmapped sid={sid})"

    # -----------------------------
    # Agent position for HUD
    # -----------------------------
    def _agent_world_pos(self):
        try:
            node = self.default_agent.scene_node
            p = node.absolute_translation
            x, y, z = float(p.x), float(p.y), float(p.z)
        except Exception:
            return None

        try:
            ag = self.sim.get_agent(0)
            st = ag.get_state()
            r = st.rotation

            if isinstance(r, quaternion.quaternion):
                q = r
            else:
                # Habitat-Sim uses [x, y, z, w] for list/np arrays
                rx, ry, rz, rw = [float(v) for v in r]
                q = quaternion.quaternion(rw, rx, ry, rz)

            fwd = quat_rotate_vector(q, np.array([0.0, 0.0, -1.0], dtype=np.float32))
            yaw_rad = math.atan2(float(fwd[0]), -float(fwd[2]))
        except Exception as e:
            logger.exception(f"[hover_v6] yaw failed: {e}")
            yaw_rad = None

        return x, y, z, yaw_rad

    def draw_text(self, sensor_spec) -> None:
        mn.gl.Renderer.enable(mn.gl.Renderer.Feature.BLENDING)
        mn.gl.Renderer.set_blend_function(
            mn.gl.Renderer.BlendFunction.ONE,
            mn.gl.Renderer.BlendFunction.ONE_MINUS_SOURCE_ALPHA,
        )

        self.shader.bind_vector_texture(self.glyph_cache.texture)
        self.shader.transformation_projection_matrix = self.window_text_transform
        self.shader.color = [1.0, 1.0, 1.0]

        pos_data = self._agent_world_pos()

        if pos_data:
            x, y, z, yaw = pos_data
            if yaw is None:
                pos_str = f"Agent XYZ: ({x:.2f}, {y:.2f}, {z:.2f}) | Yaw: n/a"
            else:
                yaw_init_convention = -yaw
                yaw_deg = math.degrees(yaw_init_convention)
                pos_str = (
                    f"Agent XYZ: ({x:.2f}, {y:.2f}, {z:.2f}) | "
                    f"Yaw(init): {yaw_init_convention:.3f} rad ({yaw_deg:+.1f}°)"
                )
        else:
            pos_str = "Agent XYZ: (n/a)"

        # If we have a world center cached, show it (nice debug)
        c = self._hover_center_world
        if c is not None:
            center_str = f"Center(WORLD): ({c.x:.2f}, {c.y:.2f}, {c.z:.2f})"
        else:
            center_str = "Center(WORLD): (n/a)"

        # --- live anchor->ghost distance (fed by annotator subclass) ---
        dist_str = "Anchor→Ghost: (n/a)"
        try:
            if (self.active_anchor_world is not None) and (self.active_ghost_center_world is not None):
                d = (self.active_ghost_center_world - self.active_anchor_world).length()
                dist_str = f"Anchor→Ghost: {float(d):.3f} m"
        except Exception:
            pass

        # --- optional: anchor->placed distance (after user places annotation) ---
        placed_str = "Anchor→Placed: (n/a)"
        try:
            if (self.active_anchor_world is not None) and (self.active_annotation_world is not None):
                d2 = (self.active_annotation_world - self.active_anchor_world).length()
                placed_str = f"Anchor→Placed: {float(d2):.3f} m"
        except Exception:
            pass

        self.window_text.render(
            f"{self.fps} FPS\n"
            f"Mouse Interaction: {'LOOK' if self.mouse_interaction.value == 0 else 'GRAB'}\n"
            f"{pos_str}\n"
            f"{self._hover_label}\n"
            f"{center_str}\n"
            f"{dist_str}\n"
            f"{placed_str}"
        )
        self.shader.draw(self.window_text.mesh)
        mn.gl.Renderer.disable(mn.gl.Renderer.Feature.BLENDING)

    # -----------------------------
    # WORLD center estimation (semantic + depth)
    # -----------------------------
    def _infer_intrinsics_from_frames(self, W: int, H: int) -> Tuple[float, float, float, float]:
        """
        Best-effort pinhole intrinsics from frame size + HFOV.
        fx, fy, cx, cy
        """
        hfov = float(np.deg2rad(90.0))
        try:
            if hasattr(self, "render_camera") and hasattr(self.render_camera, "hfov"):
                hfov = float(self.render_camera.hfov)
        except Exception:
            pass

        fx = (W * 0.5) / max(np.tan(hfov * 0.5), 1e-8)
        fy = fx
        cx = (W - 1) * 0.5
        cy = (H - 1) * 0.5
        return fx, fy, cx, cy

    def _pixel_depth_to_world(self, x: int, y: int, depth_m: float, fx: float, fy: float, cx: float, cy: float) -> Optional[mn.Vector3]:
        """
        Unproject pixel with depth -> WORLD using camera node transform.
        Camera convention: -Z forward, +X right, +Y up.
        """
        if depth_m <= 0.0 or (not np.isfinite(depth_m)):
            return None

        z = float(depth_m)
        X = (float(x) - cx) * z / fx
        Y = -(float(y) - cy) * z / fy
        cam_p = mn.Vector3(float(X), float(Y), float(-z))

        try:
            cam_node = self.render_camera.render_camera.node
            Twc = cam_node.absolute_transformation()
            return Twc.transform_point(cam_p)
        except Exception:
            return None

    # def estimate_object_center_world(
    #     self,
    #     sid: int,
    #     max_samples: int = 1600,
    #     min_samples: int = 140,
    #     depth_min: float = 0.1,
    #     depth_max: float = 25.0,
    # ) -> Optional[mn.Vector3]:
    #     """
    #     Robust WORLD center estimate for object sid.

    #     This is centroid of visible surface points (instance mask pixels unprojected).
    #     """
    #     sid = int(sid)

    #     sem = self._get_semantic_frame()
    #     dep = self._get_depth_frame()
    #     if sem is None or dep is None:
    #         return None

    #     # dep may be (H,W,1)
    #     if dep.ndim == 3 and dep.shape[-1] == 1:
    #         dep = dep[..., 0]

    #     H, W = int(sem.shape[0]), int(sem.shape[1])
    #     if dep.shape[0] != H or dep.shape[1] != W:
    #         return None

    #     mask = (sem == sid)
    #     ys, xs = np.where(mask)
    #     if xs.size == 0:
    #         return None

    #     n = xs.size
    #     k = min(max_samples, n)
    #     idx = np.random.choice(n, size=k, replace=False)

    #     fx, fy, cx, cy = self._infer_intrinsics_from_frames(W, H)

    #     pts = []
    #     for j in idx:
    #         x = int(xs[j])
    #         y = int(ys[j])
    #         d = float(dep[y, x])

    #         if (not np.isfinite(d)) or d < depth_min or d > depth_max:
    #             continue

    #         wp = self._pixel_depth_to_world(x, y, d, fx, fy, cx, cy)
    #         if wp is not None:
    #             pts.append([float(wp.x), float(wp.y), float(wp.z)])

    #     if len(pts) < min_samples:
    #         return None

    #     P = np.asarray(pts, dtype=np.float32)

    #     # robust: median -> trim -> mean
    #     med = np.median(P, axis=0)
    #     dist = np.linalg.norm(P - med[None, :], axis=1)
    #     thr = np.percentile(dist, 75.0)
    #     P2 = P[dist <= thr] if np.any(dist <= thr) else P
    #     c = np.mean(P2, axis=0)

    #     return mn.Vector3(float(c[0]), float(c[1]), float(c[2]))
    def estimate_object_center_world(
        self,
        sid: int,
        max_samples: int = 1600,
        min_samples: int = 140,
        depth_min: float = 0.1,
        depth_max: float = 25.0,
        debug_depth: bool = False,
        debug_max_logs: int = 12,
    ) -> Optional[mn.Vector3]:
        """
        Robust WORLD center estimate for object sid.

        Uses semantic instance mask + depth -> unproject to world.

        NOTE (confirmed by your DEPTH TEST):
        Habitat depth sensor here behaves like camera-Z depth (distance along camera forward),
        so we convert to ray distance via:
            ray_dist = z_depth / dot(ray_dir, cam_forward)
        """
        sid = int(sid)

        sem = self._get_semantic_frame()
        dep = self._get_depth_frame()
        if sem is None or dep is None:
            return None

        # dep may be (H,W,1)
        if dep.ndim == 3 and dep.shape[-1] == 1:
            dep = dep[..., 0]

        H, W = int(sem.shape[0]), int(sem.shape[1])
        if dep.shape[0] != H or dep.shape[1] != W:
            return None

        mask = (sem == sid)
        ys, xs = np.where(mask)
        if xs.size == 0:
            return None

        # Grab camera once
        try:
            rc = self.render_camera.render_camera
            cam_node = rc.node
            cam_pos = cam_node.absolute_translation

            cam_T = cam_node.absolute_transformation()
            cam_fwd = cam_T.transform_vector(mn.Vector3(0.0, 0.0, -1.0))
            if cam_fwd.length() > 1e-6:
                cam_fwd = cam_fwd.normalized()
            else:
                cam_fwd = mn.Vector3(0.0, 0.0, -1.0)
        except Exception:
            return None

        n = xs.size
        k = min(max_samples, n)
        idx = np.random.choice(n, size=k, replace=False)

        pts = []
        log_ct = 0

        for j in idx:
            x = int(xs[j])
            y = int(ys[j])
            d = float(dep[y, x])

            if (not np.isfinite(d)) or d < depth_min or d > depth_max:
                continue

            ray = rc.unproject(mn.Vector2i(x, y))

            # IMPORTANT: use mn.math.dot (Vector3.dot is not a binary dot in your binding)
            dotv = float(mn.math.dot(ray.direction, cam_fwd))
            if dotv < 1e-6:
                continue

            ray_dist = d / dotv
            wp = cam_pos + ray.direction * ray_dist
            pts.append([float(wp.x), float(wp.y), float(wp.z)])

            if debug_depth and log_ct < debug_max_logs:
                try:
                    wp_raydist = cam_pos + ray.direction * d
                    wp_zdepth = wp

                    hit = self.sim.cast_ray(ray=ray)
                    if hit.has_hits():
                        hp = hit.hits[0].point
                        err_ray = (hp - wp_raydist).length()
                        err_z = (hp - wp_zdepth).length()
                        logger.info(
                            f"[DEPTH TEST] sid={sid} d={d:.3f} dot={dotv:.3f} "
                            f"err(ray)={err_ray:.3f} err(z)={err_z:.3f}"
                        )
                        log_ct += 1
                except Exception as e:
                    logger.warning(f"[DEPTH TEST] failed: {e}")
                    log_ct += 1

        if len(pts) < min_samples:
            return None

        P = np.asarray(pts, dtype=np.float32)

        # robust: median -> trim -> mean
        med = np.median(P, axis=0)
        dist = np.linalg.norm(P - med[None, :], axis=1)
        thr = np.percentile(dist, 75.0)
        P2 = P[dist <= thr] if np.any(dist <= thr) else P
        c = np.mean(P2, axis=0)

        return mn.Vector3(float(c[0]), float(c[1]), float(c[2]))


    def get_current_hover_world_center(self) -> Optional[mn.Vector3]:
        """
        Cached WORLD center estimate for current hover sid.
        Recomputed only when sid changes.
        """
        sid = self.get_current_hover_sid()
        if sid <= 0:
            self._hover_center_world = None
            self._hover_center_sid = -1
            return None

        if sid != self._hover_center_sid:
            self._hover_center_sid = sid
            self._hover_center_world = self.estimate_object_center_world(sid)

        return self._hover_center_world

    # -----------------------------
    # Debug helper to print all sids in current semantic frame
    # -----------------------------
    def _dbg_get_active_render_camera(self):
        # This is the camera used by the viewer for rendering + unproject
        try:
            return self.render_camera.render_camera
        except Exception:
            return None

    def _dbg_get_frames(self):
        sem = self._get_semantic_frame()
        dep = self._get_depth_frame()
        if dep is not None and dep.ndim == 3 and dep.shape[-1] == 1:
            dep = dep[..., 0]
        return sem, dep

    def _dbg_world_from_depth_intrinsics(self, x, y, d):
        sem, dep = self._dbg_get_frames()
        if sem is None or dep is None:
            return None
        H, W = dep.shape[:2]
        fx, fy, cx, cy = self._infer_intrinsics_from_frames(W, H)
        return self._pixel_depth_to_world(x, y, float(d), fx, fy, cx, cy)

    def _dbg_world_from_depth_unproject_ray(self, x, y, d):
        """
        Convert depth pixel to world using Habitat unproject ray.

        IMPORTANT:
        Your depth here behaves like camera-Z depth (along camera forward),
        not ray distance. So convert:
            ray_dist = z_depth / dot(ray_dir, cam_forward)
        """
        rc = self._dbg_get_active_render_camera()
        if rc is None:
            return None
        try:
            px = mn.Vector2i(int(x), int(y))
            ray = rc.unproject(px)  # habitat_sim.geo.Ray (origin at camera)
            cam_node = rc.node
            cam_pos = cam_node.absolute_translation

            cam_T = cam_node.absolute_transformation()
            cam_fwd = cam_T.transform_vector(mn.Vector3(0.0, 0.0, -1.0))
            if cam_fwd.length() > 1e-6:
                cam_fwd = cam_fwd.normalized()
            else:
                cam_fwd = mn.Vector3(0.0, 0.0, -1.0)

            # Use mn.math.dot (Vector3.dot is unary in your binding)
            dotv = float(mn.math.dot(ray.direction, cam_fwd))
            if dotv < 1e-6:
                return None

            ray_dist = float(d) / dotv
            return cam_pos + ray.direction * ray_dist
        except Exception:
            return None

    def _dbg_raycast(self, x, y):
        rc = self._dbg_get_active_render_camera()
        if rc is None:
            return None
        try:
            px = mn.Vector2i(int(x), int(y))
            ray = rc.unproject(px)
            hits = self.sim.cast_ray(ray)
            if hits.has_hits():
                h0 = hits.hits[0]
                return h0
            return None
        except Exception:
            return None

    def debug_compare_pixel_world(self, x: int, y: int) -> None:
        """
        Print a detailed comparison for ONE pixel:
        - sid at pixel
        - depth at pixel
        - raycast hitpoint (world)
        - depth->world via intrinsics
        - depth->world via camera.unproject ray
        - pairwise distances
        """
        sem, dep = self._dbg_get_frames()
        rc = self._dbg_get_active_render_camera()

        logger.info("========== [DBG PIXEL WORLD] ==========")
        logger.info(f"timestamp={time.time():.6f}")

        if sem is None or dep is None or rc is None:
            logger.info(f"missing sem/dep/rc: sem={sem is not None} dep={dep is not None} rc={rc is not None}")
            return

        H, W = dep.shape[:2]
        if not (0 <= x < W and 0 <= y < H):
            logger.info(f"pixel out of bounds: (x,y)=({x},{y}) for (W,H)=({W},{H})")
            return

        sid = int(sem[y, x])
        d = float(dep[y, x])

        # HFOV / spec info
        try:
            spec = self.render_camera.specification()
            hfov_spec = getattr(spec, "hfov", None)
            logger.info(f"spec.hfov={hfov_spec}")
            logger.info(f"spec.resolution={getattr(spec,'resolution',None)} uuid={getattr(spec,'uuid',None)}")
        except Exception as e:
            logger.info(f"could not read render_camera.specification(): {e}")

        logger.info(f"frame (W,H)=({W},{H})  pixel=(x={x}, y={y})  sid={sid}  depth={d:.6f}")

        # points
        hit = self._dbg_raycast(x, y)
        p_hit = None
        if hit is not None:
            p_hit = hit.point
            logger.info(f"raycast HIT: object_id={hit.object_id}  point=({p_hit.x:.4f},{p_hit.y:.4f},{p_hit.z:.4f})  dist={hit.ray_distance:.4f}")
        else:
            logger.info("raycast HIT: None")

        p_i = self._dbg_world_from_depth_intrinsics(x, y, d)
        if p_i is not None:
            logger.info(f"depth->world (intrinsics): ({p_i.x:.4f},{p_i.y:.4f},{p_i.z:.4f})")
        else:
            logger.info("depth->world (intrinsics): None")

        p_u = self._dbg_world_from_depth_unproject_ray(x, y, d)
        if p_u is not None:
            logger.info(f"depth->world (unproject ray): ({p_u.x:.4f},{p_u.y:.4f},{p_u.z:.4f})")
        else:
            logger.info("depth->world (unproject ray): None")

        # distances
        def dist(a, b):
            if a is None or b is None:
                return None
            dx = float(a.x - b.x)
            dy = float(a.y - b.y)
            dz = float(a.z - b.z)
            return math.sqrt(dx*dx + dy*dy + dz*dz)

        if p_hit is not None:
            logger.info(f"dist(hit, intrinsics)={dist(p_hit, p_i)}")
            logger.info(f"dist(hit, unproject) ={dist(p_hit, p_u)}")
        logger.info(f"dist(intrinsics, unproject)={dist(p_i, p_u)}")
        logger.info("=======================================")

    def key_press_event(self, event):
        # Let parent handle normal keys first if it has logic
        try:
            super().key_press_event(event)
        except Exception:
            pass

        K = self.Key
        if event.key == K.F9:
            # use current mouse pos (last known) if available
            try:
                px = self.previous_mouse_point
                if px is None:
                    logger.info("[DBG] No previous_mouse_point yet. Move mouse first.")
                    return
                self.debug_compare_pixel_world(int(px.x), int(px.y))
            except Exception as e:
                logger.info(f"[DBG] failed: {e}")

            event.accepted = True
            self.redraw()
            return









    # -----------------------------
    # Update hover on mouse move
    # -----------------------------
    def pointer_move_event(self, event: Application.PointerMoveEvent) -> None:
        super().pointer_move_event(event)

        if not self.hover_enabled:
            return

        px = self.get_mouse_position(event.position)
        sid = self._semantic_at_pixel(px)

        if sid is None:
            self._hover_label = "Hover: (no semantic frame)"
            self._hover_sid = -1
            self._hover_center_world = None
            self._hover_center_sid = -1
            return

        sid = int(sid)

        if sid != self._hover_sid:
            self._hover_sid = sid
            self._hover_label = f"Hover: {self._sid_to_label(sid)}"

            # refresh cached WORLD center for this new sid
            _ = self.get_current_hover_world_center()