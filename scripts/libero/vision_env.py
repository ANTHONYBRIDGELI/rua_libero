#!/usr/bin/env python3
"""非特权视觉控制环境：只向策略暴露 RGB 相机 + 机器人本体状态。

策略（student）观测仅包含：
* ``agentview`` / ``eye_in_hand`` 两路 RGB 图像（256x256 uint8）
* 9 个机器人关节位置（7 臂 + 2 指）与速度
* 由关节编码器 FK 得到的 TCP 位置与夹爪开度（本体状态，不含场景真值）

不向策略暴露任何物体位姿、目标区域、夹具关节、success 标志等特权信息；
``env.check_success()`` 只在评测循环内部用于判定 episode 结果/教师诊断。

动作空间（低层相对笛卡尔原语）：
* ``move_ee(dx, dy, dz)``：相对当前 TCP 在世界系平移，保持顶抓姿态；
* ``set_gripper("open"|"close"|0..1)``：开合夹爪。
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.genesis.common import ROOT, to_numpy
from scripts.libero.env import (
    GRIPPER_OPEN,
    RX_PI,
    LiberoEnv,
    top_down_R,
)

DEFAULT_CONFIG = ROOT / "scripts" / "config" / "libero_vision_tasks.yaml"
MAX_MOVE_M = 0.25
RELEASE_WIDTH_THRESHOLD = 0.036  # 单指开度 >= 0.036m 视为已松开（总开口 ~0.072m+）


def _json_round(x, nd=4):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        return round(float(x), nd)
    if isinstance(x, (list, tuple)):
        return [_json_round(v, nd) for v in x]
    if isinstance(x, dict):
        return {str(k): _json_round(v, nd) for k, v in x.items()}
    return x


def encode_png_data_url(rgb: np.ndarray) -> str:
    """uint8 RGB -> data:image/png;base64,..."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def parse_gripper_state(state) -> float:
    """返回夹爪目标张开比例 0(闭合)..1(全开)。"""
    if isinstance(state, bool):
        return 1.0 if state else 0.0
    if isinstance(state, str):
        s = state.strip().lower()
        if s in ("open", "release", "1"):
            return 1.0
        if s in ("close", "closed", "grasp", "0"):
            return 0.0
        try:
            return float(np.clip(float(s), 0.0, 1.0))
        except ValueError as exc:
            raise ValueError(f"unknown gripper state {state!r}") from exc
    if isinstance(state, (int, float, np.integer, np.floating)):
        v = float(state)
        if not np.isfinite(v):
            raise ValueError("gripper state is not finite")
        return float(np.clip(v, 0.0, 1.0))
    raise ValueError(f"unknown gripper state {state!r}")


class LiberoVisionEnv:
    """面向视觉闭环策略的 LIBERO 环境包装（非特权观测）。"""

    def __init__(
        self,
        task_id: str,
        demo_name: str = "demo_0",
        *,
        res: int = 256,
        gpu_index: int = 0,
        min_free_gb: float = 2.0,
        tasks_yaml: str | Path | None = None,
        record_frames: bool = False,
        frame_interval: float = 0.05,
        overlay_crosshair: bool = False,
    ):
        self.task_id = str(task_id)
        self.demo_name = str(demo_name)
        self.res = int(res)
        self.tasks_yaml = str(tasks_yaml) if tasks_yaml is not None else str(DEFAULT_CONFIG)
        self.record_frames = bool(record_frames)
        self.frame_interval = float(frame_interval)
        self.overlay_crosshair = bool(overlay_crosshair)
        suite = str(task_id).split("__")[0]
        # 静态场景支撑面高度（可由现实场景标定得到）：LIBERO-Object 为地面 z=0
        self.support_plane_z = 0.0 if suite == "libero_object" else 0.90
        self.env = LiberoEnv(
            self.task_id,
            self.demo_name,
            res=self.res,
            reset_frame=0,
            gpu_index=gpu_index,
            min_free_gb=min_free_gb,
            tasks_yaml=self.tasks_yaml,
        )
        self.instruction = str(self.env.data.spec.get("instruction", ""))
        self.frame_records: list[dict] = []
        self._frames_enabled = False
        self._next_frame_t = 0.0
        self.env.frame_callback = self._on_control_step
        self.images: dict[str, np.ndarray] = {}
        self.reset()

    # ------------------------------------------------------------------
    def _on_control_step(self, _env) -> None:
        if not self._frames_enabled or not self.record_frames:
            return
        t = float(self.env.sim_time)
        if t + 1e-9 >= self._next_frame_t:
            self.frame_records.append(
                {
                    "sim_time": float(round(t, 6)),
                    "wall_time": float(time.time()),
                    "agentview": self.env.render("agentview").copy(),
                }
            )
            self._next_frame_t += self.frame_interval
            if self._next_frame_t <= t:
                self._next_frame_t = t + self.frame_interval

    def reset(self) -> dict:
        env = self.env
        env.frame_callback = None
        env.record_enabled = False
        env.reset(reset_frame=0)
        # 复位时张开夹爪并 settle；settle 不计入任务仿真时间
        q_hold = env.get_arm_q().copy()
        env._last_cmd_arm = q_hold.copy()
        n_settle = max(1, int(round(0.4 / env.control_dt)))
        for _ in range(n_settle):
            env._control_step(q_hold, GRIPPER_OPEN)
        env.sim_time = 0.0
        env.control_steps = 0
        self.frame_records = []
        self._frames_enabled = self.record_frames
        self._next_frame_t = 0.0
        env.frame_callback = self._on_control_step
        if self.record_frames:
            self._on_control_step(env)
        self.images = {}
        return self.get_observation()

    # ------------------------------------------------------------------
    # 非特权观测
    # ------------------------------------------------------------------
    def _joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        env = self.env
        q_arm = env.get_arm_q()
        q_fin = env.get_finger_q()
        q_pos = np.r_[q_arm, q_fin].astype(np.float64)
        try:
            v_arm = np.asarray(
                to_numpy(env.robot.get_dofs_velocity(dofs_idx_local=env.arm_dofs))
            ).reshape(-1)[:7]
            v_fin = np.asarray(
                to_numpy(env.robot.get_dofs_velocity(dofs_idx_local=env.finger_dofs))
            ).reshape(-1)[:2]
            q_vel = np.r_[v_arm, v_fin].astype(np.float64)
        except Exception:  # noqa: BLE001
            q_vel = np.zeros(9, dtype=np.float64)
        return q_pos, q_vel

    def _camera_projection(self, world_point: np.ndarray) -> dict[str, tuple[float, float] | None]:
        """把世界坐标点投影到 agentview / eye_in_hand 图像像素坐标。

        仅使用机器人关节 FK 得到的相机位姿与静态相机标定（非特权）。
        """
        out: dict[str, tuple[float, float] | None] = {"agentview": None, "eye_in_hand": None}
        try:
            env = self.env
            data = env.data
            qfull = data.qpos_from_row(env.reset_frame).copy()
            qfull[data.arm_qadr] = env.get_arm_q()
            h, w = self.res, self.res
            cam_defs = data.cameras or {}
            for key, cam_name, default_fovy in (
                ("agentview", "agentview", 45.0),
                ("eye_in_hand", "robot0_eye_in_hand", 75.0),
            ):
                try:
                    T = data.camera_world_pose(qfull, cam_name)
                except Exception:  # noqa: BLE001
                    continue
                R = T[:3, :3]
                t = T[:3, 3]
                pc = R.T @ (np.asarray(world_point, dtype=np.float64) - t)
                depth = float(-pc[2])
                if depth <= 1e-5:
                    continue
                fovy = float((cam_defs.get(cam_name) or {}).get("fovy", default_fovy))
                f = h / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
                u = w / 2.0 + f * float(pc[0]) / depth
                v = h / 2.0 - f * float(pc[1]) / depth
                if -w <= u <= 2 * w and -h <= v <= 2 * h:
                    out[key] = (u, v)
        except Exception:  # noqa: BLE001
            pass
        return out

    @staticmethod
    def _draw_crosshair(img: np.ndarray, uv: tuple[float, float] | None, arm: int = 9) -> np.ndarray:
        if uv is None:
            return img
        try:
            from PIL import Image, ImageDraw

            im = Image.fromarray(np.asarray(img, dtype=np.uint8).copy())
            dr = ImageDraw.Draw(im)
            u, v = float(uv[0]), float(uv[1])
            # 黑描边 + 亮绿准星，保证在明/暗物体上都清晰
            for col, width in (((0, 0, 0), 3), ((0, 255, 0), 1)):
                dr.line((u - arm, v, u + arm, v), fill=col, width=width)
                dr.line((u, v - arm, u, v + arm), fill=col, width=width)
            dr.ellipse((u - 4, v - 4, u + 4, v + 4), outline=(0, 0, 0), width=2)
            dr.ellipse((u - 3, v - 3, u + 3, v + 3), outline=(0, 255, 0), width=1)
            return np.asarray(im, dtype=np.uint8)
        except Exception:  # noqa: BLE001
            return img

    def get_observation(self) -> dict:
        """返回当前非特权观测（图像 + joints pos/vel + TCP 本体位姿）。"""
        env = self.env
        img_a = env.render("agentview")
        img_w = env.render("eye_in_hand")
        q_pos, q_vel = self._joint_state()
        eef_pos, _ = env.get_eef_pose()
        width = env.get_gripper_width()
        if self.overlay_crosshair:
            # 准星标记 TCP 竖直轴与支撑面（地面/桌面）的交点：
            # 在任意高度都能无透视视差地对准物体的落地投影中心/容器中心。
            support_pt = np.array([eef_pos[0], eef_pos[1], self.support_plane_z], dtype=np.float64)
            projs = self._camera_projection(support_pt)
            img_a = self._draw_crosshair(img_a, projs.get("agentview"), arm=8)
            img_w = self._draw_crosshair(img_w, projs.get("eye_in_hand"), arm=10)
        obs = {
            "instruction": self.instruction,
            "agentview": img_a,
            "eye_in_hand": img_w,
            "joint_pos": q_pos,
            "joint_vel": q_vel,
            "tcp_pos": eef_pos.astype(np.float64),
            "gripper_opening_m": float(2.0 * width),
            "sim_time_s": float(env.sim_time),
            "overlay_crosshair": bool(self.overlay_crosshair),
            "support_plane_z": float(self.support_plane_z),
        }
        self.images = {"agentview": img_a, "eye_in_hand": img_w}
        return obs

    @staticmethod
    def observation_text(obs: dict, *, turn: int = 0) -> str:
        qp = _json_round(obs["joint_pos"].tolist(), 4)
        qv = _json_round(obs["joint_vel"].tolist(), 4)
        lines = [
            f"Observation at turn {int(turn)} (sim_time_s={obs['sim_time_s']:.2f}):",
            "Robot proprioception (world frame, meters; top-down gripper):",
            f"  tcp_pos: {_json_round(obs['tcp_pos'].tolist(), 4)}",
            f"  gripper_opening_m: {_json_round(obs['gripper_opening_m'], 4)}",
            "  joint_pos [robot0_joint1..7, gripper0_finger_joint1, gripper0_finger_joint2]:",
            f"    {qp}",
            "  joint_vel [same order, rad/s or m/s]:",
            f"    {qv}",
            "Images attached in order: (1) AGENTVIEW - fixed scene camera; (2) EYE_IN_HAND - wrist camera.",
        ]
        if obs.get("overlay_crosshair"):
            support_z = float(obs.get("support_plane_z", 0.0))
            lines.append(
                "A bright green/black crosshair is drawn on each image at the projection of the point on the "
                f"support surface (z={support_z:.2f} m) directly beneath the current TCP (gripper vertical axis), "
                "computed only from robot FK + static camera calibration. It is NOT the TCP itself: its wrist-image "
                "position moves toward the TCP pixel as the gripper lowers. Align the object's floor footprint center "
                "(or the basket's center) with this crosshair to put the TCP directly above that point at any height."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 按需深度查询（腕部深度相机 -> 夹爪局部高度矩阵）
    # ------------------------------------------------------------------
    def _wrist_camera_pose(self) -> np.ndarray:
        """由当前关节角 FK 得到与腕部 RGB/深度相机同视角的 4x4 相机位姿。"""
        env = self.env
        data = env.data
        qfull = data.qpos_from_row(env.reset_frame).copy()
        qfull[data.arm_qadr] = env.get_arm_q()
        T = data.camera_world_pose(qfull, "robot0_eye_in_hand")
        return np.asarray(T, dtype=np.float64)

    def sense_depth(
        self,
        *,
        n_cells: int = 9,
        half_extent_m: float = 0.12,
    ) -> dict:
        """按需读取腕部深度相机，返回夹爪下方局部区域的高度矩阵（非特权传感器信息）。

        矩阵定义：
        * 以 TCP 的水平位置为中心，覆盖 world x/y ∈ [-half_extent, +half_extent]；
        * 行方向对应 world +x（在腕部图像中向上），从 +half_extent 到 -half_extent；
        * 列方向对应 world +y（在腕部图像中向左），从 +half_extent 到 -half_extent；
        * 单元格值 = TCP_z - surface_z（米，正数表示表面在 TCP 下方；负数表示表面高于 TCP，
          例如高瓶顶部高于指尖平面）；null 表示该格不在深度相机视野内。
        """
        try:
            depth = np.asarray(self.env.render_depth("eye_in_hand"), dtype=np.float32)
            if depth.ndim != 2 or depth.size == 0:
                return {"ok": False, "error": "empty depth image"}
            h, w = depth.shape
            env = self.env
            eef_pos, _ = env.get_eef_pose()
            T = self._wrist_camera_pose()
            R, t = T[:3, :3], T[:3, 3]
            fovy = float(
                ((env.data.cameras or {}).get("robot0_eye_in_hand") or {}).get("fovy", 75.0)
            )
            f = h / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            d = depth.astype(np.float64)
            x_cam = (uu - cx) / f * d
            y_cam = -(vv - cy) / f * d
            z_cam = -d
            p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1).reshape(-1, 3)
            p_world = p_cam @ R.T + t
            rel = p_world - np.asarray(eef_pos, dtype=np.float64).reshape(1, 3)
            rx, ry, rz = rel[:, 0], rel[:, 1], rel[:, 2]
            n = int(n_cells)
            offs = np.linspace(-float(half_extent_m), float(half_extent_m), n)
            step = float(offs[1] - offs[0]) if n > 1 else 2.0 * float(half_extent_m)
            rad = step * 0.62
            grid_x = offs[::-1]  # top row = +x (up in wrist image)
            grid_y = offs[::-1]  # left col = +y (left in wrist image)
            mat: list[list[float | None]] = []
            heights = -rz  # TCP_z - surface_z
            for gx in grid_x:
                row: list[float | None] = []
                mask_x = np.abs(rx - gx) <= rad
                for gy in grid_y:
                    m = mask_x & (np.abs(ry - gy) <= rad)
                    vals = heights[m]
                    if vals.size == 0:
                        row.append(None)
                    else:
                        row.append(round(float(np.median(vals)), 3))
                mat.append(row)
            # TCP 正下方（x=0,y=0）附近取值
            center_mask = (np.abs(rx) <= rad) & (np.abs(ry) <= rad)
            center_val = (
                round(float(np.median(heights[center_mask])), 3)
                if center_mask.any()
                else None
            )
            return {
                "ok": True,
                "tool": "sense_depth",
                "shape": [n, n],
                "units": "meters",
                "value_meaning": (
                    "height_below_tcp_m = TCP_z - surface_z (positive: surface is BELOW the TCP plane; "
                    "negative: surface is ABOVE it, e.g., a tall bottle top; null: outside depth view)"
                ),
                "layout": (
                    "rows: world +x offsets from TCP (+x is UP in wrist image), top row=+half_extent, "
                    "bottom row=-half_extent; cols: world +y offsets (+y is LEFT in wrist image), "
                    "left col=+half_extent, right col=-half_extent"
                ),
                "grid_x_offsets_m": [round(float(x), 3) for x in grid_x],
                "grid_y_offsets_m": [round(float(y), 3) for y in grid_y],
                "center_height_below_tcp_m": center_val,
                "tcp_pos": [round(float(x), 4) for x in eef_pos],
                "support_plane_z_m": float(self.support_plane_z),
                "height_below_tcp_m": mat,
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": "sense_depth", "error": f"{type(exc).__name__}: {exc}"}

    def unproject_pixel(
        self,
        *,
        camera: str = "wrist",
        u: float | None = None,
        v: float | None = None,
        plane_z_m: float | None = None,
        radius_px: int = 2,
    ) -> dict:
        """把图像像素反投影为世界坐标（非特权：相机标定 + 腕部深度或静态支撑面）。

        * camera="wrist": 使用腕部深度相机在该像素邻域的深度，返回该表面点的世界坐标与
          相对 TCP 的偏移（dx,dy,dz 可直接用作 move_ee 的相对平移）。
        * camera="agentview": 无深度相机，返回像素射线与水平面 z=plane_z_m（默认支撑面
          z=0）的交点；适合指向物体的落地投影位置/篮子底部中心。
        """
        try:
            env = self.env
            cam_key = str(camera or "wrist").strip().lower()
            if cam_key in ("wrist", "eye_in_hand", "eye-in-hand", "robot0_eye_in_hand"):
                cam_key = "wrist"
            elif cam_key in ("agentview", "agent", "agent_view"):
                cam_key = "agentview"
            else:
                return {"ok": False, "error": f"unknown camera {camera!r}; use 'wrist' or 'agentview'"}
            if u is None or v is None:
                return {"ok": False, "error": "u and v pixel coordinates are required"}
            uf, vf = float(u), float(v)
            if not (np.isfinite(uf) and np.isfinite(vf)):
                return {"ok": False, "error": "pixel coordinates must be finite"}
            depth = np.asarray(env.render_depth("eye_in_hand"), dtype=np.float32)
            h, w = depth.shape
            if not (0 <= uf <= w - 1 and 0 <= vf <= h - 1):
                return {
                    "ok": False,
                    "error": f"pixel ({uf:.1f},{vf:.1f}) outside image bounds 0..{w - 1} x 0..{h - 1}",
                }
            fovy = float(
                ((env.data.cameras or {}).get("robot0_eye_in_hand") or {}).get("fovy", 75.0)
            )
            f = h / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            eef_pos, _ = env.get_eef_pose()
            eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(3)
            if cam_key == "wrist":
                T = self._wrist_camera_pose()
                R, t = T[:3, :3], T[:3, 3]
                ui, vi = int(round(uf)), int(round(vf))
                r = max(0, int(radius_px))
                y0, y1 = max(0, vi - r), min(h - 1, vi + r)
                x0, x1 = max(0, ui - r), min(w - 1, ui + r)
                patch = depth[y0 : y1 + 1, x0 : x1 + 1]
                # 使用中心像素的深度中值（过滤可能的 0/异常值）
                vals = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
                if vals.size == 0:
                    return {"ok": False, "error": "no valid depth near pixel"}
                d = float(np.median(vals))
                # 用请求像素的射线 + 中值深度反投影
                p_cam = np.array(
                    [(uf - cx) / f * d, -(vf - cy) / f * d, -d], dtype=np.float64
                )
                p_world = R @ p_cam + t
                rel = p_world - eef_pos
                return {
                    "ok": True,
                    "tool": "unproject_pixel",
                    "camera": "wrist",
                    "pixel": [round(uf, 1), round(vf, 1)],
                    "depth_m": round(d, 4),
                    "world_point_m": [round(float(x), 4) for x in p_world],
                    "relative_to_tcp_m": [round(float(x), 4) for x in rel],
                    "xy_offset_from_tcp_m": [round(float(rel[0]), 4), round(float(rel[1]), 4)],
                    "surface_height_below_tcp_m": round(float(-rel[2]), 4),
                    "note": (
                        "world_point_m is the visible surface point at that wrist pixel; "
                        "relative_to_tcp_m = world_point - TCP (meters, world frame). "
                        "A move_ee(dx,dy,0) with dx=rel[0], dy=rel[1] places the TCP directly above it."
                    ),
                }
            # agentview: ray-floor plane intersection
            T = self.env.data.camera_world_pose(
                self._qfull_with_current_arm(), "agentview"
            )
            R, t = T[:3, :3], T[:3, 3]
            av_fovy = float(
                ((env.data.cameras or {}).get("agentview") or {}).get("fovy", 45.0)
            )
            f_av = h / (2.0 * float(np.tan(np.deg2rad(av_fovy) / 2.0)))
            z_plane = float(self.support_plane_z if plane_z_m is None else plane_z_m)
            d_cam = np.array([(uf - cx) / f_av, -(vf - cy) / f_av, -1.0], dtype=np.float64)
            d_world = R @ d_cam
            if abs(float(d_world[2])) < 1e-8:
                return {"ok": False, "error": "ray parallel to plane"}
            s = (z_plane - float(t[2])) / float(d_world[2])
            if s <= 0:
                return {"ok": False, "error": "plane is behind camera"}
            p_world = t + s * d_world
            rel = p_world - eef_pos
            return {
                "ok": True,
                "tool": "unproject_pixel",
                "camera": "agentview",
                "pixel": [round(uf, 1), round(vf, 1)],
                "plane_z_m": round(z_plane, 4),
                "world_point_m": [round(float(x), 4) for x in p_world],
                "relative_to_tcp_m": [round(float(x), 4) for x in rel],
                "xy_offset_from_tcp_m": [round(float(rel[0]), 4), round(float(rel[1]), 4)],
                "note": (
                    f"world_point_m is where this agentview pixel ray intersects the horizontal plane z={z_plane:.3f} m. "
                    "Aim at an object's floor-contact/base point or the basket bottom center in agentview; "
                    "then move_ee by relative_to_tcp_m xy to place TCP above that point."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": "unproject_pixel", "error": f"{type(exc).__name__}: {exc}"}

    def triangulate_feature(
        self,
        *,
        agentview_u: float | None = None,
        agentview_v: float | None = None,
        wrist_u: float | None = None,
        wrist_v: float | None = None,
    ) -> dict:
        """用 agentview 与腕部相机双视角标定三角化同一物理特征点的 3D 位置（无需深度）。

        observations 为同一时刻两幅图像中的像素坐标（u=列，v=行，0..res-1，左上原点）。
        返回最近两条射线的中点世界坐标、相对 TCP 偏移、夹角/射线间距/重投影误差与
        valid/reasons。仅使用相机内参、机器人 FK 相机位姿（非特权标定）。
        """
        try:
            vals = (agentview_u, agentview_v, wrist_u, wrist_v)
            if any(v is None for v in vals):
                return {
                    "ok": False,
                    "tool": "triangulate_feature",
                    "error": "agentview_u, agentview_v, wrist_u, wrist_v are all required",
                }
            a_u, a_v, w_u, w_v = [float(x) for x in vals]
            if not np.all(np.isfinite([a_u, a_v, w_u, w_v])):
                return {"ok": False, "tool": "triangulate_feature", "error": "pixel coordinates must be finite"}
            env = self.env
            res = float(self.res)
            if not (
                0 <= a_u < res and 0 <= a_v < res and 0 <= w_u < res and 0 <= w_v < res
            ):
                return {
                    "ok": False,
                    "tool": "triangulate_feature",
                    "error": f"pixels must be in [0,{res - 1}] for both cameras",
                }
            qfull = self._qfull_with_current_arm()
            eef_pos, _ = env.get_eef_pose()
            eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(3)
            data = env.data
            cams = data.cameras or {}

            def _ray(cam_name: str, fovy_default: float, u: float, v: float):
                T = data.camera_world_pose(qfull, cam_name)
                R, t = np.asarray(T[:3, :3], float), np.asarray(T[:3, 3], float)
                fovy = float((cams.get(cam_name) or {}).get("fovy", fovy_default))
                f = res / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
                cx = cy = res / 2.0
                dc = np.array([(u - cx) / f, -(v - cy) / f, -1.0], dtype=np.float64)
                dw = R @ dc
                dw = dw / np.linalg.norm(dw)
                return t, dw, T, f, cx, cy

            o1, d1, T1, f1, cx1, cy1 = _ray("agentview", 45.0, a_u, a_v)
            o2, d2, T2, f2, cx2, cy2 = _ray("robot0_eye_in_hand", 75.0, w_u, w_v)
            w0 = o1 - o2
            b = float(np.dot(d1, d2))
            denom = 1.0 - b * b
            if denom < 1e-8:
                return {
                    "ok": True,
                    "tool": "triangulate_feature",
                    "valid": False,
                    "reasons": ["rays nearly parallel; no triangulation baseline"],
                }
            d = float(np.dot(d1, w0))
            e = float(np.dot(d2, w0))
            s = (b * e - d) / denom
            t = (e - b * d) / denom
            p1 = o1 + s * d1
            p2 = o2 + t * d2
            gap = float(np.linalg.norm(p1 - p2))
            p = 0.5 * (p1 + p2)
            angle_deg = float(np.degrees(np.arccos(np.clip(abs(b), 0.0, 1.0))))

            def _reproj(T, f, cx, cy, u, v):
                R, tr = T[:3, :3], T[:3, 3]
                pc = R.T @ (p - tr)
                depth = float(-pc[2])
                if depth <= 1e-6:
                    return None
                pu = cx + f * float(pc[0]) / depth
                pv = cy - f * float(pc[1]) / depth
                return float(np.hypot(pu - u, pv - v))

            err_a = _reproj(T1, f1, cx1, cy1, a_u, a_v)
            err_w = _reproj(T2, f2, cx2, cy2, w_u, w_v)
            reasons = []
            if s <= 0:
                reasons.append("agentview intersection behind camera")
            if t <= 0:
                reasons.append("wrist intersection behind camera")
            if angle_deg < 1.0:
                reasons.append(f"ray angle too small ({angle_deg:.2f} deg < 1 deg)")
            if gap > 0.025:
                reasons.append(f"rays skew gap too large ({gap:.4f} m > 0.025 m)")
            if err_a is None or err_w is None:
                reasons.append("reprojection failed (point behind one camera)")
            valid = len(reasons) == 0
            rel = p - eef_pos
            out = {
                "ok": True,
                "tool": "triangulate_feature",
                "valid": bool(valid),
                "reasons": reasons,
                "world_point_m": [round(float(x), 4) for x in p],
                "relative_to_tcp_m": [round(float(x), 4) for x in rel],
                "xy_offset_from_tcp_m": [round(float(rel[0]), 4), round(float(rel[1]), 4)],
                "surface_height_below_tcp_m": round(float(-rel[2]), 4),
                "ray_angle_deg": round(angle_deg, 2),
                "ray_gap_m": round(gap, 4),
                "depths_m": {"agentview": round(s, 4), "wrist": round(t, 4)},
                "reproj_err_px": {
                    "agentview": None if err_a is None else round(err_a, 2),
                    "wrist": None if err_w is None else round(err_w, 2),
                },
                "pixels": {"agentview": [round(a_u, 1), round(a_v, 1)], "wrist": [round(w_u, 1), round(w_v, 1)]},
                "note": (
                    "world_point_m is the midpoint of the two calibrated pixel rays (no depth used). "
                    "It is only valid if BOTH pixels refer to the SAME physical feature; check valid/reasons, "
                    "ray_gap_m and reproj_err_px. relative_to_tcp_m is in world frame."
                ),
            }
            return out
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": "triangulate_feature", "error": f"{type(exc).__name__}: {exc}"}

    def detect_thin_boxes(self, *, cell_size_m: float = 0.004) -> dict:
        """用腕部 RGB-D 的纯深度/颜色几何检测视野中的扁平薄盒候选项（非特权预计算）。

        不读取仿真物体真值：在腕部深度点云中选取高于支撑面约 0.006-0.038m 的平坦点，
        按世界 xy 网格聚类，用 2D PCA 估计每个簇的中心、长/短轴尺寸与长轴方向，并给出
        平均 RGB 与中心像素，供模型结合当前图像/指令识别目标薄盒、选择避障握点。
        """
        try:
            from scipy import ndimage

            env = self.env
            depth = np.asarray(env.render_depth("eye_in_hand"), dtype=np.float64)
            rgb = np.asarray(env.render("eye_in_hand"), dtype=np.uint8)
            if depth.ndim != 2 or depth.size == 0:
                return {"ok": False, "tool": "detect_thin_boxes", "error": "empty depth image"}
            h, w = depth.shape
            T = self._wrist_camera_pose()
            R, t = T[:3, :3], T[:3, 3]
            eef_pos, _ = env.get_eef_pose()
            eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(3)
            fovy = float(
                ((env.data.cameras or {}).get("robot0_eye_in_hand") or {}).get("fovy", 75.0)
            )
            f = h / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            d = depth.reshape(-1)
            uuf, vvf = uu.reshape(-1), vv.reshape(-1)
            pc = np.stack([(uuf - cx) / f * d, -(vvf - cy) / f * d, -d], axis=-1)
            pw = pc @ R.T + t
            z_lo = float(self.support_plane_z) + 0.006
            z_hi = float(self.support_plane_z) + 0.038
            mask = (pw[:, 2] > z_lo) & (pw[:, 2] < z_hi)
            if int(mask.sum()) < 50:
                return {
                    "ok": True,
                    "tool": "detect_thin_boxes",
                    "candidates": [],
                    "note": "no thin-box-like elevated flat points in wrist view",
                }
            pts = pw[mask]
            pix_idx = np.nonzero(mask)[0]
            cell = float(cell_size_m)
            xmin, ymin = pts[:, 0].min() - 0.01, pts[:, 1].min() - 0.01
            ix = np.floor((pts[:, 0] - xmin) / cell).astype(int)
            iy = np.floor((pts[:, 1] - ymin) / cell).astype(int)
            cnt = np.zeros((int(ix.max()) + 1, int(iy.max()) + 1), dtype=np.int32)
            np.add.at(cnt, (ix, iy), 1)
            grid = cnt >= 1
            lab, n = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
            if n == 0:
                cands = []
            else:
                comp_ids = lab[ix, iy]
                cands = []
                for k in range(1, int(n) + 1):
                    sel = comp_ids == k
                    if int(sel.sum()) < 60:
                        continue
                    xy = pts[sel][:, :2]
                    mean = xy.mean(axis=0)
                    q = xy - mean
                    cov = q.T @ q / max(1, len(q))
                    evals, evecs = np.linalg.eigh(cov)
                    u_long = evecs[:, int(np.argmax(evals))]
                    u_long = u_long / max(1e-12, float(np.linalg.norm(u_long)))
                    if u_long[0] < 0 or (abs(u_long[0]) < 1e-6 and u_long[1] < 0):
                        u_long = -u_long
                    u_short = np.array([-u_long[1], u_long[0]], dtype=np.float64)
                    p1 = q @ u_long
                    p2 = q @ u_short
                    span_long = float(p1.max() - p1.min())
                    span_short = float(p2.max() - p2.min())
                    # 只保留薄盒尺寸特征的簇（长 ~0.08m，宽 ~0.04-0.05m）
                    if not (0.050 <= span_long <= 0.115 and 0.020 <= span_short <= 0.075):
                        continue
                    if span_long < 1.25 * max(span_short, 1e-6):
                        continue
                    center_xy = mean + u_long * 0.5 * float(p1.max() + p1.min()) + u_short * 0.5 * float(p2.max() + p2.min())
                    sel_idx = pix_idx[sel]
                    ys_p = sel_idx // w
                    xs_p = sel_idx % w
                    z_vals = pts[sel][:, 2]
                    col = rgb.reshape(-1, 3)[sel_idx].mean(axis=0)
                    cands.append(
                        {
                            "world_center_xy_m": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
                            "xy_offset_from_tcp_m": [
                                round(float(center_xy[0] - eef_pos[0]), 4),
                                round(float(center_xy[1] - eef_pos[1]), 4),
                            ],
                            "spans_m": [round(span_long, 3), round(span_short, 3)],
                            "long_axis_world_xy": [round(float(u_long[0]), 3), round(float(u_long[1]), 3)],
                            "long_axis_yaw_deg": round(float(np.degrees(np.arctan2(u_long[1], u_long[0]))), 1),
                            "top_z_above_support_m": round(float(z_vals.max() - self.support_plane_z), 3),
                            "median_z_above_support_m": round(float(np.median(z_vals) - self.support_plane_z), 3),
                            "pixel_center": [round(float(xs_p.mean()), 1), round(float(ys_p.mean()), 1)],
                            "pixel_count": int(sel.sum()),
                            "mean_rgb": [int(round(float(c))) for c in col],
                        }
                    )
                cands.sort(key=lambda c: -c["pixel_count"])
                cands = cands[:6]
            return {
                "ok": True,
                "tool": "detect_thin_boxes",
                "candidates": cands,
                "coordinate_note": (
                    "world_center_xy_m / xy_offset_from_tcp_m are world xy; long_axis_world_xy is the unit "
                    "horizontal direction along the box's ~0.08m long side. To shift the grasp point by s meters "
                    "along the long axis (e.g., away from a neighbor), add move_ee(s*long_axis_world_xy[0], "
                    "s*long_axis_world_xy[1], 0)."
                ),
                "note": (
                    "Candidates are purely depth/RGB geometry clusters (no object labels/truth). "
                    "Match the instructed object using the current wrist image + mean_rgb/pixel_center/spans; "
                    "move roughly above target box with it visible in wrist view if candidates is empty."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": "detect_thin_boxes", "error": f"{type(exc).__name__}: {exc}"}

    def locate_basket_center(
        self,
        *,
        cell_size_m: float = 0.01,
        z_lo_offset_m: float = 0.02,
        z_hi_offset_m: float = 0.16,
        exclude_tcp_radius_m: float = 0.045,
    ) -> dict:
        """基于腕部 RGB-D（深度+机器人 FK/相机标定）定位当前视野内篮子开口中心。

        纯视觉/深度几何启发式，不使用任何物体真值：选取高度处于支撑面上方约
        0.02-0.16m 的抬高结构点云，按 1cm 网格聚类，取宽度/深度接近篮子尺寸
        (0.10-0.26m) 的最大连通簇作为篮子，返回其包围盒中心的世界 xy 及相对 TCP
        的 xy 偏移。适合在 TCP z≈0.20-0.30 悬停在篮子上方、腕部相机能看到篮子时
        调用；若篮子不在视野内会返回 ok=false。
        """
        try:
            from scipy import ndimage

            env = self.env
            depth = np.asarray(env.render_depth("eye_in_hand"), dtype=np.float64)
            if depth.ndim != 2 or depth.size == 0:
                return {"ok": False, "tool": "locate_basket_center", "error": "empty depth image"}
            h, w = depth.shape
            T = self._wrist_camera_pose()
            R, t = T[:3, :3], T[:3, 3]
            eef_pos, _ = env.get_eef_pose()
            eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(3)
            fovy = float(
                ((env.data.cameras or {}).get("robot0_eye_in_hand") or {}).get("fovy", 75.0)
            )
            f = h / (2.0 * float(np.tan(np.deg2rad(fovy) / 2.0)))
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            pc = np.stack(
                [(uu - cx) / f * depth, -(vv - cy) / f * depth, -depth], axis=-1
            ).reshape(-1, 3)
            pw = pc @ R.T + t
            z_lo = float(self.support_plane_z) + float(z_lo_offset_m)
            z_hi = float(self.support_plane_z) + float(z_hi_offset_m)
            hor = pw[:, :2] - eef_pos[:2].reshape(1, 2)
            mask = (
                (pw[:, 2] > z_lo)
                & (pw[:, 2] < z_hi)
                & (np.linalg.norm(hor, axis=1) > float(exclude_tcp_radius_m))
            )
            xy = pw[mask][:, :2]
            if xy.shape[0] < 60:
                return {
                    "ok": False,
                    "tool": "locate_basket_center",
                    "error": "no elevated structure in wrist depth view; move so the basket is visible in the wrist camera",
                }
            cell = float(cell_size_m)
            xmin, ymin = xy.min(0) - 0.02
            ix = np.floor((xy[:, 0] - xmin) / cell).astype(int)
            iy = np.floor((xy[:, 1] - ymin) / cell).astype(int)
            cnt = np.zeros((int(ix.max()) + 1, int(iy.max()) + 1), dtype=np.int32)
            np.add.at(cnt, (ix, iy), 1)
            grid = cnt >= 3
            lab, n = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
            best = None
            for k in range(1, int(n) + 1):
                ixs, iys = np.nonzero(lab == k)
                if ixs.size < 20:
                    continue
                x0 = xmin + ixs.min() * cell
                x1 = xmin + (ixs.max() + 1) * cell
                y0 = ymin + iys.min() * cell
                y1 = ymin + (iys.max() + 1) * cell
                sx, sy = x1 - x0, y1 - y0
                area = int(ixs.size)
                basket_like = (0.10 < sx < 0.26) and (0.10 < sy < 0.26)
                score = float(area) if basket_like else float(area) * 0.08
                if best is None or score > best[0]:
                    best = (score, (x0 + x1) / 2.0, (y0 + y1) / 2.0, sx, sy, area, basket_like)
            if best is None:
                return {
                    "ok": False,
                    "tool": "locate_basket_center",
                    "error": "no basket-sized elevated cluster found in wrist depth view",
                }
            _, cxb, cyb, sx, sy, area, basket_like = best
            # rim height estimate from points inside this cluster's bbox
            in_bbox = (
                (xy[:, 0] >= cxb - sx / 2 - 0.005)
                & (xy[:, 0] <= cxb + sx / 2 + 0.005)
                & (xy[:, 1] >= cyb - sy / 2 - 0.005)
                & (xy[:, 1] <= cyb + sy / 2 + 0.005)
            )
            rim_z = None
            # recompute z values corresponding to masked points for rim estimate
            zvals = pw[mask][in_bbox][:, 2]
            if zvals.size:
                rim_z = round(float(np.percentile(zvals, 95)), 3)
            # 白色内衬 RGB 精修：在深度簇包围盒内选取中性高亮像素（低饱和、较亮、高于支撑面），
            # 用其 xy 中位/包围盒中心进一步校准篮子开口中心（纯渲染 RGB-D，无真值）。
            white_center = None
            white_pixels = 0
            try:
                rgb = np.asarray(env.render("eye_in_hand"), dtype=np.float64)
                rgb_flat = rgb.reshape(-1, 3)
                if rgb_flat.shape[0] == pw.shape[0] and int(rgb_flat.shape[1]) >= 3:
                    mx = rgb_flat.max(axis=1)
                    mn = rgb_flat.min(axis=1)
                    white_mask = (
                        (mx - mn <= 8.0)
                        & (mn >= 140.0)
                        & (pw[:, 2] > float(self.support_plane_z) + 0.005)
                        & (np.abs(pw[:, 0] - cxb) <= sx / 2.0 + 0.02)
                        & (np.abs(pw[:, 1] - cyb) <= sy / 2.0 + 0.02)
                        & (np.linalg.norm(hor, axis=1) > float(exclude_tcp_radius_m))
                    )
                    white_pixels = int(white_mask.sum())
                    if white_pixels >= 80:
                        wxy = pw[white_mask][:, :2]
                        x0w, x1w = np.percentile(wxy[:, 0], [2, 98])
                        y0w, y1w = np.percentile(wxy[:, 1], [2, 98])
                        wc = np.array([(x0w + x1w) / 2.0, (y0w + y1w) / 2.0], dtype=np.float64)
                        if np.linalg.norm(wc - np.array([cxb, cyb])) <= 0.06:
                            white_center = [float(wc[0]), float(wc[1])]
            except Exception:  # noqa: BLE001
                white_center = None
            if white_center is not None:
                cxb = 0.5 * (float(cxb) + white_center[0])
                cyb = 0.5 * (float(cyb) + white_center[1])
                method = "wrist RGB-D elevated-structure cluster + white-liner RGB refinement (no ground-truth poses)"
            else:
                method = "wrist RGB-D elevated-structure clustering (no ground-truth poses)"
            dx = float(cxb - eef_pos[0])
            dy = float(cyb - eef_pos[1])
            return {
                "ok": True,
                "tool": "locate_basket_center",
                "method": method,
                "basket_center_world_xy_m": [round(float(cxb), 4), round(float(cyb), 4)],
                "xy_offset_from_tcp_m": [round(dx, 4), round(dy, 4)],
                "relative_to_tcp_m": [round(dx, 4), round(dy, 4), 0.0],
                "basket_spans_xy_m": [round(float(sx), 3), round(float(sy), 3)],
                "basket_like_cluster": bool(basket_like),
                "rim_top_z_est_m": rim_z,
                "white_liner_refinement": {
                    "used": bool(white_center is not None),
                    "white_pixels": int(white_pixels),
                    "white_center_xy_m": None if white_center is None else [round(white_center[0], 4), round(white_center[1], 4)],
                },
                "tcp_pos": [round(float(x), 4) for x in eef_pos],
                "note": (
                    "Move_ee by xy_offset_from_tcp_m (dx,dy,0) to place the TCP directly above the basket opening center; "
                    "then call locate_basket_center() again to confirm the offset is small (<~0.015 m). "
                    "Call while basket is visible in wrist view (hover z~0.22-0.30, before lowering)."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": "locate_basket_center", "error": f"{type(exc).__name__}: {exc}"}

    def _qfull_with_current_arm(self) -> np.ndarray:
        env = self.env
        data = env.data
        qfull = data.qpos_from_row(env.reset_frame).copy()
        qfull[data.arm_qadr] = env.get_arm_q()
        return qfull

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------
    def _action_error(self, msg: str) -> dict:
        return {"ok": False, "blocked": False, "error": str(msg)}

    def move_ee(self, dx: float, dy: float, dz: float, **_ignored) -> dict:
        """相对当前 TCP 在世界系平移 (dx,dy,dz)，保持顶抓姿态。"""
        try:
            delta = np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
        except Exception:  # noqa: BLE001
            return self._action_error("invalid relative move arguments")
        if not np.isfinite(delta).all():
            return self._action_error("relative move arguments are not finite")
        norm = float(np.linalg.norm(delta))
        if norm > MAX_MOVE_M + 1e-9:
            return self._action_error(
                f"relative move length {norm:.3f}m exceeds max {MAX_MOVE_M:.2f}m per action; split into smaller steps"
            )
        env = self.env
        cur_pos, _ = env.get_eef_pose()
        target = cur_pos + delta
        if not (-1.5 <= target[0] <= 1.5 and -1.5 <= target[1] <= 1.5 and -0.05 <= target[2] <= 1.8):
            return self._action_error(
                f"target TCP {np.round(target, 3).tolist()} outside plausible workspace"
            )
        R = top_down_R(0.0)
        try:
            env.move_linear(target, R, speed=0.16, max_ang_speed=1.5, hold=0.08)
        except Exception as exc:  # noqa: BLE001
            return self._action_error(f"IK/motion failed: {type(exc).__name__}: {exc}")
        actual, _ = env.get_eef_pose()
        pos_err = float(np.linalg.norm(actual - target))
        blocked = bool(pos_err > 0.012)
        res = {
            "ok": True,
            "blocked": blocked,
            "error": None,
            "note": (
                "motion stalled/blocked before reaching the exact target (possibly contact with scene/object); "
                "inspect the new images and adjust"
                if blocked
                else "move executed"
            ),
        }
        return res

    def set_gripper(self, state="open", **_ignored) -> dict:
        import sys

        mod = sys.modules[__name__]
        try:
            ratio = mod.parse_gripper_state(state)
        except ValueError as exc:
            return {"ok": False, "blocked": False, "error": str(exc)}
        env = self.env
        q_hold = env.get_arm_q().copy()
        env._last_cmd_arm = q_hold.copy()
        target_val = float(ratio * GRIPPER_OPEN)
        n_steps = max(1, int(round((0.5 + 0.05) / env.control_dt)))
        for _ in range(n_steps):
            env._control_step(q_hold, target_val)
        return {"ok": True, "blocked": False, "error": None, "note": f"gripper command {state!r} executed"}

    def execute_tool(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        if name == "move_ee":
            return self.move_ee(
                args.get("dx", 0.0), args.get("dy", 0.0), args.get("dz", 0.0)
            )
        if name == "set_gripper":
            return self.set_gripper(args.get("state", "open"))
        if name == "sense_depth":
            return self.sense_depth(
                n_cells=int(args.get("n_cells", 9)),
                half_extent_m=float(args.get("half_extent_m", 0.12)),
            )
        if name == "unproject_pixel":
            return self.unproject_pixel(
                camera=args.get("camera", "wrist"),
                u=args.get("u"),
                v=args.get("v"),
                plane_z_m=args.get("plane_z_m"),
                radius_px=int(args.get("radius_px", 2)),
            )
        if name == "locate_basket_center":
            return self.locate_basket_center()
        if name == "triangulate_feature":
            return self.triangulate_feature(
                agentview_u=args.get("agentview_u"),
                agentview_v=args.get("agentview_v"),
                wrist_u=args.get("wrist_u"),
                wrist_v=args.get("wrist_v"),
            )
        if name == "detect_thin_boxes":
            return self.detect_thin_boxes()
        return {"ok": False, "blocked": False, "error": f"unknown tool {name!r}"}

    # ------------------------------------------------------------------
    # 评测内部真值（不向策略暴露）
    # ------------------------------------------------------------------
    def evaluate_success(self) -> dict:
        env = self.env
        raw_ok, details = env.check_success()
        width = env.get_gripper_width()
        released = bool(width >= RELEASE_WIDTH_THRESHOLD)
        success = bool(raw_ok and released)
        return {
            "success": success,
            "lib_predicate_success": bool(raw_ok),
            "released": released,
            "goals": details,
        }

    def privileged_state(self) -> dict:
        """仅用于教师/日志诊断，禁止放入 student 观测或提示词。"""
        env = self.env
        objs = {}
        for o in env.data.objects:
            p, q = env.get_object_pose(o.object_id)
            objs[o.object_id] = {
                "pos": p.tolist(),
                "quat_wxyz": q.tolist(),
                "category": o.category,
            }
        eef_pos, _ = env.get_eef_pose()
        return {
            "task_id": self.task_id,
            "demo": self.demo_name,
            "instruction": self.instruction,
            "objects": objs,
            "fixtures": env._fixture_qpos_map(),
            "tcp_pos": eef_pos.tolist(),
            "gripper_opening_m": float(2.0 * env.get_gripper_width()),
            "sim_time_s": float(env.sim_time),
            "success": self.evaluate_success(),
        }

    def close(self) -> None:
        try:
            self.env.frame_callback = None
        except Exception:  # noqa: BLE001
            pass
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass
