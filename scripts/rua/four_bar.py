#!/usr/bin/env python3
"""完整 Robotiq 2F-85（4-bar 连杆）夹爪的运动学标定与驱动表。

实现说明：
- 完整 ``robot_full.xml`` 夹爪有 8 个关节（左右各 driver / coupler /
  spring_link / follower），driver 范围 [0, 0.8]：0=张开、0.8=闭合。
- 闭环 4-bar 不能直接对 8 关节做刚性 least_squares（有多个装配分支），
  这里用 MuJoCo 的 spring/equality 动力学把 driver 固定在采样点、等被动关节
  自然收敛，得到对称的 q8(driver) 查表。
- 同时标定夹爪实际抓取中心：完全闭合（driver=0.8）时左右指垫内表面的中点
  在 TCP 坐标系中的位置，以及张开/闭合时指垫接触面沿工具轴的范围和开口宽度。
  注意：完整模型的 TCP 本身已经标在闭合抓取中心（local z=0.143767），而
  张开时指垫中心会沿工具轴后退约 13 mm；简化夹爪的 TCP 则位于指垫最前端。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

#: robot_full.xml 里 8 个夹爪关节的顺序（与 FourBarTable.solve 输出一致）
GRIP_JOINT_NAMES: tuple[str, ...] = (
    "right_driver_joint",
    "right_coupler_joint",
    "right_spring_link_joint",
    "right_follower_joint",
    "left_driver_joint",
    "left_coupler_joint",
    "left_spring_link_joint",
    "left_follower_joint",
)

#: driver 关节角度：0 = 张开，0.8 = 闭合
DRIVER_OPEN = 0.0
DRIVER_CLOSED = 0.8

#: 指垫内表面（抓取面）在 pad body 局部系中的位置：y=-0.0066，接触区中心 z=0.01875
PAD_FACE_LOCAL = np.array([0.0, -0.0066, 0.01875], dtype=float)
#: 指垫接触面沿工具轴（pad local z）的长度范围 0 ~ 0.0375 m
PAD_Z_LOCAL = (0.0, 0.0375)


class FourBarTable:
    """标定完整 2F-85 的 driver -> 8 关节配置与开口宽度。"""

    N_GRID = 81
    SETTLE_STEPS = 400

    def __init__(self, model_path: str | Path):
        import mujoco

        self.model_path = str(Path(model_path).resolve())
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.model.opt.gravity[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self._drivers = np.linspace(DRIVER_OPEN, DRIVER_CLOSED, self.N_GRID)
        self._table = np.zeros((self.N_GRID, 3), dtype=float)  # right coupler/spring/follower
        self._gaps = np.zeros(self.N_GRID, dtype=float)
        self._build_table()
        self._build_gap_table()

    def _build_table(self) -> None:
        d = self.data
        mj = self.mujoco
        mj.mj_resetData(self.model, d)
        for _ in range(200):
            mj.mj_step(self.model, d)
        right = ["coupler", "spring_link", "follower"]
        rd = self.model.joint("right_driver_joint").qposadr[0]
        rv = self.model.joint("right_driver_joint").dofadr[0]
        ld = self.model.joint("left_driver_joint").qposadr[0]
        lv = self.model.joint("left_driver_joint").dofadr[0]
        for i, driver in enumerate(self._drivers):
            for _ in range(self.SETTLE_STEPS):
                d.qpos[rd] = driver
                d.qvel[rv] = 0.0
                d.qpos[ld] = driver
                d.qvel[lv] = 0.0
                mj.mj_step(self.model, d)
            self._table[i] = [
                d.qpos[self.model.joint(f"right_{name}_joint").qposadr[0]]
                for name in right
            ]

    def solve(self, driver: float) -> np.ndarray:
        """给定 driver（0~0.8）返回 8 个夹爪关节的对称目标角。"""
        driver = float(np.clip(driver, DRIVER_OPEN, DRIVER_CLOSED))
        passive = np.array(
            [np.interp(driver, self._drivers, self._table[:, j]) for j in range(3)]
        )
        return np.array([driver, *passive, driver, *passive], dtype=float)

    def _face_centers_and_axes(self, driver: float):
        """返回给定 driver 下左右指垫内表面中心、TCP 位置/旋转、指垫内角点（TCP 局部系）。"""
        m = self.model
        d = self.data
        # 每次重新从 qpos0 赋值，避免残余状态影响
        d.qpos[:] = m.qpos0
        q8 = self.solve(driver)
        for name, val in zip(GRIP_JOINT_NAMES, q8):
            d.qpos[m.joint(name).qposadr[0]] = val
        self.mujoco.mj_kinematics(m, d)
        tcp_pos = d.xpos[m.body("tcp").id].copy()
        tcp_rot = d.xmat[m.body("tcp").id].reshape(3, 3).copy()
        centers = []
        corners = []
        for pad in ("right_pad", "left_pad"):
            pp = d.xpos[m.body(pad).id].copy()
            pr = d.xmat[m.body(pad).id].reshape(3, 3).copy()
            centers.append(pp + pr @ PAD_FACE_LOCAL)
            for zc in PAD_Z_LOCAL:
                corners.append(pp + pr @ np.array([0.0, PAD_FACE_LOCAL[1], zc]))
        return tcp_pos, tcp_rot, centers, np.asarray(corners, dtype=float)

    def _build_gap_table(self) -> None:
        for i, driver in enumerate(self._drivers):
            _, _, centers, _ = self._face_centers_and_axes(float(driver))
            self._gaps[i] = float(np.linalg.norm(centers[0] - centers[1]))

    def gap_at(self, driver: float) -> float:
        """driver 角度 -> 两指内表面开口距离（米）。"""
        return float(np.interp(float(np.clip(driver, DRIVER_OPEN, DRIVER_CLOSED)), self._drivers, self._gaps))

    @property
    def gap_open(self) -> float:
        return float(self._gaps[0])

    @property
    def gap_closed(self) -> float:
        return float(self._gaps[-1])


@lru_cache(maxsize=None)
def get_four_bar_table(model_path: str | Path) -> FourBarTable:
    return FourBarTable(model_path)


@lru_cache(maxsize=None)
def calibrate_full_gripper(model_path: str | Path) -> dict:
    """标定完整 4-bar 夹爪的实际抓取中心与指垫范围。

    返回字段（长度单位米）：
    - ``grasp_center_offset_tcp_closed``：完全闭合时 pad 内表面中点在 TCP 系的位置；
    - ``grasp_center_offset_tcp_open``：完全张开时的对应位置；
    - ``pad_z_span_closed_tcp``：闭合时指垫接触面沿 TCP 局部 z 的 [min, max]；
      顶抓姿态下 TCP 局部 +z 指向世界 -z（向下），因此世界系 z 范围为
      ``[tcp_z - max, tcp_z - min]``，即闭合时约为 ``tcp_z ± 0.0187``；
    - ``pad_z_span_open_tcp``：张开时的范围（会整体向 -z 回退约 13 mm）；
    - ``gap_open_m`` / ``gap_closed_m``：完全张开/闭合时的开口；
    - ``driver_open`` / ``driver_closed``：driver 关节范围；
    - ``tcp_local_z_in_gripper``：tcp 在 base_robotiq_2f85 中的 z 偏移。
    """
    model_path = Path(model_path).resolve()
    table = get_four_bar_table(model_path)

    def _measure(driver: float) -> dict:
        tcp_pos, tcp_rot, centers, corners = table._face_centers_and_axes(driver)
        grasp_center = 0.5 * (centers[0] + centers[1])
        offset_tcp = tcp_rot.T @ (grasp_center - tcp_pos)
        corners_tcp = (corners - tcp_pos) @ tcp_rot  # R^T (p - t)
        gap = float(np.linalg.norm(centers[0] - centers[1]))
        return {
            "offset_tcp": offset_tcp,
            "pad_z_min": float(corners_tcp[:, 2].min()),
            "pad_z_max": float(corners_tcp[:, 2].max()),
            "gap": gap,
        }

    closed = _measure(DRIVER_CLOSED)
    opened = _measure(DRIVER_OPEN)
    m = table.model
    tcp_local_z = float(m.body("base_robotiq_2f85").pos[2] + m.body("tcp").pos[2])
    return {
        "model_path": str(model_path),
        "driver_open": DRIVER_OPEN,
        "driver_closed": DRIVER_CLOSED,
        "grasp_center_offset_tcp_closed": closed["offset_tcp"].astype(float),
        "grasp_center_offset_tcp_open": opened["offset_tcp"].astype(float),
        "pad_z_span_closed_tcp": (closed["pad_z_min"], closed["pad_z_max"]),
        "pad_z_span_open_tcp": (opened["pad_z_min"], opened["pad_z_max"]),
        "gap_open_m": opened["gap"],
        "gap_closed_m": closed["gap"],
        "tcp_local_z_in_gripper": tcp_local_z,
        "pad_z_half_span_closed_m": 0.5 * (closed["pad_z_max"] - closed["pad_z_min"]),
        "pad_z_center_closed_tcp": 0.5 * (closed["pad_z_min"] + closed["pad_z_max"]),
    }
