#!/usr/bin/env python3
"""Panda 末端位姿 -> UR5e 关节角的 IK 封装。

坐标系统一(这是整个重录最容易出错的地方)
=========================================

LIBERO / robosuite 的 Panda
---------------------------
* ``obs/ee_pos``  : ``gripper0_eef`` body 的世界位置(与 MuJoCo FK 实测偏差 0.36 mm)
* ``obs/ee_ori``  : **轴角(rotvec)**,数值上精确等于 MuJoCo 里
  ``gripper0_leftfinger`` body 的朝向(实测残差 4e-4 rad)。
* 该坐标系满足:**z = 夹爪接近方向**(从掌心指向指尖),
  **y = 两根手指分开的方向**,且 **+y 侧那根手指向 +y 张开**。

UR5e + Robotiq 2F-85
--------------------
* ``tcp`` site 位于 ``base_robotiq_2f85`` 的 ``pos="0 0 0.14942"``,
  即指尖接触点;它的坐标系同样满足 **z = 接近方向**、
  **y = 两指分开方向**、**+y 侧的 pad 向 +y 张开**。

结论:两个坐标系的轴含义完全一致,因此
``T_world_ur5e_tcp = T_world_panda_ee @ D``,其中 ``D`` 是单位阵
(配置项 ``alignment.panda_ee_to_ur5e_tcp.rot`` 显式写出来,便于微调)。

IK 求解路径
===========

* :class:`UR5eCpuIK` —— 复用 ``assets/ur5e_2f85/kinematics.py`` 的
  ``Kinematics``(MuJoCo 精确 FK + scipy 最小二乘 IK),带 warm start,
  用于**单 demo 校验**;它保证严格满足 MJCF 关节限位,失败时抛异常。
* :class:`UR5eGpuIK` —— 用 Genesis 的 ``robot.inverse_kinematics`` 在 GPU 上
  批量求解,用于**全量录制**;失败帧会被记录下来,不会静默写错数据。
"""

from __future__ import annotations

import numpy as np

from .common import (
    ROOT,
    T_from_pos_quat,
    ensure_assets_on_path,
    quat_wxyz_to_matrix,
    matrix_to_quat_wxyz,
)


# ---------------------------------------------------------------------------
# 对齐参数
# ---------------------------------------------------------------------------
class Alignment:
    """UR5e 基座在世界系的位姿 + Panda EE -> UR5e TCP 的固定变换。"""

    def __init__(self, base_T: np.ndarray, panda_to_ur5e_rot: np.ndarray | None = None,
                 position_offset: np.ndarray | None = None):
        self.base_T = np.asarray(base_T, dtype=np.float64).reshape(4, 4)
        self.D = np.eye(4)
        if panda_to_ur5e_rot is not None:
            self.D[:3, :3] = np.asarray(panda_to_ur5e_rot, dtype=np.float64).reshape(3, 3)
        self.position_offset = (
            np.zeros(3) if position_offset is None else np.asarray(position_offset, dtype=np.float64).reshape(3)
        )

    # -- 世界系 <-> 基座系 --
    def world_to_base(self, T_world: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self.base_T) @ np.asarray(T_world, dtype=np.float64)

    def base_to_world(self, T_base: np.ndarray) -> np.ndarray:
        return self.base_T @ np.asarray(T_base, dtype=np.float64)

    # -- Panda EE -> UR5e TCP --
    def panda_ee_to_ur5e_tcp(self, T_panda_ee_world: np.ndarray) -> np.ndarray:
        """把 Panda EE 的世界位姿转成 UR5e TCP 的世界位姿。"""
        T = np.array(self.D, dtype=np.float64)
        T[:3, 3] = self.position_offset
        return np.asarray(T_panda_ee_world, dtype=np.float64) @ T

    def panda_ee_to_ur5e_tcp_base(self, T_panda_ee_world: np.ndarray) -> np.ndarray:
        """同上,但结果在 UR5e 基座系。"""
        return self.world_to_base(self.panda_ee_to_ur5e_tcp(T_panda_ee_world))

    @classmethod
    def from_config(cls, cfg: dict) -> "Alignment":
        """从 YAML 配置构造。"""
        sc = cfg.get("scene", {})
        rc = sc.get("robot", {})
        base_pos = np.array(rc.get("base_pos", [-0.6, 0.0, 0.0]), dtype=np.float64)
        base_pos = base_pos + np.array([0.0, 0.0, float(rc.get("base_z_offset", 0.0))])
        base_quat = np.array(rc.get("base_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        base_T = T_from_pos_quat(base_pos, base_quat)
        al = cfg.get("alignment", {})
        rot = al.get("panda_ee_to_ur5e_tcp", {}).get("rot")
        off = al.get("panda_ee_to_ur5e_tcp", {}).get("position_offset")
        return cls(base_T, rot, off)


# ---------------------------------------------------------------------------
# Panda 目标位姿的获取
# ---------------------------------------------------------------------------
def panda_ee_from_obs(ee_states: np.ndarray) -> np.ndarray:
    """由 ``obs/ee_states``(pos + 轴角)构造 4x4 世界位姿。

    注意:``obs/ee_states`` 是 **轴角(rotvec)** 而不是欧拉角。
    """
    from .common import T_from_pos_rotvec

    ee = np.asarray(ee_states, dtype=np.float64).reshape(6)
    return T_from_pos_rotvec(ee[:3], ee[3:])


class PandaFk:
    """用 LIBERO model_file 还原的 Panda 模型做 FK。

    只在需要"从 states 反推 EE 位姿"(而不是直接用 obs/ee_states)时才需要,
    例如批量重录时想避免依赖 obs 字段。

    注意:model_file 里的网格路径是别人机器上的绝对路径,这里会剥掉所有
    mesh/纹理资源,只保留刚体层级与关节 —— FK 不需要网格。
    """

    def __init__(self, model_xml: str):
        import xml.etree.ElementTree as ET

        import mujoco

        root = ET.fromstring(model_xml)
        for asset in root.findall("asset"):
            for child in list(asset):
                if child.tag in ("mesh", "texture", "material"):
                    asset.remove(child)
        for geom in list(root.iter("geom")):
            if geom.get("mesh") is not None:
                for p in root.iter():
                    if geom in list(p):
                        p.remove(geom)
                        break
        for elem in root.iter():
            if "material" in elem.attrib:
                del elem.attrib["material"]

        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as fp:
            ET.ElementTree(root).write(fp.name, encoding="utf-8")
            self._xml_path = fp.name
        self.model = mujoco.MjModel.from_xml_path(self._xml_path)
        self.data = mujoco.MjData(self.model)
        self._eef_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        self._finger_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_leftfinger")
        if self._eef_id < 0 or self._finger_id < 0:
            raise ValueError("model_file 中找不到 gripper0_eef / gripper0_leftfinger")
        self.nq = self.model.nq

    def ee_pose(self, qpos_robot_and_objects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """给定完整 qpos,返回 ``(位置, 朝向矩阵)``。

        朝向用 ``gripper0_leftfinger``(与 ``obs/ee_ori`` 一致),
        位置用 ``gripper0_eef``(与 ``obs/ee_pos`` 一致)。
        """
        self.data.qpos[:] = np.asarray(qpos_robot_and_objects, dtype=np.float64)
        import mujoco

        mujoco.mj_forward(self.model, self.data)
        pos = self.data.xpos[self._eef_id].copy()
        R = self.data.xmat[self._finger_id].reshape(3, 3).copy()
        return pos, R


# ---------------------------------------------------------------------------
# CPU 精确 IK(单 demo 校验)
# ---------------------------------------------------------------------------
class UR5eCpuIK:
    """复用 ``assets/ur5e_2f85/kinematics.py`` 的 UR5e IK。

    * 严格遵守 MJCF 关节限位;
    * 失败时用上一帧解 warm start 重试;
    * 全部失败则返回 ``None``(调用方必须记录失败帧,不能静默写错数据)。
    """

    def __init__(self, robot_xml=None, seed=None):
        ensure_assets_on_path()
        from ur5e_2f85.kinematics import Kinematics  # noqa: E402

        self.kin = Kinematics(robot_xml)
        self.seed = np.zeros(6) if seed is None else np.asarray(seed, dtype=np.float64)
        self.n_fail = 0
        self.n_solve = 0

    def solve(self, T_base_tcp: np.ndarray, warm_start: bool = True) -> np.ndarray | None:
        """解 IK,返回 6 个关节角(弧度)或 ``None``。"""
        self.n_solve += 1
        T = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4)
        seeds = [self.seed]
        if warm_start:
            seeds.append(self.seed)
        for seed in seeds:
            try:
                q = self.kin.ik(T, seed)
                self.seed = q
                return q
            except ValueError:
                continue
        # 再用 ik_near 做一次局部求解
        try:
            q = self.kin.ik_near(T, self.seed)
            self.seed = q
            return q
        except ValueError:
            pass
        self.n_fail += 1
        return None

    def fk(self, q: np.ndarray) -> np.ndarray:
        """基座系下的 TCP 位姿。"""
        return self.kin.fk(np.asarray(q, dtype=np.float64))


# ---------------------------------------------------------------------------
# GPU 批量 IK(全量录制)
# ---------------------------------------------------------------------------
class UR5eGpuIK:
    """Genesis GPU 批量 IK。

    用法::

        q, err = gpu_ik.solve(pos=(N,3), quat=(N,4), init_qpos=(N,6))

    ``pos`` / ``quat`` 为世界系目标;``quat`` 是 **wxyz**。
    失败的 env 会在返回结果里被标记(``err`` 超过阈值),由调用方决定跳过还是回退。
    """

    def __init__(self, robot, tcp_link, arm_dofs, cfg: dict | None = None):
        self.robot = robot
        self.tcp_link = tcp_link
        self.arm_dofs = list(arm_dofs)
        g = (cfg or {}).get("gpu", {})
        self.max_samples = int(g.get("max_samples", 20))
        self.max_solver_iters = int(g.get("max_solver_iters", 20))
        self.pos_tol = float(g.get("pos_tol", 5e-4))
        self.rot_tol = float(g.get("rot_tol", 5e-3))
        self.damping = float(g.get("damping", 0.01))
        self.respect_joint_limit = bool(g.get("respect_joint_limit", True))

    def solve(self, pos, quat_wxyz, init_qpos=None, envs_idx=None):
        """批量解 IK,返回 ``(qpos, err_pose)``。

        ``err_pose`` 是 (N, 6) 的位姿误差 [dx,dy,dz,drx,dry,drz];
        误差超标的 env 视为失败。
        """
        q, err = self.robot.inverse_kinematics(
            link=self.tcp_link,
            pos=np.asarray(pos, dtype=np.float64),
            quat=np.asarray(quat_wxyz, dtype=np.float64),
            init_qpos=init_qpos,
            dofs_idx_local=self.arm_dofs,
            respect_joint_limit=self.respect_joint_limit,
            max_samples=self.max_samples,
            max_solver_iters=self.max_solver_iters,
            damping=self.damping,
            pos_tol=self.pos_tol,
            rot_tol=self.rot_tol,
            return_error=True,
            envs_idx=envs_idx,
        )
        return q, err


# ---------------------------------------------------------------------------
# 夹爪
# ---------------------------------------------------------------------------
def panda_finger_to_ur5e(q_panda: float, cfg: dict | None = None) -> float:
    """Panda 手指 qpos -> 2F-85 手指 qpos。

    Panda  指尖间距 = ``panda_rest_gap`` + 2 * |q_panda|   (q ∈ [0, 0.04])
    2F-85  指尖间距 = ``ur5e_rest_gap``  + 2 * q_2f85      (q ∈ [0, 0.0425])

    q_panda 取绝对值:左手关节范围是 [0, 0.04],右手是 [-0.04, 0],
    两者张开时符号相反,绝对值才是"张开量"。
    """
    g = (cfg or {}).get("gripper", {}) if cfg else {}
    gain = float(g.get("gain", 1.0))
    offset = float(g.get("offset", -0.0011))
    return float(np.clip(gain * abs(float(q_panda)) + offset, 0.0, 0.0425))


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------
def target_to_ur5e_base(T_panda_ee_world: np.ndarray, alignment: Alignment) -> np.ndarray:
    """Panda EE 世界位姿 -> UR5e 基座系下的 TCP 目标位姿。"""
    return alignment.panda_ee_to_ur5e_tcp_base(T_panda_ee_world)


def quat_from_matrix_wxyz(R) -> np.ndarray:
    """3x3 旋转矩阵 -> wxyz 四元数。"""
    return matrix_to_quat_wxyz(R)
