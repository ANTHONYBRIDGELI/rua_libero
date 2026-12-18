#!/usr/bin/env python3
"""RUA —— 大模型调用底层接口控制机器人 demo 的 Genesis 仿真环境。

本模块提供 :class:`RobotEnv`：一个面向工具调用（move_to / set_gripper /
check_success / render_frame 等）的单任务机器人环境。

设计要点
========
* **场景**：UR5e + Robotiq 2F-85 + 地平面 + 任务物体 + 静态 basket + agentview
  相机（LIBERO 视角，位姿/视场取自 ``scripts/config/genesis.yaml``）。
* **物理**：dt=0.002 s、substeps=1、重力 -9.81；按经验标定开启
  ``friction_cone=elliptic``、``impratio=20``、``box_box_detection=True``、
  ``enable_torsional_friction=True``，并给足迭代数，使抓取/搬运稳定。
* **机器人控制**：复用 ``assets/ur5e_2f85/controller.py::ArmController``
  （关节力矩 PD + MuJoCo 重力补偿 + 手指力控）。末端笛卡尔目标通过
  ``assets/ur5e_2f85/kinematics.py::Kinematics``（MuJoCo 精确 FK/IK）转换到
  基座系求解；顶抓姿态为 ``R = Rz(yaw) @ Rx(pi)``（TCP +z 朝世界 -z）。
* **夹爪**：``ArmController.command`` 的 ``finger_force`` 正=闭合；本环境用
  ``force = clip(400*(q_cur - q_target) + 3*dq, -20, 20)`` 的力律跟踪每指目标
  0~0.0425 m（总开口 0~0.085 m）。
* **禁止作弊**：除 ``reset`` 复位物体外，不直接改写任何动态物体位姿。
* **Basket**：去掉 freejoint 后作为固定基座实体加载（等效每步 pin 住），
  不会被机械臂撞飞，也省去了每步 set_pos/set_quat 的开销；其
  ``contain_region`` site 信息保持与 ``assets/objects/basket/basket.xml`` 一致。
* **Reset 复用**：每个 ``RobotEnv`` 只在自己的 ``__init__`` 中构建一次 Genesis
  scene；``reset()`` 只重置机器人/物体状态并复用同一 scene。``gs.init`` 由
  模块级标志保证每个进程只调用一次，因此同进程可以顺序创建多个 task 的 env
  （不同 task 各建一个 scene，用完可调用 ``close()`` 释放显存）。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# 允许从仓库根目录直接 import scripts.rua
from scripts.genesis.common import (
    ROOT,
    import_genesis,
    load_config,
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
    T_from_pos_quat,
    to_numpy,
)
from scripts.genesis import mjcf_patch, scene as scene_mod
from .four_bar import (
    DRIVER_CLOSED,
    DRIVER_OPEN,
    GRIP_JOINT_NAMES,
    calibrate_full_gripper,
    get_four_bar_table,
)

TASKS_YAML = ROOT / "scripts" / "config" / "tasks.yaml"
GENESIS_YAML = ROOT / "scripts" / "config" / "genesis.yaml"

#: 物理步长 / 物理步数换算
SIM_DT = 0.002
#: 帧记录采样间隔（约 20 fps 仿真时间）
FRAME_INTERVAL_S = 0.05
#: 2F-85 单指最大张开量（米）
FINGER_MAX = 0.0425
#: 夹爪力律参数（与评测适配器一致：kp=400, kd=3, 限幅 ±20 N）
GRIPPER_KP = 400.0
GRIPPER_KD = 3.0
GRIPPER_FORCE_LIMIT = 20.0
#: 完整 4-bar 夹爪（robot_full.xml）的 Genesis 原生位置 PD 参数（静态标定）
GRIPPER_FULL_KP = 5.0
GRIPPER_FULL_KV = 0.5
GRIPPER_FULL_FORCE_LIMIT = 1.0
#: 完整夹爪 set_gripper 的默认仿真时长（含到达目标后的短暂保持）
GRIPPER_FULL_DURATION = 1.0
#: 顶抓姿态下手腕/夹爪的默认运动学限制
MAX_CART_SPEED = 0.50       # m/s（余弦速度曲线峰值）
MAX_YAW_SPEED_DEG = 120.0   # deg/s
MIN_MOVE_TIME = 0.30        # s
MOVE_HOLD_TIME = 0.40       # s，到达目标后保持，让关节 PD 收敛到目标

#: 默认 home TCP 位姿（世界系）与 home yaw
HOME_TCP_POS = (0.0, -0.15, 0.35)
HOME_YAW_DEG = 0.0

#: TCP 目标允许的工作空间范围（世界系，米）。超出直接报错，不做静默截断。
WORKSPACE_MIN = (-0.20, -0.40, 0.0)
WORKSPACE_MAX = (0.25, 0.38, 0.55)

#: basket 的 contain_region site（与 assets/objects/basket/basket.xml 保持一致）
BASKET_CONTAIN_LOCAL_POS = np.array([0.0, 0.0, 0.07185], dtype=np.float64)
BASKET_CONTAIN_HALF_SIZE = np.array([0.06108, 0.06108, 0.06949], dtype=np.float64)
#: 成功判据容差（米）
SUCCESS_XY_MARGIN = 0.02
SUCCESS_Z_MARGIN_TOP = 0.02
SUCCESS_Z_MARGIN_BOTTOM = 0.02

#: reset 后为了让物体/控制器稳定而空跑的物理时间（不计入 sim_time）
RESET_SETTLE_TIME = 0.30

#: 需要给 y-up 物体加 Rx(+90°) 的类别（物体 MJCF 局部 +y 为竖立长轴）
Y_UP_CATEGORIES = {
    "alphabet_soup",
    "tomato_sauce",
    "milk",
    "ketchup",
    "salad_dressing",
    "orange_juice",
}


# ---------------------------------------------------------------------------
# genesis 单进程只初始化一次
# ---------------------------------------------------------------------------
_GS = None


def _ensure_gs_init(gpu_index: int = 0):
    """确保当前进程的 Genesis 已初始化且只初始化一次。"""
    global _GS
    if _GS is not None:
        return _GS
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    gs = import_genesis()
    if not getattr(gs, "_initialized", False):
        backend = gs.gpu
        try:
            gs.init(backend=backend, logging_level="warning")
        except Exception:
            # 某些环境在已初始化时报错；以 _initialized 标志为准
            if not getattr(gs, "_initialized", False):
                raise
    _GS = gs
    return gs


# ---------------------------------------------------------------------------
# 任务配置
# ---------------------------------------------------------------------------
def load_tasks_yaml(path: str | Path | None = None) -> dict[str, dict]:
    """读取 tasks.yaml，返回 ``{task_id: task_dict}``。"""
    p = Path(path) if path is not None else TASKS_YAML
    with p.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp) or {}
    tasks = data.get("tasks") or []
    out = {}
    for t in tasks:
        tid = str(t["task_id"])
        out[tid] = t
    return out


def load_task(task_id: str, path: str | Path | None = None) -> dict:
    tasks = load_tasks_yaml(path)
    if task_id not in tasks:
        raise KeyError(f"未知 task_id={task_id!r}；可用: {sorted(tasks)}")
    return tasks[task_id]


# ---------------------------------------------------------------------------
# 让 ArmController 适配 Genesis 的 batch 维度（n_envs=1）
# ---------------------------------------------------------------------------
def _to_1d(value) -> np.ndarray:
    return np.asarray(to_numpy(value), dtype=np.float64).reshape(-1)


class _LinkShim:
    def __init__(self, link):
        self._link = link

    def __getattr__(self, name):
        return getattr(self._link, name)

    def get_pos(self, **kwargs):
        return _to_1d(self._link.get_pos(**kwargs))

    def get_quat(self, **kwargs):
        return _to_1d(self._link.get_quat(**kwargs))


class _SolverShim:
    def __init__(self, solver):
        self._solver = solver

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def get_gravity(self):
        return _to_1d(self._solver.get_gravity())


class _RobotShim:
    """把 Genesis robot entity 的 batch 维度压成一维，供 ArmController 使用。"""

    def __init__(self, robot):
        self._robot = robot
        self.solver = _SolverShim(robot.solver)

    def __getattr__(self, name):
        return getattr(self._robot, name)

    def get_link(self, name):
        return _LinkShim(self._robot.get_link(name))

    def get_dofs_position(self, dofs_idx_local=None, envs_idx=None):
        return _to_1d(self._robot.get_dofs_position(dofs_idx_local, envs_idx=envs_idx))

    def get_dofs_velocity(self, dofs_idx_local=None, envs_idx=None):
        return _to_1d(self._robot.get_dofs_velocity(dofs_idx_local, envs_idx=envs_idx))

    def control_dofs_force(self, force, dofs_idx_local=None, envs_idx=None):
        f = np.asarray(force, dtype=np.float64)
        if f.ndim == 1:
            f = f[None, :]
        return self._robot.control_dofs_force(f, dofs_idx_local, envs_idx=envs_idx)


# ---------------------------------------------------------------------------
# 主环境类
# ---------------------------------------------------------------------------
class RobotEnv:
    """UR5e + 2F-85 单任务抓取放置环境。

    参数
    ----
    task_id : tasks.yaml 中的任务 id（例如 ``pick_alphabet_soup``）。
    gpu_index : 物理 GPU 序号（默认 0；仅在启动进程前未设置 CUDA_VISIBLE_DEVICES
        时生效）。
    render_res : 渲染分辨率（方形，默认 512）。
    gripper_mode : "simple"（默认，简化 slide-finger robot.xml）或 "full"
        （完整 4-bar 连杆 robot_full.xml：8 个夹爪关节 + 真实指垫碰撞，
        TCP 位于闭合抓取中心）。
    """

    def __init__(
        self, task_id: str, gpu_index: int = 0, render_res: int = 512,
        gripper_mode: str | None = None, log=print,
    ):
        self.task_id = str(task_id)
        self.task = load_task(self.task_id)
        self.instruction = str(self.task["instruction"])
        self.target = str(self.task["target"])
        self.obj_poses = dict(self.task["objects"])
        self.render_res = int(render_res)
        self.gpu_index = int(gpu_index)
        self._log = log

        self.gs = _ensure_gs_init(self.gpu_index)
        self._cfg = load_config(GENESIS_YAML)
        cfg_mode = (self._cfg.get("scene", {}).get("robot", {}) or {}).get("gripper_mode", "simple")
        self.gripper_mode = str(gripper_mode if gripper_mode is not None else cfg_mode).strip().lower()
        if self.gripper_mode not in ("simple", "full"):
            raise ValueError(f"gripper_mode 只能是 simple / full，收到 {self.gripper_mode!r}")
        self._full_gripper = self.gripper_mode == "full"
        self._closed = False

        # 物理状态记录
        self.dt = SIM_DT
        self._sim_time = 0.0
        self._next_frame_t = FRAME_INTERVAL_S
        self.frame_records: list[dict] = []
        self._record_frames_enabled = True
        self._wall_start = time.time()

        # 从配置读取机器人基座位姿
        rcfg = self._cfg["scene"]["robot"]
        base_pos = np.asarray(rcfg.get("base_pos", [-0.6, 0.0, 0.0]), dtype=np.float64)
        base_pos = base_pos + np.array([0.0, 0.0, float(rcfg.get("base_z_offset", 0.0))])
        base_quat = np.asarray(rcfg.get("base_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        self._base_T = T_from_pos_quat(base_pos, base_quat)

        # 构建（每个 env 只建一次）scene 与控制器
        self._build_scene()
        self._setup_controller()

        # 控制状态
        self._q_cmd = self._home_q.copy()
        self._gripper_target_single = FINGER_MAX  # 简化夹爪：单指目标（米）
        if self._full_gripper:
            self._grip_q_cmd = self._four_bar.solve(DRIVER_OPEN).copy()
            self._grip_driver_target = DRIVER_OPEN
        self._yaw_deg_cmd = float(HOME_YAW_DEG)

        # 完成首次 reset（会 settle 并清零记录）
        self.reset()

    # ------------------------------------------------------------------
    # 构建场景 / 控制器
    # ------------------------------------------------------------------
    def _build_scene(self) -> None:
        gs = self.gs
        cfg = self._cfg
        vis_cfg = cfg["scene"]["vis"]
        vis_kwargs = {"split_envs": True}
        if "ambient_light" in vis_cfg:
            vis_kwargs["ambient_light"] = tuple(vis_cfg["ambient_light"])
        if "background_color" in vis_cfg:
            vis_kwargs["background_color"] = tuple(vis_cfg["background_color"])
        if "shadow" in vis_cfg:
            vis_kwargs["shadow"] = bool(vis_cfg["shadow"])
        if "lights" in vis_cfg:
            from genesis.options.vis import DirectionalLight

            vis_kwargs["lights"] = [
                DirectionalLight(
                    dir=tuple(l["dir"]),
                    color=tuple(l.get("color", [1.0, 1.0, 1.0])),
                    intensity=float(l.get("intensity", 1.0)),
                )
                for l in vis_cfg["lights"]
            ]

        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=SIM_DT,
                substeps=1,
                gravity=tuple(cfg["scene"]["gravity"]),
            ),
            rigid_options=gs.options.RigidOptions(
                # 标定：椭圆摩擦锥 + 高 impratio + box_box + 扭转摩擦 + 足够迭代
                iterations=100,
                ls_iterations=50,
                friction_cone=gs.friction_cone.elliptic,
                impratio=20.0,
                box_box_detection=True,
                enable_torsional_friction=True,
            ),
            vis_options=gs.options.VisOptions(**vis_kwargs),
            show_viewer=False,
        )

        # ---------------- 地面 ----------------
        ground_cfg = cfg["scene"]["ground"]
        sx, sy = ground_cfg.get("size", [3.0, 3.0])
        scene.add_entity(
            morph=gs.morphs.Plane(
                pos=(0.0, 0.0, float(ground_cfg.get("z", 0.0))),
                plane_size=(sx, sy),
            ),
            surface=gs.surfaces.Default(
                color=tuple(ground_cfg.get("color", [0.8, 0.8, 0.8, 1.0]))
            ),
        )

        # ---------------- 机器人 ----------------
        if self._full_gripper:
            # 完整 Robotiq 2F-85 4-bar 连杆模型（14 DOF = 6 臂 + 8 夹爪关节）
            robot_xml = ROOT / "assets" / "ur5e_2f85" / "robot_full.xml"
        else:
            robot_xml = Path(cfg["paths"]["robot_xml"])
            if not robot_xml.is_absolute():
                robot_xml = ROOT / robot_xml
        base_pos = self._base_T[:3, 3]
        base_quat = np.asarray(
            cfg["scene"]["robot"].get("base_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64
        )
        robot = scene.add_entity(
            morph=gs.morphs.MJCF(
                file=str(robot_xml),
                pos=tuple(base_pos),
                quat=tuple(base_quat),
            )
        )

        # ---------------- 物体（含 basket） ----------------
        # 补丁后的物体 MJCF 放在允许的调试输出目录，避免写仓库其它位置。
        patch_dir = ROOT / "output" / "debug" / "rua_env" / "mjcf"
        patch_dir.mkdir(parents=True, exist_ok=True)
        objects = {}
        for cat, pose in self.obj_poses.items():
            xml_path = mjcf_patch.patch_object_mjcf(cat, output_dir=patch_dir)
            if cat == "basket":
                # basket 固定（静态障碍物）：去掉 freejoint，由 Genesis 作为固定基座
                # 实体加载；这样无需每步 set_pos/set_quat pin 住，也不会被撞飞。
                xml_path = self._make_static_mjcf(xml_path, patch_dir / "basket_static.xml")
            pos = pose["pos"]
            quat = pose["quat_wxyz"]
            morph = gs.morphs.MJCF(
                file=str(xml_path),
                pos=tuple(np.asarray(pos, dtype=np.float64).reshape(3)),
                quat=tuple(np.asarray(quat, dtype=np.float64).reshape(4)),
            )
            objects[cat] = scene.add_entity(morph=morph)

        # ---------------- 相机（agentview） ----------------
        av = cfg["cameras"]["agentview"]
        cam = scene.add_camera(
            res=(self.render_res, self.render_res),
            pos=tuple(av["pos"]),
            lookat=(0.0, 0.0, 0.0),
            fov=float(av.get("fovy", 45.0)),
        )
        cameras = {"agentview": cam}

        scene.build(n_envs=1)
        # build 后设置精确位姿（LIBERO agentview）
        cam.set_pose(transform=T_from_pos_quat(av["pos"], av["quat_wxyz"]))

        self._scene = scene
        self._robot = robot
        self._objects = objects
        self._cameras = cameras
        self._tcp_link = robot.get_link("tcp")

        # basket 固定位姿（世界系）
        bpose = self.obj_poses["basket"]
        self._basket_fixed_pos = np.asarray(bpose["pos"], dtype=np.float64).reshape(3).copy()
        self._basket_fixed_quat = (
            np.asarray(bpose["quat_wxyz"], dtype=np.float64).reshape(4).copy()
        )
        self._log(
            f"[rua] scene built task={self.task_id}; objects={list(objects)}; "
            f"res={self.render_res}"
        )

    @staticmethod
    def _make_static_mjcf(src_xml: Path, dst_xml: Path) -> Path:
        """把带 freejoint 的物体 MJCF 改成固定基座版本（去掉 freejoint）。"""
        import xml.etree.ElementTree as ET

        tree = ET.parse(src_xml)
        root = tree.getroot()
        for body in root.find("worldbody").iter("body"):
            for fj in list(body.findall("freejoint")):
                body.remove(fj)
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        tree.write(dst_xml, encoding="utf-8", xml_declaration=True)
        return dst_xml

    def _setup_controller(self) -> None:
        from scripts.genesis.common import ensure_assets_on_path

        ensure_assets_on_path()
        from ur5e_2f85.controller import ArmController  # noqa: E402

        if self._full_gripper:
            robot_full_xml = ROOT / "assets" / "ur5e_2f85" / "robot_full.xml"
            self._four_bar = get_four_bar_table(robot_full_xml)
            self._full_calib = calibrate_full_gripper(robot_full_xml)
            # ArmController 只负责 6 个臂关节（finger_joint_names=()）；
            # 完整 4-bar 夹爪的 8 个关节由 Genesis 原生限力位置 PD 驱动。
            self._controller = ArmController(
                _RobotShim(self._robot),
                model_path=robot_full_xml,
                finger_joint_names=(),
            )
            self._kin = self._controller.kinematics
            self._arm_dofs = list(self._controller.arm_dofs)
            self._grip_dofs = [
                self._robot.get_joint(name).dofs_idx_local[0] for name in GRIP_JOINT_NAMES
            ]
            self._finger_dofs = []
            self._all_dofs = self._arm_dofs + self._grip_dofs
            # 夹爪关节力控/位置控制配置（静态标定参数）
            n_grip = len(self._grip_dofs)
            self._robot.set_dofs_kp(
                np.full(n_grip, GRIPPER_FULL_KP), dofs_idx_local=self._grip_dofs
            )
            self._robot.set_dofs_kv(
                np.full(n_grip, GRIPPER_FULL_KV), dofs_idx_local=self._grip_dofs
            )
            self._robot.set_dofs_force_range(
                np.full(n_grip, -GRIPPER_FULL_FORCE_LIMIT),
                np.full(n_grip, GRIPPER_FULL_FORCE_LIMIT),
                dofs_idx_local=self._grip_dofs,
            )
        else:
            self._controller = ArmController(_RobotShim(self._robot))
            self._kin = self._controller.kinematics
            self._arm_dofs = list(self._controller.arm_dofs)
            self._finger_dofs = list(self._controller.finger_dofs)
            self._all_dofs = self._arm_dofs + self._finger_dofs
        self._joint_lower = np.asarray(self._controller.kinematics.lower, dtype=np.float64)
        self._joint_upper = np.asarray(self._controller.kinematics.upper, dtype=np.float64)

        # 求 home 关节角（顶抓姿态）。
        # 注意：UR5e 基座坐在地板上，必须选“肘部朝上”的解支（elbow 为负），
        # 否则伸到地面附近时前臂会穿过地板被物理卡住。该种子对应
        # home TCP=(0,-0.15,0.35) 的肘部朝上分支。
        T_home_world = self._make_top_T(HOME_TCP_POS, HOME_YAW_DEG)
        T_home_base = np.linalg.inv(self._base_T) @ T_home_world
        up_seed = np.array([3.115, -1.84, -1.224, -1.649, 1.571, 3.115])
        try:
            self._home_q = self._kin.ik(T_home_base, up_seed)
        except ValueError:
            self._home_q = self._kin.ik(T_home_base, np.zeros(6))
        self._home_q = np.clip(self._home_q, self._joint_lower, self._joint_upper)

        # 用于 IK 路径的地板碰撞检查：这些 body 原点离地不能太低
        import mujoco

        self._floor_check_names = (
            "upper_arm_link", "forearm_link", "wrist_1_link",
            "wrist_2_link", "wrist_3_link", "base_mount",
            "base_robotiq_2f85",
        )
        self._floor_check_ids = []
        for n in self._floor_check_names:
            idx = mujoco.mj_name2id(self._kin.model, mujoco.mjtObj.mjOBJ_BODY, n)
            if idx >= 0:
                self._floor_check_ids.append(idx)

    def _min_arm_link_z(self, q: np.ndarray) -> float:
        """给定关节角，返回关键臂杆件原点在世界系的最小 z（地板碰撞检查）。"""
        import mujoco

        kin = self._kin
        kin.data.qpos[:] = kin.model.qpos0
        kin.data.qpos[kin.q_indices] = q
        mujoco.mj_kinematics(kin.model, kin.data)
        zmin = float("inf")
        for bid in self._floor_check_ids:
            p = kin.data.xpos[bid]
            pw = self._base_T[:3, :3] @ p + self._base_T[:3, 3]
            zmin = min(zmin, float(pw[2]))
        return zmin

    # ------------------------------------------------------------------
    # 位姿 / 状态工具
    # ------------------------------------------------------------------
    @staticmethod
    def _make_top_T(pos, yaw_deg: float) -> np.ndarray:
        """顶抓目标世界位姿：R = Rz(yaw) @ Rx(pi)，+z 朝世界 -z。"""
        from scipy.spatial.transform import Rotation

        R = Rotation.from_euler("z", float(yaw_deg), degrees=True).as_matrix() @ (
            Rotation.from_euler("x", np.pi).as_matrix()
        )
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
        return T

    @staticmethod
    def _yaw_from_R(R: np.ndarray) -> float:
        """从顶抓旋转矩阵提取世界 z 偏航角（弧度）。"""
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _tcp_pos(self) -> np.ndarray:
        return _to_1d(self._tcp_link.get_pos())[:3]

    def _tcp_quat_wxyz(self) -> np.ndarray:
        q = _to_1d(self._tcp_link.get_quat())[:4]
        n = np.linalg.norm(q)
        return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

    def _arm_q(self) -> np.ndarray:
        q = _to_1d(self._robot.get_dofs_position(self._arm_dofs))[:6]
        return np.clip(q, self._joint_lower, self._joint_upper)

    def _finger_q(self) -> np.ndarray:
        return _to_1d(self._robot.get_dofs_position(self._finger_dofs))[:2]

    def _grip_driver_q(self) -> float:
        """完整夹爪当前左右 driver 关节角均值（0=张开，0.8=闭合）。"""
        q = _to_1d(self._robot.get_dofs_position(self._grip_dofs))
        # GRIP_JOINT_NAMES: right_driver 索引 0，left_driver 索引 4
        return float(0.5 * (q[0] + q[4]))

    def _gripper_opening(self) -> float:
        if self._full_gripper:
            # 用标定的 driver->开口距离曲线，而不是把 8 个关节角直接相加
            return float(np.clip(self._four_bar.gap_at(self._grip_driver_q()), 0.0, self._four_bar.gap_open * 1.05))
        q = self._finger_q()
        return float(np.clip(np.sum(q), 0.0, 2.0 * FINGER_MAX))

    def _object_aabb(self, cat: str) -> tuple[np.ndarray, np.ndarray]:
        aabb = np.asarray(to_numpy(self._objects[cat].get_AABB()), dtype=np.float64)
        aabb = aabb.reshape(2, 3)
        return aabb[0].copy(), aabb[1].copy()

    def _object_origin(self, cat: str) -> np.ndarray:
        return _to_1d(self._objects[cat].get_pos())[:3]

    def _contain_region_world(self) -> dict:
        """把 basket 的 contain_region site 变换到世界系。"""
        pos = _to_1d(self._objects["basket"].get_pos())[:3]
        quat = _to_1d(self._objects["basket"].get_quat())[:4]
        quat = quat / max(np.linalg.norm(quat), 1e-12)
        R = quat_wxyz_to_matrix(quat)
        center = pos + R @ BASKET_CONTAIN_LOCAL_POS
        return {
            "basket_pos": pos,
            "basket_quat_wxyz": quat,
            "basket_R": R,
            "center": center,
            "half": BASKET_CONTAIN_HALF_SIZE.copy(),
        }

    def _pin_basket(self) -> None:
        """basket 已作为固定基座实体加载，无需每步 pin；保留空方法兼容接口。"""
        return

    # ------------------------------------------------------------------
    # 物理推进 / 控制
    # ------------------------------------------------------------------
    def _apply_control(self) -> None:
        q_target = np.clip(self._q_cmd, self._joint_lower, self._joint_upper)
        if self._full_gripper:
            # 手臂：ArmController 只下发 6 个臂关节力矩（含全夹爪姿态的重力补偿）
            self._controller.command(q_target)
            # 夹爪：8 个关节使用 Genesis 原生位置 PD，目标来自 4-bar 标定曲线
            self._robot.control_dofs_position(self._grip_q_cmd, dofs_idx_local=self._grip_dofs)
            return
        finger_q = self._finger_q()
        finger_dq = _to_1d(self._robot.get_dofs_velocity(self._finger_dofs))[:2]
        current = float(np.mean(finger_q))
        dq = float(np.mean(finger_dq))
        # 当前开度大于目标 -> 要闭合 -> 正力；ArmController 内部取负号施加到手指
        force = float(
            np.clip(
                GRIPPER_KP * (current - float(self._gripper_target_single))
                + GRIPPER_KD * dq,
                -GRIPPER_FORCE_LIMIT,
                GRIPPER_FORCE_LIMIT,
            )
        )
        self._controller.command(q_target, force)

    def _step_physics(self, n: int = 1, record: bool = True) -> None:
        """推进 ``n`` 个物理步（每步调用控制器 + pin basket + 按需采样渲染）。"""
        for _ in range(int(n)):
            self._apply_control()
            self._pin_basket()
            self._scene.step()
            self._pin_basket()
            self._sim_time += self.dt
            if record and self._record_frames_enabled:
                # 容差避免浮点累计误差漏采样
                if self._sim_time + 1e-9 >= self._next_frame_t:
                    frame = self.render_frame()
                    self.frame_records.append(
                        {
                            "sim_time": float(round(self._sim_time, 6)),
                            "wall_time": float(time.time()),
                            "frame": frame,
                        }
                    )
                    self._next_frame_t += FRAME_INTERVAL_S
                    # 若落后超过一个采样间隔，直接对齐到下一个未来时刻
                    if self._next_frame_t <= self._sim_time:
                        k = int(np.floor((self._sim_time - self._next_frame_t) / FRAME_INTERVAL_S)) + 1
                        self._next_frame_t += k * FRAME_INTERVAL_S

    # ------------------------------------------------------------------
    # 对外 API
    # ------------------------------------------------------------------
    def reset(self) -> dict:
        """复位机器人到 home、物体到任务初始位姿，settle 稳定，清空时间/帧记录。"""
        # 1) 机器人回 home、零速度、夹爪打开
        q_home = self._home_q.copy()
        if self._full_gripper:
            q_grip = self._four_bar.solve(DRIVER_OPEN)
            self._robot.set_dofs_position(
                np.r_[q_home, q_grip], dofs_idx_local=self._all_dofs, zero_velocity=True
            )
            self._grip_q_cmd = q_grip.copy()
            self._grip_driver_target = DRIVER_OPEN
            self._robot.control_dofs_position(q_grip, dofs_idx_local=self._grip_dofs)
        else:
            self._robot.set_dofs_position(
                np.r_[q_home, FINGER_MAX, FINGER_MAX], dofs_idx_local=self._all_dofs, zero_velocity=True
            )
        # 2) 动态物体回任务初始位姿（reset 允许 set pose；basket 为固定实体）
        for cat, pose in self.obj_poses.items():
            if cat == "basket":
                continue
            scene_mod.set_object_pose(
                self._objects[cat],
                np.asarray(pose["pos"], dtype=np.float64),
                np.asarray(pose["quat_wxyz"], dtype=np.float64),
            )
        self._q_cmd = q_home
        self._gripper_target_single = FINGER_MAX
        self._yaw_deg_cmd = float(HOME_YAW_DEG)

        # 3) settle（不记录帧、不计入 sim_time）
        self._record_frames_enabled = False
        self._sim_time = 0.0
        n_settle = int(round(RESET_SETTLE_TIME / self.dt))
        for _ in range(n_settle):
            self._apply_control()
            self._pin_basket()
            self._scene.step()
            self._pin_basket()
        self._record_frames_enabled = True

        # 4) 清空 episode 计时与帧记录
        self._sim_time = 0.0
        self._next_frame_t = FRAME_INTERVAL_S
        self.frame_records = []
        self._wall_start = time.time()
        return self.get_state()

    @property
    def sim_time(self) -> float:
        return float(self._sim_time)

    def get_camera_names(self) -> list[str]:
        return list(self._cameras.keys())

    def render_frame(self) -> np.ndarray:
        """渲染 agentview 当前帧（uint8, HxWx3，无额外翻转）。"""
        cam = self._cameras["agentview"]
        out = cam.render(force_render=True)
        rgb = out[0] if isinstance(out, (tuple, list)) else getattr(out, "rgb", out)
        arr = np.asarray(to_numpy(rgb))
        if arr.ndim == 4:
            arr = arr[0]
        return np.ascontiguousarray(arr.astype(np.uint8))

    def record_frame_now(self) -> np.ndarray:
        """立刻渲染当前帧并写入 frame_records（wall_time=time.time()）。"""
        frame = self.render_frame()
        self.frame_records.append(
            {
                "sim_time": float(round(self._sim_time, 6)),
                "wall_time": float(time.time()),
                "frame": frame,
            }
        )
        return frame

    def get_state(self) -> dict:
        """返回 JSON 可序列化状态。"""
        tcp_pos = self._tcp_pos()
        tcp_quat = self._tcp_quat_wxyz()
        objects_state: dict[str, Any] = {}
        for cat in self.obj_poses:
            if cat == "basket":
                continue
            lo, hi = self._object_aabb(cat)
            center = 0.5 * (lo + hi)
            origin = self._object_origin(cat)
            objects_state[cat] = {
                # pos 为物体世界 AABB 中心（物体几何中心），origin 为实体自由关节原点
                "pos": [float(x) for x in center],
                "origin": [float(x) for x in origin],
                "aabb_min": [float(x) for x in lo],
                "aabb_max": [float(x) for x in hi],
                "size": [float(x) for x in (hi - lo)],
            }

        region = self._contain_region_world()
        basket_pos = region["basket_pos"]
        basket_state = {
            "pos": [float(x) for x in basket_pos],
            "quat_wxyz": [float(x) for x in region["basket_quat_wxyz"]],
            "contain_center": [float(x) for x in region["center"]],
            "contain_half_size": [float(x) for x in region["half"]],
            "contain_local_pos": [float(x) for x in BASKET_CONTAIN_LOCAL_POS],
        }
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "sim_time": float(self._sim_time),
            "success": bool(self.check_success()),
            "robot": {
                "tcp_pos": [float(x) for x in tcp_pos],
                "tcp_quat_wxyz": [float(x) for x in tcp_quat],
                "gripper_opening_m": float(self._gripper_opening()),
                "gripper_mode": self.gripper_mode,
                **(
                    {
                        "grasp_center_offset_tcp_closed": [
                            float(x) for x in self._full_calib["grasp_center_offset_tcp_closed"]
                        ],
                        "pad_z_half_span_closed_m": float(
                            self._full_calib["pad_z_half_span_closed_m"]
                        ),
                    }
                    if self._full_gripper
                    else {}
                ),
            },
            "objects": objects_state,
            "basket": basket_state,
        }

    def check_success(self) -> bool:
        """目标物体 AABB 中心是否落在 basket 的 contain_region 盒内且已松开夹爪。

        额外要求夹爪基本张开（opening >= 0.075 m）：避免模型还夹着物体悬在篮口
        上方时就被判成功（真正的「放置」应当已经释放物体）。
        """
        if self.target not in self._objects:
            return False
        if self._gripper_opening() < 0.075:
            return False
        lo, hi = self._object_aabb(self.target)
        center = 0.5 * (lo + hi)
        region = self._contain_region_world()
        R = region["basket_R"]
        # 变到 basket 局部系，再相对 site 中心
        local = R.T @ (center - region["basket_pos"]) - BASKET_CONTAIN_LOCAL_POS
        half = region["half"]
        in_xy = bool(
            abs(local[0]) <= half[0] + SUCCESS_XY_MARGIN
            and abs(local[1]) <= half[1] + SUCCESS_XY_MARGIN
        )
        z_lo = -half[2] - SUCCESS_Z_MARGIN_BOTTOM
        z_hi = half[2] + SUCCESS_Z_MARGIN_TOP
        in_z = bool(z_lo <= local[2] <= z_hi)
        released = bool(self._gripper_opening() >= 0.075)
        return bool(in_xy and in_z and released)

    def check_success_detail(self) -> dict:
        """返回成功判据的详细数值（调试/汇报用）。"""
        lo, hi = self._object_aabb(self.target)
        center = 0.5 * (lo + hi)
        region = self._contain_region_world()
        R = region["basket_R"]
        local = R.T @ (center - region["basket_pos"]) - BASKET_CONTAIN_LOCAL_POS
        half = region["half"]
        in_xy = bool(
            abs(local[0]) <= half[0] + SUCCESS_XY_MARGIN
            and abs(local[1]) <= half[1] + SUCCESS_XY_MARGIN
        )
        z_lo = -half[2] - SUCCESS_Z_MARGIN_BOTTOM
        z_hi = half[2] + SUCCESS_Z_MARGIN_TOP
        in_z = bool(z_lo <= local[2] <= z_hi)
        released = bool(self._gripper_opening() >= 0.075)
        return {
            "success": bool(in_xy and in_z and released),
            "released": released,
            "gripper_opening_m": float(self._gripper_opening()),
            "target_center": center.tolist(),
            "contain_center": region["center"].tolist(),
            "target_local_in_contain": local.tolist(),
            "xy_limit": [
                float(half[0] + SUCCESS_XY_MARGIN),
                float(half[1] + SUCCESS_XY_MARGIN),
            ],
            "z_range": [float(z_lo), float(z_hi)],
            "in_xy": in_xy,
            "in_z": in_z,
        }

    def _plan_move(
        self, start_pos: np.ndarray, start_yaw_deg: float,
        goal_pos: np.ndarray, goal_yaw_deg: float, max_step_m: float,
    ) -> tuple[list[np.ndarray] | None, str | None]:
        """在笛卡尔直线 + 线性 yaw 路径上逐点求 IK，返回关节轨迹。"""
        dist = float(np.linalg.norm(goal_pos - start_pos))
        dyaw = float(goal_yaw_deg - start_yaw_deg)
        # 选最短旋转方向
        while dyaw > 180.0:
            dyaw -= 360.0
        while dyaw < -180.0:
            dyaw += 360.0
        goal_yaw_deg = start_yaw_deg + dyaw

        max_step_m = max(float(max_step_m), 0.002)
        n_seg = max(
            2,
            int(np.ceil(dist / max_step_m)),
            int(np.ceil(abs(dyaw) / 2.0)),
        )
        q_actual = self._arm_q()
        q_list = [q_actual.copy()]
        q_seed = q_actual.copy()
        for k in range(1, n_seg + 1):
            f = k / n_seg
            p = start_pos + f * (goal_pos - start_pos)
            yaw = start_yaw_deg + f * dyaw
            T_world = self._make_top_T(p, yaw)
            T_base = np.linalg.inv(self._base_T) @ T_world
            q_next = None
            try:
                q_next = self._kin.ik_near(T_base, q_seed)
            except ValueError:
                q_next = None
            if q_next is None:
                try:
                    q_next = self._kin.ik(T_base, q_seed)
                except ValueError as exc:
                    return None, f"IK failed at waypoint {k}/{n_seg}: {exc}"
            # 校验解精度
            T_fk = self._kin.fk(q_next)
            pos_err = float(np.linalg.norm(T_fk[:3, 3] - T_base[:3, 3]))
            # 角度误差
            R_err = T_base[:3, :3] @ T_fk[:3, :3].T
            tr = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
            rot_err = float(np.arccos(tr))
            if pos_err > 2e-4 or rot_err > 5e-3:
                return None, (
                    f"IK accuracy check failed at waypoint {k}/{n_seg}: "
                    f"pos_err={pos_err:.4g} rot_err={rot_err:.4g}"
                )
            # 防止关节跳变（IK 跳到另一支）
            if float(np.max(np.abs(q_next - q_seed))) > 0.5:
                return None, f"IK branch jump at waypoint {k}/{n_seg}"
            # 防止臂杆件穿过地板（IK 解存在但物理上会撞地）
            zmin = self._min_arm_link_z(q_next)
            if zmin < 0.03:
                return None, (
                    f"planned arm links dip below floor at waypoint {k}/{n_seg} "
                    f"(min link origin z={zmin:.4f})"
                )
            q_list.append(q_next)
            q_seed = q_next
        return q_list, None

    def _execute_joint_path(self, q_list: list[np.ndarray], duration: float) -> None:
        n_steps = max(1, int(np.ceil(duration / self.dt)))
        n_hold = max(1, int(round(MOVE_HOLD_TIME / self.dt)))
        n_wp = len(q_list) - 1
        for i in range(n_steps):
            u = i / float(n_steps)
            # 余弦缓动：首尾速度为 0
            s = 0.5 - 0.5 * np.cos(np.pi * u)
            pos_idx = s * n_wp
            k0 = int(np.floor(pos_idx))
            if k0 >= n_wp:
                q = q_list[-1]
            else:
                a = pos_idx - k0
                q = (1.0 - a) * q_list[k0] + a * q_list[k0 + 1]
            self._q_cmd = np.clip(q, self._joint_lower, self._joint_upper)
            self._step_physics(1, record=True)
        # 到达后短暂保持
        self._q_cmd = np.clip(q_list[-1].copy(), self._joint_lower, self._joint_upper)
        self._step_physics(n_hold, record=True)

    def move_to(
        self, x: float, y: float, z: float, yaw_deg: float | None = None,
        max_step_m: float = 0.01,
    ) -> dict:
        """TCP 平滑运动到世界系目标位置（保持顶抓姿态）。"""
        try:
            goal = np.array([float(x), float(y), float(z)], dtype=np.float64)
        except Exception:
            return self._move_error("invalid target coordinates")
        if not np.isfinite(goal).all():
            return self._move_error("target coordinates are not finite")
        for i, axis in enumerate("xyz"):
            if goal[i] < WORKSPACE_MIN[i] or goal[i] > WORKSPACE_MAX[i]:
                return self._move_error(
                    f"target {axis}={goal[i]:.4f} outside workspace "
                    f"[{WORKSPACE_MIN[i]}, {WORKSPACE_MAX[i]}]"
                )

        start_pos = self._tcp_pos()
        start_yaw = self._yaw_deg_cmd
        goal_yaw = start_yaw if yaw_deg is None else float(yaw_deg)
        if not np.isfinite(goal_yaw):
            return self._move_error("yaw_deg is not finite")

        q_list, err = self._plan_move(start_pos, start_yaw, goal, goal_yaw, max_step_m)
        if q_list is None:
            return self._move_error(err or "IK failed")

        dist = float(np.linalg.norm(goal - start_pos))
        dyaw = abs(goal_yaw - start_yaw)
        while dyaw > 180.0:
            dyaw = abs(dyaw - 360.0)
        # 余弦速度曲线峰值 = (pi/2) * dist / T
        t_dist = (np.pi / 2.0) * dist / MAX_CART_SPEED
        t_yaw = (np.pi / 2.0) * np.deg2rad(dyaw) / np.deg2rad(MAX_YAW_SPEED_DEG)
        duration = max(MIN_MOVE_TIME, float(t_dist), float(t_yaw))

        self._yaw_deg_cmd = float(self._normalize_yaw(goal_yaw))
        self._execute_joint_path(q_list, duration)

        tcp_pos = self._tcp_pos()
        tcp_quat = self._tcp_quat_wxyz()
        R = quat_wxyz_to_matrix(tcp_quat)
        from scipy.spatial.transform import Rotation

        rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
        pos_err = float(np.linalg.norm(tcp_pos - goal))
        return {
            "ok": True,
            "error": None,
            "tcp_pos": [float(v) for v in tcp_pos],
            "tcp_rpy_deg": [float(v) for v in rpy],
            "sim_time": float(self._sim_time),
            "pos_error_m": pos_err,
            "reached": bool(pos_err <= 0.01),
        }

    def move_relative(
        self, dx: float, dy: float, dz: float, yaw_deg: float | None = None,
        max_step_m: float = 0.01,
    ) -> dict:
        """相对当前 TCP 位置移动。"""
        cur = self._tcp_pos()
        try:
            goal = cur + np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
        except Exception:
            return self._move_error("invalid relative offset")
        return self.move_to(
            float(goal[0]), float(goal[1]), float(goal[2]),
            yaw_deg=yaw_deg, max_step_m=max_step_m,
        )

    @staticmethod
    def _normalize_yaw(deg: float) -> float:
        d = float(deg)
        while d > 180.0:
            d -= 360.0
        while d <= -180.0:
            d += 360.0
        return d

    def _move_error(self, msg: str) -> dict:
        tcp_pos = self._tcp_pos()
        tcp_quat = self._tcp_quat_wxyz()
        R = quat_wxyz_to_matrix(tcp_quat)
        from scipy.spatial.transform import Rotation

        rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
        return {
            "ok": False,
            "error": str(msg),
            "tcp_pos": [float(v) for v in tcp_pos],
            "tcp_rpy_deg": [float(v) for v in rpy],
            "sim_time": float(self._sim_time),
            "reached": False,
        }

    def set_gripper(self, state, duration_s: float | None = None) -> dict:
        """控制夹爪开合。

        state:
          * "open" / True / 1.0  -> 张开（简化夹爪单指 0.0425m；完整夹爪 driver=0）
          * "close" / False / 0.0 -> 闭合（简化夹爪单指 0；完整夹爪 driver=0.8）
          * 0.0~1.0 的浮点数       -> 按开度比例映射到目标
        """
        try:
            ratio = self._parse_gripper_state(state)
        except ValueError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "opening_m": float(self._gripper_opening()),
                "sim_time": float(self._sim_time),
            }
        if self._full_gripper:
            dur = GRIPPER_FULL_DURATION if duration_s is None else float(duration_s)
            target_driver = float(DRIVER_CLOSED * (1.0 - ratio))
            start_driver = float(np.clip(self._grip_driver_q(), DRIVER_OPEN, DRIVER_CLOSED))
            n_steps = max(1, int(round(dur / self.dt)))
            # 留出最后 ~0.2s 保持目标，让 4-bar 连杆/接触力稳定
            n_ramp = max(1, int(round(max(0.1, dur - 0.2) / self.dt)))
            for i in range(n_steps):
                u = min(1.0, (i + 1) / float(n_ramp))
                driver_cmd = start_driver + u * (target_driver - start_driver)
                self._grip_q_cmd = self._four_bar.solve(driver_cmd)
                self._grip_driver_target = driver_cmd
                self._step_physics(1, record=True)
            self._grip_driver_target = target_driver
            return {
                "ok": True,
                "error": None,
                "opening_m": float(self._gripper_opening()),
                "target_opening_m": float(self._four_bar.gap_at(target_driver)),
                "driver_deg": float(self._grip_driver_q()),
                "target_driver": float(target_driver),
                "sim_time": float(self._sim_time),
            }
        dur = 0.75 if duration_s is None else float(duration_s)
        self._gripper_target_single = float(ratio * FINGER_MAX)
        n_steps = max(1, int(round(dur / self.dt)))
        # 保持手臂当前目标不变，只执行夹爪力控
        self._step_physics(n_steps, record=True)
        return {
            "ok": True,
            "error": None,
            "opening_m": float(self._gripper_opening()),
            "target_opening_m": float(2.0 * self._gripper_target_single),
            "sim_time": float(self._sim_time),
        }

    @staticmethod
    def _parse_gripper_state(state) -> float:
        if isinstance(state, bool):
            return 1.0 if state else 0.0
        if isinstance(state, str):
            s = state.strip().lower()
            if s in ("open", "release"):
                return 1.0
            if s in ("close", "closed", "grasp"):
                return 0.0
            try:
                v = float(s)
                return float(np.clip(v, 0.0, 1.0))
            except ValueError as exc:
                raise ValueError(f"unknown gripper state {state!r}") from exc
        if isinstance(state, (int, float, np.integer, np.floating)):
            v = float(state)
            if not np.isfinite(v):
                raise ValueError("gripper state is not finite")
            return float(np.clip(v, 0.0, 1.0))
        raise ValueError(f"unknown gripper state {state!r}")

    def close(self) -> None:
        """释放当前 env 的 Genesis scene 资源（不反初始化 gs）。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._scene.destroy()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
