#!/usr/bin/env python3
"""LIBERO 原装 Panda + 完整 LIBERO 场景的 Genesis 环境。

本模块把 HDF5 ``model_file`` 里的场景完整迁入 Genesis：

* **场景固定件/家具**（地板、墙面、背景、桌子、抽屉柜、灶台、酒架等）：
  :func:`scripts.libero.twin.build_fixtures_xml` 抽取为一个 MJCF entity；
* **Panda 机器人**：``robot0_base`` 子树（原装网格、碰撞、指垫、摩擦、关节
  阻尼/armature 全部保持一致）；
* **自由物体**：每个带 free joint 的物体一个 entity，初始位姿来自 HDF5
  ``states[reset_frame]``；
* **相机**：``agentview`` 用源模型相机位姿（MuJoCo FK 求世界系 4x4），
  ``robot0_eye_in_hand`` 挂到 Genesis ``robot0_right_hand`` link 上，相对偏移由
  MuJoCo FK 在初始状态严格求出；
* **控制**：手臂 = PD 位置伺服 + 速度前馈 + 重力补偿（kp=2e4 / kv=2e2，
  力矩限幅同源模型 ctrlrange ±[80,80,80,80,80,12,12]）；手指 = 源执行器律
  （kp=1000、kv=0、力限幅 ±20 N，左正右负）。

对外接口
========
* :meth:`LiberoEnv.reset` —— 同步 HDF5 初始状态并落到 Genesis；
* :meth:`LiberoEnv.solve_ik` / :meth:`move_to_pose` / :meth:`move_joints` /
  :meth:`set_gripper` / :meth:`hold` —— 笛卡尔/关节空间运动与夹爪控制；
* :meth:`get_eef_pose` / :meth:`get_object_pose` / :meth:`get_arm_q` —— 状态读取；
* :meth:`check_success` —— 与 LIBERO 谓词 ``On`` / ``In`` 等价的几何/接触判据；
* :meth:`start_recording` / :meth:`render` —— 双相机视频帧采集。

用法::

    env = LiberoEnv("libero_spatial_black_bowl_to_plate", res=256)
    env.reset()
    env.start_recording()
    ...
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.genesis.common import (
    ROOT,
    T_from_pos_quat,
    check_gpu_memory,
    import_genesis,
    load_config,
    quat_wxyz_to_matrix,
    to_numpy,
)
from scripts.libero.data import (
    ARM_JOINTS,
    FINGER_JOINTS,
    LiberoTaskData,
)
from scripts.libero.twin import build_twin

#: 与 LIBERO 录制一致的物理定标
SIM_DT = 0.002
CONTROL_DT = 0.05  # 20 Hz 控制 / 源数据帧率
ARM_KP = 2.0e4
ARM_KV = 2.0e2
ARM_TORQUE_LIMIT = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0])
FINGER_KP = 1000.0
FINGER_FORCE = 20.0
GRIPPER_OPEN = 0.04  # 单指最大行程；总开口约 0.08 m

#: 夹爪顶抓姿态（LIBERO/Panda 约定：ee_ori = gripper0_leftfinger 姿态，
#: 局部 +z 为接近方向，局部 +y 为两指分开方向）
RX_PI = np.diag([1.0, -1.0, -1.0])


def top_down_R(yaw: float = 0.0) -> np.ndarray:
    """顶抓(approach 沿世界 -z)且绕世界 z 旋转 ``yaw`` 的 leftfinger 姿态。"""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ RX_PI


_GS = None


def _ensure_gs(gpu_index: int = 0, min_free_gb: float = 4.0, wait: bool = False):
    """初始化 Genesis(单进程一次)；启动前先检查显存，不干扰其它 GPU 进程。"""
    global _GS
    if _GS is not None:
        return _GS
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(int(gpu_index)))
    cfg = load_config()
    backend = cfg.get("gpu", {}).get("backend", "gpu")
    if backend == "gpu" and min_free_gb > 0:
        check_gpu_memory(
            min_free_gb=float(min_free_gb),
            device_index=int(gpu_index),
            wait=bool(wait),
        )
    gs = import_genesis()
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu if backend == "gpu" else gs.cpu, logging_level="error")
    _GS = gs
    return gs


def rotation_error_vec(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """``log(R_target @ R_current.T)`` -> 世界系旋转误差向量(rad)。"""
    from scipy.spatial.transform import Rotation

    R = R_target @ R_current.T
    return Rotation.from_matrix(R).as_rotvec()


def rotvec_to_R(rv: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(rv, dtype=np.float64).reshape(3)).as_matrix()


class LiberoEnv:
    """单任务 LIBERO 数字孪生闭环环境。"""

    def __init__(
        self,
        task_id: str,
        demo_name: str | None = None,
        *,
        res: int = 256,
        dt: float = SIM_DT,
        control_dt: float = CONTROL_DT,
        reset_frame: int = 0,
        gpu_index: int = 0,
        min_free_gb: float = 4.0,
        build_cameras: bool = True,
        tasks_yaml: str | None = None,
    ):
        self.task_id = str(task_id)
        self.demo_name = str(demo_name or "demo_0")
        self.res = int(res)
        self.dt = float(dt)
        self.control_dt = float(control_dt)
        self.reset_frame = int(reset_frame)
        self.steps_per_control = max(1, int(round(self.control_dt / self.dt)))
        self.tasks_yaml = str(tasks_yaml) if tasks_yaml is not None else None

        # ---------------- 源数据 / 模型文件解析 ----------------
        self.data = LiberoTaskData(self.task_id, self.demo_name, tasks_yaml=self.tasks_yaml)
        self.twin_dir = self.data.cache_dir / "twin"
        self.twin_dir.mkdir(parents=True, exist_ok=True)
        body_pairs = [(o.body_name, o.category) for o in self.data.objects]
        robot_xml, fixtures_xml, obj_xml = build_twin(
            self.data.model_xml, self.twin_dir, body_pairs
        )
        self.robot_xml = robot_xml
        self.fixtures_xml = fixtures_xml
        self.obj_xml = obj_xml

        # ---------------- Genesis 场景 ----------------
        gs = _ensure_gs(gpu_index=gpu_index, min_free_gb=min_free_gb)
        cfg = load_config()
        vis_cfg = cfg.get("scene", {}).get("vis", {})
        from genesis.options.vis import DirectionalLight

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt, substeps=1, gravity=(0.0, 0.0, -9.81)
            ),
            rigid_options=gs.options.RigidOptions(
                iterations=50,
                friction_cone=gs.friction_cone.elliptic,
                impratio=20.0,
                box_box_detection=True,
                enable_torsional_friction=True,
            ),
            vis_options=gs.options.VisOptions(
                ambient_light=tuple(vis_cfg.get("ambient_light", (0.35, 0.35, 0.35))),
                background_color=tuple(vis_cfg.get("background_color", (0.05, 0.06, 0.08))),
                shadow=bool(vis_cfg.get("shadow", False)),
                lights=[
                    DirectionalLight(
                        dir=tuple(l["dir"]),
                        color=tuple(l.get("color", [1.0, 1.0, 1.0])),
                        intensity=float(l.get("intensity", 1.0)),
                    )
                    for l in vis_cfg.get("lights", [])
                ],
            ),
            show_viewer=False,
        )

        # 实体顺序：场景固定件/家具 -> 机器人 -> 自由物体
        self.fixtures = self.scene.add_entity(
            gs.morphs.MJCF(file=str(fixtures_xml), pos=(0, 0, 0))
        )
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file=str(robot_xml), pos=(0, 0, 0)),
            material=gs.materials.Rigid(gravity_compensation=1.0),
        )
        init_state = self.data.initial_state(self.reset_frame)
        self.objects: dict[str, Any] = {}
        for o in self.data.objects:
            pos, quat = init_state["objects"][o.object_id]
            self.objects[o.object_id] = self.scene.add_entity(
                gs.morphs.MJCF(
                    file=str(obj_xml[o.object_id]),
                    pos=tuple(float(x) for x in pos),
                    quat=tuple(float(x) for x in quat),
                )
            )

        # ---------------- 相机定义（build 前创建，build 后设位姿） ----------------
        self.cam_agent = None
        self.cam_wrist = None
        self.cam_wrist_depth = None
        self.cameras: dict[str, Any] = {}
        self._av_fovy = float(self.data.cameras.get("agentview", {}).get("fovy", 45.0))
        self._wrist_fovy = float(
            self.data.cameras.get("robot0_eye_in_hand", {}).get("fovy", 75.0)
        )
        if build_cameras:
            tmp = self.data.cameras.get("agentview", {}).get("pos", np.zeros(3))
            self.cam_agent = self.scene.add_camera(
                res=(self.res, self.res),
                pos=tuple(float(x) for x in tmp),
                lookat=(0.0, 0.0, 0.0),
                fov=self._av_fovy,
            )
            self.cam_wrist = self.scene.add_camera(
                res=(self.res, self.res),
                pos=(0.0, 0.0, 0.0),
                lookat=(0.0, 0.0, 0.0),
                fov=self._wrist_fovy,
            )
            # 与腕部 RGB 相机完全同视角/同内参的深度相机（仅按需读取深度）
            self.cam_wrist_depth = self.scene.add_camera(
                res=(self.res, self.res),
                pos=(0.0, 0.0, 0.0),
                lookat=(0.0, 0.0, 0.0),
                fov=self._wrist_fovy,
            )
            self.cameras = {"agentview": self.cam_agent, "eye_in_hand": self.cam_wrist}

        self.scene.build()

        # ---------------- DOF / 伺服参数 ----------------
        self.arm_dofs = [
            int(self.robot.get_joint(j).dofs_idx_local[0]) for j in ARM_JOINTS
        ]
        self.finger_dofs = [
            int(self.robot.get_joint(j).dofs_idx_local[0]) for j in FINGER_JOINTS
        ]
        self.all_dofs = self.arm_dofs + self.finger_dofs

        self.robot.set_dofs_kp(np.full(7, ARM_KP), dofs_idx_local=self.arm_dofs)
        self.robot.set_dofs_kv(np.full(7, ARM_KV), dofs_idx_local=self.arm_dofs)
        self.robot.set_dofs_force_range(
            -ARM_TORQUE_LIMIT, ARM_TORQUE_LIMIT, self.arm_dofs
        )
        self.robot.set_dofs_kp(np.full(2, FINGER_KP), dofs_idx_local=self.finger_dofs)
        self.robot.set_dofs_kv(np.zeros(2), dofs_idx_local=self.finger_dofs)
        self.robot.set_dofs_force_range(
            np.full(2, -FINGER_FORCE), np.full(2, FINGER_FORCE), self.finger_dofs
        )
        lo, hi = self.robot.get_dofs_limit(dofs_idx_local=self.arm_dofs)
        self.arm_lower = to_numpy(lo).reshape(-1)[:7].astype(np.float64)
        self.arm_upper = to_numpy(hi).reshape(-1)[:7].astype(np.float64)

        # 固定家具/关节物体（抽屉、灶台旋钮等）的关节 DOF 映射：初始 qpos 同步自 HDF5
        self.fixture_joint_names: list[str] = []
        self.fixture_dofs: list[int] = []
        for name in self.data.fixture_joint_names:
            try:
                joint = self.fixtures.get_joint(name)
            except Exception:  # noqa: BLE001
                joint = None
            if joint is None:
                continue
            self.fixture_joint_names.append(name)
            self.fixture_dofs.append(int(joint.dofs_idx_local[0]))

        # 机器人末端 link（用于腕部相机挂载）
        self.hand_link = self.robot.get_link("robot0_right_hand")

        # ---------------- 相机位姿（与源 model_file 严格一致） ----------------
        q_row = self.data.qpos_from_row(self.reset_frame)
        if build_cameras:
            T_av = self.data.camera_world_pose(q_row, "agentview")
            self.cam_agent.set_pose(transform=T_av)

        # 运行时状态
        self.record_enabled = False
        self.frames_agent: list[np.ndarray] = []
        self.frames_wrist: list[np.ndarray] = []
        self.frame_meta: list[dict] = []
        self.stage_log: list[dict] = []
        self.episode_log: list[dict] = []
        #: 可选的外部控制步回调（LLM 评测时用来按 20Hz 采集 agentview 帧时间线）
        self.frame_callback = None
        self.sim_time = 0.0
        self.control_steps = 0
        self._q_cmd = np.zeros(7, dtype=np.float64)
        self._last_cmd_arm = np.zeros(7, dtype=np.float64)
        self._finger_cmd = 0.0
        self._started = build_cameras
        self._wrist_attached = False

        # 先复位一次（同时让腕部相机有可用的初始 link 位姿）
        self.reset(reset_frame=self.reset_frame)
        self._setup_wrist_camera()
        self._wrist_attached = True
        if build_cameras:
            self._flip_hdf5 = self._decide_flip()
        else:
            self._flip_hdf5 = True

    # ------------------------------------------------------------------
    # 腕部相机挂载
    # ------------------------------------------------------------------
    def _setup_wrist_camera(self) -> None:
        if self.cam_wrist is None:
            return
        q_row = self.data.qpos_from_row(self.reset_frame)
        T_cam_src = self.data.camera_world_pose(q_row, "robot0_eye_in_hand")
        T_hand = T_from_pos_quat(
            np.asarray(to_numpy(self.hand_link.get_pos())).reshape(3),
            np.asarray(to_numpy(self.hand_link.get_quat())).reshape(4),
        )
        wrist_offset = np.linalg.inv(T_hand) @ T_cam_src
        self.cam_wrist.attach(self.hand_link, wrist_offset)
        if self.cam_wrist_depth is not None:
            self.cam_wrist_depth.attach(self.hand_link, wrist_offset)
        self.wrist_offset = wrist_offset

    def _decide_flip(self) -> bool:
        """返回 Genesis 渲染是否需要翻转才能匹配源 HDF5 原始存图(OpenGL 上下颠倒)。"""
        try:
            from PIL import Image

            ours = self._render(self.cam_agent)
            src = np.asarray(self.data.obs["agentview_rgb"][self.reset_frame])
            small = np.asarray(
                Image.fromarray(ours).resize((src.shape[1], src.shape[0]), Image.BILINEAR)
            ).astype(float)
            mae_keep = float(np.abs(small - src.astype(float)).mean())
            mae_flip = float(np.abs(np.flipud(small) - src.astype(float)).mean())
            return bool(mae_flip < mae_keep)
        except Exception:  # noqa: BLE001
            return True

    # ------------------------------------------------------------------
    # 复位
    # ------------------------------------------------------------------
    def reset(self, reset_frame: int | None = None, seed: int | None = None) -> dict:
        rf = self.reset_frame if reset_frame is None else int(reset_frame)
        self.reset_frame = rf
        state = self.data.initial_state(rf)

        # 物体
        for oid, (pos, quat) in state["objects"].items():
            ent = self.objects[oid]
            ent.set_pos(np.asarray(pos, dtype=np.float64), zero_velocity=True)
            ent.set_quat(np.asarray(quat, dtype=np.float64), zero_velocity=True)
        # 固定家具关节
        if self.fixture_dofs:
            vals = np.array(
                [state["fixtures"][n] for n in self.fixture_joint_names], dtype=np.float64
            )
            self.fixtures.set_dofs_position(
                vals, dofs_idx_local=self.fixture_dofs, zero_velocity=True
            )
        # 机器人
        q_init = np.r_[state["robot_arm_q"], state["robot_finger_q"]].astype(np.float64)
        self.robot.set_dofs_position(
            q_init, dofs_idx_local=self.all_dofs, zero_velocity=True
        )
        self.robot.control_dofs_position(q_init, dofs_idx_local=self.all_dofs)
        self.scene.step()

        self._q_cmd = self.get_arm_q()
        self._last_cmd_arm = self._q_cmd.copy()
        self._finger_cmd = float(np.clip(self.get_gripper_width(), 0.0, GRIPPER_OPEN))
        self.sim_time = 0.0
        self.control_steps = 0
        self.frames_agent.clear()
        self.frames_wrist.clear()
        self.frame_meta.clear()
        self.stage_log.clear()
        self.episode_log.clear()
        self.record_enabled = False
        return self.get_obs(render=bool(self._wrist_attached))

    # ------------------------------------------------------------------
    # 状态读取
    # ------------------------------------------------------------------
    def get_arm_q(self) -> np.ndarray:
        return np.asarray(
            to_numpy(self.robot.get_dofs_position(dofs_idx_local=self.arm_dofs))
        ).reshape(-1)[:7].astype(np.float64).copy()

    def get_finger_q(self) -> np.ndarray:
        return np.asarray(
            to_numpy(self.robot.get_dofs_position(dofs_idx_local=self.finger_dofs))
        ).reshape(-1)[:2].astype(np.float64).copy()

    def get_gripper_width(self) -> float:
        return float(np.abs(self.get_finger_q()).mean())

    def fk_arm(self, arm_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """MuJoCo FK：返回 (gripper0_eef 世界位置, gripper0_leftfinger 世界旋转矩阵)。"""
        mujoco = self.data.mujoco
        m, d = self.data.mj_model, self.data.mj_data
        q = np.asarray(arm_q, dtype=np.float64).reshape(7)
        d.qpos[self.data.arm_qadr] = q
        mujoco.mj_kinematics(m, d)
        pos = d.xpos[self.data.eef_id].copy()
        R = d.xmat[self.data.leftfinger_id].reshape(3, 3).copy()
        return pos, R

    def get_eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.fk_arm(self.get_arm_q())

    def get_object_pose(self, object_id: str) -> tuple[np.ndarray, np.ndarray]:
        ent = self.objects[object_id]
        pos = np.asarray(to_numpy(ent.get_pos())).reshape(3).astype(np.float64)
        quat = np.asarray(to_numpy(ent.get_quat())).reshape(4).astype(np.float64)
        return pos, quat

    def get_obs(self, render: bool = True) -> dict:
        eef_pos, eef_R = self.get_eef_pose()
        obs = {
            "arm_qpos": self.get_arm_q(),
            "finger_qpos": self.get_finger_q(),
            "gripper_width": self.get_gripper_width(),
            "eef_pos": eef_pos,
            "eef_R": eef_R,
            "objects": {
                oid: self.get_object_pose(oid) for oid in self.objects
            },
            "sim_time": float(self.sim_time),
        }
        if render:
            obs["agentview"] = self.render("agentview")
            obs["eye_in_hand"] = self.render("eye_in_hand")
        return obs

    def render(self, camera: str = "agentview") -> np.ndarray:
        cam = self.cameras.get(camera)
        if cam is None:
            raise ValueError(f"相机 {camera!r} 未创建")
        img = np.asarray(cam.render()[0], dtype=np.uint8)
        return np.ascontiguousarray(img)

    def render_depth(self, camera: str = "eye_in_hand") -> np.ndarray:
        """渲染深度图（线性光学轴深度，单位米）；腕部使用与 RGB 同视角的 depth 相机。"""
        if camera == "eye_in_hand" and self.cam_wrist_depth is not None:
            cam = self.cam_wrist_depth
        else:
            cam = self.cameras.get(camera)
        if cam is None:
            raise ValueError(f"深度相机 {camera!r} 未创建")
        out = cam.render(rgb=False, depth=True)
        depth = out[1] if isinstance(out, tuple) else out
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.ascontiguousarray(arr)

    # ------------------------------------------------------------------
    # IK（MuJoCo 模型 + 阻尼最小二乘）
    # ------------------------------------------------------------------
    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray | None = None,
        *,
        max_iters: int = 200,
        pos_tol: float = 2.0e-4,
        rot_tol: float = 2.0e-3,
        damping: float = 1.0e-2,
        step_scale: float = 1.0,
        restarts: int = 4,
    ) -> tuple[np.ndarray, float, float]:
        """求 7 轴臂关节角，使 gripper0_eef 到达 ``target_pos`` 且 leftfinger 姿态为 ``target_R``。

        返回 ``(q_arm, pos_err_m, rot_err_rad)``；求解失败(残差仍大)时抛 RuntimeError。
        """
        mujoco = self.data.mujoco
        m, d = self.data.mj_model, self.data.mj_data
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_R = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
        arm_qadr = self.data.arm_qadr
        arm_dofadr = self.data.arm_dofadr

        if q_init is None:
            q_init = self.get_arm_q()
        q_init = np.clip(np.asarray(q_init, dtype=np.float64).reshape(7), self.arm_lower, self.arm_upper)

        rng = np.random.default_rng(0)
        seeds = [q_init.copy()]
        for k in range(max(0, restarts)):
            # 以当前构型为基准加小幅扰动，避免肘部奇异构型
            scale = 0.25 + 0.15 * k
            seeds.append(np.clip(q_init + rng.normal(0.0, scale, 7), self.arm_lower, self.arm_upper))

        best = None
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        I6 = np.eye(6)

        for seed in seeds:
            q = seed.copy()
            err_p = err_r = 1e9
            for _ in range(max_iters):
                d.qpos[arm_qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                p = d.xpos[self.data.eef_id]
                R = d.xmat[self.data.leftfinger_id].reshape(3, 3)
                ep = target_pos - p
                er = rotation_error_vec(target_R, R)
                err_p = float(np.linalg.norm(ep))
                err_r = float(np.linalg.norm(er))
                if err_p < pos_tol and err_r < rot_tol:
                    break
                mujoco.mj_jac(m, d, jacp, jacr, p, self.data.leftfinger_id)
                J = np.vstack([jacp[:, arm_dofadr], jacr[:, arm_dofadr]])  # 6x7
                err = np.concatenate([ep, er])
                # 误差过大时限制单步旋转/位置修正幅度，保证迭代稳定
                if np.linalg.norm(ep) > 0.08:
                    err[:3] *= 0.08 / np.linalg.norm(ep)
                if np.linalg.norm(er) > 0.5:
                    err[3:] *= 0.5 / np.linalg.norm(er)
                A = J @ J.T + (damping ** 2) * I6
                dq = J.T @ np.linalg.solve(A, err)
                # 限制单步关节增量
                max_dq = 0.25
                nrm = float(np.max(np.abs(dq)))
                if nrm > max_dq:
                    dq *= max_dq / nrm
                q = np.clip(q + step_scale * dq, self.arm_lower, self.arm_upper)
            else:
                # 最后再算一次残差
                d.qpos[arm_qadr] = q
                mujoco.mj_kinematics(m, d)
                err_p = float(np.linalg.norm(target_pos - d.xpos[self.data.eef_id]))
                err_r = float(
                    np.linalg.norm(
                        rotation_error_vec(
                            target_R, d.xmat[self.data.leftfinger_id].reshape(3, 3)
                        )
                    )
                )
            score = err_p + 0.1 * err_r
            if best is None or score < best[0]:
                best = (score, q.copy(), err_p, err_r)
            if err_p < pos_tol and err_r < rot_tol:
                break

        _, q_best, err_p, err_r = best
        if err_p > max(pos_tol * 5, 2e-3) or err_r > max(rot_tol * 5, 2e-2):
            raise RuntimeError(
                f"IK 求解失败: pos_err={err_p * 1000:.2f} mm, rot_err={err_r:.4f} rad, "
                f"target={np.round(target_pos, 4)}"
            )
        return q_best, err_p, err_r

    # ------------------------------------------------------------------
    # 低层控制步 / 记录
    # ------------------------------------------------------------------
    def _control_step(self, q_target: np.ndarray, finger_val: float) -> None:
        q_target = np.clip(
            np.asarray(q_target, dtype=np.float64).reshape(7), self.arm_lower, self.arm_upper
        )
        finger_val = float(np.clip(finger_val, 0.0, GRIPPER_OPEN))
        finger_target = np.array([finger_val, -finger_val], dtype=np.float64)
        base = self._last_cmd_arm
        vel = (q_target - base) / self.control_dt
        n = self.steps_per_control
        for k in range(n):
            alpha = (k + 1) / n
            q_sub = base + alpha * (q_target - base)
            self.robot.control_dofs_position_velocity(
                q_sub, vel, dofs_idx_local=self.arm_dofs
            )
            self.robot.control_dofs_position(
                finger_target, dofs_idx_local=self.finger_dofs
            )
            self.scene.step()
        self._last_cmd_arm = q_target.copy()
        self._q_cmd = q_target.copy()
        self._finger_cmd = finger_val
        self.sim_time += self.steps_per_control * self.dt
        self.control_steps += 1
        if self.record_enabled:
            self._capture()
        if self.frame_callback is not None:
            self.frame_callback(self)

    def _capture(self) -> None:
        img_a = self.render("agentview")
        img_w = self.render("eye_in_hand")
        self.frames_agent.append(img_a)
        self.frames_wrist.append(img_w)
        eef_pos, eef_R = self.get_eef_pose()
        from scipy.spatial.transform import Rotation

        arm_q = self.get_arm_q()
        eef_cmd_pos, _ = self.fk_arm(self._last_cmd_arm)
        objects = {}
        for oid in self.objects:
            p, q = self.get_object_pose(oid)
            objects[oid] = {"pos": p.tolist(), "quat_wxyz": q.tolist()}
        # 成功谓词（允许在录制中观察成功成立时刻）
        try:
            succ, _ = self.check_success()
        except Exception:  # noqa: BLE001
            succ = False
        self.frame_meta.append(
            {
                "t": float(self.sim_time),
                "control_step": int(self.control_steps),
                "arm_q": arm_q.tolist(),
                "arm_cmd_q": self._last_cmd_arm.tolist(),
                "arm_q_err_max": float(np.max(np.abs(arm_q - self._last_cmd_arm))),
                "finger_q": self.get_finger_q().tolist(),
                "gripper_width": float(np.abs(self.get_finger_q()).mean()),
                "eef_pos": eef_pos.tolist(),
                "eef_cmd_pos": eef_cmd_pos.tolist(),
                "eef_tracking_err_mm": float(np.linalg.norm(eef_pos - eef_cmd_pos) * 1000.0),
                "eef_ori_rotvec": Rotation.from_matrix(eef_R).as_rotvec().tolist(),
                "objects": objects,
                "success": bool(succ),
            }
        )

    def mark_stage(self, label: str) -> None:
        """记录一个阶段标记（用于视频关键帧/报告定位）。"""
        eef_pos, _ = self.get_eef_pose()
        self.stage_log.append(
            {
                "label": str(label),
                "frame_index": int(len(self.frame_meta)),
                "control_step": int(self.control_steps),
                "sim_time": float(self.sim_time),
                "eef_pos": eef_pos.tolist(),
                "physics_steps": int(len(self.frame_meta) + 1),
            }
        )

    def start_recording(self) -> None:
        """开启双相机帧录制，并记录当前帧作为视频第 0 帧。"""
        self.frames_agent.clear()
        self.frames_wrist.clear()
        self.frame_meta.clear()
        self.stage_log.clear()
        self.record_enabled = True
        self._capture()

    def stop_recording(self) -> None:
        self.record_enabled = False

    # ------------------------------------------------------------------
    # 运动 / 夹爪原语
    # ------------------------------------------------------------------
    def hold(self, duration: float = 0.2) -> None:
        n = max(1, int(round(duration / self.control_dt)))
        for _ in range(n):
            self._control_step(self._last_cmd_arm, self._finger_cmd)

    def move_joints(
        self,
        q_target: np.ndarray,
        duration: float | None = None,
        *,
        hold: float = 0.12,
        max_joint_speed: float = 1.5,
        finger_val: float | None = None,
    ) -> None:
        """关节空间平滑插值到 ``q_target``（余弦速度曲线）。"""
        q_start = self._last_cmd_arm.copy()
        q_target = np.clip(
            np.asarray(q_target, dtype=np.float64).reshape(7), self.arm_lower, self.arm_upper
        )
        if finger_val is None:
            finger_val = self._finger_cmd
        if duration is None:
            max_dq = float(np.max(np.abs(q_target - q_start)))
            duration = float(np.clip(0.25 + max_dq / max_joint_speed, 0.35, 3.0))
        n = max(2, int(round(duration / self.control_dt)))
        for i in range(n):
            s = (i + 1) / n
            w = 0.5 - 0.5 * np.cos(np.pi * s)
            self._control_step(q_start + w * (q_target - q_start), finger_val)
        if hold > 0:
            for _ in range(max(1, int(round(hold / self.control_dt)))):
                self._control_step(q_target, finger_val)

    def move_to_pose(
        self,
        pos: np.ndarray,
        R: np.ndarray | None = None,
        *,
        duration: float | None = None,
        hold: float = 0.15,
        max_joint_speed: float = 1.4,
        q_init: np.ndarray | None = None,
        finger_val: float | None = None,
    ) -> dict:
        """关节空间平滑运动到笛卡尔位姿（单次 IK + 关节插值）。"""
        if R is None:
            R = top_down_R(0.0)
        q_sol, ep, er = self.solve_ik(
            pos, R, q_init=self._last_cmd_arm if q_init is None else q_init
        )
        self.move_joints(
            q_sol,
            duration=duration,
            hold=hold,
            max_joint_speed=max_joint_speed,
            finger_val=finger_val,
        )
        return {"q": q_sol, "ik_pos_err": ep, "ik_rot_err": er}

    def move_linear(
        self,
        pos: np.ndarray,
        R: np.ndarray | None = None,
        *,
        speed: float = 0.09,
        max_ang_speed: float = 0.9,
        hold: float = 0.12,
        finger_val: float | None = None,
        ik_pos_tol: float = 1.0e-3,
    ) -> None:
        """笛卡尔直线运动（每控制步 IK 热启动），用于竖直接近/抬升/精准落位。"""
        if finger_val is None:
            finger_val = self._finger_cmd
        pos0, R0 = self.get_eef_pose()
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        if R is None:
            R = R0
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        dist = float(np.linalg.norm(pos - pos0))
        # rotation_error_vec 返回世界系左乘误差 log(R @ R0.T)；需左乘插值
        rv_rel = rotation_error_vec(R, R0)
        ang = float(np.linalg.norm(rv_rel))
        n = max(
            2,
            int(np.ceil(dist / max(speed * self.control_dt, 1e-6))),
            int(np.ceil(ang / max(max_ang_speed * self.control_dt, 1e-6))),
        )
        q_prev = self._last_cmd_arm.copy()
        q_last = q_prev.copy()
        for i in range(n):
            s = (i + 1) / n
            # 位置用余弦加减速；姿态按相对旋转向量线性插值
            w = 0.5 - 0.5 * np.cos(np.pi * s) if n > 4 else s
            p_i = pos0 + w * (pos - pos0)
            R_i = rotvec_to_R(w * rv_rel) @ R0
            try:
                q_i, ep, er = self.solve_ik(p_i, R_i, q_init=q_prev, restarts=1, max_iters=80)
            except RuntimeError:
                # 极端情况下从当前指令构型再试
                q_i, ep, er = self.solve_ik(p_i, R_i, q_init=q_prev, restarts=4, max_iters=160)
            q_prev = q_i
            q_last = q_i
            self._control_step(q_i, finger_val)
        # 终点收敛保持
        if hold > 0:
            for _ in range(max(1, int(round(hold / self.control_dt)))):
                self._control_step(q_last, finger_val)

    def set_gripper(self, open: bool = True, duration: float = 0.5, hold: float = 0.05) -> None:
        """夹爪开/合。使用源执行器律：kp=1000、力限幅 ±20 N。"""
        val = GRIPPER_OPEN if open else 0.0
        total = duration + hold
        n = max(1, int(round(total / self.control_dt)))
        q_hold = self._last_cmd_arm.copy()
        for _ in range(n):
            self._control_step(q_hold, val)

    # ------------------------------------------------------------------
    # 成功判据（与 LIBERO 谓词一致）
    # ------------------------------------------------------------------
    def _has_contact(self, ent_a, ent_b) -> bool:
        ci = ent_a.get_contacts(with_entity=ent_b)
        if ci is None:
            return False
        ga = ci.get("geom_a")
        if ga is None:
            return False
        try:
            return int(len(ga)) > 0
        except Exception:  # noqa: BLE001
            return False

    def _fixture_qpos_map(self) -> dict[str, float]:
        """当前 Genesis 中固定/关节物体的关节 qpos（按关节名）。"""
        if not self.fixture_dofs:
            return {}
        vals = np.asarray(
            to_numpy(self.fixtures.get_dofs_position(dofs_idx_local=self.fixture_dofs))
        ).reshape(-1)
        return {name: float(v) for name, v in zip(self.fixture_joint_names, vals)}

    def current_qpos_mujoco(self) -> np.ndarray:
        """用 Genesis 当前实测状态组装完整的 MuJoCo 参考模型 qpos（用于 site FK）。"""
        m = self.data.mj_model
        q = np.zeros(int(m.nq), dtype=np.float64)
        q[self.data.arm_qadr] = self.get_arm_q()
        q[self.data.finger_qadr] = self.get_finger_q()
        for o in self.data.objects:
            pos, quat = self.get_object_pose(o.object_id)
            q[o.qposadr : o.qposadr + 3] = pos
            q[o.qposadr + 3 : o.qposadr + 7] = quat
        fq = self._fixture_qpos_map()
        for jname in self.data.fixture_joint_names:
            if jname in fq:
                q[self.data.qposadr[jname]] = fq[jname]
        return q

    def _site_world_state(self, site_name: str, qpos_mj: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """返回 site 的世界位置和旋转矩阵（MuJoCo FK，含移动抽屉/门）。"""
        mj = self.data.mujoco
        m, d = self.data.mj_model, self.data.mj_data
        if qpos_mj is None:
            qpos_mj = self.current_qpos_mujoco()
        d.qpos[:] = np.asarray(qpos_mj, dtype=np.float64)[: m.nq]
        mj.mj_forward(m, d)
        sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, site_name)
        if sid < 0:
            raise ValueError(f"model_file 中找不到 site {site_name!r}")
        return d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3).copy()

    def _resolve_site_name(self, target: str) -> str:
        """把目标对象 id（如 basket_1）或 site 名解析为 model_file 中的 site 名。"""
        if target in self.data.sites:
            return target
        o = self.data.object_by_id.get(target)
        if o is not None:
            for sname in o.sites:
                if sname.endswith("contain_region") or "contain_region" in sname:
                    return sname
            for sname, sinfo in self.data.sites.items():
                if sinfo.get("owner") == target and str(sinfo.get("type")) == "box":
                    return sname
        raise ValueError(f"无法把目标 {target!r} 解析为 site")

    @staticmethod
    def _joint_in_open_range(cat: str, q: float) -> bool:
        if cat in ("wooden_cabinet", "white_cabinet"):
            return bool(q < -0.14)  # max(default_open_ranges [-0.16,-0.14])
        if cat == "microwave":
            return bool(q < -1.3)  # max([-2.094,-1.3])
        if cat == "short_cabinet":
            return bool(q > 0.10)
        if cat == "short_fridge":
            return bool(q > 2.0)
        return bool(q < -0.14)

    @staticmethod
    def _joint_in_close_range(cat: str, q: float) -> bool:
        if cat in ("wooden_cabinet", "white_cabinet"):
            return bool(q > 0.0)  # min(default_close_ranges [0.0,0.005])
        if cat == "microwave":
            return bool(q > -0.005)
        if cat in ("short_cabinet", "short_fridge"):
            return bool(q < 0.0)
        return bool(q > 0.0)

    @staticmethod
    def _joint_turned_on(cat: str, q: float) -> bool:
        if cat == "flat_stove":
            return bool(q >= 0.5)  # min([0.5,2.1])
        return bool(q >= 0.5)

    @staticmethod
    def _joint_turned_off(cat: str, q: float) -> bool:
        if cat == "flat_stove":
            return bool(q < 0.0)  # max([-0.005,0.0])
        return bool(q < 0.0)

    def _goal_check(self, goal: dict, *, _qpos_cache: dict | None = None) -> dict:
        gtype = str(goal.get("type", "")).lower()
        raw = goal.get("raw") or []
        obj_id = goal.get("object") or (raw[1] if len(raw) >= 2 else None)
        target_id = goal.get("target") or (raw[2] if len(raw) >= 3 else (raw[1] if len(raw) >= 2 else None))

        # ---------------- 一元谓词：Open / Close / Turnon / Turnoff ----------------
        if gtype in ("open", "close", "turnon", "turnoff"):
            target = str(target_id)
            if target in self.data.fixture_objects:
                fobj = self.data.fixture_objects[target]
                cat = fobj.get("category")
                joints_j = [j["name"] for j in fobj.get("joints", [])]
            else:
                sinfo = self.data.sites.get(target)
                if sinfo is None:
                    raise ValueError(f"无法解析谓词目标 {target!r}")
                owner = sinfo.get("owner")
                fobj = self.data.fixture_objects.get(owner) if owner else None
                cat = (fobj or {}).get("category") or sinfo.get("owner_category")
                joints_j = list(sinfo.get("joints") or [])
                if not joints_j and fobj:
                    joints_j = [j["name"] for j in fobj.get("joints", [])]
            fq = self._fixture_qpos_map()
            qvals: dict[str, float] = {}
            if _qpos_cache is not None:
                qfull = _qpos_cache.get("qpos_mj")
                if qfull is None:
                    qfull = self.current_qpos_mujoco()
                    _qpos_cache["qpos_mj"] = qfull
            for jn in joints_j:
                if jn in fq:
                    qvals[jn] = float(fq[jn])
                else:
                    qvals[jn] = float(self.current_qpos_mujoco()[self.data.qposadr[jn]])
            if not qvals:
                ok = False
            elif gtype == "open":
                ok = any(self._joint_in_open_range(str(cat), q) for q in qvals.values())
            elif gtype == "close":
                ok = all(self._joint_in_close_range(str(cat), q) for q in qvals.values())
            elif gtype == "turnon":
                ok = any(self._joint_turned_on(str(cat), q) for q in qvals.values())
            else:  # turnoff
                ok = all(self._joint_turned_off(str(cat), q) for q in qvals.values())
            info = {
                "type": gtype,
                "object": None,
                "target": target,
                "category": cat,
                "joints": qvals,
                "joint_names": joints_j,
                "ok": bool(ok),
            }
            # 区域类目标附带 site 世界位姿，方便模型/报告定位
            if target in self.data.sites:
                qcache = {} if _qpos_cache is None else _qpos_cache
                qfull = qcache.get("qpos_mj")
                if qfull is None:
                    qfull = self.current_qpos_mujoco()
                    qcache["qpos_mj"] = qfull
                spos, sR = self._site_world_state(target, qfull)
                size = self.data.sites[target]["size"]
                info["site_center"] = spos.tolist()
                info["site_half_size"] = np.abs(sR @ size).tolist()
            return info

        # ---------------- 二元谓词：On / In ----------------
        oid = str(obj_id)
        ent = self.objects[oid]
        op = np.asarray(to_numpy(ent.get_pos())).reshape(3).astype(float)
        info = {"type": gtype, "object": oid}
        if gtype == "on":
            tid = str(target_id)
            if tid in self.objects:
                tent = self.objects[tid]
                tp = np.asarray(to_numpy(tent.get_pos())).reshape(3).astype(float)
                xy = float(np.linalg.norm(op[:2] - tp[:2]))
                contact = self._has_contact(ent, tent)
                ok = bool((tp[2] <= op[2]) and contact and (xy < 0.03))
                info.update(
                    {
                        "target": tid,
                        "object_pos": op.tolist(),
                        "target_pos": tp.tolist(),
                        "xy_dist": xy,
                        "z_ok": bool(tp[2] <= op[2]),
                        "contact": bool(contact),
                        "ok": ok,
                    }
                )
                return info
            # target 是 site（桌面/灶台/柜顶区域等）：LIBERO SiteObject.under + 父夹具接触
            sinfo = self.data.sites.get(tid)
            if sinfo is None:
                raise ValueError(f"On 谓词目标 {tid!r} 既不是物体也不是 site")
            qcache = {} if _qpos_cache is None else _qpos_cache
            qfull = qcache.get("qpos_mj")
            if qfull is None:
                qfull = self.current_qpos_mujoco()
                qcache["qpos_mj"] = qfull
            spos, sR = self._site_world_state(tid, qfull)
            size = np.asarray(sinfo["size"], dtype=float)
            delta = sR.T @ (op - spos)
            under = bool(
                (size[2] - 0.005 < delta[2] < size[2] + 0.10)
                and np.all(np.abs(delta[:2]) < size[:2])
            )
            owner = sinfo.get("owner")
            if owner in self.objects:
                contact = self._has_contact(ent, self.objects[owner])
            else:
                contact = self._has_contact(ent, self.fixtures)
            ok = bool(under and contact)
            info.update(
                {
                    "target": tid,
                    "object_pos": op.tolist(),
                    "site_center": spos.tolist(),
                    "site_half_size": np.abs(sR @ size).tolist(),
                    "delta_local": delta.tolist(),
                    "under": bool(under),
                    "contact": bool(contact),
                    "ok": ok,
                }
            )
            return info
        if gtype == "in":
            tid = str(target_id)
            site_name = self._resolve_site_name(tid)
            qcache = {} if _qpos_cache is None else _qpos_cache
            qfull = qcache.get("qpos_mj")
            if qfull is None:
                qfull = self.current_qpos_mujoco()
                qcache["qpos_mj"] = qfull
            spos, sR = self._site_world_state(site_name, qfull)
            size = np.asarray(self.data.sites[site_name]["size"], dtype=float)
            total_size = np.abs(sR @ size)
            lb = spos - total_size
            lb[2] -= 0.01  # 与 LIBERO SiteObject.in_box 一致
            ub = spos + total_size
            inside = bool(np.all(op > lb) and np.all(op < ub))
            info.update(
                {
                    "target": site_name,
                    "object_pos": op.tolist(),
                    "site_center": spos.tolist(),
                    "site_half": total_size.tolist(),
                    "bounds_lb": lb.tolist(),
                    "bounds_ub": ub.tolist(),
                    "inside": inside,
                    "ok": inside,
                }
            )
            return info
        raise ValueError(f"不支持的谓词 {gtype!r}")

    def check_success(self) -> tuple[bool, list[dict]]:
        qcache: dict = {}
        details = [self._goal_check(g, _qpos_cache=qcache) for g in self.data.spec["goals"]]
        return all(d["ok"] for d in details), details

    def goal_summary(self) -> dict:
        ok, details = self.check_success()
        return {"success": bool(ok), "goals": details}

    # ------------------------------------------------------------------
    def close(self) -> None:
        scene = getattr(self, "scene", None)
        if scene is not None:
            try:
                scene.destroy()
            except Exception:  # noqa: BLE001
                pass
            self.scene = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


if __name__ == "__main__":  # pragma: no cover - 冒烟测试
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="libero_spatial_black_bowl_to_plate")
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()
    env = LiberoEnv(args.task, res=args.res)
    try:
        obs = env.get_obs()
        print("task:", args.task)
        print("arm_q:", np.round(obs["arm_qpos"], 4))
        print("eef:", np.round(obs["eef_pos"], 4))
        print("agentshape:", obs["agentview"].shape, "wrist:", obs["eye_in_hand"].shape)
        ok, details = env.check_success()
        print("success:", ok, details)
    finally:
        env.close()
