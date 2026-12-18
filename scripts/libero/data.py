#!/usr/bin/env python3
"""LIBERO 部分数据（HDF5）加载、model_file 解析与状态布局工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import yaml

from scripts.genesis.common import ROOT
from scripts.libero.assets import LIBERO_ASSETS_DIR, build_reference_mjcf
from scripts.libero.twin import (
    object_id_from_body,
    parse_free_object_bodies,
    parse_model_cameras,
)

DEFAULT_TASKS_YAML = ROOT / "scripts" / "config" / "libero_vision_tasks.yaml"
CACHE_ROOT = ROOT / "output" / ".genesis_cache" / "libero_rua"

ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")


def load_task_specs(path: str | Path | None = None) -> dict[str, dict]:
    p = Path(path) if path is not None else DEFAULT_TASKS_YAML
    with p.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp) or {}
    out = {}
    for spec in data.get("tasks") or []:
        spec = dict(spec)
        tid = spec["task_id"]
        spec["hdf5_path"] = (ROOT / spec["hdf5"]).resolve()
        # YAML 1.1 会把未加引号的 on / in 解析成 bool，这里统一还原成谓词字符串
        goals = []
        for goal in spec.get("goals") or []:
            g = dict(goal)
            t = g.get("type")
            if t is True:
                t = "on"
            elif t is False:
                t = "off"
            g["type"] = str(t).lower()
            goals.append(g)
        spec["goals"] = goals
        out[tid] = spec
    return out


def get_task_spec(task_id: str, path: str | Path | None = None) -> dict:
    specs = load_task_specs(path)
    if task_id not in specs:
        raise KeyError(f"未知 LIBERO task: {task_id}，可用: {sorted(specs)}")
    return specs[task_id]


@dataclass
class LibertyObjectInfo:
    object_id: str
    body_name: str
    category: str
    free_joint: str
    qposadr: int
    dofadr: int
    sites: dict = field(default_factory=dict)


class LiberoTaskData:
    """一条 LIBERO HDF5 demo + 完整 model_file 的解析结果。"""

    def __init__(self, task_id: str, demo_name: str | None = None, tasks_yaml=None):
        import mujoco

        self.spec = get_task_spec(task_id, tasks_yaml)
        self.task_id = str(task_id)
        self.demo_name = str(demo_name or self.spec.get("demo", "demo_0"))
        self.hdf5_path = Path(self.spec["hdf5_path"])
        if not self.hdf5_path.is_file():
            raise FileNotFoundError(self.hdf5_path)

        with h5py.File(self.hdf5_path, "r") as f:
            if self.demo_name not in f["data"]:
                raise KeyError(f"{self.hdf5_path.name} 中没有 {self.demo_name}")
            self.available_demos = sorted(f["data"].keys())
            d = f["data"][self.demo_name]
            self.model_xml = str(d.attrs["model_file"])
            self.states = np.asarray(d["states"][:], dtype=np.float64)
            self.actions = np.asarray(d["actions"][:], dtype=np.float64) if "actions" in d else None
            self.robot_states = np.asarray(d["robot_states"][:], dtype=np.float64) if "robot_states" in d else None
            self.obs = {}
            for k in ("agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "ee_states",
                      "joint_states", "gripper_states"):
                if f"obs/{k}" in d:
                    self.obs[k] = np.asarray(d[f"obs/{k}"][:])
            self.init_state = np.asarray(d.attrs["init_state"], dtype=np.float64) if "init_state" in d.attrs else None

        # 不同 demo 的 model_file 里家具摆放不同；缓存目录按 demo 隔离，避免并发写冲突
        self.cache_dir = CACHE_ROOT / self.task_id / self.demo_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reference_xml = build_reference_mjcf(self.model_xml, self.cache_dir / "reference")
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.reference_xml))
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mujoco = mujoco

        nq, nv = int(self.mj_model.nq), int(self.mj_model.nv)
        if self.states.shape[1] != 1 + nq + nv:
            raise ValueError(
                f"states 维度 {self.states.shape[1]} != 1+nq({nq})+nv({nv}) = {1+nq+nv}"
            )

        # ---- 关节 / qpos 布局（按 MuJoCo 编译后的 joint 顺序）----
        self.joint_names: list[str] = []
        self.qposadr: dict[str, int] = {}
        self.dofadr: dict[str, int] = {}
        for jid in range(self.mj_model.njnt):
            name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            self.joint_names.append(name)
            self.qposadr[name] = int(self.mj_model.jnt_qposadr[jid])
            self.dofadr[name] = int(self.mj_model.jnt_dofadr[jid])

        self.arm_qadr = np.array([self.qposadr[n] for n in ARM_JOINTS], dtype=int)
        self.arm_dofadr = np.array([self.dofadr[n] for n in ARM_JOINTS], dtype=int)
        self.finger_qadr = np.array([self.qposadr[n] for n in FINGER_JOINTS], dtype=int)
        self.finger_dofadr = np.array([self.dofadr[n] for n in FINGER_JOINTS], dtype=int)

        self.body_pairs = parse_free_object_bodies(self.model_xml)
        self.objects: list[LibertyObjectInfo] = []
        # 站点信息（例如 basket_1_contain_region）
        import xml.etree.ElementTree as ET
        root = ET.fromstring(self.model_xml)
        wb = root.find("worldbody")
        for body_name, cat in self.body_pairs:
            body_el = next(b for b in wb.findall("body") if b.get("name") == body_name)
            free_j = next(j for j in body_el.findall("joint") if (j.get("type") or "") == "free")
            sites = {}
            for s in body_el.iter("site"):
                sname = s.get("name")
                if not sname:
                    continue
                sites[sname] = {
                    "type": s.get("type") or "sphere",
                    "pos": np.array([float(x) for x in (s.get("pos") or "0 0 0").split()]),
                    "size": np.array([float(x) for x in (s.get("size") or "0 0 0").split()]),
                    "quat_wxyz": np.array([float(x) for x in (s.get("quat") or "1 0 0 0").split()]),
                }
            self.objects.append(
                LibertyObjectInfo(
                    object_id=object_id_from_body(body_name),
                    body_name=body_name,
                    category=cat,
                    free_joint=free_j.get("name"),
                    qposadr=self.qposadr[free_j.get("name")],
                    dofadr=self.dofadr[free_j.get("name")],
                    sites=sites,
                )
            )
        self.object_by_id = {o.object_id: o for o in self.objects}

        free_joint_names = {o.free_joint for o in self.objects}
        robot_joint_names = set(ARM_JOINTS) | set(FINGER_JOINTS)
        self.fixture_joints: list[dict] = []
        for jid in range(self.mj_model.njnt):
            name = self.joint_names[jid]
            if name in free_joint_names or name in robot_joint_names:
                continue
            jtype = int(self.mj_model.jnt_type[jid])
            self.fixture_joints.append(
                {
                    "name": name,
                    "qposadr": self.qposadr[name],
                    "dofadr": self.dofadr[name],
                    "type": {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(jtype, str(jtype)),
                    "range": self.mj_model.jnt_range[jid].tolist() if self.mj_model.jnt_limited[jid] else None,
                }
            )
        self.fixture_joint_names = [j["name"] for j in self.fixture_joints]

        # ---- 全局 site 解析（目标区域 / 夹具区域 / 物体 contain region） ----
        parent_map = {child: parent for parent in root.iter() for child in parent}
        self.sites: dict[str, dict] = {}
        for site_el in root.iter("site"):
            sname = site_el.get("name")
            if not sname:
                continue
            parent = parent_map.get(site_el)
            body_chain: list[str] = []
            node = parent
            while node is not None and node.tag != "worldbody":
                if node.tag == "body" and node.get("name"):
                    body_chain.append(node.get("name"))
                node = parent_map.get(node)
            direct_parent = parent
            # 直接父 body 上的关节；若没有，回溯最近的带关节祖先 body
            joints: list[str] = []
            node = direct_parent
            while node is not None and node.tag != "worldbody":
                if node.tag == "body":
                    js = [j.get("name") for j in node.findall("joint") if j.get("name")]
                    if js:
                        joints = js
                        break
                node = parent_map.get(node)
            size = np.array([float(x) for x in (site_el.get("size") or "0 0 0").split()])
            pos = np.array([float(x) for x in (site_el.get("pos") or "0 0 0").split()])
            quat = np.array([float(x) for x in (site_el.get("quat") or "1 0 0 0").split()])
            self.sites[sname] = {
                "name": sname,
                "type": site_el.get("type") or "sphere",
                "pos": pos,
                "size": size,
                "quat_wxyz": quat,
                "parent_body": direct_parent.get("name") if direct_parent is not None else None,
                "body_chain": body_chain,
                "joints": joints,
            }

        # ---- BDDL fixtures / objects 实例类别 + 夹具实例的关节 ----
        spec_fixtures = dict(self.spec.get("fixtures") or {})
        spec_objects = dict(self.spec.get("objects") or {})
        self.fixture_defs = spec_fixtures
        self.object_defs = spec_objects
        self.fixture_objects: dict[str, dict] = {}
        for inst, category in spec_fixtures.items():
            root_el = None
            for body in wb.findall("body"):
                bname = body.get("name") or ""
                if bname == inst or bname.startswith(inst + "_"):
                    root_el = body
                    break
            joints_info = []
            if root_el is not None:
                for j in root_el.iter("joint"):
                    jn = j.get("name")
                    if jn and jn in self.qposadr and jn in self.fixture_joint_names:
                        jid = self.mj_model.joint(jn).id
                        joints_info.append(
                            {
                                "name": jn,
                                "qposadr": self.qposadr[jn],
                                "type": {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(
                                    int(self.mj_model.jnt_type[jid]), ""
                                ),
                                "range": self.mj_model.jnt_range[jid].tolist()
                                if self.mj_model.jnt_limited[jid]
                                else None,
                            }
                        )
            self.fixture_objects[inst] = {
                "name": inst,
                "category": category,
                "root_body": root_el.get("name") if root_el is not None else None,
                "joints": joints_info,
            }

        # 每个 site 的 owner（自由物体 id 或夹具实例名，用于接触检查/解锁关节）
        all_owners = list(self.object_by_id.keys()) + list(spec_fixtures.keys())
        for sname, sinfo in self.sites.items():
            owner = None
            for cand in sorted(all_owners, key=len, reverse=True):
                if sname == cand or sname.startswith(cand + "_"):
                    owner = cand
                    break
            sinfo["owner"] = owner
            sinfo["owner_is_object"] = bool(owner in self.object_by_id)
            sinfo["owner_category"] = (
                spec_fixtures.get(owner) or spec_objects.get(owner) or None
            )

        # 相机定义
        self.cameras = parse_model_cameras(self.model_xml)

        # MuJoCo body / camera id（FK 与腕部相机）
        m = self.mj_model
        self.eef_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        self.leftfinger_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_leftfinger")
        self.right_hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        if self.eef_id < 0 or self.leftfinger_id < 0:
            raise ValueError("model_file 中找不到 gripper0_eef / gripper0_leftfinger")
        self.arm_lower = m.jnt_range[[m.joint(n).id for n in ARM_JOINTS], 0].astype(np.float64)
        self.arm_upper = m.jnt_range[[m.joint(n).id for n in ARM_JOINTS], 1].astype(np.float64)

    # ------------------------------------------------------------------
    def n_frames(self) -> int:
        return self.states.shape[0]

    def state_row(self, row_idx: int) -> np.ndarray:
        return self.states[int(row_idx)]

    def frame_state_row_index(self, frame: int) -> int:
        """源数据帧对齐：obs[t] 对应 states[t+1]。"""
        return min(int(frame) + 1, self.n_frames() - 1)

    def qpos_from_row(self, row_idx: int) -> np.ndarray:
        row = self.states[int(row_idx)]
        return np.asarray(row[1 : 1 + self.mj_model.nq], dtype=np.float64)

    def qvel_from_row(self, row_idx: int) -> np.ndarray:
        row = self.states[int(row_idx)]
        nq = self.mj_model.nq
        return np.asarray(row[1 + nq : 1 + nq + self.mj_model.nv], dtype=np.float64)

    def robot_arm_q(self, row_idx: int) -> np.ndarray:
        return self.qpos_from_row(row_idx)[self.arm_qadr].copy()

    def robot_finger_q(self, row_idx: int) -> np.ndarray:
        return self.qpos_from_row(row_idx)[self.finger_qadr].copy()

    def object_pose(self, object_id: str, row_idx: int) -> tuple[np.ndarray, np.ndarray]:
        info = self.object_by_id[object_id]
        q = self.qpos_from_row(row_idx)
        adr = info.qposadr
        return q[adr : adr + 3].copy(), q[adr + 3 : adr + 7].copy()

    def fixture_q(self, row_idx: int) -> dict[str, float]:
        q = self.qpos_from_row(row_idx)
        return {j["name"]: float(q[j["qposadr"]]) for j in self.fixture_joints}

    def initial_state(self, reset_frame: int = 0) -> dict:
        row_idx = int(reset_frame)
        return {
            "row_idx": row_idx,
            "robot_arm_q": self.robot_arm_q(row_idx),
            "robot_finger_q": self.robot_finger_q(row_idx),
            "objects": {o.object_id: self.object_pose(o.object_id, row_idx) for o in self.objects},
            "fixtures": self.fixture_q(row_idx),
        }

    # ------------------------------------------------------------------
    def fk_eef(self, qpos_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (eef 位置, leftfinger 旋转矩阵)，与 LIBERO obs/ee_pos + ee_ori 一致。"""
        mj = self.mujoco
        d = self.mj_data
        d.qpos[:] = np.asarray(qpos_full, dtype=np.float64)[: self.mj_model.nq]
        mj.mj_kinematics(self.mj_model, d)
        pos = d.xpos[self.eef_id].copy()
        R = d.xmat[self.leftfinger_id].reshape(3, 3).copy()
        return pos, R

    def fk_eef_row(self, row_idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.fk_eef(self.qpos_from_row(row_idx))

    def camera_world_pose(self, qpos_full: np.ndarray, camera_name: str) -> np.ndarray:
        """用 MuJoCo FK 求指定相机的世界 4x4 位姿。"""
        from scripts.genesis.common import T_from_pos_quat  # noqa: F401

        mj = self.mujoco
        d = self.mj_data
        d.qpos[:] = np.asarray(qpos_full, dtype=np.float64)[: self.mj_model.nq]
        # 相机位姿在 mj_camlight / mj_forward 中更新；只调 mj_kinematics 时 cam_xpos 仍为 0
        mj.mj_forward(self.mj_model, d)
        cid = mj.mj_name2id(self.mj_model, mj.mjtObj.mjOBJ_CAMERA, camera_name)
        if cid < 0:
            raise ValueError(f"model_file 没有相机 {camera_name}")
        T = np.eye(4)
        T[:3, :3] = d.cam_xmat[cid].reshape(3, 3)
        T[:3, 3] = d.cam_xpos[cid]
        return T

    def agentview_rgb_physical(self, frame: int) -> np.ndarray:
        """HDF5 原始存图是 OpenGL 约定（上下颠倒），flipud 后为物理朝向。"""
        return np.flipud(np.asarray(self.obs["agentview_rgb"][int(frame)])).copy()

    def eye_in_hand_rgb_physical(self, frame: int) -> np.ndarray:
        return np.flipud(np.asarray(self.obs["eye_in_hand_rgb"][int(frame)])).copy()

    def contain_site_info(self, object_id: str = "basket_1") -> dict | None:
        info = self.object_by_id.get(object_id)
        if info is None:
            return None
        for sname, s in info.sites.items():
            if sname.endswith("contain_region") or sname == "contain_region":
                return {"name": sname, **s}
        return None
