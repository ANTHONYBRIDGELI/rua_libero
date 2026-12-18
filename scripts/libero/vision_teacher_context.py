#!/usr/bin/env python3
"""提取 LIBERO 视觉任务的特权教师上下文（仅用于教师分析 / prompt 设计）。

注意：本模块输出包含物体真实位姿、目标区域 site、夹具状态等特权信息，
**不得**原样放入学生（student）prompt；最终给学生使用的提示词只能描述
通用的视觉控制策略，不能包含任何具体物体坐标。

实现尽量轻量：直接使用 :class:`LiberoTaskData` + 参考 MuJoCo model 做 FK
（不构建 Genesis 场景），输出紧凑、可 JSON 序列化的 dict。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scripts.genesis.common import ROOT
from scripts.libero.data import (
    DEFAULT_TASKS_YAML,
    FINGER_JOINTS,
    LiberoTaskData,
    get_task_spec,
    load_task_specs,
)

DEFAULT = DEFAULT_TASKS_YAML
DEFAULT_OUT = ROOT / "output" / "libero_vision" / "teacher_inputs" / "tasks_privileged.json"
CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")

_CORNER_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# JSON / math helpers
# ---------------------------------------------------------------------------
def _round_json(obj: Any, nd: int = 4) -> Any:
    """递归转换成 JSON 可序列化对象，并把浮点数四舍五入到 nd 位。"""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return round(v, nd)
    if isinstance(obj, np.ndarray):
        return _round_json(obj.tolist(), nd)
    if isinstance(obj, (list, tuple)):
        return [_round_json(v, nd) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _round_json(v, nd) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _quat_from_mat(mujoco, R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def _gripper_max_opening(m, mujoco) -> float:
    total = 0.0
    for jname in FINGER_JOINTS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0 and int(m.jnt_limited[jid]) != 0:
            lo, hi = (float(x) for x in m.jnt_range[jid])
            total += max(abs(lo), abs(hi))
        else:
            total += 0.04
    return float(total) if total > 0 else 0.08


# ---------------------------------------------------------------------------
# MuJoCo geometry / AABB helpers
# ---------------------------------------------------------------------------
def _is_descendant_body(m, body_id: int, root_id: int) -> bool:
    b = int(body_id)
    root_id = int(root_id)
    while b > 0:
        if b == root_id:
            return True
        parent = int(m.body_parentid[b])
        if parent == b:
            break
        b = parent
    return False


def _local_geom_aabb_half(m, g: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 geom 局部系下 (center, half_size)，优先使用编译好的 geom_aabb。"""
    try:
        a = np.asarray(m.geom_aabb[g], dtype=np.float64).reshape(-1)
        if a.size >= 6 and np.all(np.isfinite(a[:6])):
            c = a[:3].copy()
            h = np.abs(a[3:6].copy())
            if np.all(h > 1e-8):
                return c, h
    except Exception:  # noqa: BLE001
        pass

    gtype = int(m.geom_type[g])
    s = np.asarray(m.geom_size[g], dtype=np.float64).reshape(-1)
    c = np.zeros(3, dtype=np.float64)
    if gtype == 6:  # box
        h = s[:3] if s.size >= 3 else np.array([s[0], s[0], s[0]])
    elif gtype == 2:  # sphere
        h = np.array([s[0], s[0], s[0]])
    elif gtype in (3, 5):  # capsule / cylinder, axis local z
        r = float(s[0]) if s.size >= 1 else 0.01
        half_len = float(s[1]) if s.size >= 2 else r
        h = np.array([r, r, half_len + (r if gtype == 3 else 0.0)])
    elif gtype == 4:  # ellipsoid
        h = s[:3] if s.size >= 3 else np.array([s[0], s[0], s[0]])
    else:
        if s.size >= 3:
            h = s[:3].copy()
        else:
            v = float(s[0]) if s.size >= 1 else 0.01
            h = np.array([v, v, v])
    h = np.maximum(np.abs(h), 1e-5)
    return c, h


def _geom_world_aabb(m, d, g: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(d.geom_xpos[g], dtype=np.float64).reshape(3)
    R = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
    gtype = int(m.geom_type[g])
    if gtype == 6:
        s = np.asarray(m.geom_size[g], dtype=np.float64).reshape(-1)
        c = np.zeros(3, dtype=np.float64)
        h = np.maximum(np.abs(s[:3]), 1e-5)
    else:
        c, h = _local_geom_aabb_half(m, g)
    local = c[None, :] + _CORNER_SIGNS * h[None, :]
    pts = pos[None, :] + local @ R.T
    return pts.min(axis=0), pts.max(axis=0)


def _body_world_aabb(
    m, d, body_id: int, *, only_collision: bool = True
) -> tuple[np.ndarray, np.ndarray] | None:
    """计算某 body（含其子树）碰撞 geom 的世界 AABB。失败返回 None。"""
    if body_id < 0:
        return None
    geoms: list[int] = []
    for g in range(int(m.ngeom)):
        if not _is_descendant_body(m, int(m.geom_bodyid[g]), body_id):
            continue
        if int(m.geom_type[g]) == 0:  # 跳过无限平面
            continue
        if only_collision:
            if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
                continue
        geoms.append(g)
    if not geoms and only_collision:
        return _body_world_aabb(m, d, body_id, only_collision=False)
    if not geoms:
        return None
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    for g in geoms:
        glo, ghi = _geom_world_aabb(m, d, g)
        lo = np.minimum(lo, glo)
        hi = np.maximum(hi, ghi)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return None
    return lo, hi


# ---------------------------------------------------------------------------
# Goals / sites / fixtures descriptions
# ---------------------------------------------------------------------------
def _goal_parts(goal: dict) -> tuple[str, str | None, str | None, list]:
    gtype = str(goal.get("type", "")).lower()
    raw = list(goal.get("raw") or [])
    obj = goal.get("object")
    tgt = goal.get("target")
    if gtype in ("open", "close", "turnon", "turnoff"):
        if tgt is None:
            if len(raw) >= 2:
                tgt = raw[1]
    else:
        if obj is None and len(raw) >= 2:
            obj = raw[1]
        if tgt is None and len(raw) >= 3:
            tgt = raw[2]
    return gtype, (str(obj) if obj is not None else None), (str(tgt) if tgt is not None else None), raw


def _goal_criterion(
    gtype: str,
    obj: str | None,
    tgt: str | None,
    *,
    category: str | None = None,
    target_kind: str | None = None,
) -> str:
    if gtype == "in":
        return (
            "Success when object origin lies inside target site's world box "
            "(site center +/- half_extents; extra 0.01 m tolerance below in z)."
        )
    if gtype == "on":
        if target_kind == "object":
            return (
                "Success when object and target are in contact, target z <= object z, "
                "and horizontal xy distance < 0.03 m."
            )
        return (
            "Success when object origin is under target site box "
            "(local dz in [half_z-0.005, half_z+0.10], |local xy| < half_xy) "
            "and object is in contact with the site owner."
        )
    cat = str(category or "").lower()
    if gtype == "open":
        if cat in ("wooden_cabinet", "white_cabinet"):
            return "Success when any door/drawer joint qpos < -0.14 (cabinet open threshold)."
        if cat == "microwave":
            return "Success when microwave door joint qpos < -1.3 rad."
        if cat == "short_cabinet":
            return "Success when joint qpos > 0.10."
        if cat == "short_fridge":
            return "Success when joint qpos > 2.0."
        return "Success when the relevant fixture joint passes the category's open threshold."
    if gtype == "close":
        if cat in ("wooden_cabinet", "white_cabinet"):
            return "Success when all door/drawer joints qpos > 0.0 (cabinet closed)."
        if cat == "microwave":
            return "Success when microwave door joint qpos > -0.005 rad."
        if cat in ("short_cabinet", "short_fridge"):
            return "Success when joint qpos < 0.0."
        return "Success when the relevant fixture joint passes the category's closed threshold."
    if gtype == "turnon":
        return "Success when fixture joint qpos >= 0.5 (e.g. flat_stove button on)."
    if gtype == "turnoff":
        return "Success when fixture joint qpos < 0.0 (fixture off)."
    return "Predicate is evaluated by the LIBERO goal checker."


def _resolve_goal_site_name(tgt: str | None, data: LiberoTaskData | None) -> str | None:
    if not tgt or data is None:
        return None
    if tgt in data.sites:
        return tgt
    obj = data.object_by_id.get(tgt)
    if obj is not None:
        for sname in obj.sites:
            if "contain_region" in sname:
                return sname
        for sname, sinfo in data.sites.items():
            if sinfo.get("owner") == tgt and "contain_region" in sname:
                return sname
        for sname, sinfo in data.sites.items():
            if sinfo.get("owner") == tgt and str(sinfo.get("type")) == "box":
                return sname
        return None
    # 目标是夹具实例时，优先找它的区域 site（如 cook_region / top_region）
    for sname, sinfo in data.sites.items():
        if sinfo.get("owner") != tgt or str(sinfo.get("type")) != "box":
            continue
        low = sname.lower()
        if any(k in low for k in ("contain_region", "cook_region", "top_region", "cook")):
            return sname
    return None


def _site_detail(m, d, mujoco, sname: str, sinfo: dict) -> dict | None:
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, sname)
    if sid < 0:
        return None
    spos = np.asarray(d.site_xpos[sid], dtype=np.float64).reshape(3)
    sR = np.asarray(d.site_xmat[sid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(sinfo.get("size", m.site_size[sid]), dtype=np.float64).reshape(-1)
    size3 = np.zeros(3, dtype=np.float64)
    n = min(3, size.size)
    size3[:n] = size[:n]
    local_half = np.abs(size3)
    world_half = np.abs(sR @ size3)
    return {
        "type": str(sinfo.get("type") or "sphere"),
        "center": _round_json(spos, 4),
        "half_extents_world": _round_json(world_half, 4),
        "half_extents_local": _round_json(local_half, 4),
        "owner": sinfo.get("owner"),
        "owner_category": sinfo.get("owner_category"),
        "parent_body": sinfo.get("parent_body"),
    }


def _fixture_joint_state(
    category: str | None, joint_type: str | None, qpos: float | None
) -> str:
    if qpos is None or not math.isfinite(float(qpos)):
        return "unknown"
    q = float(qpos)
    cat = str(category or "").lower()
    if cat in ("wooden_cabinet", "white_cabinet"):
        if q < -0.14:
            return "open"
        if q > 0.0:
            return "closed"
        return "partial"
    if cat == "microwave":
        if q < -1.3:
            return "open"
        if q > -0.005:
            return "closed"
        return "partial"
    if cat == "short_cabinet":
        if q > 0.10:
            return "open"
        if q < 0.0:
            return "closed"
        return "partial"
    if cat == "short_fridge":
        if q > 2.0:
            return "open"
        if q < 0.0:
            return "closed"
        return "partial"
    if cat == "flat_stove":
        if q >= 0.5:
            return "on"
        if q < 0.0:
            return "off"
        return "transition"
    return "unknown"


def _find_fixture_body(
    m, mujoco, inst: str, category: str | None, fixture_info: dict | None = None
) -> str | None:
    root = (fixture_info or {}).get("root_body")
    if root:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(root))
        if bid >= 0:
            return str(root)

    cat = str(category or "")
    candidates: list[str] = []
    for bid in range(1, int(m.nbody)):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not name:
            continue
        low = name.lower()
        if low.startswith(("robot", "gripper", "mount", "world")):
            continue
        if name in (inst, cat) or name.startswith(inst + "_") or (cat and name.startswith(cat + "_")):
            candidates.append(name)
    for exact in (inst, cat):
        if exact and exact in candidates:
            return exact
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------
def extract_task_context(
    task_id: str,
    demo_name: str = "demo_0",
    tasks_yaml: str | Path | None = DEFAULT,
) -> dict:
    """提取单个 LIBERO 视觉任务的教师特权上下文（JSON 可序列化 dict）。

    所有子计算（AABB、site FK、相机、夹具等）均有容错；缺失的字段会被省略，
    并在 ``warnings`` 中记录原因，不会让教师流程崩溃。
    """
    tasks_yaml = DEFAULT if tasks_yaml is None else tasks_yaml
    spec = get_task_spec(task_id, tasks_yaml)
    demo = str(demo_name or spec.get("demo") or "demo_0")
    spec_objects = dict(spec.get("objects") or {})
    spec_fixtures = dict(spec.get("fixtures") or {})
    warnings: list[str] = []

    def warn(msg: str) -> None:
        if msg not in warnings:
            warnings.append(msg)

    ctx: dict[str, Any] = {
        "task_id": str(task_id),
        "suite": spec.get("suite"),
        "instruction": spec.get("instruction"),
        "demo": demo,
        "hdf5": str(spec.get("hdf5_path") or spec.get("hdf5") or ""),
        "goals": [],
        "robot": {
            "arm_q": [],
            "finger_q": [],
            "eef_pos": None,
            "gripper_opening": None,
        },
        "objects": {},
        "sites": {
            "goal_sites": {},
            "contain_region_sites": {},
            "box_site_names": [],
            "box_sites": {},
        },
        "fixtures": {
            "categories": {str(k): str(v) for k, v in spec_fixtures.items()},
            "static_categories": sorted({str(v) for v in spec_fixtures.values()}),
            "items": {},
        },
        "camera": {},
        "notes": [],
    }

    # ---- spec 级基线（即使 HDF5/model 不可用也能返回可用上下文）----
    for g in spec.get("goals") or []:
        gtype, obj, tgt, raw = _goal_parts(g)
        if gtype in ("open", "close", "turnon", "turnoff"):
            if tgt in spec_fixtures:
                target_kind = "fixture"
            elif tgt and "region" in tgt:
                target_kind = "site"
            else:
                target_kind = "unknown"
        elif tgt in spec_objects:
            target_kind = "object"
        elif tgt in spec_fixtures:
            target_kind = "fixture"
        elif tgt:
            target_kind = "site"
        else:
            target_kind = "unknown"
        ctx["goals"].append(
            {
                "type": gtype,
                "object": obj,
                "target": tgt,
                "raw": raw,
                "target_kind": target_kind,
                "criterion": _goal_criterion(gtype, obj, tgt, target_kind=target_kind),
            }
        )
    for oid, cat in spec_objects.items():
        ctx["objects"][str(oid)] = {"category": str(cat)}
    for inst, cat in spec_fixtures.items():
        ctx["fixtures"]["items"][str(inst)] = {
            "category": str(cat),
            "root_body": None,
            "joints": {},
        }

    data: LiberoTaskData | None = None
    try:
        data = LiberoTaskData(str(task_id), demo, tasks_yaml)
    except Exception as exc:  # noqa: BLE001
        warn(f"data_load_failed: {type(exc).__name__}: {exc}")

    if data is not None:
        m = data.mj_model
        mj = data.mujoco
        d = data.mj_data
        qpos0 = np.asarray(data.qpos_from_row(0), dtype=np.float64)
        forward_ok = False
        try:
            d.qpos[:] = qpos0[: int(m.nq)]
            mj.mj_forward(m, d)
            forward_ok = True
        except Exception as exc:  # noqa: BLE001
            warn(f"mj_forward_failed: {type(exc).__name__}: {exc}")

        # ---- 机器人初始状态 ----
        try:
            init = data.initial_state(0)
            arm_q = np.asarray(init["robot_arm_q"], dtype=np.float64)
            finger_q = np.asarray(init["robot_finger_q"], dtype=np.float64)
            opening = float(np.abs(finger_q).sum())
            max_opening = _gripper_max_opening(m, mj)
            eef_pos = None
            if forward_ok:
                eef_pos = np.asarray(d.xpos[data.eef_id], dtype=np.float64)
            elif data.eef_id >= 0:
                try:
                    eef_pos = np.asarray(data.fk_eef_row(0)[0], dtype=np.float64)
                except Exception as exc:  # noqa: BLE001
                    warn(f"eef_fk_failed: {type(exc).__name__}: {exc}")
            ctx["robot"] = {
                "arm_q": _round_json(arm_q, 4),
                "finger_q": _round_json(finger_q, 4),
                "eef_pos": _round_json(eef_pos, 4),
                "gripper_opening": _round_json(opening, 4),
                "gripper_max_opening": _round_json(max_opening, 4),
            }
        except Exception as exc:  # noqa: BLE001
            warn(f"robot_state_failed: {type(exc).__name__}: {exc}")

        # ---- 自由物体位姿 + 碰撞 AABB ----
        obj_out: dict[str, dict] = {}
        for o in data.objects:
            oid = str(o.object_id)
            entry: dict[str, Any] = {"category": str(o.category)}
            try:
                pos, quat = data.object_pose(oid, 0)
                entry["pos"] = _round_json(pos, 4)
                entry["quat_wxyz"] = _round_json(quat, 4)
            except Exception as exc:  # noqa: BLE001
                warn(f"object_pose_failed:{oid}: {type(exc).__name__}: {exc}")
            try:
                if forward_ok:
                    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, o.body_name)
                    aabb = _body_world_aabb(m, d, bid, only_collision=True)
                    if aabb is not None:
                        lo, hi = aabb
                        entry["aabb_center"] = _round_json((lo + hi) * 0.5, 4)
                        entry["aabb_size"] = _round_json(hi - lo, 4)
                        entry["top_z"] = _round_json(float(hi[2]), 4)
                        entry["bottom_z"] = _round_json(float(lo[2]), 4)
            except Exception as exc:  # noqa: BLE001
                warn(f"object_aabb_failed:{oid}: {type(exc).__name__}: {exc}")
            obj_out[oid] = entry
        for oid, cat in spec_objects.items():
            if str(oid) not in obj_out:
                obj_out[str(oid)] = {"category": str(cat)}
        ctx["objects"] = obj_out

        # ---- sites + goal 判据完善 ----
        goal_site_names: list[str] = []
        try:
            for goal in ctx["goals"]:
                gtype = goal.get("type", "")
                obj = goal.get("object")
                tgt = goal.get("target")
                resolved = _resolve_goal_site_name(tgt, data)
                category = None
                if gtype in ("open", "close", "turnon", "turnoff"):
                    target_id = tgt or obj
                    if target_id in data.sites:
                        category = data.sites[target_id].get("owner_category")
                    elif target_id in data.fixture_objects:
                        category = data.fixture_objects[target_id].get("category")
                    elif target_id in spec_fixtures:
                        category = spec_fixtures.get(target_id)
                if gtype in ("open", "close", "turnon", "turnoff"):
                    if tgt in data.fixture_objects or tgt in spec_fixtures:
                        target_kind = "fixture"
                    elif tgt in data.sites:
                        target_kind = "site"
                    else:
                        target_kind = "unknown"
                elif gtype in ("on", "in"):
                    if resolved and tgt not in data.object_by_id:
                        target_kind = "site"
                    elif tgt in data.object_by_id:
                        target_kind = "object"
                    elif resolved:
                        target_kind = "site"
                    else:
                        target_kind = goal.get("target_kind", "unknown")
                else:
                    target_kind = goal.get("target_kind", "unknown")
                goal["target_kind"] = target_kind
                if resolved:
                    goal["resolved_site"] = resolved
                    if resolved not in goal_site_names:
                        goal_site_names.append(resolved)
                goal["criterion"] = _goal_criterion(
                    gtype, obj, tgt, category=category, target_kind=target_kind
                )
        except Exception as exc:  # noqa: BLE001
            warn(f"goal_enrich_failed: {type(exc).__name__}: {exc}")

        try:
            if forward_ok:
                goal_sites = {}
                for sname in goal_site_names:
                    sinfo = data.sites.get(sname)
                    if sinfo is None:
                        continue
                    detail = _site_detail(m, d, mj, sname, sinfo)
                    if detail is not None:
                        goal_sites[sname] = detail

                contain_sites = {}
                for sname, sinfo in data.sites.items():
                    if "contain_region" not in sname:
                        continue
                    detail = _site_detail(m, d, mj, sname, sinfo)
                    if detail is not None:
                        contain_sites[sname] = detail

                box_names = [
                    sname
                    for sname, sinfo in data.sites.items()
                    if str(sinfo.get("type", "")).lower() == "box"
                ]
                box_sites: dict[str, dict] = {}
                if len(box_names) <= 48:
                    for sname in box_names:
                        detail = _site_detail(m, d, mj, sname, data.sites[sname])
                        if detail is not None:
                            box_sites[sname] = detail
                else:
                    for sname in set(goal_site_names) | set(contain_sites):
                        sinfo = data.sites.get(sname)
                        if sinfo and str(sinfo.get("type", "")).lower() == "box":
                            detail = _site_detail(m, d, mj, sname, sinfo)
                            if detail is not None:
                                box_sites[sname] = detail

                ctx["sites"] = {
                    "goal_sites": goal_sites,
                    "contain_region_sites": contain_sites,
                    "box_site_names": box_names,
                    "box_sites": box_sites,
                }
        except Exception as exc:  # noqa: BLE001
            warn(f"site_fk_failed: {type(exc).__name__}: {exc}")

        # ---- fixtures ----
        try:
            fixture_q = data.initial_state(0).get("fixtures", {})
            fixture_items: dict[str, dict] = {}
            static_cats: set[str] = set()
            for inst, cat in spec_fixtures.items():
                inst = str(inst)
                cat = str(cat)
                fobj = data.fixture_objects.get(inst, {})
                root_body = None
                try:
                    root_body = _find_fixture_body(m, mj, inst, cat, fobj)
                except Exception as exc:  # noqa: BLE001
                    warn(f"fixture_body_failed:{inst}: {type(exc).__name__}: {exc}")
                joint_entries: dict[str, dict] = {}
                joints_info = list(fobj.get("joints") or [])
                # 补充 data.fixture_joints 中按前缀匹配但 fixture_objects 未列出的关节
                if not joints_info:
                    for j in data.fixture_joints:
                        jn = str(j.get("name", ""))
                        if jn == inst or jn.startswith(inst + "_") or jn.startswith(cat + "_"):
                            joints_info.append(j)
                for jinfo in joints_info:
                    jname = jinfo.get("name")
                    if not jname:
                        continue
                    jname = str(jname)
                    qval = fixture_q.get(jname)
                    if qval is None and jname in data.qposadr:
                        adr = int(data.qposadr[jname])
                        if 0 <= adr < qpos0.size:
                            qval = float(qpos0[adr])
                    rng = jinfo.get("range")
                    if rng is None:
                        for j in data.fixture_joints:
                            if j.get("name") == jname:
                                rng = j.get("range")
                                break
                    joint_entries[jname] = {
                        "type": jinfo.get("type"),
                        "qpos": _round_json(qval, 4),
                        "range": _round_json(rng, 4),
                        "state": _fixture_joint_state(cat, jinfo.get("type"), qval),
                    }
                if joint_entries:
                    pass
                else:
                    static_cats.add(cat)
                fixture_items[inst] = {
                    "category": cat,
                    "root_body": root_body,
                    "joints": joint_entries,
                }
            all_cats = sorted({str(v) for v in spec_fixtures.values()})
            ctx["fixtures"] = {
                "categories": {str(k): str(v) for k, v in spec_fixtures.items()},
                "category_names": all_cats,
                "static_categories": sorted(static_cats) if static_cats else all_cats,
                "items": fixture_items,
            }
        except Exception as exc:  # noqa: BLE001
            warn(f"fixtures_failed: {type(exc).__name__}: {exc}")

        # ---- cameras + 近似静态场景几何 ----
        try:
            cam_out: dict[str, Any] = {
                "convention": (
                    "MuJoCo/OpenGL camera frame: R columns are image_right (+x), "
                    "image_up (+y), backward (+z); view_dir = -z."
                )
            }
            if forward_ok:
                for cname in CAMERA_NAMES:
                    try:
                        cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cname)
                        if cid < 0:
                            warn(f"camera_missing:{cname}")
                            continue
                        cpos = np.asarray(d.cam_xpos[cid], dtype=np.float64).reshape(3)
                        cR = np.asarray(d.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
                        quat = _quat_from_mat(mj, cR)
                        fovy = None
                        cam_meta = (data.cameras or {}).get(cname)
                        if cam_meta and cam_meta.get("fovy") is not None:
                            fovy = float(cam_meta["fovy"])
                        elif float(m.cam_fovy[cid]) > 0:
                            fovy = float(m.cam_fovy[cid])
                        cam_out[cname] = {
                            "pos": _round_json(cpos, 4),
                            "quat_wxyz": _round_json(quat, 4),
                            "fovy": _round_json(fovy, 2),
                            "image_right": _round_json(cR[:, 0], 4),
                            "image_up": _round_json(cR[:, 1], 4),
                            "view_dir": _round_json(-cR[:, 2], 4),
                        }
                    except Exception as exc:  # noqa: BLE001
                        warn(f"camera_failed:{cname}: {type(exc).__name__}: {exc}")
            else:
                warn("camera_skipped: mj_forward_failed")

            scene: dict[str, Any] = {}
            if forward_ok:
                # floor 高度
                try:
                    floor_gid = None
                    for g in range(int(m.ngeom)):
                        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
                        if "floor" in gname.lower():
                            floor_gid = g
                            scene["floor_name"] = gname
                            break
                    if floor_gid is None:
                        for g in range(int(m.ngeom)):
                            if int(m.geom_type[g]) == 0:
                                floor_gid = g
                                gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "plane"
                                scene["floor_name"] = gname
                                break
                    if floor_gid is not None:
                        scene["floor_z"] = _round_json(float(d.geom_xpos[floor_gid][2]), 4)
                except Exception as exc:  # noqa: BLE001
                    warn(f"floor_geometry_failed: {type(exc).__name__}: {exc}")

                # table 高度（优先 config 的 table fixture，其次按 body 名查找）
                try:
                    table_body = None
                    for inst, cat in spec_fixtures.items():
                        if "table" in str(cat).lower():
                            table_body = _find_fixture_body(
                                m, mj, str(inst), str(cat), data.fixture_objects.get(str(inst))
                            )
                            if table_body:
                                break
                    if not table_body:
                        for bid in range(1, int(m.nbody)):
                            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or ""
                            low = name.lower()
                            if (
                                "table" in low
                                and not low.startswith(("robot", "gripper", "mount"))
                            ):
                                table_body = name
                                break
                    if table_body:
                        scene["table_body"] = table_body
                        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, table_body)
                        aabb = _body_world_aabb(m, d, bid, only_collision=True)
                        if aabb is not None:
                            lo, hi = aabb
                            scene["table_top_z"] = _round_json(float(hi[2]), 4)
                            scene["table_bottom_z"] = _round_json(float(lo[2]), 4)
                            scene["table_center_xy"] = _round_json((lo[:2] + hi[:2]) * 0.5, 4)
                            scene["table_size"] = _round_json(hi - lo, 4)
                    if "table_top" in data.sites:
                        sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "table_top")
                        if sid >= 0:
                            scene["table_top_site_z"] = _round_json(
                                float(d.site_xpos[sid][2]), 4
                            )
                    if scene.get("table_top_z") is not None and scene.get("floor_z") is not None:
                        scene["table_height"] = _round_json(
                            float(scene["table_top_z"]) - float(scene["floor_z"]), 4
                        )
                except Exception as exc:  # noqa: BLE001
                    warn(f"table_geometry_failed: {type(exc).__name__}: {exc}")

            cam_out["scene_geometry"] = scene
            ctx["camera"] = cam_out
        except Exception as exc:  # noqa: BLE001
            warn(f"camera_section_failed: {type(exc).__name__}: {exc}")

    # ---- notes（目标/干扰物、宽碗 vs 夹爪开口等）----
    try:
        objects = ctx.get("objects") or {}
        goals = ctx.get("goals") or []
        target_ids: list[str] = []
        support_ids: list[str] = []
        target_fixtures: list[str] = []
        for g in goals:
            gtype = g.get("type", "")
            if gtype in ("on", "in"):
                oid = g.get("object")
                if oid and oid in (objects or spec_objects):
                    if oid not in target_ids:
                        target_ids.append(oid)
                tgt = g.get("target")
                support = None
                if tgt in spec_objects:
                    support = tgt
                elif data is not None and tgt in data.sites:
                    owner = data.sites[tgt].get("owner")
                    if owner in spec_objects or owner in objects:
                        support = owner
                if support and support not in support_ids and support not in target_ids:
                    support_ids.append(support)
            elif gtype in ("open", "close", "turnon", "turnoff"):
                tgt = g.get("target") or g.get("object")
                if tgt and tgt not in target_fixtures:
                    target_fixtures.append(str(tgt))

        def _cat(oid: str) -> str:
            entry = objects.get(oid) or {}
            return str(entry.get("category") or spec_objects.get(oid) or "unknown")

        distractors = [
            oid for oid in (list(objects) if objects else list(spec_objects))
            if oid not in target_ids and oid not in support_ids
        ]

        if target_ids:
            ctx["notes"].append(
                "Goal target object(s): "
                + ", ".join(f"{oid} ({_cat(oid)})" for oid in target_ids)
            )
        if target_fixtures and not target_ids:
            ctx["notes"].append(
                "Goal target fixture(s): " + ", ".join(target_fixtures)
            )
        if support_ids:
            ctx["notes"].append(
                "Goal support/target-container object(s): "
                + ", ".join(f"{oid} ({_cat(oid)})" for oid in support_ids)
            )
        if distractors:
            ctx["notes"].append(
                "Distractor object(s) (ignore unless instructed): "
                + ", ".join(f"{oid} ({_cat(oid)})" for oid in distractors)
            )

        for tid in target_ids:
            tcat = _cat(tid)
            same = [oid for oid in distractors if _cat(oid) == tcat]
            if same:
                ctx["notes"].append(
                    f"Identical-category distractor present for target {tid} ({tcat}): "
                    + ", ".join(same)
                    + "; disambiguate using the spatial relation in the instruction, not appearance alone."
                )

        max_opening = (ctx.get("robot") or {}).get("gripper_max_opening")
        if max_opening is None:
            max_opening = 0.08
        for tid in target_ids:
            entry = objects.get(tid) or {}
            size = entry.get("aabb_size")
            if not (isinstance(size, (list, tuple)) and len(size) >= 2):
                continue
            spans = sorted([float(size[0]), float(size[1])])
            max_span, min_span = spans[-1], spans[0]
            if max_span > float(max_opening) + 1e-4:
                cat_low = _cat(tid).lower()
                if any(k in cat_low for k in ("bowl", "cup", "pot", "mug")):
                    hint = (
                        "hollow object wider than gripper opening; grasp the rim "
                        "(one finger inside, one outside), not across the full diameter"
                    )
                else:
                    hint = (
                        "wider than gripper opening; grasp a narrower edge/rim or "
                        "orient along the narrower side, not across the full width"
                    )
                ctx["notes"].append(
                    f"Target {tid} horizontal AABB span {max_span:.3f} x {min_span:.3f} m "
                    f"exceeds gripper max opening {float(max_opening):.3f} m: {hint}."
                )

        opening = (ctx.get("robot") or {}).get("gripper_opening")
        if opening is not None:
            ctx["notes"].append(
                f"Initial gripper opening {float(opening):.3f} m "
                f"(max ~{float(max_opening):.3f} m)."
            )
        scene_geom = (ctx.get("camera") or {}).get("scene_geometry") or {}
        if scene_geom.get("table_top_z") is not None or scene_geom.get("floor_z") is not None:
            parts = []
            if scene_geom.get("table_top_z") is not None:
                parts.append(f"table top z={float(scene_geom['table_top_z']):.3f} m")
            if scene_geom.get("floor_z") is not None:
                parts.append(f"floor z={float(scene_geom['floor_z']):.3f} m")
            ctx["notes"].append("Approx static scene geometry: " + ", ".join(parts) + ".")
    except Exception as exc:  # noqa: BLE001
        warn(f"notes_failed: {type(exc).__name__}: {exc}")

    if warnings:
        ctx["warnings"] = warnings
    return _round_json(ctx, 4)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------
def _extract_demo_from_env_value(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s or None
    if isinstance(val, (int, np.integer)):
        return str(val)
    if isinstance(val, list):
        if not val:
            return None
        return _extract_demo_from_env_value(val[0])
    if isinstance(val, dict):
        # --env-plan 语义：优先取第一个 env 的 demo，而不是 task 级兜底 demo
        for key in ("envs", "env_plan", "environments", "episodes", "plan", "demos"):
            if key in val:
                got = _extract_demo_from_env_value(val[key])
                if got:
                    return got
        for key in ("demo", "demo_name", "demo_id"):
            if key in val:
                got = _extract_demo_from_env_value(val[key])
                if got:
                    return got
        for v in val.values():
            if isinstance(v, (dict, list, str)):
                got = _extract_demo_from_env_value(v)
                if got:
                    return got
    return None


def _find_task_env_plan_value(plan_data: Any, task_id: str, task_name: str | None = None) -> Any:
    if plan_data is None:
        return None
    names = [x for x in (task_id, task_name) if x]

    def _matches(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        for key in ("task_id", "task", "id", "task_name"):
            if item.get(key) in names:
                return True
        return False

    if isinstance(plan_data, dict):
        for name in names:
            if name in plan_data:
                return plan_data[name]
        for key in ("tasks", "env_plan", "envs", "plan"):
            if key not in plan_data:
                continue
            sub = plan_data[key]
            if isinstance(sub, dict):
                for name in names:
                    if name in sub:
                        return sub[name]
            elif isinstance(sub, list):
                for item in sub:
                    if _matches(item):
                        for field in ("envs", "env_plan", "episodes", "plan"):
                            if field in item:
                                return item[field]
                        return item
        return None
    if isinstance(plan_data, list):
        for item in plan_data:
            if _matches(item):
                for field in ("envs", "env_plan", "episodes", "plan"):
                    if field in item:
                        return item[field]
                return item
    return None


def _resolve_demo_for_task(
    task_id: str,
    spec: dict,
    args_demo: str,
    env_plan_arg: str | None,
    plan_data: Any,
    raw_cfg: dict,
) -> str:
    if env_plan_arg is None:
        return str(args_demo or spec.get("demo") or "demo_0")
    task_name = spec.get("task_name")
    if plan_data is not None:
        val = _find_task_env_plan_value(plan_data, task_id, task_name)
        got = _extract_demo_from_env_value(val)
        if got:
            return got
    for key in ("envs", "env_plan", "episodes", "plan"):
        if key in spec:
            got = _extract_demo_from_env_value(spec[key])
            if got:
                return got
    val = _find_task_env_plan_value(raw_cfg, task_id, task_name)
    got = _extract_demo_from_env_value(val)
    if got:
        return got
    return str(spec.get("demo") or args_demo or "demo_0")


def _select_task_ids(
    specs: dict[str, dict], tasks_arg: str | None, suites_arg: str | None
) -> list[str]:
    if tasks_arg is None or str(tasks_arg).strip().lower() in ("", "all"):
        ids = list(specs)
    else:
        name_to_id: dict[str, str] = {}
        for tid, spec in specs.items():
            name_to_id[tid] = tid
            tname = spec.get("task_name")
            if tname:
                name_to_id[str(tname)] = tid
        ids = []
        unknown = []
        for tok in [x.strip() for x in str(tasks_arg).split(",") if x.strip()]:
            tid = name_to_id.get(tok)
            if tid is None:
                for cand in specs:
                    if cand.endswith("__" + tok):
                        tid = cand
                        break
            if tid is None:
                unknown.append(tok)
            elif tid not in ids:
                ids.append(tid)
        if unknown:
            raise ValueError(f"未知 task_id: {unknown}")

    if suites_arg is not None and str(suites_arg).strip().lower() not in ("", "all"):
        allowed = {x.strip() for x in str(suites_arg).split(",") if x.strip()}
        ids = [tid for tid in ids if str(specs[tid].get("suite")) in allowed]
    return ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract privileged LIBERO teacher context (for teacher prompt design only)."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT),
        help="任务配置 YAML 路径（默认 scripts/config/libero_vision_tasks.yaml）",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="all 或逗号分隔的 task_id / task_name 列表（默认 all）",
    )
    parser.add_argument(
        "--suites",
        default="all",
        help="all 或逗号分隔的 suite 过滤，例如 libero_spatial,libero_object",
    )
    parser.add_argument(
        "--demo",
        default="demo_0",
        help="demo 名称（默认 demo_0；与 --env-plan 同用时作为兜底）",
    )
    parser.add_argument(
        "--env-plan",
        nargs="?",
        const="auto",
        default=None,
        help="读取每个 task 第一个 env 的 demo；可给 YAML/JSON 路径，或省略值读取配置内的 envs/env_plan",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"合并输出 JSON 路径（默认 {DEFAULT_OUT}）",
    )
    parser.add_argument(
        "--per-task",
        nargs="?",
        const="auto",
        default=None,
        help="可选：每任务单独 JSON 输出目录；省略目录时用 <out_dir>/per_task",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_file():
        parser.error(f"配置文件不存在: {config_path}")
    try:
        specs = load_task_specs(config_path)
    except Exception as exc:  # noqa: BLE001
        print(f"error: 加载任务配置失败: {exc}", file=sys.stderr)
        return 1

    try:
        selected_ids = _select_task_ids(specs, args.tasks, args.suites)
    except ValueError as exc:
        parser.error(str(exc))
    if not selected_ids:
        print("error: 没有匹配的任务（请检查 --tasks / --suites）", file=sys.stderr)
        return 1

    raw_cfg: dict = {}
    try:
        raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw_cfg, dict):
            raw_cfg = {}
    except Exception:  # noqa: BLE001
        raw_cfg = {}

    plan_data: Any = None
    if args.env_plan is not None:
        if args.env_plan == "auto":
            cfg_plan = raw_cfg.get("env_plan") or raw_cfg.get("envs")
            if isinstance(cfg_plan, str):
                p = Path(cfg_plan)
                if not p.is_absolute():
                    p = config_path.parent / p
                if p.is_file():
                    plan_data = yaml.safe_load(p.read_text(encoding="utf-8"))
            elif cfg_plan is not None:
                plan_data = cfg_plan
        else:
            plan_path = Path(args.env_plan)
            if not plan_path.is_file():
                parser.error(f"env plan 文件不存在: {plan_path}")
            try:
                plan_data = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                parser.error(f"读取 env plan 失败: {exc}")

    contexts: dict[str, dict] = {}
    failed: dict[str, str] = {}
    for tid in selected_ids:
        spec = specs[tid]
        demo = _resolve_demo_for_task(
            tid, spec, args.demo, args.env_plan, plan_data, raw_cfg
        )
        try:
            contexts[tid] = extract_task_context(tid, demo_name=demo, tasks_yaml=config_path)
        except Exception as exc:  # noqa: BLE001
            failed[tid] = f"{type(exc).__name__}: {exc}"
            print(f"[warn] {tid}: {failed[tid]}", file=sys.stderr)

    out_path = Path(args.out)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "libero_vision_teacher_context_v1",
            "privileged_for_teacher_only": True,
            "config": str(config_path),
            "tasks": contexts,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: 写入输出失败: {exc}", file=sys.stderr)
        return 1

    per_dir = None
    if args.per_task is not None:
        per_dir = (
            out_path.parent / "per_task"
            if args.per_task == "auto"
            else Path(args.per_task)
        )
        try:
            per_dir.mkdir(parents=True, exist_ok=True)
            for tid, ctx in contexts.items():
                (per_dir / f"{tid}.json").write_text(
                    json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except Exception as exc:  # noqa: BLE001
            print(f"error: 写入 per-task 输出失败: {exc}", file=sys.stderr)
            return 1

    print(
        f"wrote {len(contexts)}/{len(selected_ids)} task contexts -> {out_path}"
        + (f"; per-task dir: {per_dir}" if per_dir is not None else "")
    )
    if failed:
        print(f"failed {len(failed)} task(s): {list(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
