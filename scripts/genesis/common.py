#!/usr/bin/env python3
"""Genesis 重录工具的公共模块。

本文件集中处理三件"容易踩坑"的事:

1. **Genesis 源码路径**:当前 conda 环境里 ``genesis-world`` 是以 editable 方式
   安装的,但它指向的目录并不存在,直接 ``import genesis`` 有可能解析到错误的
   namespace package。因此这里显式把 ``<项目根>/genesis-world`` 插到
   ``sys.path`` 最前面,并在导入后校验 ``genesis.__file__`` 的位置。
2. **四元数约定**:Genesis 用 ``wxyz``,LIBERO / MuJoCo 用 ``xyzw``。这里提供
   双向转换函数,避免在业务代码里到处手写切片。
3. **GPU 显存检查**:任何要启动 Genesis GPU 渲染 / 批量 IK 的脚本,在跑之前
   都必须先确认目标卡有足够空闲显存;不足时只能等待或退避,**绝不能**去
   kill / reset 其它进程。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------
#: 项目根目录(本文件位于 <root>/scripts/genesis/common.py)
ROOT = Path(__file__).resolve().parents[2]
#: Genesis 1.5.0 源码目录
GENESIS_SRC = ROOT / "genesis-world"
#: 机器人 MJCF 与运动学 / 控制器
ROBOT_DIR = ROOT / "assets" / "ur5e_2f85"
ROBOT_XML = ROBOT_DIR / "robot.xml"
#: LIBERO 物体资产目录
OBJECTS_DIR = ROOT / "assets" / "objects"
#: LIBERO 原始数据目录
LIBERO_DATA_DIR = ROOT / "assets" / "libero_object"
#: task_info.json 路径(与旧 MuJoCo 流程保持同一 schema)
TASK_INFO_PATH = LIBERO_DATA_DIR / "task_info.json"
#: 配置文件
CONFIG_PATH = ROOT / "scripts" / "config" / "genesis.yaml"
#: 调试输出目录
DEBUG_OUT = ROOT / "output" / "debug" / "genesis_replay"


# ---------------------------------------------------------------------------
# Genesis 导入
# ---------------------------------------------------------------------------
def import_genesis():
    """把本地 Genesis 1.5.0 源码插到 ``sys.path`` 最前面并导入。

    必须显式做这件事:环境里 ``genesis-world`` 的 editable 安装指向一个并不存在
    的目录,直接 ``import genesis`` 可能解析到别处的 namespace package,导致
    "装的是 A 版、跑的是 B 版"这种极难排查的问题。
    """
    if str(GENESIS_SRC) not in sys.path:
        sys.path.insert(0, str(GENESIS_SRC))
    import genesis as gs  # noqa: E402  (必须在 sys.path 调整之后导入)

    # 校验导入到的是本仓库的源码
    got = Path(gs.__file__).resolve()
    want = (GENESIS_SRC / "genesis" / "__init__.py").resolve()
    if got != want:
        raise RuntimeError(
            f"导入到的 genesis 不是本仓库源码: {got} != {want}。"
            f"请确认 sys.path 中 {GENESIS_SRC} 位于最前面。"
        )
    return gs


def ensure_assets_on_path() -> None:
    """把 ``<root>/assets`` 加入 ``sys.path``,使 ``ur5e_2f85`` 能作为
    namespace package 被导入(``controller.py`` 内部用了相对导入)。"""
    p = str(ROOT / "assets")
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict:
    """读取 YAML 配置。找不到文件时返回空 dict(便于脚本自测)。"""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.is_file():
        return {}
    with cfg_path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def cfg_get(cfg: dict, dotted: str, default=None):
    """按 ``"a.b.c"`` 取配置项。"""
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# GPU 显存检查(硬约束:启动任何 GPU 任务前都要调用)
# ---------------------------------------------------------------------------
def _query_nvidia_smi() -> list[dict]:
    """执行 ``nvidia-smi --query-gpu=...`` 并解析成 dict 列表。"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi 执行失败: {out.stderr.strip()}")
    gpus = []
    for line in out.stdout.strip().splitlines():
        if not line.strip():
            continue
        idx, name, total, used, free, util = [x.strip() for x in line.split(",")]
        gpus.append(
            {
                "index": int(idx),
                "name": name,
                "memory_total_mb": float(total),
                "memory_used_mb": float(used),
                "memory_free_mb": float(free),
                "utilization_pct": float(util),
            }
        )
    return gpus


def check_gpu_memory(
    min_free_gb: float = 20.0,
    device_index: int = 0,
    wait: bool = True,
    poll_seconds: float = 60.0,
    max_wait_seconds: float = 0.0,
    log=print,
) -> dict:
    """检查目标 GPU 的空闲显存。

    规则(硬约束):
    * 任何 Genesis GPU 渲染 / 批量 IK / 训练启动前都要先调用本函数;
    * 空闲显存不足 ``min_free_gb`` 时**绝不**去 kill / reset / 抢占别人的进程,
      只能等待或退避;
    * ``device_index`` 默认 0(1 号卡上已有别的训练任务,不要动)。

    返回选中的 GPU 信息 dict。``max_wait_seconds>0`` 时最多等待这么久。
    """
    deadline = time.time() + max_wait_seconds
    while True:
        gpus = _query_nvidia_smi()
        if not gpus:
            raise RuntimeError("nvidia-smi 没有返回任何 GPU")
        gpu = next((g for g in gpus if g["index"] == device_index), None)
        if gpu is None:
            raise RuntimeError(f"找不到 GPU {device_index},可用: {[g['index'] for g in gpus]}")
        free_gb = gpu["memory_free_mb"] / 1024.0
        used_gb = gpu["memory_used_mb"] / 1024.0
        total_gb = gpu["memory_total_mb"] / 1024.0
        log(
            f"[GPU 显存检查] GPU{gpu['index']} {gpu['name']}: "
            f"总计 {total_gb:.1f} GB / 已用 {used_gb:.2f} GB / 空闲 {free_gb:.1f} GB "
            f"(要求 >= {min_free_gb:.0f} GB,利用率 {gpu['utilization_pct']:.0f}%)"
        )
        if free_gb >= min_free_gb:
            return gpu
        msg = (
            f"GPU{gpu['index']} 空闲显存 {free_gb:.1f} GB < 要求的 {min_free_gb:.0f} GB,"
            f"不启动 GPU 任务。"
        )
        if not wait:
            raise RuntimeError(msg)
        if max_wait_seconds and time.time() > deadline:
            raise TimeoutError(f"{msg} 等待超时({max_wait_seconds:.0f}s)。")
        log(f"{msg} 等待 {poll_seconds:.0f}s 后重试(不干预其它进程)……")
        time.sleep(poll_seconds)


# ---------------------------------------------------------------------------
# 四元数 / 变换工具
# ---------------------------------------------------------------------------
def quat_xyzw_to_wxyz(q) -> np.ndarray:
    """``xyzw`` 四元数 -> ``wxyz``。

    注意:**HDF5 ``states`` 里物体 free joint 的 qpos 四元数已经是 MuJoCo 的
    wxyz**(``[x,y,z,qw,qx,qy,qz]``),读取物体位姿时**不要**调用本函数。
    本函数只用于确实以 xyzw 存储的外部来源(例如某些视觉/第三方库)。
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    """``wxyz`` 四元数 -> ``xyzw``(仅在需要输出给 xyzw 约定接口时使用)。"""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_wxyz_to_matrix(q) -> np.ndarray:
    """``wxyz`` 单位四元数 -> 3x3 旋转矩阵。"""
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
            [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
            [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(R) -> np.ndarray:
    """3x3 旋转矩阵 -> ``wxyz`` 单位四元数。"""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def T_from_pos_quat(pos, quat_wxyz) -> np.ndarray:
    """由位置 + ``wxyz`` 四元数构造 4x4 齐次变换。"""
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def T_from_pos_rotvec(pos, rotvec) -> np.ndarray:
    """由位置 + 轴角(rotvec)构造 4x4 齐次变换。"""
    T = np.eye(4)
    T[:3, :3] = _rotvec_to_matrix(np.asarray(rotvec, dtype=np.float64).reshape(3))
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def _rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """轴角 -> 旋转矩阵(不依赖 scipy,保持脚本轻量)。"""
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def rotvec_to_quat_wxyz(rv) -> np.ndarray:
    """轴角 -> ``wxyz`` 四元数。"""
    rv = np.asarray(rv, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = rv / theta
    return np.concatenate([[np.cos(theta / 2)], axis * np.sin(theta / 2)])


# ---------------------------------------------------------------------------
# 杂项
# ---------------------------------------------------------------------------
def to_numpy(value) -> np.ndarray:
    """把 Genesis 返回的 torch tensor(CUDA)转成 numpy。

    Genesis 的 getter 返回的是 GPU 上的 torch tensor,直接 ``np.asarray``
    会报 "can't convert cuda:0 device type tensor to numpy"。
    """
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def write_json(path: str | Path, data) -> None:
    """写 JSON(带缩进,UTF-8 不转义)。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def parse_task_name_from_hdf5(path: str | Path) -> str:
    """``pick_up_the_X_and_place_it_in_the_basket_demo.hdf5`` -> 任务名。"""
    stem = Path(path).name
    if stem.endswith("_demo.hdf5"):
        stem = stem[: -len("_demo.hdf5")]
    return stem


def env_var_int(name: str, default: int) -> int:
    """读环境变量整数。"""
    v = os.environ.get(name)
    if v is None:
        return default
    m = re.search(r"-?\d+", v)
    return int(m.group()) if m else default
