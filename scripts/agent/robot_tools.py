#!/usr/bin/env python3
"""暴露给大模型的机器人底层接口（OpenAI function-calling tool schemas + 分发）。

工具集合刻意保持“低层、原子”风格（对应 Robot-Use Agents 的 tool-use 范式）：
- get_state     : 读取机器人 TCP、夹爪、物体与篮子状态
- move_to       : 绝对世界坐标平滑移动（保持顶抓姿态，可选偏航）
- move_relative : 相对当前位置移动
- set_gripper   : 张开 / 闭合夹爪
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np


TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": (
                "Get the current robot and scene state: TCP position, gripper opening, "
                "all object centers/sizes, basket contain region, success flag and simulated time."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to",
            "description": (
                "Move the robot TCP smoothly to an absolute world-frame position [x, y, z] (meters) "
                "while keeping a top-down grasp orientation (tool z axis pointing down). "
                "Optionally rotate the gripper about the vertical axis via yaw_deg. "
                "Floor is z=0; keep z in [0.01, 0.45]. Returns ok/error and updated state."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Target world x (m)"},
                    "y": {"type": "number", "description": "Target world y (m)"},
                    "z": {"type": "number", "description": "Target world z (m), floor is z=0"},
                    "yaw_deg": {
                        "type": "number",
                        "description": (
                            "Optional gripper yaw in degrees about vertical axis. "
                            "0 means finger opening axis is along world y; 90 means along world x."
                        ),
                    },
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_relative",
            "description": (
                "Move the robot TCP by a relative offset [dx, dy, dz] (meters) from its current position, "
                "keeping top-down orientation. Optionally set yaw_deg in absolute degrees."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"},
                    "yaw_deg": {"type": "number"},
                },
                "required": ["dx", "dy", "dz"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": (
                "Open or close the gripper. Pass 'open' or 'close' (or a fraction 0.0-1.0, "
                "0=closed, 1=fully open; max opening ~0.085 m). Runs the gripper for a short simulated time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {
                        "anyOf": [
                            {"type": "string", "enum": ["open", "close"]},
                            {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        ]
                    }
                },
                "required": ["state"],
            },
        },
    },
]


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def compact_state(state: dict) -> dict:
    """把 env.get_state() 压成适合喂给 LLM 的紧凑状态（补充 center 字段）。"""
    state = _json_safe(state)
    objects = {}
    for name, info in (state.get("objects") or {}).items():
        info = dict(info)
        if "aabb_min" in info and "aabb_max" in info:
            amin = np.asarray(info["aabb_min"], dtype=float)
            amax = np.asarray(info["aabb_max"], dtype=float)
            info["center"] = ((amin + amax) * 0.5).round(4).tolist()
            info["size"] = (amax - amin).round(4).tolist()
        if "pos" in info:
            info["pos"] = np.round(np.asarray(info["pos"], dtype=float), 4).tolist()
        objects[name] = info
    robot = dict(state.get("robot") or {})
    for k in ("tcp_pos", "tcp_rpy_deg", "tcp_quat_wxyz"):
        if k in robot:
            robot[k] = np.round(np.asarray(robot[k], dtype=float), 4).tolist()
    if "gripper_opening_m" in robot:
        robot["gripper_opening_m"] = round(float(robot["gripper_opening_m"]), 4)
    basket = dict(state.get("basket") or {})
    for k in ("pos", "contain_center", "contain_half_size"):
        if k in basket:
            basket[k] = np.round(np.asarray(basket[k], dtype=float), 4).tolist()
    out = {
        "task_id": state.get("task_id"),
        "instruction": state.get("instruction"),
        "sim_time_s": round(float(state.get("sim_time", 0.0)), 3),
        "success": bool(state.get("success", False)),
        "robot": robot,
        "objects": objects,
        "basket": basket,
    }
    return out


def execute_tool(env, name: str, arguments: dict) -> dict:
    """执行一次工具调用，返回 {ok, error, result, state}。"""
    tcp_before = None
    try:
        st0 = env.get_state()
        tcp_before = st0.get("robot", {}).get("tcp_pos")
    except Exception:  # noqa: BLE001
        pass

    try:
        if name == "get_state":
            res = {"ok": True}
        elif name == "move_to":
            res = env.move_to(
                float(arguments["x"]),
                float(arguments["y"]),
                float(arguments["z"]),
                yaw_deg=arguments.get("yaw_deg"),
            )
        elif name == "move_relative":
            res = env.move_relative(
                float(arguments["dx"]),
                float(arguments["dy"]),
                float(arguments["dz"]),
                yaw_deg=arguments.get("yaw_deg"),
            )
        elif name == "set_gripper":
            res = env.set_gripper(arguments["state"])
        else:
            return {"ok": False, "error": f"unknown tool: {name}", "result": None, "state": compact_state(env.get_state())}
    except Exception as exc:  # noqa: BLE001
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    state = env.get_state()
    ok = bool(res.get("ok", True)) if isinstance(res, dict) else True
    err = (res or {}).get("error") if isinstance(res, dict) else None
    # 计划成功但物理上被挡住（例如下降时夹爪顶到物体/桌面）：明确告诉模型没有到位。
    if isinstance(res, dict) and res.get("reached") is False and ok:
        ok = False
        pe = res.get("pos_error_m")
        tcp = res.get("tcp_pos")
        err = (
            f"motion stalled/blocked before reaching the target (pos_error_m={pe}); "
            f"TCP stopped at {tcp}. The gripper may already be resting on/around an object."
        )
    out = {
        "ok": ok,
        "error": err,
        "result": _json_safe(res),
        "state": compact_state(state),
    }
    if tcp_before is not None:
        out["tcp_before"] = np.round(np.asarray(tcp_before, dtype=float), 4).tolist()
    if not out["ok"] and not out["error"]:
        out["error"] = "tool returned ok=false"
    return out


def parse_tool_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text:
        return {}
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else {"value": val}
    except json.JSONDecodeError:
        # 容错：有些模型会包一层 markdown code fence
        t = text.strip("`")
        if t.startswith("json"):
            t = t[4:].strip()
        try:
            val = json.loads(t)
            return val if isinstance(val, dict) else {"value": val}
        except Exception:  # noqa: BLE001
            raise ValueError(f"无法解析工具参数 JSON: {text[:200]}")
