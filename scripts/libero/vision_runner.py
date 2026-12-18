#!/usr/bin/env python3
"""非特权视觉控制 episode runner（student / teacher-student 协议）。

Student 每轮只收到：
    * 任务 instruction（来自初始 user message）
    * 当前 agentview + eye_in_hand RGB 图像
    * 9 个关节 pos/vel + 由关节 FK 得到的 TCP 位置 + 夹爪开度
    * 自己之前的动作与执行反馈（文本历史）

不包含任何物体/目标区域/夹具/success 特权状态。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.agent.llm_client import ChatClient, message_text
from scripts.libero.vision_env import LiberoVisionEnv, encode_png_data_url

VISION_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "move_ee",
            "description": (
                "Move the robot end-effector by a relative translation [dx, dy, dz] in meters "
                "in the world frame, keeping a top-down grasp orientation. For example dx=+0.05 "
                "moves 5 cm along world +x. Each call supports at most 0.25 m total length; use "
                "smaller visual-servo steps when aligning with an object. Returns ok/blocked/error. "
                "New camera images and proprioception are provided after the action."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "number", "description": "Relative world x displacement in meters"},
                    "dy": {"type": "number", "description": "Relative world y displacement in meters"},
                    "dz": {"type": "number", "description": "Relative world z displacement in meters"},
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
                "Open or close the parallel-jaw gripper. Use 'close' to grasp an object when the fingers "
                "straddle it, and 'open' to release it. A fractional value 0..1 is also accepted "
                "(0=fully closed, 1=fully open; max total opening about 0.08 m)."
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
    {
        "type": "function",
        "function": {
            "name": "unproject_pixel",
            "description": (
                "On-demand geometric precomputation (FREE: does not move the robot or consume an action turn). "
                "Convert an image pixel to a world point and relative TCP offset. "
                "camera='wrist': uses the wrist depth sensor at pixel (u,v) (pixels: u=column 0..255 left->right, "
                "v=row 0..255 top->bottom) and returns the visible surface point, relative_to_tcp_m=[dx,dy,dz], "
                "and surface_height_below_tcp_m; use it to get exact move offsets to center over an object or "
                "basket center seen in the wrist image. camera='agentview': intersects that pixel ray with the "
                "horizontal support plane z=plane_z_m (default 0.0 floor; use ~0.14 for basket rim level) and "
                "returns the world point/relative offset; aim at an object's floor-contact base or the basket center."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "enum": ["wrist", "agentview"]},
                    "u": {"type": "number", "description": "pixel column (0..255, left to right)"},
                    "v": {"type": "number", "description": "pixel row (0..255, top to bottom)"},
                    "plane_z_m": {
                        "type": "number",
                        "description": "only for agentview: height of assumed horizontal plane (default 0.0 floor)",
                    },
                    "radius_px": {
                        "type": "integer",
                        "description": "only for wrist: depth patch radius in pixels (default 2)",
                    },
                },
                "required": ["camera", "u", "v"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "triangulate_feature",
            "description": (
                "On-demand calibrated two-view triangulation (FREE: no robot motion, no action turn). "
                "Given a pixel in agentview and a pixel in the wrist camera that show the SAME physical "
                "feature point at the current instant, triangulates its 3D world point WITHOUT using depth. "
                "Pixels: u=column 0..255 left->right, v=row 0..255 top->bottom. Returns world_point_m, "
                "relative_to_tcp_m=[dx,dy,dz], xy_offset_from_tcp_m, surface_height_below_tcp_m, plus "
                "valid/reasons, ray_angle_deg, ray_gap_m and reproj_err_px for quality control. "
                "Use for object centers/corners/edges or basket features visible in both views; accuracy "
                "depends on pointing the same physical feature in both images."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agentview_u": {"type": "number", "description": "agentview pixel column 0..255"},
                    "agentview_v": {"type": "number", "description": "agentview pixel row 0..255"},
                    "wrist_u": {"type": "number", "description": "wrist eye_in_hand pixel column 0..255"},
                    "wrist_v": {"type": "number", "description": "wrist eye_in_hand pixel row 0..255"},
                },
                "required": ["agentview_u", "agentview_v", "wrist_u", "wrist_v"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_thin_boxes",
            "description": (
                "On-demand pure wrist RGB-D geometry precomputation (FREE: no robot motion, no action turn). "
                "Segments flat low objects (height ~0.006-0.038 m above floor) in the current wrist view and "
                "returns thin-box candidates with world_center_xy_m, xy_offset_from_tcp_m, spans_m, "
                "long_axis_world_xy, long_axis_yaw_deg, top_z_above_support_m, pixel_center and mean_rgb. "
                "No object labels/ground truth: match the instructed object using the current wrist image and "
                "candidate color/position/spans. If a neighbor blocks a centered descent, use long_axis_world_xy "
                "to shift the grasp point ~0.02-0.03 m along the box's long axis away from the neighbor."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "locate_basket_center",
            "description": (
                "On-demand vision precomputation (FREE: does not move the robot or consume an action turn). "
                "Uses the wrist RGB-D camera (depth + robot FK/calibration, NO ground truth) to locate the white-lined "
                "basket currently visible in the wrist view: clusters elevated structure near the floor and returns the "
                "basket opening center as world xy and xy_offset_from_tcp_m=[dx,dy] (move_ee(dx,dy,0) puts TCP directly "
                "above it), plus basket spans and estimated rim height. Call when hovering roughly above/near the basket "
                "(z~0.22-0.30) with the basket visible in the wrist image; call again after moving to confirm offset < ~0.015 m. "
                "Returns ok=false if the basket is not in view."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sense_depth",
            "description": (
                "On-demand wrist depth-sensor query. Does NOT move the robot or consume an action turn "
                "(you get the result immediately and may still act in the same turn). Returns a 9x9 "
                "height matrix around the gripper: grid centered on the TCP horizontally, covering "
                "world x/y offsets +/-0.12 m; rows = world +x (UP in wrist image), cols = world +y "
                "(LEFT in wrist image). Each cell value = vertical distance from the TCP plane DOWN to "
                "the nearest visible surface in meters (positive = surface below TCP; negative = surface "
                "above TCP, e.g., tall bottle top; null = outside camera view). Also gives the center "
                "value directly under the TCP. Use when unsure about object top height, whether the "
                "gripper is centered over an object/basket opening, or how far to descend."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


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
    except json.JSONDecodeError:
        t = text.strip("`")
        if t.startswith("json"):
            t = t[4:].strip()
        try:
            val = json.loads(t)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"无法解析工具参数 JSON: {text[:200]}") from exc
    return val if isinstance(val, dict) else {"value": val}


def _prune_old_images(messages: list[dict]) -> list[dict]:
    """保留最新一条带图 user 消息的图像，之前消息中的图像替换为文字占位。"""
    # 找到最后一条含 image_url 的消息
    last_img_idx = None
    for i, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
            last_img_idx = i
    out = []
    for i, m in enumerate(messages):
        if i == last_img_idx:
            out.append(m)
            continue
        c = m.get("content")
        if isinstance(c, list):
            new_parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    new_parts.append({"type": "text", "text": "[previous camera frame omitted]"})
                else:
                    new_parts.append(p)
            m2 = dict(m)
            m2["content"] = new_parts
            out.append(m2)
        else:
            out.append(m)
    return out


def _user_obs_message(obs: dict, turn: int, *, initial: bool = False, instruction: str = "") -> dict:
    text_parts = []
    if initial:
        text_parts.append(f"Task: {instruction}")
    text_parts.append(LiberoVisionEnv.observation_text(obs, turn=turn))
    if not initial:
        text_parts.append(
            "The two attached images are the CURRENT observation after your previous action. "
            "Older camera frames are omitted; use the current images and the action history to decide the next tool call."
        )
    else:
        text_parts.append(
            "You will receive fresh agentview and eye-in-hand RGB images plus joint states after every action. "
            "Use the images to locate the target object/container and decide the next relative motion or gripper command."
        )
    content = [{"type": "text", "text": "\n".join(text_parts)}]
    content.append({"type": "image_url", "image_url": {"url": encode_png_data_url(obs["agentview"])}})
    content.append({"type": "image_url", "image_url": {"url": encode_png_data_url(obs["eye_in_hand"])}})
    return {"role": "user", "content": content}


def _obs_summary(obs: dict) -> dict:
    return {
        "tcp_pos": np.round(np.asarray(obs["tcp_pos"], dtype=float), 4).tolist(),
        "gripper_opening_m": round(float(obs["gripper_opening_m"]), 4),
        "joint_pos": np.round(np.asarray(obs["joint_pos"], dtype=float), 4).tolist(),
        "joint_vel": np.round(np.asarray(obs["joint_vel"], dtype=float), 4).tolist(),
        "sim_time_s": round(float(obs["sim_time_s"]), 3),
    }


def _chat_with_length_retry(client: ChatClient, messages: list[dict]):
    """调用一次 chat；若因 max_tokens 截断且无 tool_calls，则自动放大 max_tokens 重试。"""
    old_max = client.cfg.max_tokens
    attempts = 0
    resp = None
    try:
        for retry_i in range(3):
            resp = client.chat(_prune_old_images(messages), tools=VISION_TOOL_SCHEMAS)
            attempts += 1
            _msg = resp.get("message") or {}
            _tcs = _msg.get("tool_calls") or []
            if (
                resp.get("finish_reason") == "length"
                and not _tcs
                and retry_i < 2
            ):
                client.cfg.max_tokens = min(int(client.cfg.max_tokens) * 2, 32768)
                continue
            break
    finally:
        client.cfg.max_tokens = old_max
    return resp, max(1, attempts)


def run_vision_episode(
    env: LiberoVisionEnv,
    client: ChatClient,
    *,
    prompt_text: str,
    task_id: str,
    instruction: str,
    max_turns: int = 20,
    max_tool_calls: int = 40,
    save_frames: bool = False,
    frame_dir: str | Path | None = None,
    prompt_version: str = "v0",
) -> dict:
    """运行一个非特权视觉控制 episode；返回结果与诊断轨迹。"""
    from PIL import Image

    t_reset0 = time.time()
    obs = env.reset()
    reset_wall_s = time.time() - t_reset0
    # 仅用于教师/日志诊断，绝不进入 student 输入
    priv_initial = env.privileged_state()
    frame_paths: list[dict] = []
    if save_frames and frame_dir is not None:
        fd = Path(frame_dir)
        fd.mkdir(parents=True, exist_ok=True)
        Image.fromarray(obs["agentview"]).save(fd / "turn00_agentview.png")
        Image.fromarray(obs["eye_in_hand"]).save(fd / "turn00_eye_in_hand.png")
        frame_paths.append(
            {
                "turn": 0,
                "agentview": str(fd / "turn00_agentview.png"),
                "eye_in_hand": str(fd / "turn00_eye_in_hand.png"),
            }
        )

    messages: list[dict] = [
        {"role": "system", "content": str(prompt_text)},
        _user_obs_message(obs, 0, initial=True, instruction=instruction),
    ]
    steps: list[dict] = []
    turns_log: list[dict] = []
    n_llm_calls = 0
    n_tool_calls = 0
    n_turns = 0
    llm_wall_s = 0.0
    tool_wall_s = 0.0
    error_note = None
    finish_reason = None
    success = False
    final_text = ""
    t_start = time.time()

    sensor_queries = 0
    max_sensor_queries = 16
    for turn in range(max_turns):
        t_llm0 = time.time()
        llm_latency = 0.0
        resp = None
        while True:
            try:
                resp, attempts = _chat_with_length_retry(client, messages)
            except Exception as exc:  # noqa: BLE001
                error_note = f"llm_error: {exc}"
                finish_reason = "llm_error"
                break
            llm_latency = time.time() - t_llm0
            llm_wall_s += llm_latency
            n_llm_calls += int(attempts)
            msg = resp["message"]
            reasoning = msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls") or []
            content_text = message_text(msg)
            turns_log.append(
                {
                    "turn": turn,
                    "latency_s": round(llm_latency, 3),
                    "finish_reason": resp.get("finish_reason"),
                    "usage": resp.get("usage"),
                    "content": content_text[:2000],
                    "reasoning_content": reasoning[:4000] if reasoning else "",
                    "tool_calls": tool_calls,
                }
            )
            if not tool_calls:
                break
            names = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                names.append(fn.get("name") or tc.get("name"))
            if all(n in ("sense_depth", "unproject_pixel", "locate_basket_center", "triangulate_feature", "detect_thin_boxes") for n in names):
                if sensor_queries + len(tool_calls) > max_sensor_queries:
                    messages.append(client.assistant_message_for_history(msg))
                    for tc_idx, tc in enumerate(tool_calls):
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id"),
                                "name": names[tc_idx],
                                "content": json.dumps(
                                    {
                                        "ok": False,
                                        "error": "sensor/query budget exhausted; decide and act from current images",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                    t_llm0 = time.time()
                    continue
                messages.append(client.assistant_message_for_history(msg))
                for tc_idx, tc in enumerate(tool_calls):
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    t_tool0 = time.time()
                    name_sensor = names[tc_idx]
                    try:
                        args = parse_tool_arguments(raw_args)
                        res = env.execute_tool(name_sensor, args)
                    except Exception as exc:  # noqa: BLE001
                        args = raw_args
                        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    tool_latency = time.time() - t_tool0
                    tool_wall_s += tool_latency
                    sensor_queries += 1
                    # 免费预计算查询不计入 40 次动作工具调用预算（与提示词一致）
                    obs_now = env.get_observation()
                    steps.append(
                        {
                            "turn": turn,
                            "tool": name_sensor,
                            "arguments": args,
                            "result": res,
                            "tool_latency_s": round(tool_latency, 3),
                            "observation": _obs_summary(obs_now),
                            "private_success_now": False,
                            "sensor_query": True,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": name_sensor,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )
                t_llm0 = time.time()
                continue
            break
        if finish_reason:
            break
        n_turns += 1
        if resp is None:
            error_note = error_note or "no_response"
            finish_reason = "llm_error"
            break

        if not tool_calls:
            if resp.get("finish_reason") == "length":
                error_note = "llm_length_truncated"
                finish_reason = "llm_length"
                break
            final_text = content_text.strip()
            messages.append(client.assistant_message_for_history(msg))
            finish_reason = "final_answer"
            break

        messages.append(client.assistant_message_for_history(msg))
        obs_after = None
        for tc in tool_calls:
            if n_tool_calls >= max_tool_calls:
                finish_reason = "max_tool_calls"
                break
            fn = tc.get("function") or {}
            name = fn.get("name") or tc.get("name")
            raw_args = fn.get("arguments")
            t_tool0 = time.time()
            try:
                args = parse_tool_arguments(raw_args)
                res = env.execute_tool(name, args)
            except Exception as exc:  # noqa: BLE001
                args = raw_args
                res = {"ok": False, "blocked": False, "error": f"{type(exc).__name__}: {exc}"}
            tool_latency = time.time() - t_tool0
            tool_wall_s += tool_latency
            n_tool_calls += 1
            obs_after = env.get_observation()
            ev = env.evaluate_success()
            steps.append(
                {
                    "turn": turn,
                    "tool": name,
                    "arguments": args,
                    "result": res,
                    "tool_latency_s": round(tool_latency, 3),
                    "observation": _obs_summary(obs_after),
                    "private_success_now": bool(ev["success"]),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "name": name,
                    "content": json.dumps(res, ensure_ascii=False),
                }
            )
            if ev["success"]:
                success = True
                finish_reason = "success"
                break
            if finish_reason == "max_tool_calls":
                break
        if success:
            break
        if finish_reason == "max_tool_calls":
            break
        obs = obs_after if obs_after is not None else env.get_observation()
        if save_frames and frame_dir is not None:
            fd = Path(frame_dir)
            fd.mkdir(parents=True, exist_ok=True)
            ta = fd / f"turn{turn + 1:02d}_agentview.png"
            tw = fd / f"turn{turn + 1:02d}_eye_in_hand.png"
            Image.fromarray(obs["agentview"]).save(ta)
            Image.fromarray(obs["eye_in_hand"]).save(tw)
            frame_paths.append({"turn": turn + 1, "agentview": str(ta), "eye_in_hand": str(tw)})
        messages.append(_user_obs_message(obs, turn + 1, initial=False))
    else:
        finish_reason = finish_reason or "max_turns"

    wall_time_s = time.time() - t_start
    final_eval = env.evaluate_success()
    success = bool(success or final_eval["success"])
    if not success and finish_reason == "final_answer":
        finish_reason = "finished_without_success"
    if not success and finish_reason is None:
        finish_reason = "max_turns"
    final_obs = env.get_observation()
    priv = env.privileged_state()
    stats = dict(client.stats)
    result = {
        "model": client.cfg.name,
        "provider": client.cfg.provider,
        "model_id": client.cfg.model,
        "reasoning_effort": client.cfg.reasoning_effort,
        "temperature": client.cfg.temperature,
        "protocol": "non_privileged_vision_v1",
        "task_id": task_id,
        "instruction": instruction,
        "demo": env.demo_name,
        "prompt_version": prompt_version,
        "success": bool(success),
        "finish_reason": finish_reason,
        "error": error_note,
        "wall_time_s": round(wall_time_s, 3),
        "reset_wall_s": round(reset_wall_s, 3),
        "sim_time_s": round(float(env.env.sim_time), 3),
        "turns": n_turns,
        "max_turns_budget": int(max_turns),
        "llm_calls": n_llm_calls,
        "tool_calls": n_tool_calls,
        "depth_queries": sensor_queries,
        "llm_wall_s": round(llm_wall_s, 3),
        "tool_wall_s": round(tool_wall_s, 3),
        "prompt_tokens": stats.get("prompt_tokens", 0),
        "completion_tokens": stats.get("completion_tokens", 0),
        "reasoning_tokens": stats.get("reasoning_tokens", 0),
        "total_tokens": stats.get("total_tokens", 0),
        "final_text": final_text[:2000],
        "final_observation": _obs_summary(final_obs),
        "private_final_eval": final_eval,
        "steps": steps,
        "turns_log": turns_log,
        "frame_paths": frame_paths,
    }
    # 供教师诊断使用的特权最终状态（不进入 student 输入）
    result["private_privileged_initial_state"] = priv_initial
    result["private_privileged_final_state"] = priv
    return result
