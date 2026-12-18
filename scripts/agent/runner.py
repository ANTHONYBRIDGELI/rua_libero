#!/usr/bin/env python3
"""单个 episode 的大模型机器人控制循环（tool-use agent）。

流程：
1. env.reset() 复位（不计入任务时间）；
2. 记录初始帧 / 墙钟起点；
3. 多轮调用 LLM（OpenAI 兼容 chat.completions + tools），执行底层机器人接口；
4. 一旦 success 或模型给出最终回答 / 达到最大轮数则结束；
5. 记录仿真时间、现实时间、token 用量、轨迹，并导出两种时间轴的 mp4。
"""

from __future__ import annotations

import json
import time
import traceback
from datetime import datetime
from pathlib import Path

from .llm_client import ChatClient, ModelConfig, message_text
from .prompts import build_messages
from .robot_tools import TOOL_SCHEMAS, compact_state, execute_tool, parse_tool_arguments


def _record_now(env):
    if hasattr(env, "record_frame_now"):
        try:
            env.record_frame_now()
        except Exception:  # noqa: BLE001
            pass


def run_episode(
    env,
    client: ChatClient,
    *,
    task_id: str,
    instruction: str,
    trial: int = 0,
    max_turns: int = 14,
    max_tool_calls: int = 30,
    video_dir: str | Path | None = None,
    traj_dir: str | Path | None = None,
    export_videos: bool = True,
) -> dict:
    """运行一次完整 episode，返回结果记录 dict。"""
    started_iso = datetime.now().isoformat(timespec="seconds")

    # ---- reset（不计入任务耗时；reset 内部会清零 sim_time 与帧记录）----
    init_state = env.reset()
    _record_now(env)

    records = getattr(env, "frame_records", []) or []
    if records:
        start_wall = float(records[-1].get("wall_time", time.time()))
    else:
        start_wall = time.time()
    t_start = time.time()

    messages = build_messages(instruction, compact_state(init_state), max_turns)
    steps: list[dict] = []
    llm_log: list[dict] = []
    final_text = ""
    finish_reason = None
    success = False
    n_llm_calls = 0
    n_tool_calls = 0
    llm_wall_s = 0.0
    tool_wall_s = 0.0
    error_note = None

    try:
        for turn in range(max_turns):
            turn_info: dict = {"turn": turn}
            t_llm0 = time.time()
            try:
                resp = client.chat(messages, tools=TOOL_SCHEMAS)
            except Exception as exc:  # noqa: BLE001
                error_note = f"llm_error: {exc}"
                finish_reason = "llm_error"
                break
            llm_latency = time.time() - t_llm0
            llm_wall_s += llm_latency
            n_llm_calls += 1
            msg = resp["message"]
            reasoning = msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls") or []
            content_text = message_text(msg)
            llm_log.append(
                {
                    "turn": turn,
                    "latency_s": round(llm_latency, 3),
                    "usage": resp.get("usage"),
                    "finish_reason": resp.get("finish_reason"),
                    "content": content_text[:2000],
                    "reasoning_content": reasoning[:4000] if reasoning else "",
                    "tool_calls": tool_calls,
                }
            )
            turn_info.update(
                {
                    "llm_latency_s": round(llm_latency, 3),
                    "finish_reason": resp.get("finish_reason"),
                    "n_tool_calls": len(tool_calls),
                }
            )

            if not tool_calls:
                final_text = content_text.strip()
                messages.append(client.assistant_message_for_history(msg))
                finish_reason = "final_answer"
                # 若此前已经成功，标记；否则也检查一次
                try:
                    success = bool(env.check_success())
                except Exception:  # noqa: BLE001
                    success = bool((env.get_state() or {}).get("success", False))
                break

            # 有工具调用：记录 assistant 消息（含 tool_calls）
            messages.append(client.assistant_message_for_history(msg))
            turn_success = False
            for tc in tool_calls:
                if n_tool_calls >= max_tool_calls:
                    finish_reason = "max_tool_calls"
                    break
                fn = (tc.get("function") or {})
                name = fn.get("name") or tc.get("name")
                raw_args = fn.get("arguments")
                t_tool0 = time.time()
                try:
                    args = parse_tool_arguments(raw_args)
                    result = execute_tool(env, name, args)
                except Exception as exc:  # noqa: BLE001
                    args = raw_args
                    result = {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "result": None,
                        "state": compact_state(env.get_state()),
                    }
                tool_latency = time.time() - t_tool0
                tool_wall_s += tool_latency
                n_tool_calls += 1
                _record_now(env)
                step_rec = {
                    "turn": turn,
                    "tool_call_id": tc.get("id"),
                    "tool": name,
                    "arguments": args,
                    "ok": result.get("ok"),
                    "error": result.get("error"),
                    "result": result.get("result"),
                    "state": result.get("state"),
                    "tool_latency_s": round(tool_latency, 3),
                    "wall_elapsed_s": round(time.time() - start_wall, 3),
                    "sim_time_s": float(
                        result.get("state", {}).get("sim_time_s", result.get("state", {}).get("sim_time", 0.0))
                    ),
                }
                steps.append(step_rec)
                # tool 消息回填
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                if result.get("state", {}).get("success"):
                    success = True
                    turn_success = True
                if finish_reason == "max_tool_calls":
                    break
            if success:
                finish_reason = "success"
                break
            if finish_reason == "max_tool_calls":
                break
        else:
            finish_reason = finish_reason or "max_turns"
    except Exception as exc:  # noqa: BLE001
        error_note = f"runner_exception: {type(exc).__name__}: {exc}\n{traceback.format_exc()[:1500]}"
        finish_reason = finish_reason or "exception"

    _record_now(env)
    try:
        final_success = bool(env.check_success())
    except Exception:  # noqa: BLE001
        final_success = False
    success = bool(success or final_success)

    try:
        final_state = compact_state(env.get_state())
    except Exception as exc:  # noqa: BLE001
        final_state = {"error": str(exc)}

    end_wall = time.time()
    records = getattr(env, "frame_records", []) or []
    if records:
        end_wall = max(end_wall, float(records[-1].get("wall_time", end_wall)))
    wall_time_s = max(0.0, end_wall - start_wall)
    try:
        sim_time_s = float(getattr(env, "sim_time", final_state.get("sim_time_s", 0.0)))
    except Exception:  # noqa: BLE001
        sim_time_s = float(final_state.get("sim_time_s", 0.0))

    if not success and finish_reason == "final_answer":
        finish_reason = "finished_without_success"
    if not success and finish_reason is None:
        finish_reason = "unknown"

    model_name = client.cfg.name
    stem = f"{task_id}__trial{trial:02d}__{'success' if success else 'failure'}"
    videos = {}
    if export_videos and video_dir is not None:
        try:
            from scripts.eval.video_utils import export_episode_videos

            header = [
                f"model={model_name} task={task_id} trial={trial} outcome={'SUCCESS' if success else 'FAIL'}",
                f"final: wall={wall_time_s:.1f}s sim={sim_time_s:.2f}s tools={n_tool_calls}",
            ]
            videos = export_episode_videos(
                records,
                Path(video_dir),
                stem,
                header,
                wall_start=start_wall,
                wall_end=end_wall,
            )
        except Exception as exc:  # noqa: BLE001
            videos = {"error": f"{type(exc).__name__}: {exc}"}

    stats = dict(client.stats)
    result = {
        "model": model_name,
        "provider": client.cfg.provider,
        "model_id": client.cfg.model,
        "reasoning_effort": client.cfg.reasoning_effort,
        "temperature": client.cfg.temperature,
        "gripper_mode": getattr(env, "gripper_mode", "simple"),
        "task_id": task_id,
        "instruction": instruction,
        "trial": trial,
        "success": bool(success),
        "finish_reason": finish_reason,
        "error": error_note,
        "wall_time_s": round(wall_time_s, 3),
        "sim_time_s": round(sim_time_s, 3),
        "turns": n_llm_calls,
        "llm_calls": n_llm_calls,
        "tool_calls": n_tool_calls,
        "llm_wall_s": round(llm_wall_s, 3),
        "tool_wall_s": round(tool_wall_s, 3),
        "prompt_tokens": stats.get("prompt_tokens", 0),
        "completion_tokens": stats.get("completion_tokens", 0),
        "reasoning_tokens": stats.get("reasoning_tokens", 0),
        "total_tokens": stats.get("total_tokens", 0),
        "final_text": final_text[:1000],
        "final_state": final_state,
        "videos": videos,
        "started_at": started_iso,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "steps": steps,
    }

    if traj_dir is not None:
        traj_dir = Path(traj_dir)
        traj_dir.mkdir(parents=True, exist_ok=True)
        traj_path = traj_dir / f"{stem}.json"
        traj_payload = {
            "result": {k: v for k, v in result.items() if k != "steps"},
            "steps": steps,
            "llm_log": llm_log,
            "messages": messages,
            "frame_record_count": len(records),
        }
        with traj_path.open("w", encoding="utf-8") as fp:
            json.dump(traj_payload, fp, ensure_ascii=False, indent=2, default=str)
        result["trajectory"] = str(traj_path)

    return result
