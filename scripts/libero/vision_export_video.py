#!/usr/bin/env python3
"""从非特权视觉评测结果中的动作序列重放并导出双相机视频/关键帧。

输出：
* ``*__sim.mp4``：按仿真时间（20 Hz 控制步）导出的 agentview | eye_in_hand 并排视频；
* ``*__realtime.mp4``：按评测记录的真实延迟（每轮 LLM 思考冻结 + 动作执行时间）
  重建的现实时间时间轴视频（10 fps）；
* ``keyframes.png`` / ``contact_sheet.png``：关键帧与全时间线抽帧拼图；
* ``video_meta.json``：重放校验（recorded_success vs replay_success）与时序统计。

重放复用相同的 LiberoVisionEnv 与 execute_tool 动作，物理/控制确定性一致。

用法::

    python -m scripts.libero.vision_export_video \
        --result output/libero_vision/parts/v9/<part>.json \
        --out-dir output/libero_vision/videos/v9_deepseek/milk_success \
        --prefix milk \
        --gpu-index 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.libero.vision_env import LiberoVisionEnv  # noqa: E402

DEFAULT_CONFIG = ROOT / "scripts" / "config" / "libero_vision_tasks.yaml"
SENSOR_TOOLS = {
    "sense_depth",
    "unproject_pixel",
    "locate_basket_center",
    "triangulate_feature",
    "detect_thin_boxes",
}


def _save_video(frames: list[np.ndarray], fps: float, path: Path) -> bool:
    """用 imageio-ffmpeg 写 H.264 mp4；若失败退回 OpenCV。"""
    if not frames:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        w = imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        try:
            for fr in frames:
                w.append_data(np.asarray(fr, dtype=np.uint8))
        finally:
            w.close()
        if path.is_file() and path.stat().st_size > 0:
            return True
    except Exception as exc:  # noqa: BLE001
        print(f"[video] imageio failed: {type(exc).__name__}: {exc}; fallback cv2", flush=True)
    try:
        import cv2

        h, w_ = frames[0].shape[:2]
        vw = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(w_), int(h))
        )
        if not vw.isOpened():
            return False
        for fr in frames:
            vw.write(cv2.cvtColor(np.asarray(fr, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        vw.release()
        return path.is_file() and path.stat().st_size > 0
    except Exception as exc:  # noqa: BLE001
        print(f"[video] cv2 failed: {type(exc).__name__}: {exc}", flush=True)
        return False


def _make_contact_sheet(
    items: list[tuple[str, np.ndarray, np.ndarray]], out_path: Path, cols: int = 4
) -> None:
    """items: [(label, agentview_rgb, wrist_rgb)] -> 接触表 PNG（每格为双相机拼接）。"""
    if not items:
        return
    cell_w, cell_h = 512, 256 + 22
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, ag, wr) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        a = Image.fromarray(np.asarray(ag, dtype=np.uint8)).resize((256, 256), Image.BILINEAR)
        w = Image.fromarray(np.asarray(wr, dtype=np.uint8)).resize((256, 256), Image.BILINEAR)
        canvas.paste(a, (x0, y0 + 22))
        canvas.paste(w, (x0 + 256, y0 + 22))
        draw.text((x0 + 4, y0 + 4), label[:64], fill=(240, 240, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def export_video(
    result_path: Path,
    out_dir: Path,
    *,
    tasks_yaml: Path = DEFAULT_CONFIG,
    res: int = 256,
    gpu_index: int = 0,
    min_free_gb: float = 1.0,
    prefix: str | None = None,
    sim_fps: float = 20.0,
    realtime_fps: float = 10.0,
    max_tool_calls: int = 120,
    contact_cols: int = 4,
) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    task_id = str(result["task_id"])
    demo = str(result.get("demo") or result.get("plan_env", {}).get("demo") or "demo_0")
    instruction = str(result.get("instruction") or "")
    all_steps = list(result.get("steps") or [])[:max_tool_calls]
    action_steps = [
        s for s in all_steps if str(s.get("tool")) not in SENSOR_TOOLS
    ]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(prefix or task_id.split("__")[1][:36] or "episode")

    env = LiberoVisionEnv(
        task_id,
        demo_name=demo,
        res=int(res),
        gpu_index=int(gpu_index),
        min_free_gb=float(min_free_gb),
        tasks_yaml=str(tasks_yaml),
        record_frames=False,
    )
    contact_items: list[tuple[str, np.ndarray, np.ndarray]] = []
    replay_steps: list[dict] = []
    action_segments: list[dict] = []
    t0 = time.time()
    try:
        obs = env.reset()
        inner = env.env
        inner.start_recording()
        side_frames: list[np.ndarray] = []

        def _append_side_range(start_i: int, end_i: int) -> list[np.ndarray]:
            out = []
            n_total = min(len(inner.frames_agent), len(inner.frames_wrist))
            for k in range(start_i, min(end_i, n_total)):
                out.append(
                    np.concatenate(
                        [
                            np.asarray(inner.frames_agent[k], dtype=np.uint8),
                            np.asarray(inner.frames_wrist[k], dtype=np.uint8),
                        ],
                        axis=1,
                    )
                )
            return out

        # 初始帧（start_recording 捕获的第 0 帧）
        side_frames.extend(_append_side_range(0, min(1, len(inner.frames_agent))))
        for i, step in enumerate(action_steps):
            tool = str(step.get("tool"))
            args = step.get("arguments") or {}
            start_frame = len(inner.frames_agent)
            res_i = env.execute_tool(tool, args)
            end_frame = len(inner.frames_agent)
            seg_frames = _append_side_range(start_frame, end_frame)
            if not seg_frames:
                # 动作未产生新仿真帧（如被拒绝）：用当前帧占位
                if side_frames:
                    seg_frames = [side_frames[-1]]
            side_frames.extend(seg_frames)
            turn = int(step.get("turn", 0) or 0)
            seg = {
                "idx": i,
                "turn": turn,
                "tool": tool,
                "arguments": args,
                "ok": bool(res_i.get("ok")),
                "blocked": bool(res_i.get("blocked")),
                "error": res_i.get("error"),
                "recorded_tool_latency_s": float(step.get("tool_latency_s", 0.0) or 0.0),
                "n_frames": len(seg_frames),
            }
            action_segments.append(seg)
            replay_steps.append(seg)
            obs_after = env.get_observation()
            contact_items.append(
                (
                    f"turn{turn:02d} {tool} {json.dumps(args, ensure_ascii=False)}",
                    obs_after["agentview"].copy(),
                    obs_after["eye_in_hand"].copy(),
                )
            )
        inner.stop_recording()
        frames_a = list(inner.frames_agent)
        frames_w = list(inner.frames_wrist)
        frame_meta = list(inner.frame_meta)
        env_success = bool(env.evaluate_success().get("success"))
        replay_sim_time = float(inner.sim_time)
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    n = min(len(frames_a), len(frames_w))
    if len(side_frames) < n:
        side_frames = [
            np.concatenate(
                [np.asarray(frames_a[k], np.uint8), np.asarray(frames_w[k], np.uint8)],
                axis=1,
            )
            for k in range(n)
        ]

    # ---- 仿真时间轴 mp4 ----
    sim_video_path = out_dir / f"{prefix}__sim.mp4"
    ok_sim = _save_video(side_frames, fps=float(sim_fps), path=sim_video_path)

    # ---- 现实时间轴 mp4（按记录 LLM 延迟冻结 + 动作实际耗时抽样）----
    llm_lat_by_turn: dict[int, float] = defaultdict(float)
    for entry in result.get("turns_log") or []:
        try:
            llm_lat_by_turn[int(entry.get("turn", 0))] += float(entry.get("latency_s", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            pass
    actions_by_turn: dict[int, list[dict]] = defaultdict(list)
    for seg in action_segments:
        actions_by_turn[seg["turn"]].append(seg)
    # 每个动作段的真实耗时：优先记录 tool_latency_s；至少 0.05s
    cur_frame = side_frames[0] if side_frames else np.zeros((res, res * 2, 3), np.uint8)
    real_frames: list[np.ndarray] = []
    rt_fps = float(realtime_fps)

    def _hold(dur: float) -> None:
        if dur <= 0:
            return
        k = max(1, int(round(dur * rt_fps)))
        for _ in range(k):
            real_frames.append(cur_frame)

    all_turns = sorted(set(llm_lat_by_turn.keys()) | set(actions_by_turn.keys()))
    # 拆分每动作分段对应的 sim frame 列表，用于按现实耗时均匀取帧
    frame_slices: dict[int, tuple[int, int]] = {}
    # 计算每段在 side_frames 中的起止索引：
    # index 0 是初始帧；之后各段依次累加 n_frames（无帧段占位已计入）
    cursor = 1
    for seg in action_segments:
        cnt = int(seg["n_frames"])
        frame_slices[seg["idx"]] = (cursor, cursor + cnt)
        cursor += cnt
    for turn in all_turns:
        _hold(float(llm_lat_by_turn.get(turn, 0.0)))
        for seg in actions_by_turn.get(turn, []):
            a, b = frame_slices.get(seg["idx"], (0, 1))
            seg_frames = side_frames[a:b] if b > a else [side_frames[min(a, len(side_frames) - 1)]]
            dur = float(seg["recorded_tool_latency_s"])
            if dur <= 0:
                dur = len(seg_frames) / max(float(sim_fps), 1e-6)
            k = max(1, int(round(dur * rt_fps)))
            idxs = np.linspace(0, len(seg_frames) - 1, k).round().astype(int).tolist()
            for idx in idxs:
                real_frames.append(seg_frames[idx])
            cur_frame = seg_frames[-1]
    # 结尾保持 0.5s
    _hold(0.5)
    realtime_video_path = out_dir / f"{prefix}__realtime.mp4"
    ok_rt = _save_video(real_frames, fps=rt_fps, path=realtime_video_path)

    # ---- 接触表：全时间线等间隔抽样，用于人工/抽帧验证 ----
    if n > 0:
        n_show = min(12, n)
        picks = np.linspace(0, n - 1, n_show).round().astype(int).tolist()
        cs_items = []
        for k in picks:
            t_sim = float(frame_meta[k].get("t", k * 0.05)) if k < len(frame_meta) else k * 0.05
            cs_items.append(
                (f"frame {k}/{n-1} sim={t_sim:.2f}s", frames_a[k].copy(), frames_w[k].copy())
            )
    else:
        cs_items = contact_items
    sheet_path = out_dir / "contact_sheet.png"
    _make_contact_sheet(cs_items, sheet_path, cols=int(contact_cols))
    # 动作边界接触表（若动作数不多）
    action_sheet_path = out_dir / "action_contact_sheet.png"
    _make_contact_sheet(contact_items[:16], action_sheet_path, cols=int(contact_cols))

    # ---- 关键帧（起始/中段/结束） ----
    keyframes: list[str] = []
    if n > 0:
        for tag, k in [("start", 0), ("mid", n // 2), ("end", n - 1)]:
            kp = out_dir / f"key_{tag}_agentview.png"
            Image.fromarray(np.asarray(frames_a[k], dtype=np.uint8)).save(kp)
            kw = out_dir / f"key_{tag}_wrist.png"
            Image.fromarray(np.asarray(frames_w[k], dtype=np.uint8)).save(kw)
            keyframes.extend([str(kp), str(kw)])

    meta = {
        "result_file": str(result_path),
        "task_id": task_id,
        "demo": demo,
        "instruction": instruction,
        "recorded_success": bool(result.get("success")),
        "replay_success": bool(env_success),
        "recorded_finish_reason": result.get("finish_reason"),
        "recorded_wall_time_s": result.get("wall_time_s"),
        "recorded_sim_time_s": result.get("sim_time_s"),
        "n_sensor_queries": sum(1 for s in all_steps if str(s.get("tool")) in SENSOR_TOOLS),
        "n_action_steps_replayed": len(action_steps),
        "n_frames": n,
        "replay_sim_time_s": round(float(replay_sim_time), 3),
        "sim_video_path": str(sim_video_path) if ok_sim else None,
        "sim_video_bytes": int(sim_video_path.stat().st_size) if ok_sim and sim_video_path.is_file() else 0,
        "sim_video_duration_s": round(n / max(float(sim_fps), 1e-6), 2),
        "realtime_video_path": str(realtime_video_path) if ok_rt else None,
        "realtime_video_bytes": int(realtime_video_path.stat().st_size) if ok_rt and realtime_video_path.is_file() else 0,
        "realtime_video_duration_s": round(len(real_frames) / max(rt_fps, 1e-6), 2),
        "contact_sheet": str(sheet_path) if sheet_path.is_file() else None,
        "action_contact_sheet": str(action_sheet_path) if action_sheet_path.is_file() else None,
        "keyframes": keyframes,
        "replay_steps": replay_steps,
        "wall_time_s": round(time.time() - t0, 2),
    }
    (out_dir / "video_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="重放视觉控制 episode 并导出仿真/现实时间双相机视频与关键帧")
    ap.add_argument("--result", type=Path, required=True, help="parts/trajectory JSON")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default=None, help="输出文件名前缀（默认 task 名）")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=1.0)
    ap.add_argument("--sim-fps", type=float, default=20.0)
    ap.add_argument("--realtime-fps", type=float, default=10.0)
    ap.add_argument("--max-tool-calls", type=int, default=120)
    args = ap.parse_args()
    meta = export_video(
        args.result,
        args.out_dir,
        tasks_yaml=args.config,
        res=args.res,
        gpu_index=args.gpu_index,
        min_free_gb=args.min_free_gb,
        prefix=args.prefix,
        sim_fps=args.sim_fps,
        realtime_fps=args.realtime_fps,
        max_tool_calls=args.max_tool_calls,
    )
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "task_id",
                    "demo",
                    "recorded_success",
                    "replay_success",
                    "n_frames",
                    "sim_video_path",
                    "realtime_video_path",
                    "contact_sheet",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
