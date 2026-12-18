#!/usr/bin/env python3
"""把环境记录的 agentview 帧时间线导出成两种 mp4：

1. **仿真时间视频**（无停顿）：按仿真时间轴均匀重采样，只体现机器人物理运动；
2. **现实时间视频**（含大模型思考停顿）：按真实壁钟时间轴重采样，模型思考期间
   画面保持静止（>= 最新一帧），因此视频时长与真实耗时一致。

帧记录约定：`env.frame_records` 为 list[dict]，每个元素至少含
`sim_time` (float, 秒)、`wall_time` (float, `time.time()` 时间戳)、`frame` (H,W,3 uint8)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

import imageio.v2 as imageio


def _as_uint8(frame) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def overlay_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    img = Image.fromarray(_as_uint8(frame)).convert("RGB")
    draw = ImageDraw.Draw(img)
    y = 6
    for line in lines:
        try:
            bbox = draw.textbbox((8, y), line)
        except Exception:  # noqa: BLE001
            bbox = (8, y, 8 + 8 * len(line), y + 12)
        draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=(0, 0, 0))
        draw.text((8, y), line, fill=(255, 255, 255))
        y += 14
    return np.asarray(img)


def _select_latest(records: list[dict], times: np.ndarray, key: str) -> list[int]:
    """对每个目标时间返回 records 中 key <= t 的最后一个下标。"""
    idxs = []
    j = 0
    n = len(records)
    ts = [float(r[key]) for r in records]
    for t in times:
        while j + 1 < n and ts[j + 1] <= t + 1e-9:
            j += 1
        # 如果第一个记录时间就大于目标（极小误差），仍用 0
        idxs.append(j)
    return idxs


def write_video_from_records(
    records: list[dict],
    out_path: str | Path,
    *,
    time_key: str = "sim_time",
    fps: float = 20.0,
    start_time: float | None = None,
    end_time: float | None = None,
    overlay_fn: Callable[[float, float], list[str]] | None = None,
) -> dict:
    """按 time_key 时间轴把帧记录导出为 mp4。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("frame_records 为空，无法导出视频")
    recs = sorted(records, key=lambda r: float(r[time_key]))
    if start_time is None:
        start_time = float(recs[0][time_key])
    if end_time is None:
        end_time = float(recs[-1][time_key])
    duration = max(0.0, float(end_time) - float(start_time))
    n_frames = max(1, int(round(duration * fps)) + 1)
    times = start_time + np.arange(n_frames, dtype=np.float64) / float(fps)
    idxs = _select_latest(recs, times, time_key)

    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=None,
        ffmpeg_params=["-movflags", "+faststart"],
    )
    try:
        for k, (t, idx) in enumerate(zip(times, idxs)):
            frame = _as_uint8(recs[idx]["frame"])
            if overlay_fn is not None:
                lines = overlay_fn(float(t), float(t - start_time))
                if lines:
                    frame = overlay_text(frame, lines)
            writer.append_data(frame)
    finally:
        writer.close()
    return {
        "path": str(out_path),
        "fps": float(fps),
        "n_frames": int(n_frames),
        "duration_s": float(duration),
        "start_time": float(start_time),
        "end_time": float(end_time),
    }


def export_episode_videos(
    frame_records: list[dict],
    video_dir: str | Path,
    stem: str,
    header_lines: list[str],
    *,
    sim_fps: float = 20.0,
    realtime_fps: float = 10.0,
    wall_start: float | None = None,
    wall_end: float | None = None,
) -> dict:
    """同时导出仿真时间视频、现实时间视频和关键帧拼图。"""
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    records = [r for r in frame_records if "frame" in r]
    if not records:
        raise ValueError("没有可用的渲染帧")

    def sim_overlay(t, t_rel):
        return list(header_lines) + [f"[SIM TIME] t={t_rel:6.2f}s"]

    def wall_overlay(t, t_rel):
        return list(header_lines) + [f"[REAL TIME] t={t_rel:6.2f}s"]

    sim_path = video_dir / f"{stem}__sim.mp4"
    wall_path = video_dir / f"{stem}__realtime.mp4"

    sim_start = min(float(r["sim_time"]) for r in records)
    sim_end = max(float(r["sim_time"]) for r in records)
    sim_meta = write_video_from_records(
        records,
        sim_path,
        time_key="sim_time",
        fps=sim_fps,
        start_time=sim_start,
        end_time=sim_end,
        overlay_fn=sim_overlay,
    )

    if wall_start is None:
        wall_start = min(float(r["wall_time"]) for r in records)
    if wall_end is None:
        wall_end = max(float(r["wall_time"]) for r in records)
    if wall_end <= wall_start:
        wall_end = wall_start + 1.0 / realtime_fps
    wall_meta = write_video_from_records(
        records,
        wall_path,
        time_key="wall_time",
        fps=realtime_fps,
        start_time=wall_start,
        end_time=wall_end,
        overlay_fn=wall_overlay,
    )

    # 关键帧拼图：按仿真时间等间隔取 6 帧
    sim_recs = sorted(records, key=lambda r: float(r["sim_time"]))
    n = min(6, len(sim_recs))
    idxs = np.linspace(0, len(sim_recs) - 1, num=n).round().astype(int)
    tiles = []
    for idx in idxs:
        r = sim_recs[int(idx)]
        frame = _as_uint8(r["frame"])
        lines = list(header_lines) + [f"sim t={float(r['sim_time']):.2f}s"]
        img = Image.fromarray(overlay_text(frame, lines)).resize((256, 256), Image.BILINEAR)
        tiles.append(np.asarray(img))
    strip = np.concatenate(tiles, axis=1)
    kf_path = video_dir / f"{stem}__keyframes.png"
    Image.fromarray(strip).save(kf_path)

    return {
        "sim_video": sim_meta,
        "realtime_video": wall_meta,
        "keyframes": str(kf_path),
    }


def probe_video(path: str | Path) -> dict:
    """读取 mp4 元数据（验证可播放、非空）。"""
    rdr = imageio.get_reader(str(path))
    meta = dict(rdr.get_meta_data())
    n = 0
    last_shape = None
    for frame in rdr:
        n += 1
        last_shape = frame.shape
        if n == 1:
            first_mean = float(np.asarray(frame).mean())
    rdr.close()
    return {"nframes_read": n, "frame_shape": last_shape, "first_frame_mean": first_mean, **meta}
