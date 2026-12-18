#!/usr/bin/env python3
"""从完整评测结果中挑选典型成功/失败 case，复制视频并生成抽帧审阅拼图。

用法::

    python scripts/eval/select_cases.py \
        --results output/eval/results.json \
        --out-dir output/videos/typical_cases \
        --manifest output/eval/typical_cases.json

    # 只查看挑选结果，不写任何文件
    python scripts/eval/select_cases.py --dry-run

输入 ``results.json`` 为 list[dict]，每个 episode 至少包含 ``model`` / ``task_id`` /
``trial`` / ``success`` / ``finish_reason`` / ``wall_time_s`` / ``sim_time_s`` /
``llm_calls`` / ``tool_calls`` / ``total_tokens`` / ``error`` / ``videos`` / ``final_state``。

本脚本只读取评测结果和已有视频，不会修改它们；输出仅写到 ``--out-dir`` 与 ``--manifest``。
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS = ROOT / "output/eval/results.json"
DEFAULT_OUT_DIR = ROOT / "output/videos/typical_cases"
DEFAULT_MANIFEST = ROOT / "output/eval/typical_cases.json"

# 这些 finish_reason 表示评测基础设施 / 模型接口层面的异常，而不是模型自身的行为失败。
# 其余取值（如 finished_without_success / max_turns / max_tool_calls / unknown 等）都算模型行为失败。
INFRA_FINISH_REASONS = {"runner_exception", "llm_error", "exception"}

# 写进 manifest 的 result 关键字段
RESULT_KEYS = [
    "model",
    "task_id",
    "trial",
    "success",
    "finish_reason",
    "wall_time_s",
    "sim_time_s",
    "llm_calls",
    "tool_calls",
    "total_tokens",
    "error",
    "final_state",
]


class SelectCasesError(RuntimeError):
    """输入层面的可预期错误（由 main 转成非 0 退出码）。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _num(value, default: float = 0.0) -> float:
    """尽量把值转成 float，失败时返回 default（用于排序键，保证确定性且不崩溃）。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _num_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _as_uint8(frame) -> np.ndarray:
    """把任意帧（float / 灰度 / RGBA / 批量）规范成 HxWx3 uint8。"""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.ascontiguousarray(arr)


def _fit_text(text: object, limit: int = 40) -> str:
    """截断过长的标题文字，避免在 256x256 的格子里溢出。"""
    s = str(text)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _draw_lines(img: Image.Image, lines: list[str]) -> Image.Image:
    """在图片左上角画若干行带黑色背景的文字。"""
    draw = ImageDraw.Draw(img)
    y = 4
    for line in lines:
        try:
            bbox = draw.textbbox((5, y), line)
        except Exception:  # noqa: BLE001 - 极老版本 Pillow 没有 textbbox
            bbox = (5, y, 5 + 6 * len(line), y + 11)
        draw.rectangle((bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1), fill=(0, 0, 0))
        draw.text((5, y), line, fill=(255, 255, 255))
        y += 13
    return img


def case_stem(result: dict) -> str:
    """<model>__<task_id>__trial<NN>__<success|failure>"""
    outcome = "success" if bool(result.get("success")) else "failure"
    trial = int(_num(result.get("trial")))
    return f"{result.get('model')}__{result.get('task_id')}__trial{trial:02d}__{outcome}"


def result_summary(result: dict) -> dict:
    """只保留 result 的关键字段，避免 manifest 变得过大。"""
    return {key: result.get(key) for key in RESULT_KEYS}


# ---------------------------------------------------------------------------
# 读取与挑选
# ---------------------------------------------------------------------------


def load_results(path: Path) -> list[dict]:
    if not path.is_file():
        raise SelectCasesError(f"结果文件不存在: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SelectCasesError(f"结果文件不是合法 JSON: {path}: {exc}") from exc

    # 兼容 {"results": [...]} 的包装格式
    if isinstance(raw, dict):
        raw = raw.get("results", [])
    if not isinstance(raw, list):
        raise SelectCasesError(f"results 顶层应为 list[dict]，实际是 {type(raw).__name__}")

    items = [
        r
        for r in raw
        if isinstance(r, dict) and r.get("model") is not None and r.get("task_id") is not None
    ]
    if not items:
        raise SelectCasesError(f"结果为空（没有有效的 episode 记录）: {path}")
    if len(items) != len(raw):
        print(f"[select_cases] 警告: 跳过 {len(raw) - len(items)} 条缺少 model/task_id 的记录")
    return items


def select_success(cases: list[dict]) -> tuple[dict | None, dict]:
    """成功 case：sim_time_s 最接近该模型成功 case 中位数；并列按 (task_id, trial)。"""
    if not cases:
        return None, {"criterion": "success_sim_time_closest_to_median", "n_candidates": 0}
    median = float(statistics.median([_num(c.get("sim_time_s")) for c in cases]))
    chosen = min(
        cases,
        key=lambda c: (
            abs(_num(c.get("sim_time_s")) - median),
            str(c.get("task_id")),
            int(_num(c.get("trial"))),
        ),
    )
    return chosen, {
        "criterion": "success_sim_time_closest_to_median",
        "median_sim_time_s": median,
        "n_candidates": len(cases),
    }


def select_failure(cases: list[dict]) -> tuple[dict | None, dict]:
    """失败 case：优先模型行为失败（非基础设施异常），再按 llm_calls 多、
    wall_time_s 接近失败 case 中位数排序；最后用 (task_id, trial) 保证确定性。"""
    if not cases:
        return None, {"criterion": "failure_behavior_then_llm_calls_then_wall_median", "n_candidates": 0}
    median = float(statistics.median([_num(c.get("wall_time_s")) for c in cases]))

    def _key(c: dict) -> tuple:
        reason = c.get("finish_reason")
        behavior_rank = 0 if reason not in INFRA_FINISH_REASONS else 1
        return (
            behavior_rank,  # 模型行为失败优先
            -int(_num(c.get("llm_calls"))),  # llm_calls 越多越典型
            abs(_num(c.get("wall_time_s")) - median),  # 越接近中位数越典型
            str(c.get("task_id")),
            int(_num(c.get("trial"))),
        )

    chosen = min(cases, key=_key)
    return chosen, {
        "criterion": "failure_behavior_then_llm_calls_then_wall_median",
        "median_wall_time_s": median,
        "n_candidates": len(cases),
    }


def _video_path(videos: object, key: str) -> str | None:
    """从 videos 字段里取视频路径，兼容 dict 内 path 或直接字符串。"""
    if not isinstance(videos, dict):
        return None
    value = videos.get(key)
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        path = value.get("path")
        return str(path) if path else None
    return None


# ---------------------------------------------------------------------------
# 视频 probe / 抽帧拼图
# ---------------------------------------------------------------------------


def probe_video(path: str | Path) -> dict:
    """顺序读一遍视频，记录 fps、读取帧数、时长和首帧亮度均值（确认非黑）。"""
    p = str(path)
    probe: dict = {
        "path": p,
        "readable": False,
        "fps": None,
        "nframes_read": 0,
        "duration_s": None,
        "first_frame_mean": None,
    }
    try:
        reader = imageio.get_reader(p)
    except Exception as exc:  # noqa: BLE001
        probe["error"] = f"无法打开视频: {type(exc).__name__}: {exc}"
        return probe

    meta: dict = {}
    try:
        meta = dict(reader.get_meta_data())
    except Exception:  # noqa: BLE001
        pass

    fps = _num_or_none(meta.get("fps"))
    n = 0
    first_mean = None
    frame_shape = None
    try:
        for frame in reader:
            arr = np.asarray(frame)
            if frame_shape is None:
                frame_shape = list(arr.shape)
            if first_mean is None:
                first_mean = float(arr.mean())
            n += 1
    except Exception as exc:  # noqa: BLE001 - 坏视频只记录错误，不让脚本崩溃
        probe["read_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            reader.close()
        except Exception:  # noqa: BLE001
            pass

    probe["fps"] = fps
    probe["nframes_read"] = n
    probe["frame_shape"] = frame_shape
    probe["first_frame_mean"] = first_mean
    if fps and fps > 0:
        probe["duration_s"] = round(n / fps, 3)
    else:
        probe["duration_s"] = _num_or_none(meta.get("duration"))
    probe["readable"] = n > 0
    if not probe["readable"] and "error" not in probe:
        probe["error"] = "视频中没有可读帧"
    if first_mean is not None and first_mean < 1.0:
        probe["warning"] = "首帧接近全黑"
    return probe


def _read_frames_at(path: str | Path, indices: list[int]) -> dict[int, np.ndarray]:
    """第二遍顺序读取视频，只保留指定下标的帧。"""
    wanted = sorted({int(i) for i in indices})
    if not wanted:
        return {}
    wanted_set = set(wanted)
    last = wanted[-1]
    out: dict[int, np.ndarray] = {}
    reader = imageio.get_reader(str(path))
    try:
        for i, frame in enumerate(reader):
            if i in wanted_set:
                out[i] = np.asarray(frame)
            if i >= last:
                break
    finally:
        try:
            reader.close()
        except Exception:  # noqa: BLE001
            pass
    return out


def extract_montage(
    path: str | Path,
    nframes: int,
    fps: float | None,
    montage_path: str | Path,
    title_lines: list[str],
    *,
    n_samples: int = 8,
    cell: int = 256,
    cols: int = 4,
) -> dict:
    """在全时间线上均匀抽 8 帧，拼成 2x4（每格 256x256）的审阅图。"""
    if nframes <= 0:
        raise ValueError("视频没有可读帧，无法抽帧")

    # 均匀采样；帧数不足 8 时用最后一帧补齐，保证固定 2x4 布局
    if nframes >= n_samples:
        indices = np.linspace(0, nframes - 1, num=n_samples).round().astype(int).tolist()
    else:
        indices = list(range(nframes)) + [nframes - 1] * (n_samples - nframes)

    frames = _read_frames_at(path, indices)
    rows = (n_samples + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell, rows * cell), (32, 32, 32))
    missing = 0
    for k, idx in enumerate(indices):
        row, col = divmod(k, cols)
        frame = frames.get(idx)
        if frame is None:
            missing += 1
            tile = Image.new("RGB", (cell, cell), (16, 16, 16))
            _draw_lines(tile, [f"#{k} idx={idx}", "frame read failed"])
        else:
            tile = Image.fromarray(_as_uint8(frame)).convert("RGB").resize((cell, cell), Image.BILINEAR)
            if fps and fps > 0:
                time_line = f"#{k} idx={idx} t={idx / fps:.2f}s"
            else:
                time_line = f"#{k} idx={idx}"
            _draw_lines(tile, list(title_lines) + [time_line])
        canvas.paste(tile, (col * cell, row * cell))

    montage_path = Path(montage_path)
    montage_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(montage_path)
    return {
        "path": str(montage_path),
        "sampled_indices": indices,
        "missing_frames": missing,
        "grid": f"{rows}x{cols}",
        "cell": [cell, cell],
    }


# ---------------------------------------------------------------------------
# 单个 case 的处理
# ---------------------------------------------------------------------------


def process_case(result: dict, out_dir: Path) -> dict:
    """复制视频、probe、抽帧拼图；任何单点失败都记录到 errors 而不中断整体流程。"""
    stem = case_stem(result)
    videos = result.get("videos") or {}
    entry: dict = {
        "result": result_summary(result),
        "stem": stem,
        "videos": {},
        "probes": {},
        "frames_png": None,
        "frames_source": None,
        "errors": [],
    }

    copied: dict[str, Path] = {}
    for kind, key, suffix in (
        ("sim", "sim_video", "sim.mp4"),
        ("realtime", "realtime_video", "realtime.mp4"),
    ):
        src = _video_path(videos, key)
        info: dict = {"source": src, "copied": None}
        if src is None:
            info["error"] = f"results 中没有 {key} 路径"
        else:
            src_path = Path(src)
            if not src_path.is_file():
                info["error"] = f"源视频不存在: {src}"
            else:
                dest = out_dir / f"{stem}__{suffix}"
                try:
                    shutil.copy2(src_path, dest)
                    info["copied"] = str(dest)
                    copied[kind] = dest
                except Exception as exc:  # noqa: BLE001
                    info["error"] = f"复制失败: {type(exc).__name__}: {exc}"
        entry["videos"][kind] = info
        if info.get("error"):
            entry["errors"].append(f"video[{kind}]: {info['error']}")

    # 对复制成功的每个视频记录简单元数据
    for kind, dest in copied.items():
        probe = probe_video(dest)
        entry["probes"][kind] = probe
        if not probe.get("readable"):
            entry["errors"].append(f"probe[{kind}]: {probe.get('error', '不可读')}")

    # 优先 sim 视频做抽帧，失败则回退 realtime
    title_lines = [
        _fit_text(f"{result.get('model')} {result.get('task_id')}"),
        _fit_text(f"trial {int(_num(result.get('trial'))):02d} "
                  f"{'SUCCESS' if bool(result.get('success')) else 'FAIL'}"),
    ]
    montage_path = out_dir / f"{stem}__frames_8.png"
    for kind in ("sim", "realtime"):
        if kind not in copied:
            continue
        probe = entry["probes"].get(kind) or {}
        if not probe.get("readable"):
            continue
        try:
            meta = extract_montage(
                copied[kind],
                int(probe.get("nframes_read") or 0),
                probe.get("fps"),
                montage_path,
                title_lines,
            )
            entry["frames_png"] = meta["path"]
            entry["frames_source"] = kind
            entry["frames_meta"] = meta
            break
        except Exception as exc:  # noqa: BLE001
            entry["errors"].append(f"frames[{kind}]: {type(exc).__name__}: {exc}")

    if entry["frames_png"] is None:
        entry["errors"].append("没有生成抽帧拼图")
    return entry


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def _print_dry_run(selections: dict, n_results: int) -> None:
    print(f"[select_cases] dry-run（不写任何文件）：共 {n_results} 条结果，{len(selections)} 个模型")
    for model, sel in selections.items():
        print(f"  model={model}")
        for outcome in ("success", "failure"):
            case, info = sel[outcome]
            if case is None:
                print(f"    {outcome}: null")
                continue
            videos = case.get("videos") or {}
            print(
                f"    {outcome}: task={case.get('task_id')} trial={case.get('trial')} "
                f"finish_reason={case.get('finish_reason')} "
                f"sim={case.get('sim_time_s')}s wall={case.get('wall_time_s')}s "
                f"llm_calls={case.get('llm_calls')} -> {case_stem(case)}"
            )
            print(
                f"      sim_video={_video_path(videos, 'sim_video')} "
                f"realtime_video={_video_path(videos, 'realtime_video')}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="挑选典型成功/失败 case，复制视频并生成 8 帧审阅拼图。",
    )
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="评测结果 results.json")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="复制视频与拼图的输出目录")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="manifest JSON 输出路径")
    ap.add_argument("--dry-run", action="store_true", help="只打印挑选结果，不写任何文件")
    args = ap.parse_args(argv)

    results_path = Path(args.results)
    try:
        results = load_results(results_path)
    except SelectCasesError as exc:
        print(f"[select_cases] 错误: {exc}", file=sys.stderr)
        return 2

    # 按模型分组，每个模型独立挑选一个成功 case 和一个失败 case
    models = sorted({str(r.get("model")) for r in results})
    selections: dict[str, dict] = {}
    for model in models:
        items = [r for r in results if str(r.get("model")) == model]
        success_case, success_info = select_success([r for r in items if bool(r.get("success"))])
        failure_case, failure_info = select_failure([r for r in items if not bool(r.get("success"))])
        selections[model] = {
            "success": (success_case, success_info),
            "failure": (failure_case, failure_info),
        }

    if args.dry_run:
        _print_dry_run(selections, len(results))
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "results_path": str(results_path),
        "out_dir": str(out_dir),
        "n_results": len(results),
        "models": {},
    }
    for model, sel in selections.items():
        model_entry: dict = {}
        for outcome in ("success", "failure"):
            case, info = sel[outcome]
            if case is None:
                model_entry[outcome] = None
                continue
            entry = process_case(case, out_dir)
            entry["selection"] = info
            model_entry[outcome] = entry
        manifest["models"][model] = model_entry

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"[select_cases] out_dir: {out_dir}")
    print(f"[select_cases] manifest: {manifest_path}")
    for model, sel in selections.items():
        for outcome in ("success", "failure"):
            case, _ = sel[outcome]
            print(f"  model={model} {outcome}: {case_stem(case) if case else 'null'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
