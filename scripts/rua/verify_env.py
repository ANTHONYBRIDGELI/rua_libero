#!/usr/bin/env python3
"""自动化验证：对 tasks.yaml 的全部 5 个任务跑确定性脚本化 oracle 抓取放置。

流程（每个任务连续 reset 后跑 ``--runs`` 次，默认 2 次）：
    reset -> 移到物体上方 -> 下降到抓取高度 -> close -> 抬升
          -> 移到 basket 上方 -> 下降到释放高度 -> open -> 抬升
          -> check_success

同时保存：
  * ``output/videos/verify_env/<task_id>.mp4``：agentview 验证视频（约 20fps 仿真时间）；
  * ``output/debug/rua_env/keyframes/<task_id>_*.png``：各阶段关键帧；
  * ``output/debug/rua_env/<task_id>_keyframes.png``：关键帧拼图；
  * ``output/verify_env_summary.json``：每任务成功率、判据数值、耗时、视频路径。

运行环境：
    CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
        python scripts/rua/verify_env.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rua.env import RobotEnv, load_tasks_yaml  # noqa: E402

VIDEO_DIR = ROOT / "output" / "videos" / "verify_env"
DEBUG_DIR = ROOT / "output" / "debug" / "rua_env"
KEYFRAME_DIR = DEBUG_DIR / "keyframes"
SUMMARY_PATH = ROOT / "output" / "verify_env_summary.json"

#: 抓取时两指目标间距 85mm；物体较窄水平轴由 AABB 判断，宽物体按需要处理。
GRASP_YAW_FOR_NARROW_X = 90.0
GRASP_YAW_FOR_NARROW_Y = 0.0


def _save_rgb(path: Path, frame: np.ndarray) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(str(path), np.asarray(frame, dtype=np.uint8))


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError(f"没有可写视频的帧: {path}")
    # imageio-ffmpeg 的 H.264 要求宽高为偶数；512/384/256 均满足
    writer = imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=2,
        pixelformat="yuv420p",
    )
    try:
        for f in frames:
            writer.append_data(np.asarray(f, dtype=np.uint8))
    finally:
        writer.close()


def _make_montage(frames: list[tuple[str, np.ndarray]], cols: int = 3) -> np.ndarray:
    """把带标签的关键帧拼成一张检查图（numpy 上绘制粗略文字标记）。"""
    from PIL import Image, ImageDraw

    n = len(frames)
    if n == 0:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    h, w = frames[0][1].shape[:2]
    rows = (n + cols - 1) // cols
    label_h = 18
    canvas = np.zeros((rows * (h + label_h), cols * w, 3), dtype=np.uint8)
    for i, (label, fr) in enumerate(frames):
        r, c = divmod(i, cols)
        y0 = r * (h + label_h)
        x0 = c * w
        canvas[y0 + label_h : y0 + label_h + h, x0 : x0 + w] = fr
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        draw.rectangle([x0, y0, x0 + w, y0 + label_h], fill=(20, 20, 20))
        draw.text((x0 + 4, y0 + 3), f"{i}: {label}", fill=(255, 255, 255))
        canvas = np.array(img)
    return canvas


def oracle_grasp_params(state: dict, target: str, gripper_mode: str = "simple") -> dict:
    """按目标物体当前 AABB 计算顶抓 yaw 与 TCP 抓取高度。

    两种夹爪的 TCP 几何不同：
    * simple（简化 slide-finger）：TCP 在指垫最前端，接触区从 TCP 向上约 37.5 mm；
      因此把指垫中心放到物体中心时 ``z_grasp = center_z - 0.01875``。
    * full（完整 4-bar）：TCP 标定在**完全闭合时的指垫内表面中心**
      （``grasp_center_offset_tcp_closed ≈ 0``），闭合时指垫接触区沿工具轴
      关于 TCP 对称（±0.01875 m）。因此 ``z_grasp = center_z``，但对很扁的
      物体必须保证闭合指垫最低点不穿地：``z_grasp >= lo_z + 0.01875 + 0.002``。
    """
    o = state["objects"][target]
    lo = np.asarray(o["aabb_min"], dtype=np.float64)
    hi = np.asarray(o["aabb_max"], dtype=np.float64)
    center = np.asarray(o["pos"], dtype=np.float64)  # AABB 中心
    size = hi - lo
    h = float(size[2])

    # 两指沿 TCP 的 y 轴开合；顶抓 R=Rz(yaw)@Rx(pi) 时：
    #   yaw=0  -> 手指开合方向为世界 y；yaw=90 -> 世界 x。
    # 让两指跨过物体较窄的水平轴，抓取更稳。
    if size[0] < size[1] - 0.002:
        grasp_yaw = GRASP_YAW_FOR_NARROW_X
    elif size[1] < size[0] - 0.002:
        grasp_yaw = GRASP_YAW_FOR_NARROW_Y
    else:
        grasp_yaw = GRASP_YAW_FOR_NARROW_Y

    if gripper_mode == "full":
        # 完整 4-bar 夹爪：TCP 是闭合指垫中心（±0.01875 m 接触区），
        # 目标抓取高度 = 物体中心高度；扁物体不能低于 lo + 半指垫长 + 2mm 离地余量。
        z_grasp = float(lo[2] + max(0.5 * h, 0.01875 + 0.002))
        z_grasp = max(z_grasp, float(lo[2]) + 0.0208)
    else:
        # 简化夹爪：TCP 是指垫最前端，指垫从 TCP 向上延伸 37.5mm；
        # 让指垫接触区大致关于物体中心。
        z_grasp = float(lo[2] + max(0.003, 0.5 * h - 0.01875))
        # 对很扁的物体，TCP 至少离地 3mm
        z_grasp = max(z_grasp, float(lo[2]) + 0.003)
    return {
        "center": center,
        "lo": lo,
        "hi": hi,
        "size": size,
        "height": h,
        "grasp_yaw": grasp_yaw,
        "z_grasp": z_grasp,
    }


def oracle_episode(
    env: RobotEnv,
    run_index: int,
    collect_keyframes: bool = True,
    write_video: bool = True,
    video_path: Path | None = None,
) -> dict:
    """一次确定性 pick-place episode。"""
    t_wall0 = time.time()
    call_times: dict[str, float] = {}
    keyframes: list[tuple[str, np.ndarray]] = []

    def timed(name, fn, *args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        call_times[name] = round(time.time() - t0, 4)
        return out

    def snap(label: str):
        if collect_keyframes:
            keyframes.append((label, env.render_frame()))

    # 1) reset + 初始帧
    state = timed("reset", env.reset)
    env.record_frame_now()
    snap("0 reset")
    st0 = env.get_state()
    gp = oracle_grasp_params(st0, env.target, getattr(env, "gripper_mode", "simple"))
    cx, cy = float(gp["center"][0]), float(gp["center"][1])
    z_grasp = float(gp["z_grasp"])
    grasp_yaw = float(gp["grasp_yaw"])
    travel_z = 0.24

    # 2) 移到物体上方
    r_pre = timed(
        "move_pre_grasp",
        env.move_to, cx, cy, travel_z, yaw_deg=grasp_yaw,
    )
    snap("1 above object")

    # 3) 下降到抓取高度
    r_down = timed(
        "move_grasp",
        env.move_to, cx, cy, z_grasp, yaw_deg=grasp_yaw,
    )
    snap("2 descend to grasp")

    # 4) 闭合夹爪
    st_before_close = env.get_state()
    r_close = timed("gripper_close", env.set_gripper, "close")
    st_after_close = env.get_state()
    snap("3 close gripper")

    # 5) 抬升
    r_lift = timed(
        "move_lift",
        env.move_to, cx, cy, travel_z, yaw_deg=grasp_yaw,
    )
    st_lifted = env.get_state()
    snap("4 lift")

    # 6) 移到 basket 上方
    basket = st0["basket"]
    bx, by = float(basket["pos"][0]), float(basket["pos"][1])
    r_above_basket = timed(
        "move_above_basket",
        env.move_to, bx, by, travel_z, yaw_deg=grasp_yaw,
    )
    snap("5 above basket")

    # 7) 下降/到篮口：让物体底面到达 basket 底面上方约 3.5cm 处释放
    #    抓取时物体底面在 tcp_z - z_grasp=0；因此 release tcp_z = z_grasp + 0.035
    release_tcp_z = float(z_grasp + 0.035)
    r_lower = timed(
        "move_lower_basket",
        env.move_to, bx, by, release_tcp_z, yaw_deg=grasp_yaw,
    )
    snap("6 lower into basket")

    # 8) 张开夹爪释放
    r_open = timed("gripper_open", env.set_gripper, "open")
    snap("7 open release")

    # 9) 抬升离开
    r_up = timed(
        "move_retreat",
        env.move_to, bx, by, travel_z, yaw_deg=grasp_yaw,
    )
    snap("8 retreat")

    # 10) 成功判定
    success = bool(env.check_success())
    success_detail = env.check_success_detail()
    if write_video and video_path is not None:
        frames = [rec["frame"] for rec in env.frame_records]
        _write_video(video_path, frames, fps=20.0)
    snap("9 final")

    wall_end = time.time()
    final_state = env.get_state()
    obj_name = env.target
    lifted_height = float(
        np.asarray(st_lifted["objects"][obj_name]["pos"])[2]
        - np.asarray(st_after_close["objects"][obj_name]["pos"])[2]
    )
    return {
        "run": int(run_index),
        "success": success,
        "success_detail": success_detail,
        "sim_time_s": float(env.sim_time),
        "wall_time_s": float(wall_end - t_wall0),
        "call_wall_times_s": call_times,
        "n_frame_records": len(env.frame_records),
        "grasp_params": {
            "target_center": gp["center"].tolist(),
            "size": gp["size"].tolist(),
            "grasp_yaw_deg": grasp_yaw,
            "z_grasp": z_grasp,
            "release_tcp_z": release_tcp_z,
        },
        "gripper_after_close": {
            "opening_m": r_close.get("opening_m"),
            "ok": r_close.get("ok"),
        },
        "gripper_after_open": {
            "opening_m": r_open.get("opening_m"),
            "ok": r_open.get("ok"),
        },
        "lift_delta_z_m": lifted_height,
        "moves_ok": all(
            bool(r.get("ok"))
            for r in [r_pre, r_down, r_lift, r_above_basket, r_lower, r_up]
        ),
        "move_errors": [
            r.get("error")
            for r in [r_pre, r_down, r_lift, r_above_basket, r_lower, r_up]
            if not r.get("ok")
        ],
        "final_state": final_state,
        "video_path": str(video_path) if (write_video and video_path is not None) else None,
        "_keyframes": keyframes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="验证 RobotEnv 的 5 个抓取放置任务")
    ap.add_argument("--tasks", nargs="*", default=None, help="只跑指定 task_id")
    ap.add_argument("--runs", type=int, default=2, help="每个任务连续 reset 次数")
    ap.add_argument("--render-res", type=int, default=512)
    ap.add_argument("--gripper-mode", choices=["simple", "full"], default="full",
                    help="simple=简化 slide-finger robot.xml；full=完整 4-bar robot_full.xml（默认）")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    global VIDEO_DIR, DEBUG_DIR, KEYFRAME_DIR, SUMMARY_PATH
    if args.gripper_mode == "full":
        VIDEO_DIR = ROOT / "output" / "videos" / "verify_env_full"
        DEBUG_DIR = ROOT / "output" / "debug" / "rua_env_full"
        KEYFRAME_DIR = DEBUG_DIR / "keyframes"
        SUMMARY_PATH = ROOT / "output" / "verify_env_summary_full.json"

    tasks = load_tasks_yaml()
    task_ids = list(args.tasks) if args.tasks else list(tasks.keys())
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    KEYFRAME_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    summary_tasks: dict[str, dict] = {}
    overall_success = True

    for tid in task_ids:
        print(f"\n=== task: {tid} ===", flush=True)
        t_build = time.time()
        env = RobotEnv(tid, render_res=args.render_res, gripper_mode=args.gripper_mode)
        build_time = time.time() - t_build
        print(f"  scene build/init: {build_time:.2f}s", flush=True)

        runs = []
        all_ok = True
        for i in range(args.runs):
            # 只有最后一次 run 写正式视频（前面 run 只验证成功/计时，不重复编码）
            vpath = VIDEO_DIR / f"{tid}.mp4" if i == args.runs - 1 else None
            if args.no_video:
                vpath = None
            res = oracle_episode(
                env,
                run_index=i + 1,
                collect_keyframes=(i == args.runs - 1),
                write_video=(vpath is not None),
                video_path=vpath,
            )
            keyframes = res.pop("_keyframes", [])
            if i == args.runs - 1:
                # 保存关键帧与拼图
                kf_paths = []
                for idx, (label, fr) in enumerate(keyframes):
                    safe = label.replace(" ", "_").replace("/", "_")
                    p = KEYFRAME_DIR / f"{tid}_{idx}_{safe}.png"
                    _save_rgb(p, fr)
                    kf_paths.append(str(p))
                montage = _make_montage(keyframes, cols=3)
                montage_path = DEBUG_DIR / f"{tid}_keyframes.png"
                _save_rgb(montage_path, montage)
                res["keyframe_paths"] = kf_paths
                res["keyframe_montage_path"] = str(montage_path)
            else:
                res["keyframe_paths"] = []
                res["keyframe_montage_path"] = None
            runs.append(res)
            all_ok = all_ok and bool(res["success"])
            print(
                f"  run {i+1}: success={res['success']} "
                f"sim_time={res['sim_time_s']:.2f}s wall={res['wall_time_s']:.2f}s "
                f"n_frames={res['n_frame_records']} moves_ok={res['moves_ok']} "
                f"lift_dz={res['lift_delta_z_m']:.3f} "
                f"local_contain={np.round(res['success_detail']['target_local_in_contain'],4).tolist()}",
                flush=True,
            )
            if not res["success"] or not res["moves_ok"]:
                all_ok = False

        summary_tasks[tid] = {
            "task_id": tid,
            "instruction": env.instruction,
            "target": env.target,
            "success": bool(all_ok),
            "n_runs": int(args.runs),
            "n_success": int(sum(1 for r in runs if r["success"])),
            "scene_build_wall_time_s": float(build_time),
            "video_path": str(VIDEO_DIR / f"{tid}.mp4") if not args.no_video else None,
            "runs": runs,
        }
        overall_success = overall_success and bool(all_ok)
        env.close()

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "render_res": int(args.render_res),
        "gripper_mode": args.gripper_mode,
        "runs_per_task": int(args.runs),
        "overall_success": bool(overall_success),
        "n_tasks": len(task_ids),
        "n_tasks_success": int(sum(1 for v in summary_tasks.values() if v["success"])),
        "tasks": summary_tasks,
    }
    # 如果只跑部分任务，保留旧 summary 中其它任务
    if args.tasks and SUMMARY_PATH.is_file():
        try:
            old = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            merged = dict(old.get("tasks") or {})
            merged.update(summary_tasks)
            summary["tasks"] = merged
            summary["n_tasks"] = len(merged)
            summary["n_tasks_success"] = int(sum(1 for v in merged.values() if v["success"]))
            summary["overall_success"] = all(v.get("success") for v in merged.values())
        except Exception:
            pass
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary -> {SUMMARY_PATH}")
    print(f"overall_success={summary['overall_success']} "
          f"({summary['n_tasks_success']}/{summary['n_tasks']})")
    return 0 if summary["overall_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
