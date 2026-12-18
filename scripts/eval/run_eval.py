#!/usr/bin/env python3
"""批量评测（UR5e 工具调用 RUA）：DeepSeek V4.1 Flash 1214。

用法示例::

    CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl python -m scripts.eval.run_eval \
        --models deepseek_v4.1_flash_1214 \
        --tasks all --trials 2 --max-turns 14 --reasoning-effort low
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.agent.llm_client import ChatClient, get_model_configs  # noqa: E402
from scripts.agent.runner import run_episode  # noqa: E402


def load_tasks(path: Path = ROOT / "scripts/config/tasks.yaml") -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp)
    if isinstance(raw, dict) and "tasks" in raw:
        raw = raw["tasks"]
    if isinstance(raw, dict):
        tasks = []
        for tid, spec in raw.items():
            if isinstance(spec, dict):
                spec = dict(spec)
                spec.setdefault("task_id", tid)
                tasks.append(spec)
        raw = tasks
    out = []
    for spec in raw or []:
        spec = dict(spec)
        tid = spec.get("task_id") or spec.get("id") or spec.get("name")
        inst = spec.get("instruction") or f"pick up the {spec.get('target')} and place it in the basket"
        out.append({"task_id": tid, "instruction": inst, **spec})
    return out


def summarize(results: list[dict]) -> dict:
    models = sorted({r["model"] for r in results})
    summary: dict = {
        "n_episodes": len(results),
        "models": {},
        "gripper_modes": sorted({r.get("gripper_mode", "simple") for r in results}),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    def _stats(vals):
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            return {"mean": None, "median": None, "min": None, "max": None}
        return {
            "mean": round(statistics.mean(vals), 3),
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    def _block(items: list[dict]) -> dict:
        succ = [r for r in items if r["success"]]
        fail = [r for r in items if not r["success"]]
        return {
            "episodes": len(items),
            "successes": len(succ),
            "failures": len(fail),
            "success_rate": round(len(succ) / len(items), 4) if items else 0.0,
            "all": {
                "sim_time_s": _stats(r["sim_time_s"] for r in items),
                "wall_time_s": _stats(r["wall_time_s"] for r in items),
                "llm_calls": _stats(r["llm_calls"] for r in items),
                "tool_calls": _stats(r["tool_calls"] for r in items),
                "total_tokens": _stats(r.get("total_tokens", 0) for r in items),
            },
            "success_cases": {
                "sim_time_s": _stats(r["sim_time_s"] for r in succ),
                "wall_time_s": _stats(r["wall_time_s"] for r in succ),
                "llm_calls": _stats(r["llm_calls"] for r in succ),
                "tool_calls": _stats(r["tool_calls"] for r in succ),
            },
            "failure_cases": {
                "sim_time_s": _stats(r["sim_time_s"] for r in fail),
                "wall_time_s": _stats(r["wall_time_s"] for r in fail),
                "llm_calls": _stats(r["llm_calls"] for r in fail),
                "tool_calls": _stats(r["tool_calls"] for r in fail),
            },
        }

    for model in models:
        items = [r for r in results if r["model"] == model]
        modes = sorted({r.get("gripper_mode", "simple") for r in items})
        msum = _block(items)
        msum["gripper_modes"] = modes
        per_task = {}
        for tid in sorted({r["task_id"] for r in items}):
            per_task[tid] = _block([r for r in items if r["task_id"] == tid])
        msum["per_task"] = per_task
        summary["models"][model] = msum
    return summary


def write_summary_markdown(summary: dict, path: Path) -> None:
    lines = ["# 评测汇总（自动生成）", ""]
    lines.append(f"生成时间: {summary.get('generated_at')}，episodes={summary['n_episodes']}")
    lines.append("")
    for model, m in summary["models"].items():
        lines.append(f"## {model}")
        lines.append("")
        if m.get("gripper_modes"):
            lines.append(f"- 夹爪模型: {', '.join(m['gripper_modes'])}")
            lines.append("")
        lines.append(
            f"- 成功率: **{m['successes']}/{m['episodes']} = {m['success_rate']*100:.1f}%**"
        )
        a = m["all"]
        s = m["success_cases"]
        f = m["failure_cases"]
        lines.append(
            f"- 全部 episode: 仿真时间 mean={a['sim_time_s']['mean']}s median={a['sim_time_s']['median']}s; "
            f"现实时间 mean={a['wall_time_s']['mean']}s median={a['wall_time_s']['median']}s; "
            f"LLM calls mean={a['llm_calls']['mean']}; tool calls mean={a['tool_calls']['mean']}; "
            f"tokens mean={a['total_tokens']['mean']}"
        )
        lines.append(
            f"- 成功 case (完成耗时): 仿真时间 mean={s['sim_time_s']['mean']}s median={s['sim_time_s']['median']}s; "
            f"现实时间 mean={s['wall_time_s']['mean']}s median={s['wall_time_s']['median']}s"
        )
        if m["failures"]:
            lines.append(
                f"- 失败 case: 仿真时间 mean={f['sim_time_s']['mean']}s; 现实时间 mean={f['wall_time_s']['mean']}s"
            )
        lines.append("")
        lines.append("| task | 成功率 | sim_time(mean/median, s) | wall_time(mean/median, s) |")
        lines.append("|---|---|---|---|")
        for tid, t in m["per_task"].items():
            lines.append(
                f"| {tid} | {t['successes']}/{t['episodes']} ({t['success_rate']*100:.0f}%) | "
                f"{t['all']['sim_time_s']['mean']} / {t['all']['sim_time_s']['median']} | "
                f"{t['all']['wall_time_s']['mean']} / {t['all']['wall_time_s']['median']} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="deepseek_v4.1_flash_1214")
    ap.add_argument("--tasks", default="all", help="'all' 或逗号分隔 task_id")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--max-tool-calls", type=int, default=30)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--gpu-index", type=int, default=1)
    ap.add_argument("--render-res", type=int, default=512)
    ap.add_argument("--gripper-mode", choices=["simple", "full"], default="full",
                    help="simple=简化 slide-finger robot.xml；full=完整 4-bar robot_full.xml（默认）")
    ap.add_argument("--out-dir", default=None,
                    help="默认 full->output/eval_full，simple->output/eval")
    ap.add_argument("--videos-dir", default=None,
                    help="默认 full->output/videos_full，simple->output/videos")
    ap.add_argument("--traj-dir", default=None,
                    help="默认 full->output/trajectories_full，simple->output/trajectories")
    ap.add_argument("--resume", action="store_true", help="跳过 results.json 中已存在的 (model, task, trial)")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    suffix = "_full" if args.gripper_mode == "full" else ""
    if args.out_dir is None:
        args.out_dir = str(ROOT / "output" / f"eval{suffix}")
    if args.videos_dir is None:
        args.videos_dir = str(ROOT / "output" / f"videos{suffix}")
    if args.traj_dir is None:
        args.traj_dir = str(ROOT / "output" / f"trajectories{suffix}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results: list[dict] = []
    done_keys = set()
    if args.resume and results_path.is_file():
        try:
            prev = json.loads(results_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                prev = prev.get("results", [])
            results = list(prev)
            done_keys = {(r["model"], r["task_id"], r["trial"]) for r in results}
            print(f"[resume] 已有 {len(results)} 条结果")
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] 读取旧 results.json 失败，忽略: {exc}")

    task_specs = load_tasks()
    if args.tasks != "all":
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        task_specs = [t for t in task_specs if t["task_id"] in wanted]
        missing = set(wanted) - {t["task_id"] for t in task_specs}
        if missing:
            raise SystemExit(f"未知 task_id: {sorted(missing)}")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    cfgs = get_model_configs(args.reasoning_effort)
    for mn in model_names:
        if mn not in cfgs:
            raise SystemExit(f"未知模型: {mn}，可选: {list(cfgs)}")
        if args.temperature is not None:
            cfgs[mn].temperature = args.temperature

    from scripts.rua.env import RobotEnv

    todo = [
        (t, m, k)
        for t in task_specs
        for m in model_names
        for k in range(args.trials)
        if (m, t["task_id"], k) not in done_keys
    ]
    print(f"[eval] tasks={len(task_specs)} models={model_names} trials={args.trials} todo={len(todo)}", flush=True)

    current_task_id = None
    env = None
    try:
        for task_spec, model_name, trial in todo:
            task_id = task_spec["task_id"]
            instruction = task_spec["instruction"]
            if task_id != current_task_id:
                if env is not None:
                    try:
                        env.close()
                    except Exception:  # noqa: BLE001
                        pass
                t0 = time.time()
                env = RobotEnv(
                    task_id=task_id,
                    gpu_index=args.gpu_index,
                    render_res=args.render_res,
                    gripper_mode=args.gripper_mode,
                )
                current_task_id = task_id
                print(f"[eval] built env for {task_id} in {time.time()-t0:.1f}s", flush=True)

            client = ChatClient(cfgs[model_name])
            video_dir = Path(args.videos_dir) / model_name
            traj_dir = Path(args.traj_dir) / model_name
            print(f"[eval] RUN model={model_name} task={task_id} trial={trial}", flush=True)
            t0 = time.time()
            try:
                result = run_episode(
                    env,
                    client,
                    task_id=task_id,
                    instruction=instruction,
                    trial=trial,
                    max_turns=args.max_turns,
                    max_tool_calls=args.max_tool_calls,
                    video_dir=video_dir,
                    traj_dir=traj_dir,
                    export_videos=not args.no_videos,
                )
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                result = {
                    "model": model_name,
                    "task_id": task_id,
                    "instruction": instruction,
                    "trial": trial,
                    "success": False,
                    "finish_reason": "runner_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_time_s": round(time.time() - t0, 3),
                    "sim_time_s": 0.0,
                    "turns": 0,
                    "llm_calls": 0,
                    "tool_calls": 0,
                    "total_tokens": 0,
                    "videos": {},
                }
            results.append(result)
            # 增量落盘
            with results_path.open("w", encoding="utf-8") as fp:
                json.dump(results, fp, ensure_ascii=False, indent=2, default=str)
            print(
                f"[eval] DONE model={model_name} task={task_id} trial={trial} "
                f"success={result['success']} wall={result.get('wall_time_s')}s "
                f"sim={result.get('sim_time_s')}s turns={result.get('llm_calls')} "
                f"tools={result.get('tool_calls')} reason={result.get('finish_reason')}",
                flush=True,
            )
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass

    summary = summarize(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_markdown(summary, out_dir / "summary.md")
    print("[eval] summary written to", out_dir / "summary.md", flush=True)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
