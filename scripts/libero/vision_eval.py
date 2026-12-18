#!/usr/bin/env python3
"""LIBERO 非特权视觉控制评测：环境计划生成、worker 执行与结果汇总。

用法示例::

    # 1. 从任务 HDF5 随机抽取 demo，生成环境计划
    python scripts/libero/vision_eval.py --make-plan --n-envs 4

    # 2. 单 worker 小规模试跑 prompt
    python scripts/libero/vision_eval.py \
        --prompt-file scripts/libero/prompts/vision_student_v0.txt \
        --env-limit 1 --max-turns 20 --gpu-index 0

    # 3. 多 worker 并行（每个 worker 使用不同 GPU）
    python scripts/libero/vision_eval.py --prompt-file ... \
        --worker-index 0 --num-workers 2 --gpu-index 0

    # 4. 汇总 parts 目录
    python scripts/libero/vision_eval.py --aggregate --prompt-version v0
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

DEFAULT_CONFIG = ROOT / "scripts" / "config" / "libero_vision_tasks.yaml"
DEFAULT_OUT_DIR = ROOT / "output" / "libero_vision"
DEFAULT_ENV_PLAN = DEFAULT_OUT_DIR / "env_plan.json"


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _parse_csv_arg(value: str | None) -> list[str] | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() == "all":
        return None
    items = [x.strip() for x in s.split(",") if x.strip()]
    return items or None


def load_task_config(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"任务配置不存在: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"读取任务配置失败 ({path}): {exc}") from exc
    if isinstance(raw, dict) and "tasks" in raw:
        raw = raw["tasks"]
    tasks: list[dict] = []
    if isinstance(raw, dict):
        for tid, spec in raw.items():
            if isinstance(spec, dict):
                spec = dict(spec)
                spec.setdefault("task_id", tid)
                tasks.append(spec)
    elif isinstance(raw, list):
        for spec in raw:
            if isinstance(spec, dict):
                tasks.append(dict(spec))
    else:
        raise SystemExit(f"任务配置格式无法识别: {path}")
    for i, spec in enumerate(tasks):
        tid = spec.get("task_id")
        if not tid:
            raise SystemExit(f"任务配置第 {i} 项缺少 task_id: {path}")
    if not tasks:
        raise SystemExit(f"任务配置为空: {path}")
    return tasks


def select_tasks(
    tasks: list[dict], tasks_arg: str | None, suites_arg: str | None
) -> list[dict]:
    wanted_tasks = _parse_csv_arg(tasks_arg)
    wanted_suites = _parse_csv_arg(suites_arg)
    if wanted_tasks:
        known = {str(t["task_id"]) for t in tasks}
        missing = [t for t in wanted_tasks if t not in known]
        if missing:
            raise SystemExit(f"未知 task_id: {missing}")
        wanted_set = set(wanted_tasks)
        tasks = [t for t in tasks if str(t["task_id"]) in wanted_set]
    if wanted_suites:
        known_suites = {str(t.get("suite")) for t in tasks}
        missing_suites = [s for s in wanted_suites if s not in known_suites]
        if missing_suites:
            raise SystemExit(
                f"未知 suite: {missing_suites}，可选: {sorted(known_suites)}"
            )
        suite_set = set(wanted_suites)
        tasks = [t for t in tasks if str(t.get("suite")) in suite_set]
    if not tasks:
        raise SystemExit(f"没有匹配的任务 (tasks={tasks_arg!r}, suites={suites_arg!r})")
    return tasks


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(data + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _parse_demo_index(demo_name: str, fallback: int = 0) -> int:
    try:
        return int(str(demo_name).rsplit("_", 1)[-1])
    except (ValueError, TypeError):
        return int(fallback)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        if v != v:  # NaN
            return default
        return v
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# --make-plan
# ---------------------------------------------------------------------------
def make_plan(args: argparse.Namespace, config_path: Path, env_plan_path: Path) -> None:
    import h5py

    tasks = select_tasks(load_task_config(config_path), args.tasks, args.suites)
    n_envs = int(args.n_envs)
    if n_envs <= 0:
        raise SystemExit(f"--n-envs 必须为正整数，收到 {n_envs}")
    seed = int(args.seed)

    plan_tasks: dict[str, dict] = {}
    for task_idx, spec in enumerate(tasks):
        task_id = str(spec["task_id"])
        raw_hdf5 = spec.get("hdf5")
        if not raw_hdf5:
            raise SystemExit(f"[make-plan] 任务 {task_id} 缺少 hdf5 字段")
        hdf5_path = Path(raw_hdf5)
        if not hdf5_path.is_absolute():
            hdf5_path = ROOT / hdf5_path
        if not hdf5_path.is_file():
            raise SystemExit(
                f"[make-plan] HDF5 文件不存在: {hdf5_path} (task_id={task_id})"
            )
        try:
            with h5py.File(hdf5_path, "r") as f:
                if "data" not in f:
                    raise SystemExit(
                        f"[make-plan] HDF5 缺少 'data' 组: {hdf5_path} (task_id={task_id})"
                    )
                demos = sorted(str(k) for k in f["data"].keys())
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"[make-plan] 读取 HDF5 失败: {hdf5_path} (task_id={task_id}): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not demos:
            raise SystemExit(
                f"[make-plan] HDF5 中没有 demo: {hdf5_path} (task_id={task_id})"
            )
        if n_envs > len(demos):
            raise SystemExit(
                f"[make-plan] task {task_id} 只有 {len(demos)} 个 demo，"
                f"不足 --n-envs={n_envs}"
            )
        rng = random.Random(seed + task_idx)
        chosen = rng.sample(demos, n_envs)
        envs = [
            {
                "trial": trial,
                "demo_index": _parse_demo_index(demo, trial),
                "demo": demo,
            }
            for trial, demo in enumerate(chosen)
        ]
        plan_tasks[task_id] = {
            "suite": spec.get("suite"),
            "task_name": spec.get("task_name"),
            "hdf5": str(raw_hdf5),
            "envs": envs,
        }
        print(
            f"[make-plan] {task_id}: 从 {len(demos)} 个 demo 中抽取 {n_envs} 个 -> "
            + ", ".join(envs_i["demo"] for envs_i in envs),
            flush=True,
        )

    plan = {
        "seed": seed,
        "n_envs_per_task": n_envs,
        "tasks": plan_tasks,
    }
    atomic_write_json(env_plan_path, plan)
    print(
        f"[make-plan] 已写入 {env_plan_path}（{len(plan_tasks)} 个任务，每任务 {n_envs} 个 env，seed={seed}）",
        flush=True,
    )


# ---------------------------------------------------------------------------
# worker 模式
# ---------------------------------------------------------------------------
def _load_plan_envs(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"环境计划不存在: {path}（请先运行 --make-plan）")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"读取环境计划失败 ({path}): {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), dict):
        raise SystemExit(f"环境计划格式错误（需要 tasks 映射）: {path}")
    return data


def _build_jobs(
    args: argparse.Namespace, plan: dict, task_specs: list[dict]
) -> list[dict]:
    cfg_by_id = {str(t["task_id"]): t for t in task_specs}
    plan_tasks = plan["tasks"]
    wanted_tasks = _parse_csv_arg(args.tasks)
    wanted_suites = _parse_csv_arg(args.suites)

    if wanted_tasks:
        missing = [t for t in wanted_tasks if t not in plan_tasks]
        if missing:
            raise SystemExit(f"环境计划中没有这些 task_id: {missing}")

    known_suites = set()
    for tid, entry in plan_tasks.items():
        spec = cfg_by_id.get(str(tid), {})
        if isinstance(entry, dict) and entry.get("suite"):
            known_suites.add(str(entry.get("suite")))
        elif spec.get("suite"):
            known_suites.add(str(spec.get("suite")))
    if wanted_suites:
        missing_suites = [s for s in wanted_suites if s not in known_suites]
        if missing_suites:
            raise SystemExit(
                f"环境计划中没有这些 suite: {missing_suites}，可选: {sorted(known_suites)}"
            )

    env_limit = int(args.env_limit)
    jobs: list[dict] = []
    for tid, entry in plan_tasks.items():
        task_id = str(tid)
        if wanted_tasks and task_id not in set(wanted_tasks):
            continue
        if not isinstance(entry, dict):
            raise SystemExit(f"环境计划任务项格式错误: {task_id}")
        spec = cfg_by_id.get(task_id, {})
        suite = entry.get("suite") or spec.get("suite")
        if wanted_suites and suite not in set(wanted_suites):
            continue
        task_name = entry.get("task_name") or spec.get("task_name")
        envs = list(entry.get("envs") or [])
        if env_limit > 0:
            envs = envs[:env_limit]
        for env_index, plan_env in enumerate(envs):
            if not isinstance(plan_env, dict):
                raise SystemExit(
                    f"环境计划 env 项格式错误: task_id={task_id}, index={env_index}"
                )
            demo = plan_env.get("demo") or plan_env.get("demo_name")
            if not demo:
                raise SystemExit(
                    f"环境计划 env 项缺少 demo: task_id={task_id}, index={env_index}"
                )
            trial = _safe_int(plan_env.get("trial", env_index), env_index)
            demo_index = _safe_int(
                plan_env.get("demo_index", _parse_demo_index(str(demo), env_index)),
                env_index,
            )
            jobs.append(
                {
                    "task_id": task_id,
                    "suite": suite,
                    "task_name": task_name,
                    "instruction": spec.get("instruction", ""),
                    "hdf5": entry.get("hdf5") or spec.get("hdf5"),
                    "trial": trial,
                    "demo": str(demo),
                    "demo_index": demo_index,
                    "env_index": env_index,
                    "plan_env": plan_env,
                }
            )
    jobs.sort(key=lambda j: (j["task_id"], j["trial"], j["env_index"]))
    return jobs


def _session_id(worker_index: int, trial: int, task_id: str) -> str:
    digest = hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:8]
    return f"ses_rua_vision_w{int(worker_index)}_{int(trial):02d}_{digest}"


def _exception_result(
    args: argparse.Namespace,
    job: dict,
    cfg: Any,
    exc: Exception,
    elapsed_s: float,
    prompt_sha: str,
) -> dict:
    return {
        "model": args.model,
        "provider": getattr(cfg, "provider", None),
        "model_id": getattr(cfg, "model", None),
        "reasoning_effort": getattr(cfg, "reasoning_effort", args.reasoning_effort),
        "temperature": getattr(cfg, "temperature", args.temperature),
        "protocol": "non_privileged_vision_v1",
        "task_id": job["task_id"],
        "instruction": job.get("instruction", ""),
        "demo": job["demo"],
        "prompt_version": args.prompt_version,
        "success": False,
        "finish_reason": "runner_exception",
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "wall_time_s": round(elapsed_s, 3),
        "reset_wall_s": 0.0,
        "sim_time_s": 0.0,
        "turns": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "llm_wall_s": 0.0,
        "tool_wall_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "final_text": "",
        "final_observation": None,
        "private_final_eval": None,
        "steps": [],
        "turns_log": [],
        "frame_paths": [],
        "suite": job.get("suite"),
        "task_name": job.get("task_name"),
        "trial": int(job["trial"]),
        "demo_index": int(job["demo_index"]),
        "env_index": int(job["env_index"]),
        "plan_env": job["plan_env"],
        "prompt_file": str(args.prompt_file),
        "prompt_sha256": prompt_sha,
        "worker_index": int(args.worker_index),
    }


def run_worker(
    args: argparse.Namespace,
    config_path: Path,
    env_plan_path: Path,
    out_dir: Path,
    parts_dir: Path,
    frames_dir: Path,
    traj_dir: Path,
) -> None:
    if not args.prompt_file:
        raise SystemExit("worker 模式必须提供 --prompt-file")
    prompt_path = Path(args.prompt_file)
    if not prompt_path.is_file():
        raise SystemExit(f"prompt 文件不存在: {prompt_path}")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]

    task_specs = load_task_config(config_path)
    plan = _load_plan_envs(env_plan_path)
    jobs = _build_jobs(args, plan, task_specs)

    num_workers = int(args.num_workers)
    worker_index = int(args.worker_index)
    if num_workers <= 0:
        raise SystemExit(f"--num-workers 必须 >=1，收到 {num_workers}")
    if not (0 <= worker_index < num_workers):
        raise SystemExit(
            f"--worker-index 必须在 [0, {num_workers - 1}]，收到 {worker_index}"
        )
    my_jobs = [
        (global_idx, job)
        for global_idx, job in enumerate(jobs)
        if global_idx % num_workers == worker_index
    ]

    print(
        f"[worker {worker_index}/{num_workers}] 共 {len(jobs)} 个 jobs，"
        f"本 worker {len(my_jobs)} 个；model={args.model} prompt={prompt_path} "
        f"sha256={prompt_sha} tasks={args.tasks} suites={args.suites} "
        f"env_limit={args.env_limit}",
        flush=True,
    )

    from scripts.agent.llm_client import ChatClient, get_model_configs
    from scripts.libero.vision_env import LiberoVisionEnv
    from scripts.libero.vision_runner import run_vision_episode

    parts_dir.mkdir(parents=True, exist_ok=True)
    if args.save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    counts = {"ran": 0, "skipped": 0, "success": 0, "exception": 0}
    for global_idx, job in my_jobs:
        task_id = job["task_id"]
        trial = int(job["trial"])
        demo = job["demo"]
        demo_index = int(job["demo_index"])
        env_index = int(job["env_index"])
        part_name = f"{args.model}__{task_id}__trial{trial:02d}.json"
        part_path = parts_dir / part_name

        if part_path.is_file() and args.skip_existing and not args.overwrite:
            print(
                f"[worker {worker_index}/{num_workers}] SKIP idx={global_idx} "
                f"task={task_id} trial={trial:02d} demo={demo} -> {part_path}",
                flush=True,
            )
            counts["skipped"] += 1
            continue

        print(
            f"[worker {worker_index}/{num_workers}] RUN idx={global_idx} "
            f"task={task_id} suite={job['suite']} trial={trial:02d} "
            f"demo={demo} env_index={env_index}",
            flush=True,
        )

        env = None
        cfg = None
        result: dict | None = None
        t0 = time.time()
        try:
            all_cfgs = get_model_configs(args.reasoning_effort)
            if args.model not in all_cfgs:
                raise KeyError(
                    f"未知模型 {args.model!r}，可选: {sorted(all_cfgs.keys())}"
                )
            cfg = copy.deepcopy(all_cfgs[args.model])
            cfg.max_tokens = int(args.max_tokens)
            cfg.temperature = float(args.temperature)
            cfg.session_id = _session_id(worker_index, trial, task_id)
            client = ChatClient(cfg)

            env = LiberoVisionEnv(
                task_id,
                demo_name=demo,
                res=int(args.res),
                gpu_index=int(args.gpu_index),
                min_free_gb=float(args.min_free_gb),
                tasks_yaml=str(config_path),
                record_frames=False,
                overlay_crosshair=bool(getattr(args, "overlay_crosshair", False)),
            )
            instruction = str(
                getattr(env, "instruction", "") or job.get("instruction") or ""
            )
            frame_dir = None
            if args.save_frames:
                frame_dir = frames_dir / f"{task_id}__trial{trial:02d}_demo{demo_index:02d}"
            result = run_vision_episode(
                env,
                client,
                prompt_text=prompt_text,
                task_id=task_id,
                instruction=instruction,
                max_turns=int(args.max_turns),
                max_tool_calls=int(args.max_tool_calls),
                save_frames=bool(args.save_frames),
                frame_dir=frame_dir,
                prompt_version=args.prompt_version,
            )
            if not isinstance(result, dict):
                raise TypeError(
                    f"run_vision_episode 返回了非 dict 结果: {type(result).__name__}"
                )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            counts["exception"] += 1
            result = _exception_result(
                args, job, cfg, exc, time.time() - t0, prompt_sha
            )
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            gc.collect()

        # 追加本次评测的定位/追踪元数据
        result.update(
            {
                "suite": job["suite"],
                "task_name": job["task_name"],
                "trial": trial,
                "demo_index": demo_index,
                "env_index": env_index,
                "plan_env": job["plan_env"],
                "prompt_file": str(args.prompt_file),
                "prompt_sha256": prompt_sha,
                "worker_index": worker_index,
                "overlay_crosshair": bool(getattr(args, "overlay_crosshair", False)),
                "max_turns": int(args.max_turns),
                "max_tokens_arg": int(args.max_tokens),
            }
        )
        atomic_write_json(part_path, result)
        atomic_write_json(traj_dir / part_name, result)

        counts["ran"] += 1
        if bool(result.get("success")):
            counts["success"] += 1
        print(
            f"[worker {worker_index}/{num_workers}] DONE task={task_id} "
            f"trial={trial:02d} success={bool(result.get('success'))} "
            f"finish_reason={result.get('finish_reason')} "
            f"wall={result.get('wall_time_s')}s tool_calls={result.get('tool_calls')} "
            f"tokens={result.get('total_tokens')} -> {part_path}",
            flush=True,
        )
        if result.get("error"):
            print(
                f"[worker {worker_index}/{num_workers}] ERROR task={task_id} "
                f"trial={trial:02d}: {result.get('error')}",
                flush=True,
            )

    print(
        f"[worker {worker_index}/{num_workers}] 摘要: total={len(my_jobs)} "
        f"ran={counts['ran']} skipped={counts['skipped']} "
        f"success={counts['success']} exception={counts['exception']} "
        f"parts_dir={parts_dir}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# --aggregate
# ---------------------------------------------------------------------------
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summarize_metrics(records: list[dict]) -> dict:
    n = len(records)
    success_count = sum(1 for r in records if bool(r.get("success")))
    finish_reasons: dict[str, int] = defaultdict(int)
    for r in records:
        finish_reasons[str(r.get("finish_reason") or "unknown")] += 1

    def avg(field: str, default: float = 0.0) -> float:
        return _mean([_safe_float(r.get(field), default) for r in records])

    return {
        "n": n,
        "success_count": success_count,
        "success_rate": round(success_count / n, 4) if n else 0.0,
        "avg_sim_time_s": round(avg("sim_time_s"), 3),
        "avg_wall_time_s": round(avg("wall_time_s"), 3),
        "avg_tool_calls": round(avg("tool_calls"), 3),
        "avg_turns": round(avg("turns"), 3),
        "avg_llm_calls": round(avg("llm_calls"), 3),
        "avg_prompt_tokens": round(avg("prompt_tokens"), 1),
        "avg_completion_tokens": round(avg("completion_tokens"), 1),
        "avg_reasoning_tokens": round(avg("reasoning_tokens"), 1),
        "avg_total_tokens": round(avg("total_tokens"), 1),
        "finish_reasons": dict(sorted(finish_reasons.items())),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return lines


def _format_summary_md(summary: dict) -> str:
    lines = [
        f"# LIBERO Vision Eval Summary — {summary['prompt_version']}",
        "",
        f"- generated_at: {summary['generated_at']}",
        f"- parts_dir: `{summary['parts_dir']}`",
        f"- part_files: {summary['n_parts_files']}",
        f"- records_deduped: {summary['n_records']}",
        f"- models: {', '.join(summary['models']) or '(none)'}",
        f"- prompt_files: {', '.join(summary['prompt_files']) or '(none)'}",
        f"- prompt_sha256: {', '.join(summary['prompt_sha256']) or '(none)'}",
        "",
        "## Overall",
        "",
    ]
    metrics_headers = [
        "n",
        "success",
        "success_rate",
        "avg_sim_s",
        "avg_wall_s",
        "avg_tool_calls",
        "avg_total_tokens",
    ]

    def metric_row(m: dict) -> list[Any]:
        return [
            m["n"],
            m["success_count"],
            f"{m['success_rate']:.4f}",
            m["avg_sim_time_s"],
            m["avg_wall_time_s"],
            m["avg_tool_calls"],
            m["avg_total_tokens"],
        ]

    lines += _md_table(metrics_headers, [metric_row(summary["overall"])])
    lines += ["", "## By suite", ""]
    lines += _md_table(
        ["suite"] + metrics_headers,
        [
            [suite] + metric_row(m)
            for suite, m in sorted(summary["by_suite"].items())
        ],
    )
    lines += ["", "## By task", ""]
    lines += _md_table(
        ["task_id", "suite"] + metrics_headers,
        [
            [task_id, info.get("suite")]
            + metric_row(info)
            for task_id, info in sorted(summary["by_task"].items())
        ],
    )
    lines += ["", "## Finish reasons (overall)", ""]
    lines += _md_table(
        ["finish_reason", "count"],
        [
            [reason, count]
            for reason, count in sorted(summary["overall"]["finish_reasons"].items())
        ],
    )
    return "\n".join(lines) + "\n"


def aggregate(args: argparse.Namespace, out_dir: Path, parts_dir: Path) -> None:
    parts_dir = Path(parts_dir)
    if not parts_dir.is_dir():
        raise SystemExit(f"parts 目录不存在: {parts_dir}")

    files = sorted(
        parts_dir.glob("*.json"),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    dedup: dict[tuple[str, str, str, int], dict] = {}
    for path in files:
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[aggregate] 跳过无法解析的文件 {path}: {exc}", flush=True)
            continue
        if not isinstance(rec, dict):
            print(f"[aggregate] 跳过非 dict 结果文件 {path}", flush=True)
            continue
        key = (
            str(rec.get("model") or args.model),
            str(rec.get("prompt_version") or args.prompt_version),
            str(rec.get("task_id") or ""),
            _safe_int(rec.get("trial"), 0),
        )
        dedup[key] = rec

    records = sorted(
        dedup.values(),
        key=lambda r: (
            str(r.get("task_id") or ""),
            _safe_int(r.get("trial"), 0),
            str(r.get("model") or ""),
        ),
    )

    by_suite: dict[str, list[dict]] = defaultdict(list)
    by_task: dict[str, list[dict]] = defaultdict(list)
    task_suite: dict[str, str] = {}
    for rec in records:
        task_id = str(rec.get("task_id") or "unknown")
        suite = rec.get("suite")
        if not suite:
            suite = task_id.split("__", 1)[0] if "__" in task_id else "unknown"
        suite = str(suite)
        by_suite[suite].append(rec)
        by_task[task_id].append(rec)
        task_suite[task_id] = suite

    by_task_out: dict[str, dict] = {}
    for task_id, recs in sorted(by_task.items()):
        info = {"suite": task_suite.get(task_id)}
        info.update(_summarize_metrics(recs))
        by_task_out[task_id] = info

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "prompt_version": args.prompt_version,
        "out_dir": str(out_dir),
        "parts_dir": str(parts_dir),
        "n_parts_files": len(files),
        "n_records": len(records),
        "models": sorted({str(r.get("model") or "") for r in records}),
        "prompt_files": sorted(
            {str(r.get("prompt_file")) for r in records if r.get("prompt_file")}
        ),
        "prompt_sha256": sorted(
            {str(r.get("prompt_sha256")) for r in records if r.get("prompt_sha256")}
        ),
        "overall": _summarize_metrics(records),
        "by_suite": {
            suite: _summarize_metrics(recs)
            for suite, recs in sorted(by_suite.items())
        },
        "by_task": by_task_out,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / f"summary_{args.prompt_version}.json"
    summary_md = out_dir / f"summary_{args.prompt_version}.md"
    atomic_write_json(summary_json, summary)
    summary_md.write_text(_format_summary_md(summary), encoding="utf-8")

    ov = summary["overall"]
    print(
        f"[aggregate] 读取 {len(files)} 个 part 文件，去重后 {len(records)} 条；"
        f"写入 {summary_json} 和 {summary_md}",
        flush=True,
    )
    print(
        f"总体: n={ov['n']} success={ov['success_count']}/{ov['n']} "
        f"rate={ov['success_rate']:.4f} avg_sim={ov['avg_sim_time_s']}s "
        f"avg_wall={ov['avg_wall_time_s']}s avg_tool_calls={ov['avg_tool_calls']} "
        f"avg_tokens={ov['avg_total_tokens']}",
        flush=True,
    )
    print(
        "finish_reasons: "
        + ", ".join(f"{k}={v}" for k, v in sorted(ov["finish_reasons"].items())),
        flush=True,
    )
    for suite, m in sorted(summary["by_suite"].items()):
        print(
            f"suite {suite}: n={m['n']} success={m['success_count']}/{m['n']} "
            f"rate={m['success_rate']:.4f} avg_sim={m['avg_sim_time_s']}s "
            f"avg_wall={m['avg_wall_time_s']}s avg_tool_calls={m['avg_tool_calls']} "
            f"avg_tokens={m['avg_total_tokens']}",
            flush=True,
        )
    for task_id, m in sorted(summary["by_task"].items()):
        print(
            f"task {task_id}: n={m['n']} success={m['success_count']}/{m['n']} "
            f"rate={m['success_rate']:.4f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="LIBERO 非特权视觉控制评测（plan / worker / aggregate）"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--make-plan",
        action="store_true",
        help="从任务 HDF5 随机抽 demo，生成 --env-plan JSON 后退出",
    )
    mode.add_argument(
        "--aggregate",
        action="store_true",
        help="汇总 parts_dir 中的结果并写 summary_<prompt_version>.json/.md 后退出",
    )

    ap.add_argument(
        "--config",
        default=None,
        help="任务配置 yaml（默认 scripts/config/libero_vision_tasks.yaml）",
    )
    ap.add_argument("--tasks", default="all", help="'all' 或逗号分隔 task_id")
    ap.add_argument(
        "--suites",
        default="all",
        help="'all' 或逗号分隔 suite（如 libero_object,libero_spatial）",
    )
    ap.add_argument(
        "--env-plan",
        default=None,
        help="环境计划 JSON（默认 output/libero_vision/env_plan.json）",
    )

    # --make-plan 参数
    ap.add_argument("--n-envs", type=int, default=4, help="每个 task 抽取的 demo 数（默认 4）")
    ap.add_argument("--seed", type=int, default=20261217, help="抽样随机种子")

    # worker 参数
    ap.add_argument("--prompt-file", default=None, help="student system prompt 文件（worker 模式必填）")
    ap.add_argument("--prompt-version", default="v0", help="prompt 版本标签（默认 v0）")
    ap.add_argument("--model", default="deepseek_v4.1_flash_1214")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument(
        "--env-limit",
        type=int,
        default=1,
        help="每个 task 只取计划中前 N 个 env；0 表示全部（默认 1）",
    )
    ap.add_argument("--out-dir", default=None, help="默认 output/libero_vision")
    ap.add_argument("--parts-dir", default=None, help="默认 <out-dir>/parts/<prompt_version>")
    ap.add_argument("--frames-dir", default=None, help="默认 <out-dir>/frames/<prompt_version>")
    ap.add_argument(
        "--traj-dir", default=None, help="默认 <out-dir>/trajectories/<prompt_version>"
    )
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--worker-index", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="若 part 文件已存在则跳过（默认开启；--no-skip-existing 关闭）",
    )
    ap.add_argument(
        "--save-frames",
        action="store_true",
        help="保存每回合 agentview/eye_in_hand PNG 帧到 frames_dir",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="忽略已有 part 文件，强制重新运行",
    )
    ap.add_argument(
        "--overlay-crosshair",
        action="store_true",
        help="在 student 图像上叠加由 TCP 投影得到的亮绿准星（非特权，仅机器人 FK+相机标定）",
    )
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    env_plan_path = Path(args.env_plan) if args.env_plan else DEFAULT_ENV_PLAN
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    parts_dir = (
        Path(args.parts_dir)
        if args.parts_dir
        else out_dir / "parts" / args.prompt_version
    )
    frames_dir = (
        Path(args.frames_dir)
        if args.frames_dir
        else out_dir / "frames" / args.prompt_version
    )
    traj_dir = (
        Path(args.traj_dir)
        if args.traj_dir
        else out_dir / "trajectories" / args.prompt_version
    )

    if args.make_plan:
        make_plan(args, config_path, env_plan_path)
        return 0
    if args.aggregate:
        aggregate(args, out_dir, parts_dir)
        return 0
    if not args.prompt_file:
        ap.error("worker 模式必须提供 --prompt-file（或使用 --make-plan / --aggregate）")
    run_worker(
        args,
        config_path,
        env_plan_path,
        out_dir,
        parts_dir,
        frames_dir,
        traj_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
