#!/usr/bin/env python3
"""教师模型（DeepSeek V4.1）基于特权信息优化学生视觉控制 system prompt。

教师可以看到：
* 全部任务/初始状态的特权信息（物体真实位姿/尺寸、目标区域、夹具等）；
* 学生当前 prompt 与 rollout 结果（动作序列、内部成功判据、最终真值状态）。

教师输出：
* 诊断 + 一份新的通用 system prompt（不得包含逐任务/逐 demo 的物体坐标、答案或真值）。

用法（由外层脚本按迭代调用）::

    python -m scripts.libero.vision_teacher_optimize \
        --current-prompt output/libero_vision/prompts/vision_student_v0.txt \
        --task-context output/libero_vision/teacher_inputs/tasks_privileged.json \
        --parts-dir output/libero_vision/runs/iter0_p0/parts \
        --out-prompt output/libero_vision/prompts/vision_student_v1.txt \
        --out-meta output/libero_vision/teacher_steps/step1.json \
        --step 1 --training-tasks taskA,taskB,...
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.agent.llm_client import ChatClient, get_model_configs, message_text  # noqa: E402

DEFAULT_TEACHER_MODEL = "deepseek_v4.1_flash_1214"
DEFAULT_TEACHER_PROMPT = """You are an expert embodied-AI prompt engineer and robotics coach. You do NOT control the robot directly. Your job is to write/improve a SYSTEM PROMPT for a STUDENT vision-language robot controller (a separate DeepSeek model) that must accomplish LIBERO pick-and-place tasks using ONLY non-privileged information: two RGB camera images (agentview + eye-in-hand wrist camera), robot joint positions/velocities, TCP position derived from joint encoders, gripper opening, and its own action history.

You (the teacher) ARE allowed to inspect privileged ground truth provided below: task goals, true object poses/sizes, fixture states, target region geometry, camera calibration, and privileged diagnostic outcomes of student rollouts. NOTE: the TASKS section may show object positions from one demo (often demo_0) whereas each student rollout uses a different randomly-chosen demo; object positions can vary substantially across demos. Always use each rollout's own initial/final privileged object states (when provided) for episode-specific diagnosis, and use the TASKS section mainly to understand the task set, scene layout, geometry, object sizes, and success criteria. Use this privileged insight to diagnose why the student fails and to craft better general guidance.

STRICT RULES for the student prompt you write:
1. The student prompt MUST be general across ALL tasks in the evaluation scope stated in the TASK CONTEXT / ADDITIONAL GUIDANCE (follow that scope strictly: e.g., when scope is ONLY the 10 LIBERO-Object floor-scene tasks where the robot picks the named object and places it in the basket, do NOT include any LIBERO-Spatial / tabletop / bowl-to-plate instructions).
2. NEVER include task-specific or demo-specific ground-truth facts in the student prompt: no exact object world coordinates, no task_id/demo names, no exact target coordinates, no fixture joint values, no "the bowl is at ...", no precomputed action sequences or success flags. The student must infer locations from its current images.
3. You MAY include static, general calibration/geometry facts that hold across the benchmark and help interpret images and proprioception: e.g., world axes conventions and how they appear in agentview and wrist camera, wrist camera fovy=75 deg and the approximate image footprint formula (image width at depth d ≈ 2*d*tan(37.5°); with wrist camera roughly at TCP height + ~0.07-0.12 m), typical scene heights (LIBERO-Object floor z≈0 with target/objects resting around z≈0.02-0.07 and basket rim around z≈0.08-0.1; LIBERO-Spatial tabletop around z≈0.90 with plates around z≈0.90-0.92 and bowl rim around z≈0.95; cabinet top/stove/drawer variants higher), typical object sizes (soup/tomato cans ~0.063 m diameter × 0.076 m tall; milk/juice cartons ~0.053 m wide × 0.13 m tall; butter/cream cheese boxes ~0.08×0.04×0.018 m; akita black bowl ~0.107 m diameter × 0.05 m tall, wider than the 0.08 m max gripper opening so it must be pinched by the rim; plate ~0.136 m diameter; basket ~0.16×0.17 m opening; cabinet drawer openings and objects placed on/near them), general visual recognition hints (two similar speckled bowls in Spatial: follow the instruction's spatial relation to pick the correct one; in Object identify the named object among 6 floor items), and generic strategy/recovery rules derived from the student's failures.
4. Preserve accurate interface facts (verify details against ADDITIONAL GUIDANCE; that guidance overrides any outdated wording here):
   - Action tools: `move_ee(dx, dy, dz)` = relative world-frame TCP translation, TOTAL displacement length <=0.25 m per call (NOT per axis), fixed top-down orientation; returns ok=false if IK/pose infeasible or blocked=true if contact prevents exact displacement. `set_gripper("open"|"close"|fraction)`.
   - Free on-demand precompute/sensor tools (do NOT move the robot; do NOT consume an assistant action turn; call alone and receive result immediately; up to 8 queries per episode): `sense_depth()` returns a 9x9 height matrix around TCP in meters (rows = world +x, UP in wrist image; cols = world +y, LEFT in wrist image; values = vertical distance from TCP plane DOWN to nearest surface; positive = surface below TCP, negative = surface above TCP, e.g., tall bottle top; null = outside view) plus center value; `unproject_pixel(camera, u, v, plane_z_m?, radius_px?)` converts pixel (u=column 0..255 left->right, v=row 0..255 top->bottom) to a world point + relative TCP offset — camera='wrist' uses the wrist depth camera at that pixel (surface point + relative_to_tcp_m + height below TCP); camera='agentview' intersects the pixel ray with horizontal plane z=plane_z_m (default 0.0 floor) and returns the plane point/relative offset.
   - Observations: two 256x256 RGB images (agentview + eye_in_hand) plus proprioception (joint pos/vel, TCP world pos, gripper opening in meters). Previous images omitted. The harness draws a bright-green/black crosshair on both images at the projection of the point on the SUPPORT SURFACE (floor z=0.0 for LIBERO-Object; tabletop z=0.90 for Spatial) directly beneath the current TCP (gripper vertical axis) — NOT the TCP itself. Use it to align an object's floor footprint center / destination center with the TCP vertical axis at any height without parallax. Calibration facts (camera intrinsics/extrinsics, hand-eye mount offset, gripper geometry, floor plane) are physically measurable and allowed; see ADDITIONAL GUIDANCE.
   - Max 25 assistant turns (plus free sensor/precompute queries) and max 40 tool calls; final brief text reply only after visual confirmation. Max 8 free sensor/precompute queries per episode.
5. Make the prompt concise, concrete, and actionable (target 600-900 words / roughly 4000-7500 characters, hard max ~8500 characters). Prefer short decision rules and concrete visual-servo/use-of-tools heuristics over vague advice or long checklists, and tell the student to decide and act promptly without long deliberation (excessive reasoning can truncate or waste time). Emphasize using free precompute tools instead of doing pixel arithmetic in the head.

Return your answer using exactly these two XML-like sections:
<diagnosis>
Short diagnosis of what the student currently does wrong / what strategic gaps exist, referencing privileged facts as needed (the diagnosis is NOT shown to the student).
</diagnosis>
<system_prompt>
The complete new system prompt for the student (plain text, no markdown fences).
</system_prompt>
"""


def _read_parts(parts_dirs: list[Path], training_tasks: list[str] | None = None) -> list[dict]:
    results = []
    seen = set()
    for d in parts_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if "task_id" not in r or "success" not in r:
                continue
            key = (r.get("task_id"), r.get("demo"), r.get("trial"), r.get("prompt_version"))
            if key in seen:
                continue
            seen.add(key)
            if training_tasks and r["task_id"] not in training_tasks:
                continue
            results.append(r)
    return results


def _summarize_rollouts(results: list[dict]) -> str:
    lines = []
    n = len(results)
    succ = sum(1 for r in results if r.get("success"))
    lines.append(f"Student rollout summary: {succ}/{n} succeeded.")
    by_task = {}
    for r in results:
        by_task.setdefault(r["task_id"], []).append(r)
    for tid, items in sorted(by_task.items()):
        sc = sum(1 for r in items if r.get("success"))
        lines.append(f"\nTASK {tid} ({items[0].get('instruction', '')}): {sc}/{len(items)} success")
        for r in items:
            lines.append(
                f"  episode prompt_ver={r.get('prompt_version')} demo={r.get('demo')} trial={r.get('trial')} success={r.get('success')} "
                f"finish_reason={r.get('finish_reason')} turns={r.get('turns')} tool_calls={r.get('tool_calls')} "
                f"sim_time_s={r.get('sim_time_s')} error={str(r.get('error'))[:120]}"
            )
            fe = r.get("private_final_eval") or {}
            lines.append(
                f"    private_final_eval_flags: predicate={fe.get('lib_predicate_success')} "
                f"released={fe.get('released')} success={fe.get('success')}"
            )
            fo = r.get("final_observation") or {}
            lines.append(
                f"    final_proprio: gripper_opening_m={fo.get('gripper_opening_m')} tcp_pos={fo.get('tcp_pos')}"
            )
            goals = fe.get("goals") or []
            if goals:
                gsum = []
                for g in goals:
                    gi = {"type": g.get("type"), "object": g.get("object"), "target": g.get("target"), "ok": g.get("ok")}
                    for k in ("xy_dist", "z_ok", "contact", "under", "inside", "object_pos", "target_pos"):
                        if k in g:
                            v = g[k]
                            if isinstance(v, list):
                                v = [round(float(x), 3) for x in v]
                            elif isinstance(v, float):
                                v = round(v, 3)
                            gi[k] = v
                    gsum.append(gi)
                lines.append(f"    private_goal_eval={json.dumps(gsum, ensure_ascii=False)}")
            def _obj_positions(priv_state):
                if not isinstance(priv_state, dict):
                    return None
                objs = priv_state.get("objects") or {}
                if not isinstance(objs, dict) or not objs:
                    return None
                out = {}
                for k, v in list(objs.items())[:12]:
                    if not isinstance(v, dict):
                        continue
                    out[k] = {
                        "cat": v.get("category"),
                        "pos": [round(float(x), 3) for x in (v.get("pos") or [])],
                    }
                return out

            init_pos = _obj_positions(r.get("private_privileged_initial_state"))
            final_pos = _obj_positions(r.get("private_privileged_final_state"))
            if init_pos:
                lines.append(f"    private_initial_objects={json.dumps(init_pos, ensure_ascii=False)}")
            if final_pos:
                lines.append(f"    private_final_objects={json.dumps(final_pos, ensure_ascii=False)}")
            steps = r.get("steps") or []
            compact_steps = []
            for s in steps:
                ob = s.get("observation") or {}
                compact_steps.append(
                    f"t{s.get('turn')} {s.get('tool')}({json.dumps(s.get('arguments'), ensure_ascii=False)})"
                    f"->ok={s.get('result', {}).get('ok')},blocked={s.get('result', {}).get('blocked')}"
                    f",tcp={ob.get('tcp_pos')},open={ob.get('gripper_opening_m')}"
                )
            if compact_steps:
                lines.append("    actions: " + " | ".join(compact_steps))
            if not r.get("success") and r.get("final_text"):
                lines.append(f"    final_text={str(r.get('final_text'))[:300]!r}")
            if not r.get("success"):
                tl = r.get("turns_log") or []
                if tl:
                    first = tl[0] or {}
                    fthought = str(first.get("reasoning_content") or first.get("content") or "").strip()
                    if fthought:
                        lines.append(f"    first_model_thought={fthought[:260]!r}")
                    last = tl[-1] or {}
                    thought = str(last.get("content") or last.get("reasoning_content") or "").strip()
                    if thought:
                        lines.append(f"    last_model_thought={thought[:320]!r}")
    return "\n".join(lines)


def _collect_sample_images(results: list[dict], max_episodes_per_suite: int = 1) -> list[dict]:
    """从学生 rollout 中挑选每 suite 代表性 episode 的首/末帧（agentview + wrist）供教师查看。"""
    picked: list[dict] = []
    by_suite: dict[str, list[dict]] = {}
    for r in results:
        by_suite.setdefault(str(r.get("suite") or r.get("task_id", "").split("__")[0]), []).append(r)
    for suite, items in sorted(by_suite.items()):
        # 优先失败 episode，若没有失败则取成功 episode
        fails = [r for r in items if not r.get("success")]
        succs = [r for r in items if r.get("success")]
        chosen = (fails[:max_episodes_per_suite] + succs[: max(0, max_episodes_per_suite - len(fails[:max_episodes_per_suite]))])
        for r in chosen:
            fp = r.get("frame_paths") or []
            if not fp:
                continue
            frames_to_show = []
            first = fp[0]
            last = fp[-1]
            frames_to_show.append((int(first.get("turn", 0)), first))
            if int(last.get("turn", 0)) != int(first.get("turn", 0)):
                frames_to_show.append((int(last.get("turn", 0)), last))
            for turn, fr in frames_to_show:
                for cam_key, label in (("agentview", "AGENTVIEW"), ("eye_in_hand", "EYE_IN_HAND")):
                    path = fr.get(cam_key)
                    if path and Path(path).is_file():
                        picked.append(
                            {
                                "suite": suite,
                                "task_id": r.get("task_id"),
                                "demo": r.get("demo"),
                                "success": bool(r.get("success")),
                                "turn": turn,
                                "camera": label,
                                "path": str(path),
                            }
                        )
    return picked


def _compact_task_context(obj) -> str:
    """把教师特权上下文压缩为紧凑、完整的逐任务 JSON 行（尽量保留全部任务）。"""
    if isinstance(obj, dict) and "tasks" in obj and isinstance(obj["tasks"], dict):
        obj = obj["tasks"]
    if not isinstance(obj, dict):
        return str(obj)[:120000]
    out_lines = []
    cam_summary: dict = {}
    for tid, ctx in obj.items():
        if not isinstance(ctx, dict):
            continue
        suite = str(ctx.get("suite") or tid.split("__")[0])
        sites = ctx.get("sites") or {}
        fixtures = ctx.get("fixtures") or {}
        fix_items = {}
        for name, item in (fixtures.get("items") or {}).items():
            if not isinstance(item, dict):
                continue
            joints = item.get("joints") or {}
            if not joints:
                continue
            fix_items[name] = {
                "category": item.get("category"),
                "joints": {
                    jn: {
                        k: jd.get(k)
                        for k in ("type", "qpos", "range", "state")
                        if k in jd
                    }
                    for jn, jd in joints.items()
                    if isinstance(jd, dict)
                },
            }
        cam = ctx.get("camera") or {}
        if suite not in cam_summary and cam:
            cam_summary[suite] = {
                k: cam.get(k)
                for k in ("agentview", "robot0_eye_in_hand", "scene_geometry")
                if cam.get(k) is not None
            }
        entry = {
            "suite": suite,
            "instruction": ctx.get("instruction"),
            "goals": ctx.get("goals"),
            "robot": {
                k: (ctx.get("robot") or {}).get(k)
                for k in ("arm_q", "finger_q", "eef_pos", "gripper_opening")
                if (ctx.get("robot") or {}).get(k) is not None
            },
            "objects": ctx.get("objects"),
            "goal_sites": sites.get("goal_sites") or {},
            "contain_region_sites": sites.get("contain_region_sites") or {},
            "fixtures": fix_items,
            "notes": ctx.get("notes"),
        }
        out_lines.append(f"- {tid}: " + json.dumps(entry, ensure_ascii=False, separators=(",", ":")))
    header = "CAMERA_GEOMETRY_BY_SUITE (static reference): " + json.dumps(cam_summary, ensure_ascii=False, separators=(",", ":"))
    text = header + "\nTASKS (one JSON per line; privileged ground truth for your analysis only):\n" + "\n".join(out_lines)
    if len(text) > 150000:
        text = text[:150000] + "\n...<truncated>"
    return text


def parse_teacher_output(text: str) -> tuple[str, str]:
    m_diag = re.search(r"<diagnosis>(.*?)</diagnosis>", text, re.S | re.I)
    m_prompt = re.search(r"<system_prompt>(.*?)</system_prompt>", text, re.S | re.I)
    diagnosis = m_diag.group(1).strip() if m_diag else ""
    if m_prompt:
        prompt = m_prompt.group(1).strip()
    else:
        # 容错：去掉 diagnosis 后取剩余文本
        prompt = re.sub(r"<diagnosis>.*?</diagnosis>", "", text, flags=re.S | re.I).strip()
    # 去掉可能的 markdown fence
    if prompt.startswith("```"):
        prompt = re.sub(r"^```[a-zA-Z]*\n", "", prompt)
        if prompt.endswith("```"):
            prompt = prompt[:-3]
        prompt = prompt.strip()
    return diagnosis, prompt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Teacher LLM 优化视觉控制 system prompt")
    ap.add_argument("--current-prompt", type=Path, required=True)
    ap.add_argument("--out-prompt", type=Path, required=True)
    ap.add_argument("--out-meta", type=Path, default=None)
    ap.add_argument("--task-context", type=Path, default=None)
    ap.add_argument("--parts-dir", type=Path, action="append", default=[])
    ap.add_argument("--training-tasks", default=None, help="逗号分隔 task_id；仅把这些任务的 rollout 给教师")
    ap.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument(
        "--attach-sample-images",
        action="store_true",
        help="把每 suite 代表性失败/成功 episode 的首末帧图像附给教师（多模态诊断）",
    )
    ap.add_argument("--extra-guidance", type=Path, default=None, help="额外说明文件（追加到 teacher user prompt）")
    ap.add_argument("--max-turns", type=int, default=20, help="学生 episode 最大 assistant turns（用于更新教师提示词）")
    args = ap.parse_args(argv)

    current_prompt = Path(args.current_prompt).read_text(encoding="utf-8")
    training_tasks = None
    if args.training_tasks:
        training_tasks = [t.strip() for t in args.training_tasks.split(",") if t.strip()]
    results = _read_parts([Path(p) for p in args.parts_dir], training_tasks=training_tasks)
    rollout_summary = _summarize_rollouts(results)

    task_context_text = ""
    if args.task_context and Path(args.task_context).is_file():
        try:
            ctx_obj = json.loads(Path(args.task_context).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ctx_obj = None
        if isinstance(ctx_obj, dict) and "tasks" in ctx_obj and isinstance(ctx_obj["tasks"], dict):
            ctx_obj = ctx_obj["tasks"]
        task_context_text = _compact_task_context(ctx_obj)
    elif args.task_context:
        task_context_text = Path(args.task_context).read_text(encoding="utf-8")

    extra_block = ""
    if args.extra_guidance is not None:
        try:
            extra_text = Path(args.extra_guidance).read_text(encoding="utf-8").strip()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"无法读取 --extra-guidance 文件: {exc}")
        if extra_text:
            extra_block = "\n===== ADDITIONAL GUIDANCE FROM HARNESS DESIGNER (follow strictly) =====\n" + extra_text + "\n"

    user_content = f"""Please improve the student system prompt.

===== CURRENT STUDENT SYSTEM PROMPT =====
{current_prompt}

===== PRIVILEGED TASK CONTEXT (for your analysis only; DO NOT copy task-specific coordinates/answers into the student prompt) =====
{task_context_text}

===== STUDENT ROLLOUT DIAGNOSTICS (training subset) =====
{rollout_summary}

{extra_block}Now produce the diagnosis and a complete improved student system prompt following the strict general rules."""

    cfgs = get_model_configs(args.reasoning_effort)
    if args.teacher_model not in cfgs:
        raise SystemExit(f"unknown teacher model {args.teacher_model}; available={list(cfgs)}")
    cfg = copy.deepcopy(cfgs[args.teacher_model])
    cfg.max_tokens = int(args.max_tokens)
    cfg.temperature = float(args.temperature)
    cfg.session_id = f"ses_rua_vision_teacher_step{args.step}"
    client = ChatClient(cfg)
    t0 = time.time()
    user_parts: list[dict] = [{"type": "text", "text": user_content}]
    attached_images: list[dict] = []
    if args.attach_sample_images:
        from scripts.libero.vision_env import encode_png_data_url

        attached_images = _collect_sample_images(results)
        if attached_images:
            cap_lines = ["\n===== SAMPLE STUDENT OBSERVATION FRAMES (for visual diagnosis only; do not copy task-specific details into the student prompt) ====="]
            for im in attached_images:
                cap_lines.append(
                    f"- suite={im['suite']} task={im['task_id']} demo={im['demo']} success={im['success']} turn={im['turn']} camera={im['camera']}"
                )
            user_parts.append({"type": "text", "text": "\n".join(cap_lines)})
            for im in attached_images:
                img_arr = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(im["path"]).convert("RGB"))
                user_parts.append(
                    {
                        "type": "text",
                        "text": f"[{im['suite']}] success={im['success']} turn={im['turn']} {im['camera']}",
                    }
                )
                user_parts.append(
                    {"type": "image_url", "image_url": {"url": encode_png_data_url(img_arr)}}
                )
    if len(user_parts) == 1:
        user_content_payload: Any = user_content
    else:
        user_content_payload = user_parts
    teacher_system_prompt = DEFAULT_TEACHER_PROMPT.replace(
        "at most 20 assistant turns", f"at most {int(args.max_turns)} assistant turns"
    )
    messages = [
        {"role": "system", "content": teacher_system_prompt},
        {"role": "user", "content": user_content_payload},
    ]
    try:
        resp = client.chat(messages)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"teacher request failed: {type(exc).__name__}: {exc}")
    msg = resp["message"]
    content = message_text(msg)
    diagnosis, new_prompt = parse_teacher_output(content)
    if len(new_prompt) < 400:
        raise SystemExit(f"teacher output prompt too short/parse failed; content head={content[:500]}")
    # 基础泄漏检查（打印警告，不自动失败）
    warnings = []
    if "libero_spatial__" in new_prompt or "libero_object__" in new_prompt:
        warnings.append("student prompt contains task_id-like token")
    suspicious = re.findall(r"\[-?\d\.\d+,\s*-?\d\.\d+,\s*-?\d\.\d+\]", new_prompt)
    if len(suspicious) >= 3:
        warnings.append(f"student prompt contains many explicit coordinate triples: {suspicious[:5]}")
    args.out_prompt.parent.mkdir(parents=True, exist_ok=True)
    args.out_prompt.write_text(new_prompt + "\n", encoding="utf-8")
    meta = {
        "step": int(args.step),
        "teacher_model": cfg.name,
        "latency_s": round(time.time() - t0, 3),
        "usage": resp.get("usage"),
        "finish_reason": resp.get("finish_reason"),
        "current_prompt_file": str(args.current_prompt),
        "current_prompt_sha256": hashlib.sha256(current_prompt.encode()).hexdigest()[:16],
        "new_prompt_file": str(args.out_prompt),
        "new_prompt_sha256": hashlib.sha256((new_prompt + "\n").encode()).hexdigest()[:16],
        "new_prompt_chars": len(new_prompt),
        "diagnosis": diagnosis,
        "warnings": warnings,
        "n_rollout_episodes": len(results),
        "training_tasks": training_tasks,
        "max_turns": int(args.max_turns),
        "extra_guidance": str(args.extra_guidance) if args.extra_guidance else None,
        "attached_images": [
            {k: im[k] for k in ("suite", "task_id", "demo", "success", "turn", "camera", "path")}
            for im in attached_images
        ],
        "teacher_content": content,
    }
    meta_path = args.out_meta or args.out_prompt.with_suffix(".teacher_meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[teacher] step={args.step} model={cfg.name} new_prompt_chars={len(new_prompt)} "
        f"latency={meta['latency_s']}s warnings={warnings}",
        flush=True,
    )
    print("[teacher] diagnosis:\n" + diagnosis[:2000], flush=True)
    print(f"[teacher] wrote {args.out_prompt} and {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
