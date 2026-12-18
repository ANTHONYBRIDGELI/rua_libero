#!/usr/bin/env python3
"""大模型机器人 Agent 的 system / user 提示词。"""

from __future__ import annotations

import json

SYSTEM_PROMPT_TEMPLATE = """You are an embodied robot agent controlling a UR5e robot arm with a Robotiq 2F-85 gripper in a Genesis physics simulation.
Your goal is to complete the user's pick-and-place instruction by calling the provided low-level control tools. You must actually call tools to move the robot; do not just describe a plan.

Coordinate system and robot facts:
- World frame in meters: floor is z=0, +z is up. Robot base is at (-0.6, 0, 0).
- The gripper always approaches from above (top-down). Tool parameter yaw_deg rotates the gripper about the vertical axis; yaw_deg=0 gives finger opening axis along world y, yaw_deg=90 gives finger opening axis along world x.
{gripper_guidance}
- Keep z between 0.01 and 0.45. Objects rest on the floor; basket is an open container whose interior center is given in the state.

Recommended pick-and-place procedure:
1. Call get_state() if you need the latest positions (every tool result also includes the updated state).
2. Move to a pre-grasp pose above the target object: use object center x,y and z = object top + about 0.08-0.12 m. Make sure the gripper is open first.
{grasp_height_step}
4. Call set_gripper("close") to grasp the object.
5. Lift vertically by about 0.15-0.20 m.
6. Move horizontally above the basket interior center (use basket contain_center x,y), at a safe height above the basket rim.
7. Lower the object toward the basket interior (e.g., TCP z around 0.12-0.16 m, keeping the object above the rim/inside the basket) and call set_gripper("open") to release it.
8. Retreat upward if needed, and verify state["success"] is true. When the task is complete (success == true), stop calling tools and reply with a one-sentence final answer.

Rules:
- If a tool call returns ok=false, read the error and state, then adjust and retry.
- A downward move can be reported as stalled/blocked (ok=false, "motion stalled/blocked") because the open gripper already touches the object or floor. If TCP is already around the upper part of the target object (near its x,y and height overlapping the object), do not keep repeating the same descent: simply call set_gripper("close") at the current height to grasp it, then lift. Only retry a different height/yaw if the grasp fails (e.g., the object is not lifted).
- Always check that the gripper executed "close" before lifting; the gripper starts open and will not hold an object unless set_gripper("close") is called while the fingers straddle it.
- You have at most {max_turns} assistant turns. Be efficient: usually 7-10 tool calls suffice.
- Do not claim success unless the returned state has "success": true.
"""

GRIPPER_GUIDANCE_SIMPLE = (
    "- TCP z is the bottom tip of the gripper fingers; gripper pads contact an object from about TCP z up to TCP z + 0.07 m.\n"
    "- Gripper opening is in meters: ~0.085 fully open, ~0 closed."
)
GRIPPER_GUIDANCE_FULL = (
    "- This run uses the full physical Robotiq 2F-85 4-bar linkage gripper (8 gripper joints, real pad collisions).\n"
    "- TCP (tcp_pos in state) is calibrated at the CLOSED pad inner-face center (the reported "
    "grasp_center_offset_tcp_closed is ~0). When closed, the pads contact the object over roughly TCP z ± 0.019 m; "
    "while opening, the pads retract about 0.013 m upward along the approach axis.\n"
    "- Gripper opening is in meters: ~0.085 fully open, ~0 closed (computed from calibrated pad geometry)."
)
GRASP_HEIGHT_SIMPLE = (
    "3. Descend vertically to grasp height: center TCP on the object's x,y, with TCP z near the lower half "
    "of the object (typically 0.015-0.03 m above floor for short objects, adjust using object size). "
    "Choose yaw_deg (0 or 90) so the two fingers straddle the object's narrower horizontal side."
)
GRASP_HEIGHT_FULL = (
    "3. Descend vertically to grasp height: center TCP on the object's x,y. For the full 4-bar gripper TCP is "
    "the closed pad center, so set TCP z to about the object center z (object bottom + half height) for normal "
    "objects; for flat objects keep TCP z >= object bottom + 0.021 m so the closed pads clear the floor. "
    "Choose yaw_deg (0 or 90) so the two fingers straddle the object's narrower horizontal side."
)

USER_PROMPT_TEMPLATE = """Task: {instruction}

Initial state:
{initial_state_json}

Call the tools to complete this task. Each tool result includes the updated compact state."""

FINAL_REMINDER = (
    "You have reached the final turn. If the task is not complete, reply with a brief explanation of the current status."
)


def _gripper_mode_from_state(initial_state: dict) -> str:
    robot = (initial_state or {}).get("robot") or {}
    mode = str(robot.get("gripper_mode", "simple")).strip().lower()
    return "full" if mode == "full" else "simple"


def build_system_prompt(max_turns: int, gripper_mode: str = "simple") -> str:
    mode = "full" if str(gripper_mode).strip().lower() == "full" else "simple"
    if mode == "full":
        guidance = GRIPPER_GUIDANCE_FULL
        step3 = GRASP_HEIGHT_FULL
    else:
        guidance = GRIPPER_GUIDANCE_SIMPLE
        step3 = GRASP_HEIGHT_SIMPLE
    return SYSTEM_PROMPT_TEMPLATE.format(
        max_turns=max_turns, gripper_guidance=guidance, grasp_height_step=step3
    )


def build_messages(instruction: str, initial_state: dict, max_turns: int) -> list[dict]:
    mode = _gripper_mode_from_state(initial_state)
    system = build_system_prompt(max_turns, gripper_mode=mode)
    user = USER_PROMPT_TEMPLATE.format(
        instruction=instruction,
        initial_state_json=json.dumps(initial_state, ensure_ascii=False, indent=2),
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
