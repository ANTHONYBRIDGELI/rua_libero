# scripts/rua —— 大模型工具调用机器人仿真环境

## 文件

- `scripts/config/tasks.yaml`：5 个抓取放置任务（目标物体 + 1-2 个干扰物 + basket）。
  物体初始位姿为 Genesis 物理 settle 校准后的稳定位姿（自由关节原点 + wxyz 四元数）。
- `scripts/rua/env.py`：核心 `RobotEnv`（`gripper_mode="full"` 默认使用完整 4-bar 夹爪 `robot_full.xml`；`"simple"` 兼容简化 `robot.xml`）。
- `scripts/rua/four_bar.py`：完整 Robotiq 2F-85 夹爪 driver→8 关节查表、开口宽度曲线与闭合抓取中心标定。
- `scripts/rua/verify_env.py`：5 任务脚本化 oracle 验证 + 视频/关键帧/汇总 JSON。

## 使用示例

```python
import json
from scripts.rua import RobotEnv

env = RobotEnv("pick_alphabet_soup", gpu_index=0, render_res=512)  # 默认 gripper_mode="full"（完整 4-bar 夹爪）
state = env.reset()                      # -> JSON 可序列化 state; sim_time=0, frame_records=[]
print(state["instruction"])
print(state["objects"]["alphabet_soup"]) # pos 为世界 AABB 中心; origin 为实体原点

# 顶层 API 调用（每次推进物理时间，自动按 20fps 仿真时间采样写 frame_records）
r = env.move_to(0.095, -0.11, 0.24, yaw_deg=0.0)
print(r)                                  # {ok, error, tcp_pos, tcp_rpy_deg, sim_time}
r = env.move_to(0.095, -0.11, 0.038, yaw_deg=0.0)  # full: TCP=闭合指垫中心，放在物体中心高度
r = env.set_gripper("close")              # full 约 1.0s 仿真时间; 返回 opening_m/target_driver 等
r = env.move_to(0.095, -0.11, 0.24, yaw_deg=0.0)
r = env.move_relative(0.0, 0.25, 0.0)     # 保持当前 yaw
r = env.move_to(0.095, 0.14, 0.24)
r = env.set_gripper("open")
print("success:", env.check_success())
frame = env.render_frame()                # uint8 (H,W,3), Genesis 原始朝向(无额外翻转)
env.record_frame_now()                    # 立刻渲染并追加到 frame_records(大模型思考打点)

# frame_records: [{sim_time, wall_time, frame(np.ndarray uint8)}, ...]
# env.sim_time: 当前 episode 已执行仿真时间(秒)
env.close()                               # 释放该 env 的 Genesis scene(不反初始化 gs)
```

同进程顺序创建多个 task 的 `RobotEnv` 时，`gs.init` 只执行一次；每个 env 构建一次
自己的 scene，`reset()` 复用该 scene，`close()` 释放 scene 显存。

## 状态字段说明

- `objects[name]["pos"]`：物体**碰撞几何 AABB 的中心**（世界系）；同时提供
  `"origin"`（自由关节实体原点）、`aabb_min`、`aabb_max`、`size`。
- `robot.gripper_opening_m`：`full` 模式由标定的 driver→开口曲线得到（0 闭合 ~ 0.085 张开）；`simple` 模式为两指滑动量之和。
- `robot.gripper_mode`：`"full"` 或 `"simple"`；`full` 模式额外提供 `grasp_center_offset_tcp_closed`（≈0）与 `pad_z_half_span_closed_m`（≈0.0187 m，闭合指垫以 TCP 为中心的垂直半跨度；张开时指垫沿工具轴后退约 13 mm）。
- `basket`：`pos` 为固定 basket 实体原点；`contain_center` / `contain_half_size` 为
  basket `contain_region` site 的世界中心与半尺寸（basket 朝向单位四元数）。
- `check_success()`：目标物体 AABB 中心变换到 basket 局部系后，判断是否在
  contain_region 盒内（容差 xy=0.02 m、z_top=0.02 m、z_bottom=0.02 m）。

## 物理与性能（实测，CUDA_VISIBLE_DEVICES=0，512 渲染）

- dt=0.002 s，substeps=1，重力 -9.81；椭圆摩擦锥、impratio=20、box_box_detection、
  torsional friction、iterations=100；ArmController 力矩 PD + 重力补偿 + 夹爪力控。
- 每个任务一次完整 oracle pick-place：仿真时间 8.0~9.0 s，壁钟约 5.6~6.3 s（含 512
  分辨率 20fps 帧记录与关键帧渲染）；场景构建首次（含编译缓存）约 7.7 s，后续任务约 1 s。
- basket 作为固定基座实体加载，无需每个物理步 set_pos 钉住，显著降低每步开销。

## 验证

```bash
# 默认完整 4-bar 夹爪（输出带 _full 后缀）
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
  .venv/bin/python scripts/rua/verify_env.py --runs 2

# 简化夹爪（对比）
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
  .venv/bin/python scripts/rua/verify_env.py --runs 2 --gripper-mode simple
```

产物：`full` 模式为 `output/videos/verify_env_full/<task_id>.mp4`、`output/verify_env_summary_full.json`、`output/debug/rua_env_full/`；`simple` 模式为 `output/videos/verify_env/`、`output/verify_env_summary.json`、`output/debug/rua_env/`。
