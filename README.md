# deepseek_rua

**DeepSeek Robot-Use Agent (RUA)** —— 使用 DeepSeek V4.1 Flash 1214（OpenCode Go OpenAI 兼容端点）作为唯一大模型的机器人工具调用/具身控制仓库。

仓库包含两套可运行能力：

1. **LIBERO 非特权视觉控制（当前主线）**：`scripts/libero/`
   - 策略模型（学生 DeepSeek）只能看到 `agentview`、`eye_in_hand` 两路 RGB 图像与机器人本体状态（关节位置/速度、TCP 位置、夹爪开度），**不接触物体/目标真值位姿、success 等仿真特权状态**；
   - 提供低层动作工具 `move_ee` / `set_gripper`，以及按需访问的非特权几何预计算工具（深度高度矩阵、像素反投影、双视角三角化、篮子定位、薄盒检测）；
   - 支持 DeepSeek 教师-学生提示词迭代：教师（离线诊断阶段）可读取特权任务上下文与学生失败轨迹，生成/优化学生 system prompt；学生执行阶段只依赖非特权观测；
   - 当前开发评测收敛在 `LIBERO-Object` 的 10 个任务上，`scripts/libero/prompts/vision_student_v9.txt` 为当前推荐提示词。
2. **UR5e 工具调用 RUA（旧版示例）**：`scripts/rua/` + `scripts/agent/` + `scripts/eval/`
   - Genesis 仿真中的 UR5e + Robotiq 2F-85 抓取放置 demo；
   - 模型通过 OpenAI function calling 调用 `get_state` / `move_to` / `move_relative` / `set_gripper`，属于结构化状态文本接口。

---

## 1. 目录结构

```
deepseek_rua/
├── README.md
├── assets/                       # 仅跟踪自定义 UR5e/2F85 文件（约 63KB）；第三方模型由 bootstrap 下载
├── scripts/
│   ├── setup/                    # 仓库初始化与部署脚本（环境、Genesis、LIBERO 数据）
│   │   ├── bootstrap.sh          # 一键初始化入口
│   │   ├── setup_env.sh          # 创建 .venv 并安装依赖
│   │   ├── download_genesis.sh   # 下载 Genesis 1.5.0 源码到 genesis-world/
│   │   ├── download_data.py      # 下载 LIBERO HDF5 demos 到 datasets/raw/libero_source/
│   │   ├── restore_assets.py     # 按 pinned commit 下载/恢复第三方模型资产
│   │   ├── asset_manifest.json   # 第三方资产目标路径/大小/上游来源清单
│   │   ├── check_env.py          # 检查依赖/资产/数据是否就绪
│   │   └── requirements.txt
│   ├── libero/                   # 非特权视觉控制（主线）
│   │   ├── data.py               # HDF5 demo / model_file / 相机 FK 解析
│   │   ├── assets.py, twin.py    # LIBERO 资产解析与 MJCF 抽取
│   │   ├── env.py                # 原装 Panda + LIBERO 场景（Genesis）
│   │   ├── vision_env.py         # 非特权观测 env + 动作/预计算工具 + 深度相机
│   │   ├── vision_runner.py      # 视觉控制 episode 循环（工具调用/免费查询/多轮）
│   │   ├── vision_eval.py        # 并行评测、帧保存、聚合统计
│   │   ├── vision_teacher_context.py   # 教师特权任务上下文生成
│   │   ├── vision_teacher_optimize.py  # 教师基于特权诊断优化学生 prompt
│   │   ├── vision_export_video.py      # 动作重放 + 仿真/现实时间轴双相机视频导出
│   │   └── prompts/              # 学生提示词迭代版本 vision_student_v0..v9.txt
│   ├── agent/                    # UR5e RUA 的 LLM 客户端、提示词、工具 schema、runner
│   ├── rua/                      # UR5e + 2F-85 RobotEnv、控制/标定、oracle 验证
│   ├── eval/                     # UR5e RUA 批量评测与视频导出
│   ├── genesis/                  # Genesis 导入、GPU 显存检查等公共模块
│   └── config/
│       ├── libero_vision_tasks.yaml       # LIBERO-Object + LIBERO-Spatial 任务配置
│       ├── libero_object_calibration.yaml # LIBERO-Object 相机/夹爪/地面静态标定
│       ├── tasks.yaml                     # UR5e RUA 的 5 个任务
│       └── genesis.yaml
├── docs/                         # 被 .gitignore 忽略（本地私有报告，不随仓库分发）
├── output/                       # 被忽略：评测结果、帧、视频、轨迹
├── datasets/                     # 被忽略：LIBERO HDF5 数据（bootstrap 下载）
├── genesis-world/                # 被忽略：Genesis 1.5.0 源码（bootstrap 下载）
├── models/                       # 被忽略：本地额外模型权重（本仓库 DeepSeek API 运行不需要）
├── .secrets/                     # 被忽略：opencode_go.key 等凭据
├── .tools/                       # 被忽略：本地工具/缓存
└── .venv/                        # 被忽略：bootstrap 创建的 Python 虚拟环境
```

所有隐藏文件/目录（`.*`，顶层 `.gitignore` 除外）以及 `output/`、`datasets/`、`genesis-world/`、`models/`、`docs/`、`AGENTS.md` 均在 `.gitignore` 中忽略。`assets/` 只跟踪自定义修改的 UR5e/2F85 MJCF 与控制脚本（约 63KB）；可直接从上游下载的 LIBERO、robosuite、Genesis UR5e、Robotiq 2F85 模型资产（约 572 MiB）被忽略，由 `scripts/setup/restore_assets.py` 按固定上游 commit 自动恢复。

---

## 2. 部署与初始化

### 2.1 系统要求

- Linux + NVIDIA GPU（CUDA 驱动可用；无显示器渲染需 EGL 库，如 `libgl1 libegl1 libosmesa6`）；
- Python 3.12（Genesis 1.5.0 要求 `>=3.12,<3.15`）；
- 网络可访问 GitHub / HuggingFace（或 hf-mirror）；
- 一个 OpenCode Go API key（DeepSeek V4.1 Flash 1214 端点）。

### 2.2 一键初始化（推荐）

```bash
# 仅初始化当前主线所需（LIBERO-Object 10 个 HDF5，约 7 GB）
bash scripts/setup/bootstrap.sh --suites libero_object

# 或同时下载 LIBERO-Spatial（20 个 HDF5，约 13 GB）
bash scripts/setup/bootstrap.sh --suites libero_object,libero_spatial
```

`bootstrap.sh` 会依次完成：
1. 创建 `output/`、`.secrets/`、`datasets/raw/libero_source/` 等目录；
2. 下载 Genesis 1.5.0 源码到 `genesis-world/`（`scripts/setup/download_genesis.sh`，git clone 失败时回退 zip）；
3. 创建 `.venv/` 并安装 `scripts/setup/requirements.txt` 与 Genesis editable 包（`scripts/setup/setup_env.sh`）；
4. 按 `scripts/config/libero_vision_tasks.yaml` 下载缺失的 LIBERO HDF5 数据到 `datasets/raw/libero_source/`（`scripts/setup/download_data.py`，支持 hf-mirror/HuggingFace 回退、断点续传与重试）；
5. 按 `scripts/setup/asset_manifest.json` 恢复可下载的第三方模型资产（`scripts/setup/restore_assets.py`）：LIBERO 官方仓库（pinned commit `8f1084e3`）的 `assets/libero_assets` 与 `assets/libero_bddl`；robosuite（pinned commit `5ce6643f`）的 Panda/夹爪资产到 `assets/libero_source_assets`；从 LIBERO 资产复制生成 `assets/objects`；从 Genesis `v1.5.0` 复制 UR5e `.obj` 网格到 `assets/ur5e_2f85/meshes`；从 mujoco_menagerie（pinned commit `c78175e2`）下载 Robotiq 2F85 STL；
6. 检查 `assets/` 是否完整，并运行依赖/数据自检（`scripts/setup/check_env.py`）。

常用选项：

```bash
bash scripts/setup/bootstrap.sh --help
# --skip-env / --skip-genesis / --skip-data / --skip-assets   跳过对应步骤
# --force-assets                               强制重新恢复第三方模型资产
# --python /path/to/python                     指定 Python（或已有 conda 环境 python）
# --venv PATH                                  指定虚拟环境目录（默认 .venv）
# --proxy http://host:port                     下载数据时使用代理
# --force-data                                 强制重新下载 HDF5
```

如果已有可用的 Python / conda 环境，可复用而不用新建 `.venv`：

```bash
bash scripts/setup/bootstrap.sh --skip-env \
  --python /path/to/python \
  --suites libero_object
```

也可以分步执行：

```bash
bash scripts/setup/download_genesis.sh
bash scripts/setup/setup_env.sh
.venv/bin/python scripts/setup/download_data.py --suites libero_object
.venv/bin/python scripts/setup/restore_assets.py --proxy http://host:port
```

### 2.3 配置 API key

在仓库根目录创建 `.secrets/opencode_go.key`（单行 key，无引号，权限 600）：

```bash
mkdir -p .secrets && chmod 700 .secrets
printf '%s\n' '<YOUR_OPENCODE_GO_KEY>' > .secrets/opencode_go.key
chmod 600 .secrets/opencode_go.key
```

或者导出环境变量：

```bash
export OPENCODE_GO_API_KEY=<YOUR_OPENCODE_GO_KEY>
```

可选环境变量：`OPENCODE_GO_BASE_URL`（默认 `https://opencode.ai/inference/go/openai/v1`）、`OPENCODE_GO_MODEL`（默认 `deepseek-v4.1-flash`）。

无显示器环境运行时设置：

```bash
export MUJOCO_GL=egl
```

---

## 3. LIBERO 非特权视觉控制（主线）

### 3.1 观测与接口

**学生模型观测（非特权）**：
- 两路 256×256 RGB 图像：`agentview`（固定斜视角）与 `eye_in_hand`（腕部相机，直向下，FOV 75°）；
- 机器人本体状态：9 个关节位置/速度（7 臂 + 2 指）、由 FK 得到的 TCP 世界位置、夹爪开度（米）；
- 两路图像叠加亮绿色准星：TCP 竖直轴与地面 `z=0` 的交点投影（由机器人 FK + 静态标定计算，非物体真值），用于任意高度下无透视视差地对准物体落地投影/篮子中心；
- 历史图像会被裁掉，仅保留最新一轮图像 + 动作历史。

**动作工具**（`scripts/libero/vision_runner.py`）：
| 工具 | 说明 |
|---|---|
| `move_ee(dx,dy,dz)` | 相对当前 TCP 的世界系平移，总位移长度 ≤0.25 m/次，保持顶抓姿态；返回 `ok/blocked/error` |
| `set_gripper("open"|"close"|0..1)` | 开合平行夹爪（最大总开口约 0.08 m） |
| `sense_depth()` | 免费按需查询：腕部 depth 相机（与 RGB 同视角）变换为 TCP 周围 9×9 高度矩阵（行=+x、列=+y，值=表面在 TCP 下方/上方距离，米） |
| `unproject_pixel(camera, u, v, plane_z_m?, radius_px?)` | 免费按需查询：像素反投影为世界点/TCP 相对偏移；`wrist` 用深度，`agentview` 与支撑面求交（仅适合粗定位） |
| `triangulate_feature(agentview_u, agentview_v, wrist_u, wrist_v)` | 免费按需查询：agentview + 腕部双视角标定三角化同一物理特征点（不依赖深度），返回 `valid/reasons`、射线夹角/间距、重投影误差 |
| `locate_basket_center()` | 免费按需查询：纯腕部 RGB-D 几何（深度聚类 + 白色内衬 RGB 精修）定位白篮开口中心，返回相对 TCP 的 `[dx,dy]` |
| `detect_thin_boxes()` | 免费按需查询：纯腕部 RGB-D 几何分割扁平薄盒候选，返回中心/尺寸/长轴方向/高度/像素/平均 RGB |

预算：25 个 assistant 回合、40 次动作工具调用、16 次免费预计算查询。成功判定（BDDL 谓词 + 夹爪已释放）只在评测侧检查，不反馈给学生。

### 3.2 任务配置与数据

- 任务配置：`scripts/config/libero_vision_tasks.yaml`（10 个 `libero_object` + 10 个 `libero_spatial` 任务，含 instruction/hdf5/goals）；
- 标定参考：`scripts/config/libero_object_calibration.yaml`（相机内外参、手眼安装偏移、夹爪几何、地面高度等静态可标定信息）；
- HDF5 数据：`datasets/raw/libero_source/{libero_object,libero_spatial}/*_demo.hdf5`（由 `scripts/setup/download_data.py` 下载）。

### 3.3 运行评测

```bash
# 0) 环境
source .venv/bin/activate          # 或使用已有 conda 环境
export MUJOCO_GL=egl

# 1) 生成评测计划（每任务随机抽取 4 个 demo）
python -m scripts.libero.vision_eval --make-plan \
  --config scripts/config/libero_vision_tasks.yaml \
  --env-plan output/libero_vision/env_plan.json \
  --n-envs 4 --seed 20261217

# 2) 运行单个 worker（实际批量可用多个 --worker-index / --num-workers 并行）
CUDA_VISIBLE_DEVICES=0 python -m scripts.libero.vision_eval \
  --prompt-file scripts/libero/prompts/vision_student_v9.txt \
  --prompt-version v9 \
  --env-plan output/libero_vision/env_plan.json \
  --suites libero_object --env-limit 1 \
  --num-workers 10 --worker-index 0 \
  --gpu-index 0 --min-free-gb 1.0 \
  --save-frames --overlay-crosshair \
  --max-turns 25 --max-tool-calls 40 --max-tokens 8192 \
  --out-dir output/libero_vision

# 3) 汇总结果
python -m scripts.libero.vision_eval --aggregate \
  --prompt-version v9 --out-dir output/libero_vision \
  --parts-dir output/libero_vision/parts/v9
```

### 3.4 教师-学生提示词优化

```bash
# 生成 10 个 libero_object 任务的特权教师上下文
python -m scripts.libero.vision_teacher_context \
  --config scripts/config/libero_vision_tasks.yaml \
  --suites libero_object \
  --env-plan output/libero_vision/env_plan.json \
  --out output/libero_vision/teacher_inputs/object_tasks_privileged.json

# 基于当前学生 prompt + 学生 rollout 诊断生成新版 prompt
python -m scripts.libero.vision_teacher_optimize \
  --current-prompt scripts/libero/prompts/vision_student_v7.txt \
  --out-prompt scripts/libero/prompts/vision_student_v9.txt \
  --out-meta output/libero_vision/teacher_steps/step9.json \
  --task-context output/libero_vision/teacher_inputs/object_tasks_privileged.json \
  --parts-dir output/libero_vision/parts/v7 \
  --training-tasks <逗号分隔的10个 libero_object task_id> \
  --extra-guidance <可选额外指导文件> \
  --attach-sample-images \
  --max-turns 25 --max-tokens 24000 --temperature 0.6
```

提示词版本沿革在 `scripts/libero/prompts/`；当前推荐 `vision_student_v9.txt`。

### 3.5 视频导出与抽帧验证

`vision_export_video.py` 对已记录的动作序列进行确定性物理重放，导出双相机（agentview | eye_in_hand）视频：

```bash
python -m scripts.libero.vision_export_video \
  --result output/libero_vision/parts/v9/<part>.json \
  --out-dir output/libero_vision/videos/v9_deepseek/success_milk \
  --prefix milk_success --gpu-index 0
```

输出：
- `<prefix>__sim.mp4`：仿真时间轴（20 fps，控制步时长）；
- `<prefix>__realtime.mp4`：现实时间轴（10 fps，按记录的 LLM/tool 延迟重建：思考冻结 + 动作耗时）；
- `contact_sheet.png`、`action_contact_sheet.png`、`key_*` 关键帧、`video_meta.json`（含 recorded/replay success 校验）。

### 3.6 当前评测结果（4 组随机环境测试）

**10 个 `libero_object` 任务 × 每任务 4 个随机抽取的 demo = 40 个 episode**（`trial00`–`trial03`，`seed=20261217`）。每个 trial 使用不同 HDF5 demo 对应的初始场景布局与模型文件（随机化环境）；学生模型 DeepSeek V4.1 Flash 1214，提示词 `scripts/libero/prompts/vision_student_v9.txt`（`v9_fixed`），`--max-turns 25 --max-tokens 8192 --temperature 0.7 --reasoning-effort low`，非特权视觉观测。

- **总成功率：35/40（87.5%）**（成功/失败严格按环境 `success` 判定；失败为 4 次 `max_turns=25` + 1 次 `finished_without_success`）

| Task | Trial 1 (`trial00`) | Trial 2 (`trial01`) | Trial 3 (`trial02`) | Trial 4 (`trial03`) | 成功 |
|---|---|---|---|---|---|
| 字母汤 `alphabet_soup` | ✅ demo_13 | ✅ demo_41 | ✅ demo_28 | ✅ demo_31 | 4/4 |
| 烧烤酱 `bbq_sauce` | ✅ demo_30 | ✅ demo_00 | ✅ demo_41 | ✅ demo_24 | 4/4 |
| 黄油 `butter` | ✅ demo_42 | ✅ demo_29 | ✅ demo_43 | ✅ demo_05 | 4/4 |
| 巧克力布丁 `chocolate_pudding` | ✅ demo_43 | ✅ demo_13 | ✅ demo_04 | ✅ demo_14 | 4/4 |
| 奶油奶酪 `cream_cheese` | ✅ demo_11 | ✅ demo_48 | ✅ demo_12 | ✅ demo_34 | 4/4 |
| 番茄酱 `ketchup` | ❌ demo_37 | ✅ demo_02 | ❌ demo_13 | ❌ demo_39 | 1/4 |
| 牛奶 `milk` | ✅ demo_47 | ✅ demo_40 | ✅ demo_38 | ✅ demo_12 | 4/4 |
| 橙汁 `orange_juice` | ✅ demo_15 | ✅ demo_31 | ✅ demo_08 | ✅ demo_37 | 4/4 |
| 沙拉酱 `salad_dressing` | ❌ demo_31 | ❌ demo_07 | ✅ demo_13 | ✅ demo_23 | 2/4 |
| 番茄沙司 `tomato_sauce` | ✅ demo_18 | ✅ demo_46 | ✅ demo_05 | ✅ demo_09 | 4/4 |
| **总计** | | | | | **35/40（87.5%）** |

> 说明：Trial 1–4 对应 `output/libero_vision/parts/v9_fixed/` 中的 `trial00`–`trial03`，每个单元格中 ✅/❌ 为结果、`demo_XX` 为该次随机抽取的 LIBERO HDF5 demo 编号；同一任务的 4 次测试使用不同 demo，因此初始物体位置/场景模型文件不同。汇总文件：`output/libero_vision/summary_v9_fixed.json` / `.md`。

历史 prompt 迭代（单 demo 筛选，非正式多 trial）：v0 2/10 → v1 3/10 → v2 5/10 → v7 8/10 → v9 8/10 → `v9_fixed` 8/10；上表为 `v9_fixed` 在 4 组随机环境上的完整评测结果。

视频验证示例（本地，`output/` 被 git 忽略）：
- 成功：`output/libero_vision/showcase/clips/walkthrough_milk_t0/`（milk，`replay_success == recorded_success == true`）；
- 失败：`output/libero_vision/showcase/clips/` 下失败案例重放目录（`replay_success == recorded_success == false`）；
- 展示视频：`output/libero_vision/showcase/rua_libero_object_showcase.mp4`。

---

## 4. UR5e 工具调用 RUA（旧版示例）

`scripts/rua/env.py` 提供 Genesis 中的 UR5e + Robotiq 2F-85 抓取放置环境（5 个任务定义于 `scripts/config/tasks.yaml`，`scripts/rua/README.md` 为环境 API 说明），`scripts/agent/` 提供 DeepSeek 的函数调用闭环：

| 工具 | 说明 |
|---|---|
| `get_state()` | 任务、仿真时间、success、TCP 位姿、夹爪开度、各物体 AABB 中心/尺寸、basket 容器区域 |
| `move_to(x,y,z,yaw_deg?)` | 绝对世界坐标直线移动，保持顶抓姿态，可选偏航角 |
| `move_relative(dx,dy,dz,yaw_deg?)` | 相对 TCP 偏移移动 |
| `set_gripper("open"|"close"|0..1)` | 力控开合夹爪 |

运行批量评测（使用 DeepSeek 云端端点，需先配置 `.secrets/opencode_go.key`）：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
python -m scripts.eval.run_eval \
  --models deepseek_v4.1_flash_1214 \
  --tasks all --trials 2 --max-turns 14 \
  --gripper-mode full --reasoning-effort low
```

旧版本地 4-bar 夹爪评测记录：DeepSeek V4.1 Flash 1214 在 5 任务 ×2 trials 上 **10/10 成功**；结果与视频写入 `output/eval_full/`、`output/videos_full/`（`output/` 被 git 忽略，仅在运行环境本地保留）。

注意：该旧版接口向模型提供结构化物体 AABB/容器中心/success 状态，属于**特权状态工具**示例；LIBERO 视觉控制主线（`scripts/libero/`）不使用这些特权观测。

---

## 5. 常见问题

- **`Host key verification failed` / 网络**：下载 Genesis/数据时如遇网络受限，可使用 `HTTPS_PROXY=http://host:port` 或 `--proxy`；LIBERO 数据支持 `--endpoint` 指定 HuggingFace/镜像端点。
- **CUDA/EGL**：无显示器渲染前需安装 EGL/OpenGL 系统库并设置 `MUJOCO_GL=egl`；启动仿真前脚本会检查目标 GPU 空闲显存（`--min-free-gb`）。
- **`genesis-world` 版本**：必须为 Genesis 1.5.0；`scripts/genesis/common.py` 会把仓库内 `genesis-world/` 放到 `sys.path` 最前。
- **隐藏文件/目录**：`.gitignore` 忽略所有 `.*`（保留 `.gitignore` 本身），以及 `output/`、`datasets/`、`genesis-world/`、`models/`、`docs/`、`AGENTS.md`；`assets/` 中仅自定义 UR5e/2F85 文件跟踪，第三方可下载模型由 bootstrap 恢复（约 572 MiB）。
- **API key**：`.secrets/opencode_go.key` 或环境变量 `OPENCODE_GO_API_KEY` 二选一；不要把密钥提交到仓库。
