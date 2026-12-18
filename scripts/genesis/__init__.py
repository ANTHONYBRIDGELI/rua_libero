"""Genesis 重录工具包。

模块划分::

    common      路径 / Genesis 导入 / YAML 配置 / GPU 显存检查 / 四元数工具
    task_spec   HDF5 model_file 解析 -> task_info.json,以及任务元数据读取
    mjcf_patch  LIBERO 物体 MJCF -> Genesis 兼容 MJCF(自由关节/网格/命名/姿态)
    scene       Genesis 场景搭建(机器人 / 地面 / 物体 / 两路相机)
    ik_bridge   Panda EE 目标 -> UR5e 关节角(CPU 精确 IK + GPU 批量 IK)
    replay_demo 单 demo 回放 + 图像对齐对比 + report.md
    record_batch 批量录制(n_envs, GPU IK, npz 输出)
"""

from __future__ import annotations

__all__ = ["common", "task_spec", "mjcf_patch", "scene", "ik_bridge", "replay_demo", "record_batch"]
