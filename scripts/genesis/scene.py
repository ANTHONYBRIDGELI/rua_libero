#!/usr/bin/env python3
"""Genesis 场景搭建:UR5e + 2F-85、地面、LIBERO 物体、两路相机。

场景与原始 LIBERO(MuJoCo)的对应关系
====================================

* **地面**:LIBERO 的 ``libero_object`` 任务属于 ``Libero_Floor_Manipulation``,
  物体直接放在地板上(z=0),机器人基座也坐在地板上。原始 model_file 里只有
  ``<geom name="floor" type="plane"/>``,**没有桌子**。所以这里默认建平面,
  需要"桌面"时把配置里的 ``scene.ground.type`` 改成 ``box`` 即可。
* **机器人**:UR5e 基座放在 ``(-0.6, 0, 0)``——与 LIBERO 的 Panda 基座
  (``robot0_base pos="-0.6 0 0"``)完全一致,保证可达域与原任务相同。
* **物体**:每个物体是一个独立的 Genesis entity(带 free joint),
  逐帧用 ``set_pos`` / ``set_quat`` 摆到 LIBERO 记录的世界位姿上。
  **LIBERO/MuJoCo 的 free joint qpos 里四元数已经是 ``wxyz``**
  (``states`` 布局为 ``[x,y,z,qw,qx,qy,qz]``),与 Genesis 的 ``wxyz``
  约定一致,因此 :func:`set_object_pose` **直接使用,不做 xyzw→wxyz 交换**。
  (历史 bug:旧代码误当成 xyzw 又调用了 ``quat_xyzw_to_wxyz``,
  导致所有物体/篮子朝向被额外转 90°、篮子侧躺。)
* **相机**:场景相机位姿直接取自 LIBERO model_file 里的 ``<camera name="agentview">``;
  腕部相机挂在 UR5e 的 ``base_robotiq_2f85`` link 上,相对位姿沿用 LIBERO
  ``robot0_eye_in_hand`` 相对 Panda 手爪的位姿。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import mjcf_patch
from .common import (
    OBJECTS_DIR,
    ROBOT_XML,
    T_from_pos_quat,
    import_genesis,
    matrix_to_quat_wxyz,
)


@dataclass
class SceneBundle:
    """一次场景搭建的产物句柄。"""

    gs: object
    scene: object
    robot: object
    objects: dict = field(default_factory=dict)      # category -> entity
    cameras: dict = field(default_factory=dict)      # 逻辑名 -> Camera
    tcp_link: object = None
    wrist_link: object = None
    robot_base_T: np.ndarray = None                  # UR5e 基座在世界系的位姿


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _morph_obj_texture(gs):
    """Genesis 的默认表面(带纹理)。"""
    return gs.surfaces.Default()


def build_scene(
    cfg: dict,
    object_categories: list[str],
    n_envs: 1,
    gravity_zero: bool = True,
    initial_object_poses: dict | None = None,
    log=print,
) -> SceneBundle:
    """按配置搭建 Genesis 场景。

    参数
    ----
    cfg: ``scripts/config/genesis.yaml`` 解析出来的 dict
    object_categories: 需要加载的物体类别列表
    n_envs: 并行环境数(1 = 单环境调试)
    gravity_zero: 是否把重力置 0(回放时避免物理漂移)
    initial_object_poses: ``{category: (pos, quat_wxyz)}``,物体在 build 时的初始位姿。
        注意 ``quat_wxyz`` 直接来自 HDF5 ``states``(MuJoCo qpos 即 wxyz),
        **不要**再做 xyzw→wxyz 交换。
        不给的话所有物体会叠在原点,Genesis 会在 build 后报"初始状态非法"
        (候选接触点过多)的警告。
    """
    gs = import_genesis()
    if not getattr(gs, "_initialized", False):
        # 已经初始化过就直接复用(方便脚本里先手动 init 再建场景)
        gs.init(backend=gs.gpu if cfg.get("gpu", {}).get("backend", "gpu") == "gpu" else gs.cpu)

    sim_cfg = cfg.get("scene", {}).get("sim", {})
    vis_cfg = cfg.get("scene", {}).get("vis", {})
    vis_kwargs = {"split_envs": True}
    if "ambient_light" in vis_cfg:
        vis_kwargs["ambient_light"] = tuple(vis_cfg["ambient_light"])
    if "background_color" in vis_cfg:
        vis_kwargs["background_color"] = tuple(vis_cfg["background_color"])
    if "shadow" in vis_cfg:
        vis_kwargs["shadow"] = bool(vis_cfg["shadow"])
    if "lights" in vis_cfg:
        from genesis.options.vis import DirectionalLight

        vis_kwargs["lights"] = [
            DirectionalLight(
                dir=tuple(l["dir"]),
                color=tuple(l.get("color", [1.0, 1.0, 1.0])),
                intensity=float(l.get("intensity", 1.0)),
            )
            for l in vis_cfg["lights"]
        ]

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=sim_cfg.get("dt", 0.005),
            substeps=sim_cfg.get("substeps", 2),
            gravity=(0.0, 0.0, 0.0) if gravity_zero else tuple(cfg["scene"]["gravity"]),
        ),
        rigid_options=gs.options.RigidOptions(
            iterations=sim_cfg.get("iterations", 10),
        ),
        vis_options=gs.options.VisOptions(**vis_kwargs),
        show_viewer=False,
    )

    # ---------------- 地面 ----------------
    ground_cfg = cfg["scene"]["ground"]
    if ground_cfg.get("type", "plane") == "box":
        sx, sy = ground_cfg.get("size", [1.0, 1.0])
        h = ground_cfg.get("height", 0.05)
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(sx, sy, h),
                pos=(0.0, 0.0, ground_cfg.get("z", 0.0) - h),
            ),
            surface=gs.surfaces.Default(color=tuple(ground_cfg.get("color", [0.8, 0.8, 0.8, 1.0]))),
        )
    else:
        sx, sy = ground_cfg.get("size", [3.0, 3.0])
        scene.add_entity(
            morph=gs.morphs.Plane(
                pos=(0.0, 0.0, ground_cfg.get("z", 0.0)),
                plane_size=(sx, sy),
            ),
            surface=gs.surfaces.Default(color=tuple(ground_cfg.get("color", [0.8, 0.8, 0.8, 1.0]))),
        )

    # ---------------- 机器人 ----------------
    robot_cfg = cfg["scene"]["robot"]
    base_pos = np.array(robot_cfg["base_pos"], dtype=np.float64)
    base_pos = base_pos + np.array([0.0, 0.0, float(robot_cfg.get("base_z_offset", 0.0))])
    base_quat = np.array(robot_cfg.get("base_quat_wxyz", [1, 0, 0, 0]), dtype=np.float64)

    # 允许通过配置切换机器人 MJCF：默认仍是设计好的简化 UR5e+2F85；
    # 检查抓取物理时可用 assets/ur5e_2f85/robot_full.xml（完整 4-bar 连杆）。
    robot_xml = Path(cfg.get("paths", {}).get("robot_xml", ROBOT_XML))
    if not robot_xml.is_absolute():
        from .common import ROOT

        robot_xml = ROOT / robot_xml
    robot_morph = gs.morphs.MJCF(
        file=str(robot_xml),
        pos=tuple(base_pos),
        quat=tuple(base_quat),
        # 注意:MJCF morph 没有 merge_fixed_links 选项(只有 URDF 有),
        # 而 Genesis 的 MJCF 解析器默认就**不**合并 fixed link,
        # 所以 tcp / base_robotiq_2f85 这些 body 都会保留成独立的 link。
    )
    robot = scene.add_entity(morph=robot_morph)

    # ---------------- 物体 ----------------
    objects: dict = {}
    patch_dir = cfg.get("paths", {}).get("mjcf_cache", mjcf_patch.MJCF_CACHE_DIR)
    initial_object_poses = initial_object_poses or {}
    for cat in object_categories:
        xml_path = mjcf_patch.patch_object_mjcf(cat, output_dir=patch_dir)
        pose = initial_object_poses.get(cat)
        morph_kw = {}
        if pose is not None:
            pos, quat_wxyz = pose
            # 物体的根 body 带 freejoint,pos/quat 会作用在浮动基座上。
            # HDF5 states 里的自由关节四元数是 MuJoCo 的 wxyz,与 Genesis 一致,
            # 直接传入(历史 bug:曾误当 xyzw 再交换,导致物体/篮子转向 90°)。
            morph_kw["pos"] = tuple(np.asarray(pos, dtype=np.float64).reshape(3))
            morph_kw["quat"] = tuple(np.asarray(quat_wxyz, dtype=np.float64).reshape(4))
        morph = gs.morphs.MJCF(file=str(xml_path), **morph_kw)
        objects[cat] = scene.add_entity(morph=morph)

    # ---------------- 相机 ----------------
    cameras = _add_cameras(gs, scene, cfg, robot, log=log)

    scene.build(n_envs=n_envs)

    # 精确位姿必须在 build 之后设置(相机未 build 时 set_pose 会失败)
    _configure_camera_poses(cameras, cfg)

    bundle = SceneBundle(
        gs=gs,
        scene=scene,
        robot=robot,
        objects=objects,
        cameras=cameras,
        tcp_link=robot.get_link("tcp"),
        wrist_link=robot.get_link(cfg["cameras"]["wrist"].get("attach_link", "base_robotiq_2f85")),
        robot_base_T=T_from_pos_quat(base_pos, base_quat),
    )
    log(
        f"[scene] 机器人 DOF={robot.n_dofs} link={robot.n_links};"
        f"物体={list(objects)};相机={list(cameras)};n_envs={n_envs}"
    )
    return bundle


def _add_cameras(gs, scene, cfg, robot, log=print):
    """创建两路相机(位姿在 build 之后再精确设置)。

    * ``agentview``:世界系固定相机,位姿取自 LIBERO model_file;
    * ``wrist``:挂在 UR5e 夹爪 link 上,相对位姿沿用 LIBERO 腕部相机。

    注意 ``Camera.fov`` 是只读属性,必须在 ``add_camera`` 时指定。
    """
    cams = {}
    cam_cfg = cfg["cameras"]

    av = cam_cfg["agentview"]
    cams["agentview"] = scene.add_camera(
        res=tuple(av.get("res", (512, 512))),
        pos=tuple(av["pos"]),
        lookat=(0.0, 0.0, 0.0),
        fov=float(av.get("fovy", 45.0)),
    )

    wr = cam_cfg["wrist"]
    cams["wrist"] = scene.add_camera(
        res=tuple(wr.get("res", (512, 512))),
        pos=(0.0, 0.0, 0.0),
        lookat=(0.0, 0.0, 0.0),
        fov=float(wr.get("fovy", 75.0)),
    )
    link = robot.get_link(wr.get("attach_link", "base_robotiq_2f85"))
    offset_T = T_from_pos_quat(wr["pos"], wr["quat_wxyz"])
    cams["wrist"].attach(link, offset_T)

    # 可选：固定侧视相机，用于近距离检查 pad-物体接触（不参与训练/录制）
    for name in ("side", "front"):
        extra = cam_cfg.get(name)
        if extra:
            cams[name] = scene.add_camera(
                res=tuple(extra.get("res", (512, 512))),
                pos=tuple(extra["pos"]),
                lookat=tuple(extra.get("lookat", (0.0, 0.0, 0.0))),
                fov=float(extra.get("fovy", 35.0)),
            )
    return cams


def _configure_camera_poses(cameras: dict, cfg: dict) -> None:
    """build 之后设置相机的精确位姿。

    Genesis 的相机坐标系与 OpenGL / MuJoCo 一致:
    局部 +z 指向相机背后,局部 +y 向上,视线方向是局��� -z。
    所以可以直接用 LIBERO model_file 里的 ``pos`` + ``quat(wxyz)`` 构造 4x4。
    """
    av = cfg["cameras"]["agentview"]
    cameras["agentview"].set_pose(transform=T_from_pos_quat(av["pos"], av["quat_wxyz"]))


# ---------------------------------------------------------------------------
# 位姿设置
# ---------------------------------------------------------------------------
def set_object_pose(entity, pos, quat_wxyz, envs_idx=None) -> None:
    """把物体摆到世界位姿。

    参数
    ----
    pos: (3,) 世界位置(米)
    quat_wxyz: (4,) **wxyz** 四元数,直接来自 HDF5 ``states``
        (MuJoCo/MuJoCo-Warp free joint qpos 布局为 ``[x,y,z,qw,qx,qy,qz]``)。

    Genesis 的 ``set_quat`` 同样使用 wxyz,所以这里**直接使用,不做任何交换**。
    """
    entity.set_pos(np.asarray(pos, dtype=np.float64), envs_idx=envs_idx, zero_velocity=True)
    entity.set_quat(np.asarray(quat_wxyz, dtype=np.float64), envs_idx=envs_idx, zero_velocity=True)


def set_object_poses(entities: dict, categories: list[str], states_row: np.ndarray, task, envs_idx=None):
    """按 ``states`` 的一行摆放所有物体。

    ``states_row`` 的布局见 :mod:`scripts.genesis.task_spec`。
    """
    for i, cat in enumerate(categories):
        obj = next((o for o in task.objects if o.category == cat), None)
        if obj is None:
            continue
        qpos = states_row[obj.qpos_start : obj.qpos_end]
        if qpos.size < 7:
            continue
        set_object_pose(entities[cat], qpos[:3], qpos[3:7], envs_idx=envs_idx)


def render_rgb(camera, flip_vertical: bool = False, **kwargs):
    """渲染 RGB,并按需上下翻转。

    实测结论(见 ``output/debug/genesis_replay/report.md``):
    * Genesis 的 ``camera.render()`` 返回的数组 **row0 在顶部(已是正立)**,
      与 ``mujoco.Renderer.render()`` 一致;
    * 只有 HDF5 里存的 LIBERO 原始图像是 OpenGL 约定(``macros_image_convention
      == 'opengl'``),相对正立画面上下颠倒。

    因此默认 **不翻转** Genesis 渲染结果;原始存图在写对比图时单独用
    ``np.flipud`` 翻正(与 ``decode_libero_hdf5.py`` 的 ``FLIP_TOP_BOTTOM`` 一致)。
    ``flip_vertical=True`` 仅保留给需要和"原始存图裸数据"逐像素比较的旧路径。
    """
    out = camera.render(**kwargs)
    rgb = np.asarray(out[0])
    if flip_vertical:
        rgb = np.flip(rgb, axis=0)
    return rgb
