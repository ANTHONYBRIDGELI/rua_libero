#!/usr/bin/env python3
"""把 LIBERO 物体 MJCF 改造成 Genesis 1.5.0 可用的 MJCF。

需要打的补丁
============

1. **自由关节**:LIBERO 的物体 MJCF 里,``<worldbody>`` 下的最外层 ``<body>``
   没有关节,物体是靠 BDDL 生成器额外注入 free joint 的。Genesis 不会注入,
   所以必须自己给最外层 body 加 ``<freejoint/>``。
   (注:Genesis 1.5.0 的 ``gs.morphs.MJCF`` **没有** ``fixed`` 这个参数,
   传 ``fixed=False`` 会直接报 ``TypeError``;想要"固定物体"应该改用
   ``gs.morphs.MJCF`` 之外的方式,或者干脆不给它 freejoint。)
2. **网格换成带纹理的 .obj**:原始 XML 引用的是 ``visual/<name>_vis.msh``
   (MuJoCo 二进制网格,几何正确但没有可直接使用的纹理路径),同目录下却有
   带 UV + 贴图的 ``textured.obj``。把 mesh 的 ``file`` 换成 ``.obj``,
   **保留 XML 里原有的 ``scale``**(cm 级的物体是 0.01,basket 是米级 1.0)。
3. **命名冲突**:``object`` / ``textured_vis`` / ``tex-textured`` / ``textured``
   这些名字在所有物体里都一样,统一加上类别前缀。
4. **网格姿态对齐**:``.obj`` 与 ``.msh`` 是同一份几何(顶点数完全相同),
   但**坐标轴朝向不同**(例如 alphabet_soup 的罐体在 .obj 里沿 y 轴、在 .msh
   里沿 z 轴)。物体的 qpos 是按 ``.msh`` 那一套坐标系记录的,所以必须把
   ``.obj`` 旋回 ``.msh`` 的朝向,否则罐子会躺着而不是立着。本模块用
   "24 种带符号轴置换 + 包围盒匹配"自动求这个刚体变换。
5. **隐藏 group=0 的碰撞盒**:LIBERO 用半透明盒子(group 0)当碰撞体,
   渲染时必须隐藏(旧流程 ``hide_group0_geoms`` 就是干这个的)。

产物写在 ``output/.genesis_cache/mjcf/<category>.xml``。
"""

from __future__ import annotations

import itertools
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .common import OBJECTS_DIR, ROOT

#: 补丁后的 MJCF 缓存目录
MJCF_CACHE_DIR = ROOT / "output" / ".genesis_cache" / "mjcf"
#: 网格对齐参数缓存
ALIGN_CACHE = ROOT / "output" / ".genesis_cache" / "mesh_alignment.json"

#: 需要做"最外层 body 加 freejoint"的物体 XML 结构关键词
_OUTER_BODY_XPATH = "./worldbody/body"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _proper_rotations() -> list[np.ndarray]:
    """24 个行列式为 +1 的带符号轴置换矩阵。"""
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, p in enumerate(perm):
                M[i, p] = signs[i]
            if abs(np.linalg.det(M) - 1.0) < 1e-9:
                rots.append(M)
    return rots


_ROTATIONS = _proper_rotations()


def _pick_texture_mesh(category: str, obj_dir: Path) -> Path | None:
    """挑选该物体的"带纹理网格"文件。

    优先 ``textured.obj``;没有则用 ``<category>.obj``;再没有返回 None
    (调用方会退回使用 .msh)。
    """
    for cand in ("textured.obj", f"{category}.obj"):
        p = obj_dir / cand
        if p.is_file():
            return p
    return None


def _compile_msh_bbox(category: str, obj_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """用 MuJoCo 编译原始物体 XML,取 ``.msh`` 网格(已含 XML scale)的包围盒。

    返回 ``(min_xyz, max_xyz)``,单位米;编译失败返回 None。
    """
    import mujoco

    src = obj_dir / f"{category}.xml"
    if not src.is_file():
        return None
    txt = src.read_text(encoding="utf-8")
    for tex in ("texture_map.png", "texture.png"):
        p = obj_dir / tex
        if p.is_file():
            txt = txt.replace(f'file="{tex}"', f'file="{p}"')
    # 临时文件必须放在物体目录里,否则 .msh 的相对路径会失效
    tmp = obj_dir / f"_tmp_mjcf_probe_{category}.xml"
    try:
        tmp.write_text(txt, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(tmp))
    except Exception:
        return None
    finally:
        tmp.unlink(missing_ok=True)

    if model.nmesh == 0:
        return None
    adr = model.mesh_vertadr[0]
    num = model.mesh_vertnum[0]
    verts = model.mesh_vert[adr : adr + num]
    return verts.min(0).astype(float), verts.max(0).astype(float)


def _obj_bbox(path: Path, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """读取 ``.obj`` 包围盒并乘上 XML 里的 scale(米)。"""
    import trimesh

    mesh = trimesh.load(str(path), process=False, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=float) * scale
    return verts.min(0), verts.max(0)


def _collision_bbox_from_xml(category: str, obj_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """从原始物体 XML 的 group=0 box 碰撞体求并集 AABB。

    这是视觉网格应该对齐的**物理真值**。LIBERO 的碰撞盒在物体 body 局部系里，
    和源 ``states`` 的物体 qpos 使用同一套坐标；而 ``visual/*.msh`` 的坐标轴
    可能和碰撞盒不一致（ketchup 就是典型：.msh 长轴沿 z，碰撞盒长轴沿 y）。
    旧逻辑对齐 .msh，导致视觉瓶体侧躺、碰撞体直立，夹爪“隔空抓取”。
    """
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    src = obj_dir / f"{category}.xml"
    if not src.is_file():
        return None
    root = ET.parse(src).getroot()
    corners_all = []
    for geom in root.iter("geom"):
        if geom.get("group") != "0":
            continue
        if (geom.get("type") or "box") != "box":
            continue
        pos = np.array([float(x) for x in (geom.get("pos") or "0 0 0").split()], dtype=float)
        quat = np.array([float(x) for x in (geom.get("quat") or "1 0 0 0").split()], dtype=float)
        size = np.array([float(x) for x in (geom.get("size") or "0 0 0").split()], dtype=float)
        # XML/MuJoCo 四元数是 wxyz；scipy 用 xyzw
        R = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        corners_all.append((signs * size) @ R.T + pos)
    if not corners_all:
        return None
    pts = np.concatenate(corners_all, axis=0)
    return pts.min(0), pts.max(0)


def compute_mesh_alignment(category: str, force: bool = False) -> dict:
    """求 ``.obj`` -> **碰撞盒** 的刚体变换(旋转 R + 平移 t)。

    关键修正：目标不是 ``visual/*.msh``，而是原始 XML 里 group=0 的 box 碰撞体。
    LIBERO 的源 ``states`` 物体 qpos 和碰撞盒在同一套坐标里；``.msh`` 的坐标轴
    可能和碰撞盒差 90°（ketchup 的 .msh 长轴沿 z，碰撞盒长轴沿 y）。如果按
    .msh 对齐，视觉瓶体就会侧躺，而碰撞体直立，夹爪会“隔空抓取”。

    * 旋转：在 24 种带符号轴置换中，选使视觉 OBJ 包围盒最匹配碰撞盒并集的；
    * 平移：对齐两个包围盒中心；
    * 如果 XML 没有 box 碰撞体，才回退到旧的 .msh 包围盒。

    结果缓存到 ``output/.genesis_cache/mesh_alignment.json``。
    """
    if not force and ALIGN_CACHE.is_file():
        with ALIGN_CACHE.open("r", encoding="utf-8") as fp:
            cached = json.load(fp)
        if category in cached and cached[category].get("source") == "collision_boxes":
            return cached[category]

    obj_dir = OBJECTS_DIR / category
    obj_mesh = _pick_texture_mesh(category, obj_dir)
    result = {"rot": np.eye(3).tolist(), "trans": [0.0, 0.0, 0.0], "residual": None, "source": "none"}
    if obj_mesh is None:
        result["source"] = "obj"
    else:
        # 从原始 XML 读 mesh 的 scale
        tree = ET.parse(obj_dir / f"{category}.xml")
        scale = np.ones(3)
        for m in tree.getroot().iter("mesh"):
            sc = m.get("scale")
            if sc:
                scale = np.array([float(x) for x in sc.split()], dtype=float)
            break

        target = _collision_bbox_from_xml(category, obj_dir)
        source = "collision_boxes"
        if target is None:
            target = _compile_msh_bbox(category, obj_dir)
            source = "msh"
        o_min, o_max = _obj_bbox(obj_mesh, scale)
        if target is None:
            result.update(source="obj", residual=None)
        else:
            m_min, m_max = target
            best = None
            for R in _ROTATIONS:
                corners = np.array(
                    [[x, y, z] for x in (o_min[0], o_max[0])
                     for y in (o_min[1], o_max[1]) for z in (o_min[2], o_max[2])]
                )
                rc = corners @ R.T
                r_min, r_max = rc.min(0), rc.max(0)
                resid = float(np.abs(r_min - m_min).sum() + np.abs(r_max - m_max).sum())
                if best is None or resid < best[0]:
                    best = (resid, R, r_min, r_max)
            resid, R, r_min, r_max = best
            # 即使残差较大也使用最优旋转；视觉/碰撞的尺寸差通常只是扫描网格差异，
            # 不能因为残差大就退回 R=I（那正是 ketchup 侧躺的原因）。
            t = 0.5 * (m_min + m_max) - 0.5 * (r_min + r_max)
            result.update(rot=R.tolist(), trans=t.tolist(), residual=resid, source=source)

    MJCF_CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if ALIGN_CACHE.is_file():
        with ALIGN_CACHE.open("r", encoding="utf-8") as fp:
            cache = json.load(fp)
    cache[category] = result
    with ALIGN_CACHE.open("w", encoding="utf-8") as fp:
        json.dump(cache, fp, indent=2)
    return result


# ---------------------------------------------------------------------------
# MJCF 补丁
# ---------------------------------------------------------------------------
def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    from .common import matrix_to_quat_wxyz

    return matrix_to_quat_wxyz(R)


def patch_object_mjcf(
    category: str,
    output_dir: str | Path = MJCF_CACHE_DIR,
    use_obj_mesh: bool = True,
    hide_collision_boxes: bool = True,
) -> Path:
    """生成补丁后的物体 MJCF,返回文件路径。"""
    obj_dir = OBJECTS_DIR / category
    src = obj_dir / f"{category}.xml"
    if not src.is_file():
        raise FileNotFoundError(f"物体 MJCF 不存在: {src}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{category}.xml"

    tree = ET.parse(src)
    root = tree.getroot()
    root.set("model", f"{category}_genesis")

    # ---- 1) asset:改名 + 换网格 + 绝对路径 ----
    asset = root.find("asset")
    if asset is not None:
        for tex in asset.findall("texture"):
            name = tex.get("name") or ""
            tex.set("name", name.replace("tex-textured", f"tex-{category}"))
            f = tex.get("file")
            if f and not Path(f).is_absolute():
                cand = obj_dir / Path(f).name
                if cand.is_file():
                    tex.set("file", str(cand))
        for mat in asset.findall("material"):
            name = mat.get("name") or ""
            if name == "textured":
                mat.set("name", f"{category}_mat")
            if mat.get("texture") == "tex-textured":
                mat.set("texture", f"tex-{category}")
        for mesh in asset.findall("mesh"):
            name = mesh.get("name") or ""
            if name == "textured_vis":
                mesh.set("name", f"{category}_vis")
            file_attr = mesh.get("file") or ""
            if use_obj_mesh and file_attr.endswith(".msh"):
                obj_mesh = _pick_texture_mesh(category, obj_dir)
                if obj_mesh is not None:
                    # 关键:保留 XML 里的 scale(只换文件,不换缩放)
                    mesh.set("file", str(obj_mesh))
            if mesh.get("name") == f"{category}_vis" and mesh.get("file", "").endswith(".obj"):
                align = compute_mesh_alignment(category)
                mesh.set("_align", json.dumps(align))  # 临时携带,稍后转成 geom 的 pos/quat

    # ---- 2) 修正 geom / site 对 asset 的引用(改名之后) ----
    for elem in root.iter():
        if elem.get("mesh") == "textured_vis":
            elem.set("mesh", f"{category}_vis")
        if elem.get("material") == "textured":
            elem.set("material", f"{category}_mat")
        if elem.get("texture") == "tex-textured":
            elem.set("texture", f"tex-{category}")

    # ---- 2) worldbody:最外层 body 加 freejoint;内部 body/geom/site 改名 ----
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{src} 缺少 <worldbody>")
    outer = worldbody.find("body")
    if outer is None:
        raise ValueError(f"{src} 的 <worldbody> 下没有 <body>")
    # 最外层 body 必须是 free joint 的载体(Genesis 要求 free joint 在根 body 上)
    if outer.find("freejoint") is None and outer.find("joint") is None:
        fj = ET.Element("freejoint")
        outer.insert(0, fj)

    for body in worldbody.iter("body"):
        if body.get("name") == "object":
            body.set("name", f"{category}_body")
    for site in worldbody.iter("site"):
        name = site.get("name")
        if name:
            site.set("name", f"{category}_{name}")

    # ---- 3) geom:mesh 用对齐后的 pos/quat;group0 碰撞盒隐藏 ----
    align = compute_mesh_alignment(category)
    R = np.array(align["rot"], dtype=float)
    t = np.array(align["trans"], dtype=float)
    quat = _mat_to_quat_wxyz(R)

    for geom in worldbody.iter("geom"):
        mesh_name = geom.get("mesh")
        if mesh_name == f"{category}_vis" and align.get("source") == "obj":
            # 把 .obj 旋回 .msh 的坐标系
            geom.set("quat", " ".join(f"{v:.9g}" for v in quat))
            geom.set("pos", " ".join(f"{v:.9g}" for v in t))
        if hide_collision_boxes and geom.get("group") == "0":
            rgba = (geom.get("rgba") or "0.8 0.8 0.8 0.3").split()
            if len(rgba) == 3:
                rgba = rgba + ["0"]
            elif len(rgba) == 4:
                rgba[3] = "0"
            geom.set("rgba", " ".join(rgba))

    # 去掉临时属性
    for mesh in root.iter("mesh"):
        mesh.attrib.pop("_align", None)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def patch_all_objects(categories, output_dir: str | Path = MJCF_CACHE_DIR, **kw) -> dict[str, Path]:
    """批量打补丁,返回 ``{category: patched_xml_path}``。"""
    out = {}
    for c in categories:
        out[c] = patch_object_mjcf(c, output_dir=output_dir, **kw)
    return out


def copy_mesh_assets(categories) -> None:
    """把 ``.obj`` 及其 ``.mtl`` / 贴图复制到缓存目录(可选,用于打包)。

    默认不打补丁时用绝对路径引用原文件,不需要复制;这里保留接口以便将来
    把缓存目录打包成可分发的 scene 目录。
    """
    for c in categories:
        obj_dir = OBJECTS_DIR / c
        m = _pick_texture_mesh(c, obj_dir)
        if m is None:
            continue
        dst = MJCF_CACHE_DIR / f"{c}_{m.name}"
        shutil.copy2(m, dst)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="为 LIBERO 物体 MJCF 打 Genesis 补丁")
    ap.add_argument("categories", nargs="*", default=None)
    ap.add_argument("--output-dir", default=str(MJCF_CACHE_DIR))
    ap.add_argument("--use-msh", action="store_true", help="不使用 .obj,直接用原始 .msh")
    args = ap.parse_args()

    cats = args.categories or sorted(p.name for p in OBJECTS_DIR.iterdir() if p.is_dir())
    for c in cats:
        p = patch_object_mjcf(c, output_dir=args.output_dir, use_obj_mesh=not args.use_msh)
        align = compute_mesh_alignment(c)
        print(f"{c}: {p}  (mesh={align['source']}, residual={align['residual']})")
