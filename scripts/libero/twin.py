#!/usr/bin/env python3
"""LIBERO 数字孪生 MJCF 拆件（Genesis 用）。

LIBERO 数字孪生 MJCF 拆件实现要点：

* 资产解析改为 :func:`scripts.libero.assets.resolve_asset`，支持 LIBERO 全量资产
  （stable_hope_objects / stable_scanned_objects / turbosquid_objects /
  articulated_objects / scenes / textures）以及按路径后缀精确映射，避免同名
  ``textured_vis.msh`` / ``model_vis.msh`` 冲突；
* 新增 :func:`build_fixtures_xml`：把除机器人、自由物体以外的场景内容（地板、
  墙面、桌子、背景、抽屉柜、灶台、微波炉等固定/关节物体，以及 worldbody 下的
  直接 geom）提取成一个固定基座 MJCF，保持与 LIBERO ``model_file`` 同步；
* 保留机器人 ``robot0_base`` 子树、自由物体（每个一个带 freejoint 的 MJCF），
  隐藏 group=0 碰撞几何的渲染、显式补齐 MuJoCo 默认 solref/solimp。
"""

from __future__ import annotations

import copy
import os
import uuid
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from scripts.genesis.common import ROOT
from scripts.libero.assets import (
    LIBERO_ASSETS_DIR,
    ROBOT_ASSET_DIRS,
    SCENE_TEXTURE_DIRS,
    resolve_asset,
)

#: MuJoCo 默认接触参数（必须显式写进每个 geom / joint，防止 Genesis 注入 solref=eps）
MUJOCO_DEFAULT_SOLREF = "0.02 1"
MUJOCO_DEFAULT_SOLIMP = "0.9 0.95 0.001 0.5 2"

_BODY_SUFFIX_RE = re.compile(r"^(?P<cat>.+?)_\d+_main$")


def _atomic_write_xml(root: ET.Element, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, dst)


def parse_free_object_bodies(model_xml: str) -> list[tuple[str, str]]:
    """按 XML 文档顺序返回 ``[(body_name, category), ...]``（带 free joint 的物体）。"""
    root = ET.fromstring(model_xml)
    out: list[tuple[str, str]] = []
    worldbody = root.find("worldbody")
    if worldbody is None:
        return out
    for body in worldbody.findall("body"):
        joints = list(body.findall("joint"))
        if not any((j.get("type") or "").lower() == "free" for j in joints):
            continue
        name = body.get("name")
        if not name:
            raise ValueError("free-joint body 缺少 name")
        m = _BODY_SUFFIX_RE.match(name)
        out.append((name, m.group("cat") if m else name))
    return out


def parse_model_cameras(model_xml: str) -> dict[str, dict]:
    root = ET.fromstring(model_xml)
    cams: dict[str, dict] = {}
    for cam in root.iter("camera"):
        name = cam.get("name")
        if not name:
            continue
        pos = np.array([float(x) for x in (cam.get("pos") or "0 0 0").split()], dtype=np.float64)
        quat = np.array([float(x) for x in (cam.get("quat") or "1 0 0 0").split()], dtype=np.float64)
        fovy = float(cam.get("fovy") or 45.0)
        cams[name] = {"pos": pos, "quat_wxyz": quat, "fovy": fovy}
    return cams


def _hide_collision_visuals(body: ET.Element) -> int:
    n = 0
    for geom in body.iter("geom"):
        group = geom.get("group")
        if group is not None and group != "0":
            continue
        geom.set("group", "3")
        rgba = (geom.get("rgba") or "0.5 0.5 0.5 1").split()
        if len(rgba) == 3:
            rgba.append("0")
        else:
            rgba[3] = "0"
        geom.set("rgba", " ".join(rgba))
        n += 1
    return n


def _materialize_mujoco_defaults(elem: ET.Element) -> int:
    n = 0
    for geom in elem.iter("geom"):
        if geom.get("solref") is None:
            geom.set("solref", MUJOCO_DEFAULT_SOLREF)
            n += 1
        if geom.get("solimp") is None:
            geom.set("solimp", MUJOCO_DEFAULT_SOLIMP)
            n += 1
    for joint in elem.iter("joint"):
        for attr in ("solreflimit", "solreffriction"):
            if joint.get(attr) is None:
                joint.set(attr, MUJOCO_DEFAULT_SOLREF)
                n += 1
    return n


def _collect_refs(elem: ET.Element) -> tuple[set[str], set[str]]:
    meshes: set[str] = set()
    materials: set[str] = set()
    for geom in elem.iter("geom"):
        if geom.get("mesh"):
            meshes.add(geom.get("mesh"))
        if geom.get("material"):
            materials.add(geom.get("material"))
    return meshes, materials


def _copy_assets(
    src_root: ET.Element,
    dst_root: ET.Element,
    meshes: set[str],
    materials: set[str],
    *,
    category: str | None = None,
) -> set[str]:
    """复制被引用的 material / texture / mesh 到新 MJCF，返回缺失的 mesh 名。"""
    dst_asset = ET.SubElement(dst_root, "asset")
    src_asset = src_root.find("asset")
    missing: set[str] = set()
    if src_asset is None:
        return set(meshes)

    textures_needed: set[str] = set()
    src_mats = {m.get("name"): m for m in src_asset.findall("material")}
    for mname in sorted(materials):
        mat = src_mats.get(mname)
        if mat is None:
            continue
        new_mat = copy.deepcopy(mat)
        dst_asset.append(new_mat)
        tex = new_mat.get("texture")
        if tex:
            textures_needed.add(tex)

    src_texs = {t.get("name"): t for t in src_asset.findall("texture")}
    for tname in sorted(textures_needed):
        tex = src_texs.get(tname)
        if tex is None:
            continue
        new_tex = copy.deepcopy(tex)
        f = new_tex.get("file")
        if f:
            local = resolve_asset(f, category)
            if local is not None:
                new_tex.set("file", str(local))
            else:
                # 找不到贴图时保留 builtin/flat 兜底，避免编译器报错
                new_tex.attrib.pop("file", None)
                new_tex.set("builtin", "flat")
                new_tex.set("rgb1", "0.6 0.6 0.6")
        dst_asset.append(new_tex)

    src_meshes = {m.get("name"): m for m in src_asset.findall("mesh")}
    for mesh_name in sorted(meshes):
        mesh = src_meshes.get(mesh_name)
        if mesh is None:
            missing.add(mesh_name)
            continue
        new_mesh = copy.deepcopy(mesh)
        f = new_mesh.get("file")
        local = resolve_asset(f, category) if f else None
        if local is None:
            missing.add(mesh_name)
            continue
        new_mesh.set("file", str(local))
        dst_asset.append(new_mesh)
    return missing


def _drop_geoms_with_missing_mesh(elem: ET.Element, missing: set[str]) -> int:
    if not missing:
        return 0
    n = 0
    for parent in elem.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("mesh") in missing:
                parent.remove(geom)
                n += 1
    return n


def _new_root(model_name: str, src_root: ET.Element) -> ET.Element:
    root = ET.Element("mujoco", {"model": model_name})
    compiler = src_root.find("compiler")
    attrs = {"angle": "radian", "autolimits": "true"}
    if compiler is not None:
        for k in ("angle", "autolimits"):
            if compiler.get(k):
                attrs[k] = compiler.get(k)
    ET.SubElement(root, "compiler", attrs)
    option = src_root.find("option")
    if option is not None:
        root.append(copy.deepcopy(option))
    for default in src_root.findall("default"):
        root.append(copy.deepcopy(default))
    return root


def build_robot_xml(model_xml: str, out_dir: Path, name: str = "robot") -> Path:
    src = ET.fromstring(model_xml)
    worldbody = src.find("worldbody")
    base = None
    for body in worldbody.findall("body"):
        if body.get("name") == "robot0_base":
            base = body
            break
    if base is None:
        raise ValueError("model_file 里没有 robot0_base")

    root = _new_root("libero_panda", src)
    body = copy.deepcopy(base)
    meshes, materials = _collect_refs(body)
    missing = _copy_assets(src, root, meshes, materials)
    dropped = _drop_geoms_with_missing_mesh(body, missing)
    hidden = _hide_collision_visuals(body)
    defaults = _materialize_mujoco_defaults(body)
    wb = ET.SubElement(root, "worldbody")
    wb.append(body)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"libero_{name}.xml"
    _atomic_write_xml(root, dst)
    return dst


def object_id_from_body(body_name: str) -> str:
    """``akita_black_bowl_1_main`` -> ``akita_black_bowl_1``（唯一实例 id）。"""
    return body_name[:-5] if body_name.endswith("_main") else body_name


def build_object_xml(
    model_xml: str,
    body_name: str,
    category: str,
    out_dir: Path,
    object_id: str | None = None,
) -> Path:
    src = ET.fromstring(model_xml)
    worldbody = src.find("worldbody")
    target = None
    for body in worldbody.findall("body"):
        if body.get("name") == body_name:
            target = body
            break
    if target is None:
        raise ValueError(f"model_file 里没有 {body_name}")

    object_id = object_id or object_id_from_body(body_name)
    root = _new_root(f"libero_{object_id}", src)
    body = copy.deepcopy(target)
    meshes, materials = _collect_refs(body)
    missing = _copy_assets(src, root, meshes, materials, category=category)
    dropped = _drop_geoms_with_missing_mesh(body, missing)
    hidden = _hide_collision_visuals(body)
    defaults = _materialize_mujoco_defaults(body)
    wb = ET.SubElement(root, "worldbody")
    wb.append(body)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"libero_{object_id}.xml"
    _atomic_write_xml(root, dst)
    return dst


def build_fixtures_xml(model_xml: str, out_dir: Path, body_pairs: list[tuple[str, str]] | None = None) -> Path:
    """提取场景中除机器人/自由物体之外的固定几何与关节物体（地板、墙、桌、柜子等）。"""
    src = ET.fromstring(model_xml)
    worldbody = src.find("worldbody")
    if worldbody is None:
        raise ValueError("model_file 没有 worldbody")
    free_names = {b for b, _ in (body_pairs or parse_free_object_bodies(model_xml))}

    root = _new_root("libero_scene", src)
    wb_new = ET.SubElement(root, "worldbody")

    # worldbody 下的直接 geom（地板 / 墙 / 背景等）集中放入 scene_static body
    direct_geoms = [copy.deepcopy(g) for g in worldbody.findall("geom")]
    if direct_geoms:
        static_body = ET.SubElement(wb_new, "body", {"name": "scene_static", "pos": "0 0 0"})
        for g in direct_geoms:
            static_body.append(g)

    fixed_bodies = []
    for body in worldbody.findall("body"):
        name = body.get("name")
        if name == "robot0_base" or name in free_names:
            continue
        # 跳过任何带 free joint 的 body
        if any((j.get("type") or "").lower() == "free" for j in body.iter("joint")):
            continue
        fixed_bodies.append(copy.deepcopy(body))
    for b in fixed_bodies:
        wb_new.append(b)

    # 收集所有被引用资产
    meshes: set[str] = set()
    materials: set[str] = set()
    for child in wb_new:
        m, mat = _collect_refs(child)
        meshes |= m
        materials |= mat
    # 注意：如果 fixture 里引用了某个 material 定义在 root asset，复制时只复制被引用的
    missing = _copy_assets(src, root, meshes, materials)
    dropped = _drop_geoms_with_missing_mesh(wb_new, missing)
    hidden = _hide_collision_visuals(wb_new)
    defaults = _materialize_mujoco_defaults(wb_new)

    # 保留可能有用的 sites/defaults 等；不复制 actuator/equality（本任务静态背景）
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "libero_scene_fixtures.xml"
    _atomic_write_xml(root, dst)
    return dst


def build_twin(
    model_xml: str,
    out_dir: Path,
    body_pairs: list[tuple[str, str]],
) -> tuple[Path, Path, dict[str, Path]]:
    robot_xml = build_robot_xml(model_xml, out_dir)
    fixtures_xml = build_fixtures_xml(model_xml, out_dir, body_pairs)
    obj_xml = {
        object_id_from_body(body): build_object_xml(
            model_xml, body, cat, out_dir, object_id=object_id_from_body(body)
        )
        for body, cat in body_pairs
    }
    return robot_xml, fixtures_xml, obj_xml
