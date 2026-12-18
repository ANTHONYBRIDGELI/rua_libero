#!/usr/bin/env python3
"""LIBERO 资产映射与参考 MJCF 构建。

本模块把 LIBERO HDF5 ``model_file`` 中记录的外部资源路径（robosuite / chiliocosm
原始绝对路径）解析到当前仓库的本地资产：

* 机器人 / 夹爪网格 -> ``assets/libero_source_assets/{panda,gripper}``
* LIBERO 物体、场景、关节物体、贴图 -> ``assets/libero_assets``
* 旧版 LIBERO-Object 物体 -> ``assets/objects``

同时提供：
* :func:`build_reference_mjcf` —— 生成一份所有资源路径都已本地化、可被 MuJoCo
  编译的完整 MJCF（用于相机 FK、状态切片解析、参考渲染与对比）；
* :func:`resolve_asset` —— 供数字孪生拆件复用的路径解析函数。
"""

from __future__ import annotations

import os
import posixpath
import uuid
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from scripts.genesis.common import ROOT

LIBERO_ASSETS_DIR = ROOT / "assets" / "libero_assets"
LIBERO_SOURCE_DIR = ROOT / "assets" / "libero_source_assets"
LIBERO_BDDL_DIR = ROOT / "assets" / "libero_bddl"
OLD_OBJECTS_DIR = ROOT / "assets" / "objects"

ROBOT_ASSET_DIRS = (
    LIBERO_SOURCE_DIR / "panda",
    LIBERO_SOURCE_DIR / "gripper",
)
SCENE_TEXTURE_DIRS = (
    LIBERO_ASSETS_DIR / "textures",
    LIBERO_SOURCE_DIR / "textures",
)

_ALL_ROOTS = (LIBERO_ASSETS_DIR, LIBERO_SOURCE_DIR, OLD_OBJECTS_DIR)


@lru_cache(maxsize=None)
def _basename_index(root_str: str) -> dict[str, tuple[str, ...]]:
    root = Path(root_str)
    out: dict[str, list[str]] = {}
    if not root.is_dir():
        return {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out.setdefault(p.name, []).append(str(p))
    return {k: tuple(v) for k, v in out.items()}


def resolve_asset(file_attr: str | None, category: str | None = None) -> Path | None:
    """把 model_file 中的一个 asset 文件路径解析到本地真实文件。"""
    if not file_attr:
        return None
    p = str(file_attr).replace("\\", "/").strip()
    if not p:
        return None

    # 1) 路径里带 /assets/ 时优先按相对路径直接映射到 assets/libero_assets 等本地目录
    if "/assets/" in p:
        suffix = posixpath.normpath(p.split("/assets/", 1)[1])
        if suffix and not suffix.startswith(".."):
            for base in (LIBERO_ASSETS_DIR, LIBERO_SOURCE_DIR, ROOT):
                cand = base / suffix
                if cand.is_file():
                    return cand.resolve()
            # 兼容旧的 assets/objects/<cat>/... 路径碎片
            parts = Path(suffix).parts
            if parts and parts[0] in ("stable_hope_objects", "stable_scanned_objects",
                                      "turbosquid_objects", "articulated_objects"):
                if len(parts) >= 2:
                    cat_dir = OLD_OBJECTS_DIR / parts[1]
                    fname = Path(suffix).name
                    if cat_dir.is_dir():
                        for f in sorted(cat_dir.rglob(fname)):
                            if f.is_file():
                                return f.resolve()

    fname = Path(p).name

    # 2) 已知类别目录（物体/场景）内按文件名查找
    if category:
        for root in (LIBERO_ASSETS_DIR, OLD_OBJECTS_DIR):
            if not root.is_dir():
                continue
            for d in sorted(root.rglob(category)):
                if d.is_dir():
                    for f in sorted(d.rglob(fname)):
                        if f.is_file():
                            return f.resolve()

    # 3) 全局文件名索引（机器人网格、贴图、旧物体等）
    for root in _ALL_ROOTS:
        hits = _basename_index(str(root)).get(fname)
        if hits:
            return Path(hits[0]).resolve()
    return None


def _resolve_and_localize_mjcf(
    model_xml: str,
    out_dir: Path,
    category: str | None = None,
) -> Path:
    """写出资源路径全部本地化、可由 MuJoCo 编译的完整参考 MJCF。"""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = ET.fromstring(model_xml)
    compiler = root.find("compiler")
    if compiler is not None and "meshdir" in compiler.attrib:
        del compiler.attrib["meshdir"]

    parent_map = {child: parent for parent in root.iter() for child in parent}
    asset = root.find("asset")
    missing_mesh_names: set[str] = set()
    missing_tex_idx = 0
    if asset is not None:
        # 先处理 texture（mesh 引用 material/texture 无关，但 geom 编译需要纹理存在）
        for tex in list(asset.findall("texture")):
            f = tex.get("file")
            if not f:
                continue
            local = resolve_asset(f, category)
            if local is None:
                # 生成纯色占位贴图，保证 MuJoCo 可编译
                ph = out_dir / f"_placeholder_tex_{missing_tex_idx}.png"
                missing_tex_idx += 1
                if not ph.exists():
                    Image.new("RGB", (64, 64), (190, 188, 182)).save(ph)
                tex.set("file", str(ph))
            else:
                tex.set("file", str(local))
        for mesh in list(asset.findall("mesh")):
            f = mesh.get("file")
            if not f:
                continue
            local = resolve_asset(f, category)
            if local is None:
                missing_mesh_names.add(mesh.get("name") or "")
                asset.remove(mesh)
            else:
                mesh.set("file", str(local))

    if missing_mesh_names:
        for parent in list(root.iter()):
            for geom in list(parent.findall("geom")):
                if geom.get("mesh") in missing_mesh_names:
                    parent.remove(geom)
            for body in list(parent.findall("body")):
                # body 的 mesh 由 geom 引用，无需额外处理
                pass

    # 有些 material 引用了被删掉的 texture：解除引用，避免编译错误
    if asset is not None:
        tex_names = {t.get("name") for t in asset.findall("texture") if t.get("name")}
        for mat in asset.findall("material"):
            tname = mat.get("texture")
            if tname and tname not in tex_names:
                del mat.attrib["texture"]
            # 旧 LIBERO 贴图解放置可能有多余属性，保持其余不变

    dst = out_dir / "reference_full.xml"
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, dst)
    return dst


def build_reference_mjcf(model_xml: str, out_dir: Path, category: str | None = None) -> Path:
    """构建可供 MuJoCo 编译的本地化完整 model_file MJCF。"""
    return _resolve_and_localize_mjcf(model_xml, out_dir, category=category)
