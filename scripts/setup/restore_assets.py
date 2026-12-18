#!/usr/bin/env python3
"""Restore third-party / unmodified model assets that are git-ignored.

The repository tracks only the custom-modified assets (UR5e/2F85 MJCF and controller
scripts). The following unmodified upstream assets are ignored by git and restored
on demand from pinned upstream sources:

  * assets/libero_assets/, assets/libero_bddl/   <- LIBERO GitHub repo (pinned commit)
  * assets/libero_source_assets/                 <- robosuite GitHub repo (pinned commit)
  * assets/objects/                              <- subset copied from assets/libero_assets
  * assets/ur5e_2f85/meshes/*.obj                <- Genesis repo (universal_robots_ur5e)
  * assets/ur5e_2f85/robotiq_2f85_assets/*.stl   <- mujoco_menagerie robotiq_2f85
  * assets/ur5e_2f85/meshes/*.stl (duplicates)   <- copied from robotiq_2f85_assets

All sources, commits, target paths and sizes are listed in
``scripts/setup/asset_manifest.json``.

Usage:
    python scripts/setup/restore_assets.py
    python scripts/setup/restore_assets.py --proxy http://host:port
    python scripts/setup/restore_assets.py --dry-run
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "scripts" / "setup" / "asset_manifest.json"


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _download_file(session, url: str, dst: Path, *, retries: int = 4, timeout=(20, 180)) -> bool:
    _ensure_parent(dst)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=timeout) as r:
                if r.status_code != 200:
                    print(f"    HTTP {r.status_code} for {url}", flush=True)
                    time.sleep(2 + attempt * 2)
                    continue
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1024 * 256):
                        if chunk:
                            f.write(chunk)
            if part.is_file() and part.stat().st_size > 0:
                os.replace(part, dst)
                return True
            print(f"    empty download for {url}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    retry {attempt+1} failed for {url}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(2 + attempt * 2)
    part.unlink(missing_ok=True)
    return False


def _copy_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    _ensure_parent(dst)
    tmp = dst.with_name(dst.name + ".restore_tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return True


def restore_libero(
    root: Path,
    manifest: dict,
    session,
    *,
    force: bool = False,
    libero_zip: Path | None = None,
    cache_dir: Path | None = None,
    proxy: str | None = None,
) -> dict:
    files = {}
    for group in ("libero_assets", "libero_bddl"):
        for rel, info in manifest[group].items():
            files[(group, rel)] = info
    missing = {
        (g, rel): info
        for (g, rel), info in files.items()
        if force or not _present(root / "assets" / g / rel)
    }
    result = {"group": "libero", "total": len(files), "missing": len(missing), "downloaded": 0}
    if not missing:
        return result

    zip_path = None
    if libero_zip is not None and Path(libero_zip).is_file():
        zip_path = Path(libero_zip)
    elif cache_dir is not None:
        cand = cache_dir / f"LIBERO-{manifest['_meta']['libero_commit'][:12]}.zip"
        if cand.is_file() and cand.stat().st_size > 0:
            zip_path = cand
    if zip_path is None:
        if cache_dir is None:
            cache_dir = root / ".tools" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / f"LIBERO-{manifest['_meta']['libero_commit'][:12]}.zip"
        url = manifest["_meta"]["libero_archive_url"]
        print(f"[assets] Downloading LIBERO archive -> {zip_path}", flush=True)
        if not _download_file(session, url, zip_path, retries=5, timeout=(30, 600)):
            raise RuntimeError(f"failed to download LIBERO archive: {url}")

    print(f"[assets] Restoring {len(missing)} LIBERO asset/BDDL file(s) from {zip_path}", flush=True)
    # Build suffix index: "/libero/libero/assets/<rel>" or "/libero/libero/bddl_files/<rel>"
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        suffix_asset = "/libero/libero/assets/"
        suffix_bddl = "/libero/libero/bddl_files/"
        idx_asset = {}
        idx_bddl = {}
        for n in names:
            if suffix_asset in n:
                idx_asset[n.split(suffix_asset, 1)[1]] = n
            if suffix_bddl in n:
                idx_bddl[n.split(suffix_bddl, 1)[1]] = n
        for (group, rel), info in missing.items():
            entry = idx_asset.get(rel) if group == "libero_assets" else idx_bddl.get(rel)
            if entry is None:
                raise RuntimeError(f"entry not found in LIBERO archive: {group}/{rel}")
            dst = root / "assets" / group / rel
            _ensure_parent(dst)
            tmp = dst.with_name(dst.name + ".restore_tmp")
            with zf.open(entry) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            os.replace(tmp, dst)
            result["downloaded"] += 1
    return result


def _download_many(
    session,
    jobs: list[tuple[str, Path]],
    *,
    workers: int = 6,
    label: str = "assets",
) -> int:
    if not jobs:
        return 0
    ok_count = 0
    lock_n = {"done": 0}

    def _one(job):
        url, dst = job
        if _present(dst):
            return True
        return _download_file(session, url, dst)

    with cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for fut in cf.as_completed(futs):
            if fut.result():
                ok_count += 1
            lock_n["done"] += 1
            if lock_n["done"] % 10 == 0 or lock_n["done"] == len(futs):
                print(
                    f"[assets] {label}: {lock_n['done']}/{len(futs)} done, ok={ok_count}",
                    flush=True,
                )
    return ok_count


def restore_robosuite(root: Path, manifest: dict, session, *, force: bool = False) -> dict:
    commit = manifest["_meta"]["robosuite_commit"]
    base = f"https://raw.githubusercontent.com/ARISE-Initiative/robosuite/{commit}/"
    jobs = []
    result = {"group": "robosuite", "total": len(manifest["libero_source_assets"]), "missing": 0, "downloaded": 0}
    for rel, info in manifest["libero_source_assets"].items():
        dst = root / "assets" / "libero_source_assets" / rel
        if force or not _present(dst):
            jobs.append((base + info["repo_path"], dst))
    result["missing"] = len(jobs)
    if not jobs:
        return result
    print(f"[assets] Downloading {len(jobs)} robosuite asset file(s)...", flush=True)
    result["downloaded"] = _download_many(session, jobs, label="robosuite")
    return result


def restore_objects(root: Path, manifest: dict, *, force: bool = False) -> dict:
    src_root = root / "assets" / "libero_assets"
    dst_root = root / "assets" / "objects"
    result = {"group": "objects", "total": len(manifest["objects"]), "missing": 0, "copied": 0}
    for rel, info in manifest["objects"].items():
        src = src_root / info["asset_rel"]
        dst = dst_root / rel
        if force or not _present(dst):
            result["missing"] += 1
            if not src.is_file():
                raise RuntimeError(f"missing LIBERO source asset for object copy: {src}")
            _copy_file(src, dst)
            result["copied"] += 1
    return result


def restore_ur5e_obj(root: Path, manifest: dict, *, force: bool = False) -> dict:
    gen_root = root / "genesis-world"
    dst_root = root / "assets" / "ur5e_2f85"
    result = {"group": "ur5e_obj", "total": len(manifest["ur5e_meshes_obj"]), "missing": 0, "copied": 0}
    for rel, info in manifest["ur5e_meshes_obj"].items():
        src = gen_root / info["genesis_rel"]
        dst = dst_root / rel
        if force or not _present(dst):
            result["missing"] += 1
            if not src.is_file():
                raise RuntimeError(
                    f"missing Genesis UR5e mesh {src}; run scripts/setup/download_genesis.sh first"
                )
            _copy_file(src, dst)
            result["copied"] += 1
    return result


def restore_robotiq(root: Path, manifest: dict, session, *, force: bool = False) -> dict:
    commit = manifest["_meta"]["mujoco_menagerie_commit"]
    base = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/"
    rq_dir = root / "assets" / "ur5e_2f85" / "robotiq_2f85_assets"
    rq_jobs = []
    for name, info in manifest["robotiq_2f85_stl"].items():
        dst = rq_dir / name
        if force or not _present(dst):
            rq_jobs.append((base + info["menagerie_rel"], dst))
    result = {
        "group": "robotiq",
        "total": len(manifest["robotiq_2f85_stl"]),
        "missing": len(rq_jobs),
        "downloaded": 0,
        "dupes_copied": 0,
    }
    if rq_jobs:
        print(f"[assets] Downloading {len(rq_jobs)} Robotiq 2F85 STL file(s)...", flush=True)
        result["downloaded"] = _download_many(session, rq_jobs, label="robotiq")
    meshes_dir = root / "assets" / "ur5e_2f85" / "meshes"
    for item in manifest.get("ur5e_meshes_stl_dupes", []):
        src = rq_dir / item["from_robotiq"]
        dst = meshes_dir / item["name"]
        if force or not _present(dst):
            if not src.is_file():
                raise RuntimeError(f"missing Robotiq source STL for duplicate copy: {src}")
            _copy_file(src, dst)
            result["dupes_copied"] += 1
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Restore git-ignored downloadable assets from pinned upstream sources")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--proxy", default=None, help="HTTP(S) proxy URL for downloads")
    ap.add_argument("--libero-zip", type=Path, default=None, help="optional local LIBERO archive zip")
    ap.add_argument("--cache-dir", type=Path, default=None, help="cache dir for downloaded archives")
    ap.add_argument("--force", action="store_true", help="re-download/re-copy even if present")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-libero", action="store_true")
    ap.add_argument("--skip-robosuite", action="store_true")
    ap.add_argument("--skip-objects", action="store_true")
    ap.add_argument("--skip-ur5e", action="store_true")
    ap.add_argument("--skip-robotiq", action="store_true")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    try:
        import requests
    except Exception as exc:  # noqa: BLE001
        print(f"[assets] requests is required: {exc}", file=sys.stderr)
        return 1
    session = requests.Session()
    if args.proxy:
        session.proxies.update({"http": args.proxy, "https": args.proxy})

    # count missing for dry-run without downloading
    if args.dry_run:
        checks = []
        for group in ("libero_assets", "libero_bddl", "libero_source_assets", "objects"):
            checks.append((group, manifest[group], root / "assets" / group))
        print("[assets] dry-run missing counts:")
        total_missing = 0
        for group, files, base in checks:
            missing = []
            for rel in files:
                dst = base / rel
                # objects/ur5e paths in manifest include relative prefix for some groups
                if group == "libero_assets" or group == "libero_bddl" or group == "libero_source_assets":
                    p = dst
                else:
                    p = dst
                if not _present(p):
                    missing.append(rel)
            total_missing += len(missing)
            print(f"  {group}: {len(files)} total, {len(missing)} missing")
        ur_missing = sum(
            1 for rel in manifest["ur5e_meshes_obj"]
            if not _present(root / "assets" / "ur5e_2f85" / rel)
        )
        rq_missing = sum(
            1 for name in manifest["robotiq_2f85_stl"]
            if not _present(root / "assets" / "ur5e_2f85" / "robotiq_2f85_assets" / name)
        )
        dup_missing = sum(
            1 for item in manifest["ur5e_meshes_stl_dupes"]
            if not _present(root / "assets" / "ur5e_2f85" / "meshes" / item["name"])
        )
        total_missing += ur_missing + rq_missing + dup_missing
        print(f"  ur5e_meshes_obj: {len(manifest['ur5e_meshes_obj'])} total, {ur_missing} missing")
        print(f"  robotiq_2f85_stl: {len(manifest['robotiq_2f85_stl'])} total, {rq_missing} missing")
        print(f"  ur5e_meshes_stl_dupes: {len(manifest['ur5e_meshes_stl_dupes'])} total, {dup_missing} missing")
        print(f"  TOTAL MISSING: {total_missing}")
        return 0

    results = []
    try:
        if not args.skip_libero:
            results.append(
                restore_libero(
                    root,
                    manifest,
                    session,
                    force=args.force,
                    libero_zip=args.libero_zip,
                    cache_dir=args.cache_dir,
                    proxy=args.proxy,
                )
            )
        if not args.skip_objects:
            results.append(restore_objects(root, manifest, force=args.force))
        if not args.skip_robosuite:
            results.append(restore_robosuite(root, manifest, session, force=args.force))
        if not args.skip_ur5e:
            results.append(restore_ur5e_obj(root, manifest, force=args.force))
        if not args.skip_robotiq:
            results.append(restore_robotiq(root, manifest, session, force=args.force))
    except Exception as exc:  # noqa: BLE001
        print(f"[assets] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("[assets] Summary:")
    for r in results:
        print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))
    print("[assets] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
