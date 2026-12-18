#!/usr/bin/env python3
"""Download the LIBERO HDF5 demo datasets required by this repository.

Source dataset: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
Destination:    datasets/raw/libero_source/<suite>/<task>_demo.hdf5

The list of files is read from scripts/config/libero_vision_tasks.yaml, so only
the HDF5 files referenced by the task configuration are downloaded. Existing
complete files are skipped, partial downloads use a temporary .part file with
resume/retry support, and multiple endpoints (HuggingFace / hf-mirror) are tried.

Usage:
    python scripts/setup/download_data.py --suites libero_object
    python scripts/setup/download_data.py --suites libero_object,libero_spatial
    python scripts/setup/download_data.py --suites all --proxy http://host:port
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "scripts" / "config" / "libero_vision_tasks.yaml"
DATASET_REPO = "yifengzhu-hf/LIBERO-datasets"
DEFAULT_ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]
CHUNK = 4 * 1024 * 1024


def _load_tasks(config_path: Path) -> list[dict]:
    import yaml

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if isinstance(raw, dict) and "tasks" in raw:
        raw = raw["tasks"]
    return list(raw or [])


def _collect_files(config_path: Path, suites: list[str] | None) -> list[tuple[str, str, Path]]:
    tasks = _load_tasks(config_path)
    out: list[tuple[str, str, Path]] = []
    seen: set[Path] = set()
    for t in tasks:
        suite = str(t.get("suite") or "")
        hdf5 = t.get("hdf5")
        if not hdf5:
            continue
        if suites and suite not in suites:
            continue
        rel = Path(str(hdf5))
        dst = rel if rel.is_absolute() else (ROOT / rel)
        if dst in seen:
            continue
        seen.add(dst)
        fname = dst.name
        out.append((suite, fname, dst))
    return out


def _download_one(
    session,
    endpoint: str,
    suite: str,
    fname: str,
    dst: Path,
    *,
    proxy: str | None = None,
    min_bytes: int = 10 * 1024 * 1024,
) -> bool:
    import requests

    url = f"{endpoint.rstrip('/')}/datasets/{DATASET_REPO}/resolve/main/{suite}/{quote(fname)}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    try:
        r = session.get(url, stream=True, timeout=(20, 120), headers=headers)
        if r.status_code == 416 and existing > 0:
            # Part file may already be complete.
            r.close()
            if part.stat().st_size >= min_bytes:
                os.replace(part, dst)
                return True
            existing = 0
            part.unlink(missing_ok=True)
            r = session.get(url, stream=True, timeout=(20, 120), headers={})
        if r.status_code not in (200, 206):
            print(f"    HTTP {r.status_code} from {endpoint}", flush=True)
            r.close()
            return False
        mode = "ab" if r.status_code == 206 and existing > 0 else "wb"
        if mode == "wb":
            existing = 0
        total = None
        cl = r.headers.get("Content-Length")
        if cl and cl.isdigit():
            total = int(cl) + existing
        done = existing
        last_print = time.time()
        with open(part, mode) as f:
            for chunk in r.iter_content(CHUNK):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if time.time() - last_print >= 15:
                    if total:
                        print(
                            f"    {fname}: {done/1e9:.2f}/{total/1e9:.2f} GB "
                            f"({100.0*done/max(total,1):.1f}%)",
                            flush=True,
                        )
                    else:
                        print(f"    {fname}: {done/1e9:.2f} GB", flush=True)
                    last_print = time.time()
        r.close()
        size = part.stat().st_size if part.exists() else 0
        if size < min_bytes:
            print(f"    downloaded file too small ({size} bytes); discarding", flush=True)
            part.unlink(missing_ok=True)
            return False
        os.replace(part, dst)
        print(f"    OK {fname} ({size/1e9:.2f} GB from {endpoint})", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"    failed on {endpoint}: {type(exc).__name__}: {exc}", flush=True)
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download LIBERO HDF5 datasets needed by config")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument(
        "--suites",
        default="libero_object,libero_spatial",
        help="Comma-separated suites (libero_object,libero_spatial) or 'all'",
    )
    ap.add_argument(
        "--endpoint",
        action="append",
        default=None,
        help="Dataset base endpoint (repeatable); default: HF_ENDPOINT or huggingface.co + hf-mirror.com",
    )
    ap.add_argument("--proxy", default=None, help="HTTP(S) proxy URL, e.g. http://host:port")
    ap.add_argument("--force", action="store_true", help="Re-download even if destination exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    try:
        import requests
    except Exception as exc:  # noqa: BLE001
        print(f"[data] requests is required: {exc}", file=sys.stderr)
        return 1

    suites = None
    if args.suites and args.suites.strip().lower() != "all":
        suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    files = _collect_files(args.config, suites)
    if not files:
        print("[data] No HDF5 files matched the requested suites/config", file=sys.stderr)
        return 1

    endpoints = args.endpoint
    if not endpoints:
        endpoints = [os.environ["HF_ENDPOINT"]] if os.environ.get("HF_ENDPOINT") else list(DEFAULT_ENDPOINTS)
    proxy = args.proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    session = requests.Session()
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
        print(f"[data] Using proxy: {proxy}", flush=True)

    print(
        f"[data] {len(files)} HDF5 files -> {ROOT / 'datasets/raw/libero_source'}; endpoints={endpoints}",
        flush=True,
    )
    missing = []
    for suite, fname, dst in files:
        if dst.is_file() and dst.stat().st_size > 10 * 1024 * 1024 and not args.force:
            print(f"[data] SKIP {dst.relative_to(ROOT)} ({dst.stat().st_size/1e9:.2f} GB)", flush=True)
            continue
        rel = str(dst.relative_to(ROOT))
        if args.dry_run:
            print(f"[data] WOULD DOWNLOAD {suite}/{fname} -> {rel}", flush=True)
            continue
        ok = False
        for attempt in range(3):
            for ep in endpoints:
                print(f"[data] Download {suite}/{fname} from {ep} (try {attempt+1})", flush=True)
                if _download_one(session, ep, suite, fname, dst, proxy=proxy):
                    ok = True
                    break
            if ok:
                break
            time.sleep(2 + attempt * 3)
        if not ok:
            missing.append(rel)
    if missing:
        print(f"[data] FAILED to download {len(missing)} file(s):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 1
    print("[data] Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
