#!/usr/bin/env python3
"""Check that a fresh checkout / deployment has all required local components."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check_imports(pkgs: list[str]) -> list[tuple[str, bool, str]]:
    out = []
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            out.append((p, True, getattr(m, "__version__", "ok")))
        except Exception as exc:  # noqa: BLE001
            out.append((p, False, f"{type(exc).__name__}: {exc}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify environment, assets, and datasets")
    ap.add_argument("--require-key", action="store_true", help="Fail if .secrets/opencode_go.key is missing")
    ap.add_argument("--config", type=Path, default=ROOT / "scripts/config/libero_vision_tasks.yaml")
    ap.add_argument("--suites", default="libero_object,libero_spatial")
    args = ap.parse_args(argv)
    ok = True
    print(f"repo root: {ROOT}")

    pkgs = [
        "numpy", "scipy", "PIL", "yaml", "h5py", "requests",
        "cv2", "imageio", "mujoco", "torch",
    ]
    print("\nPython packages:")
    for name, good, info in check_imports(pkgs):
        print(f"  [{'OK' if good else 'MISSING'}] {name}: {info}")
        if not good:
            ok = False

    genesis_ver = ROOT / "genesis-world/genesis/version.py"
    if genesis_ver.is_file():
        ns = {}
        exec(genesis_ver.read_text(encoding="utf-8"), ns)
        print(f"\nGenesis source: OK ({ns.get('__version__', '?')}) at genesis-world/")
    else:
        print("\nGenesis source: MISSING (run scripts/setup/download_genesis.sh)")
        ok = False

    required_assets = [
        "assets/libero_assets",
        "assets/libero_bddl",
        "assets/objects",
        "assets/libero_source_assets",
    ]
    print("\nAssets:")
    for rel in required_assets:
        p = ROOT / rel
        good = p.is_dir() and any(p.iterdir())
        print(f"  [{'OK' if good else 'MISSING'}] {rel}")
        if not good:
            ok = False

    print("\nDatasets (from config):")
    try:
        import yaml

        raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        tasks = raw.get("tasks", raw) if isinstance(raw, dict) else raw
        suites = None if args.suites.strip().lower() == "all" else {s.strip() for s in args.suites.split(",")}
        missing = []
        total = 0
        for t in tasks:
            if suites is not None and t.get("suite") not in suites:
                continue
            h = t.get("hdf5")
            if not h:
                continue
            total += 1
            if not (ROOT / h).is_file():
                missing.append(h)
        print(f"  expected={total} missing={len(missing)}")
        for m in missing[:10]:
            print(f"  [MISSING] {m}")
        if missing:
            ok = False
    except Exception as exc:  # noqa: BLE001
        print(f"  failed to parse config: {exc}")
        ok = False

    key = ROOT / ".secrets/opencode_go.key"
    if key.is_file() and key.stat().st_size > 0:
        print("\nAPI key: OK (.secrets/opencode_go.key)")
    else:
        msg = "MISSING (.secrets/opencode_go.key or OPENCODE_GO_API_KEY env)"
        print(f"\nAPI key: {msg}")
        if args.require_key:
            ok = False

    print(f"\nOverall: {'OK' if ok else 'INCOMPLETE'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
