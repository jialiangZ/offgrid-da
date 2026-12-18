#!/usr/bin/env python
"""Dataset V1.0.1 — HDD-first storage migration driver (plan §P4).  Every step is explicit, resumable and ledgered; the HDD copy is
staged, verified file by file (SHA256) and only then published and switched; NVMe rollback copies are reclaimed by whitelist after a
second full verification.  Nothing is moved across file systems, no global delete, frozen manifests are never rewritten.

  .venv/bin/python scripts/dataset_v1_storage.py inventory                 # P0.2 table → audit/storage_inventory.{csv,json}
  .venv/bin/python scripts/dataset_v1_storage.py plan <item|all>           # per-file SHA256 manifest on the HDD (_migration/plan_*.jsonl)
  .venv/bin/python scripts/dataset_v1_storage.py copy <item|all>           # NVMe → HDD _staging (regular files, no follow, no overwrite)
  .venv/bin/python scripts/dataset_v1_storage.py verify <item|all>         # staged files vs plan; sources unchanged
  .venv/bin/python scripts/dataset_v1_storage.py publish <item|all>        # atomic rename inside the HDD file system
  .venv/bin/python scripts/dataset_v1_storage.py switch [--stamp S] [--items a b]   # rename NVMe originals → _rollback_<stamp>/, link → HDD
  .venv/bin/python scripts/dataset_v1_storage.py verify_switch             # device / path mapping / sample reads / historical entry points
  .venv/bin/python scripts/dataset_v1_storage.py reclaim <stamp> [--items a b] [--no-rehash]   # whitelisted NVMe rollback copies
  .venv/bin/python scripts/dataset_v1_storage.py rollback <stamp> [--items a b]
  .venv/bin/python scripts/dataset_v1_storage.py status
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from offgrid_da.dataset_v1 import storage as S  # noqa: E402
from offgrid_da.dataset_v1.common import atomic_json, timestamp, git_head, AUDIT  # noqa: E402


def _items(arg: str):
    return list(S.ITEMS) if arg == "all" else arg.split(",")


def verify_switch() -> dict:
    """After the switch: every logical path resolves onto the HDD copy (device check), the path mapping is written, the V1 dataset
    reads through the new root, and the historical entry points (METAR partitions, H6 cache, da_12 caches) still resolve."""
    import pandas as pd
    rows = S.path_mapping_table(); df = pd.DataFrame(rows); df.to_csv(AUDIT / "storage_paths.csv", index=False)
    out = {"generated": timestamp(), "git_head": git_head(), "items": rows, "checks": {}}
    for r in rows:
        if r["is_symlink"]:
            d = S.device_of(Path(r["logical_path"]))
            out["checks"][r["item"]] = {"link_ok": Path(r["logical_path"]).is_symlink() and Path(r["logical_path"]).resolve() == Path(r["hdd_target"]).resolve(), "device": d.get("source"), "on_hdd": d.get("source") == "/dev/sda", "exists": d.get("exists")}
    # runtime guard + a sample read through the new root
    from offgrid_da.dataset_v1 import storage
    g = storage.guard(); out["guard"] = g
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    ds = OffgridDataset(split="val", limit=1, sources=("metar", "aircraft", "drifter")); s = ds[0]
    out["dataset_read"] = {"sample_id": s["sample_id"], "n": {k: int(v["n"]) for k, v in s["observations"].items()}, "background_finite": bool(s["background"].isfinite().all())}
    hist = {}
    try:
        from offgrid_da.obs_time import metar_timeline as mt
        p = mt.partition_path(pd.Timestamp("2021-01-15T00")); hist["metar_partition"] = {"path": str(p), "exists": p.exists(), "device": S.device_of(p).get("source")}
        h6 = ROOT / "outputs/obs_time_pilot/metar_cache/befdbf8672f8fc87c071010a37ec5487253540744bd85b7ca530a8140cb612f8/20210115T00.pt"
        hist["h6_cache"] = {"path": str(h6), "exists": h6.exists(), "device": S.device_of(h6).get("source")}
    except Exception as e:  # noqa: BLE001
        hist["metar_partition_error"] = str(e)[:200]
    out["historical_entry_points"] = hist
    out["ok"] = all(c.get("on_hdd") and c.get("link_ok") and c.get("exists") for c in out["checks"].values()) and all(v.get("exists", False) for k, v in hist.items() if isinstance(v, dict) and "exists" in v)
    atomic_json(AUDIT / "storage_switch_verification.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory"); sub.add_parser("status"); sub.add_parser("verify_switch")
    for name in ("plan", "copy", "verify", "publish"):
        p = sub.add_parser(name); p.add_argument("item"); p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("switch"); p.add_argument("--stamp", default=None); p.add_argument("--items", default=None)
    p = sub.add_parser("reclaim"); p.add_argument("stamp"); p.add_argument("--items", default=None); p.add_argument("--no-rehash", action="store_true")
    p = sub.add_parser("rollback"); p.add_argument("stamp"); p.add_argument("--items", default=None)
    a = ap.parse_args()
    if a.cmd == "inventory":
        r = S.inventory_report(); print(json.dumps({"items": len(r["items"]), "total_GiB": round(r["total_apparent_GiB"], 2), "free": r["free"]}, indent=1))
    elif a.cmd == "status":
        led = S._switch_ledger(); print(json.dumps({"hdd": S.device_of(S.HDD_PROJECT), "rollback_ledger": S.read_json(led) if led.exists() else None}, indent=1, default=str)[:3000])
    elif a.cmd in ("plan", "copy", "verify", "publish"):
        for it in _items(a.item):
            t0 = time.time(); r = getattr(S, a.cmd)(it, workers=a.workers) if a.cmd in ("plan", "copy", "verify") else getattr(S, a.cmd)(it)
            print(a.cmd, it, {k: v for k, v in r.items() if k not in ("problems", "bad")}, f"{time.time() - t0:.0f}s", flush=True)
    elif a.cmd == "switch":
        items = a.items.split(",") if a.items else list(S.ITEMS); r = S.switch(items, a.stamp); print(json.dumps(r["switches"], indent=1))
    elif a.cmd == "verify_switch":
        print(json.dumps(verify_switch(), indent=1, default=str)[:4000])
    elif a.cmd == "reclaim":
        items = a.items.split(",") if a.items else list(S.ITEMS); r = S.reclaim(a.stamp, items, reverify_sha=not a.no_rehash); print(json.dumps(r, indent=1))
    elif a.cmd == "rollback":
        items = a.items.split(",") if a.items else list(S.ITEMS); print(json.dumps(S.rollback(items, a.stamp), indent=1))
