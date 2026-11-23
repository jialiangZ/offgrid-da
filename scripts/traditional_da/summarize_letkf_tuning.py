#!/usr/bin/env python3
"""Summarize a LETKF tuning run directory (many named configs under one root).

Configurations are compared ONLY on cycles that every configuration has
completed, so partial runs can never be ranked against more complete ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402

LOSS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"


def read_run(directory):
    recs = {}
    for p in sorted((Path(directory) / "cycles").glob("*.npz")):
        with np.load(p) as z:
            recs[str(z["time"])] = {k: z[k] for k in z.files}
    return recs


def pool_records(recs, times):
    pool = ev.Pool()
    for t in times:
        pool.add(recs[t])
    return pool.frame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stats = json.loads(LOSS.read_text())
    runs = {}
    for d in sorted(Path(args.root).iterdir()):
        if not (d / "cycles").is_dir():
            continue
        r = read_run(d)
        if r:
            runs[d.name] = r
    if not runs:
        raise SystemExit("no runs found")
    common = set(runs[list(runs)[0]])
    for r in runs.values():
        common &= set(r)
    common = sorted(common)
    print(f"{len(runs)} configs, {len(common)} common cycles")
    rows = []
    for name, recs in runs.items():
        f = pool_records(recs, common)
        s = ev.summarize(f, stats["loss_weights"], stats["physical_std"], CHANNELS)
        cfg = {}
        p = Path(args.root) / name / "run_summary.json"
        if p.exists():
            cfg = json.loads(p.read_text()).get("config", {}) or {}
        rows.append({
            "name": name, "cycles": s["cycles"],
            "t2m": s["surface_rmse"]["letkf"]["t2m"],
            "u10": s["surface_rmse"]["letkf"]["u10"],
            "v10": s["surface_rmse"]["letkf"]["v10"],
            "mslp": s["surface_rmse"]["letkf"]["mslp"],
            "score": s["score"]["letkf"],
            "background_t2m": s["surface_rmse"]["background"]["t2m"],
            "background_u10": s["surface_rmse"]["background"]["u10"],
            "background_v10": s["surface_rmse"]["background"]["v10"],
            "background_mslp": s["surface_rmse"]["background"]["mslp"],
            "config": cfg,
        })
    rows.sort(key=lambda r: r["t2m"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"common_cycles": len(common), "runs": rows}, indent=1) + "\n")
    print(f"background T2M {rows[0]['background_t2m']:.5f} on common cycles")
    for r in rows:
        c = r["config"]
        print(f"  {r['name']:28s} T2M {r['t2m']:.5f} ({r['t2m']-r['background_t2m']:+.5f}) "
              f"U10 {r['u10']:.4f} V10 {r['v10']:.4f} MSLP {r['mslp']:.2f} "
              f"| k {c.get('k')} r {c.get('r_loc_km')} infl {c.get('inflation')} "
              f"g {c.get('gamma')} blk {c.get('thinning_block')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
