#!/usr/bin/env python3
"""Final analysis driver: compare all arms on identical cycles, bootstrap, figures.

Arms (each scored from its own per-cycle records, merged by valid time):
  background, nc_s42/s43, da09_s42/s43, da11_s42/s43 (neural),
  var3d (static 3D-Var), letkf (LETKF-pbc), clim (climatology bias map).

Usage:
  analyze_all.py --year 2021 [--year 2022]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402

BASE = ROOT / "outputs/traditional_da_v1"
LOSS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"
KEYS = ("sse", "sse_season", "sse_latband", "sse_region", "sse_dist", "sse_station")

# arm name -> (run directory template, group inside the record)
ARMS = {
    "nc_s42": ("runs/neural_{year}", "nc_s42"),
    "nc_s43": ("runs/neural_{year}", "nc_s43"),
    "da09_s42": ("runs/neural_{year}", "da09_s42"),
    "da09_s43": ("runs/neural_{year}", "da09_s43"),
    "da11_s42": ("runs/neural_{year}", "da11_s42"),
    "da11_s43": ("runs/neural_{year}", "da11_s43"),
    "var3d": ("runs/var3d_{year}", "var3d"),
    "letkf": ("runs/letkf_{year}/letkf_frozen_v1", "letkf"),
    "clim": ("runs/climatology_{year}", "clim"),
}


def read_arm(directory, group):
    recs = {}
    files = sorted((Path(directory) / "cycles").glob("*.npz"))
    if not files:
        return recs
    for p in files:
        with np.load(p) as z:
            t = str(z["time"])
            names = list(z["groups"])
            gi = names.index(group)
            bi = names.index("background")
            rec = {"arm": z["sse"][gi], "bg": z["sse"][bi], "den": float(z["den"])}
            for key in KEYS[1:]:
                rec[key] = z[key][[bi, gi]]
            rec["den_season"] = z["den_season"]
            rec["den_latband"] = z["den_latband"]
            rec["den_region"] = z["den_region"]
            rec["den_dist"] = z["den_dist"]
            rec["station_n"] = z["station_n"]
            recs[t] = rec
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, action="append", required=True)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--bootstrap-blocks", default="7,14,30")
    args = ap.parse_args()
    stats = json.loads(LOSS.read_text())
    for year in args.year:
        data, found = {}, []
        for name, (tmpl, group) in ARMS.items():
            recs = read_arm(BASE / tmpl.format(year=year), group)
            if recs:
                data[name] = recs
                found.append(name)
        if not found:
            print(f"{year}: no arms found")
            continue
        common = set(data[found[0]])
        for r in data.values():
            common &= set(r)
        common = sorted(common)
        print(f"{year}: arms {found}; common cycles {len(common)}")

        ref = data[found[0]][common[0]]
        names = ["background"] + found
        n = len(common)
        sse = np.empty((n, len(names), 82))
        strata = {k: None for k in KEYS[1:]}
        for k in KEYS[1:]:
            shape = (n, len(names)) + ref[k].shape[1:]
            strata[k] = np.empty(shape)
        den = np.empty(n)
        den_season = np.zeros_like(ref["den_season"], dtype=float)
        den_latband = np.zeros_like(ref["den_latband"], dtype=float)
        den_region = np.zeros_like(ref["den_region"], dtype=float)
        den_dist = np.zeros_like(ref["den_dist"], dtype=float)
        station_n = np.zeros(2, dtype=np.int64)
        for i, t in enumerate(common):
            r0 = data[found[0]][t]
            sse[i, 0] = r0["bg"]
            for k in KEYS[1:]:
                strata[k][i, 0] = r0[k][0]
            for a, name in enumerate(found):
                r = data[name][t]
                sse[i, a + 1] = r["arm"]
                for k in KEYS[1:]:
                    strata[k][i, a + 1] = r[k][1]
            den[i] = r0["den"]
            den_season += r0["den_season"]
            den_latband += r0["den_latband"]
            den_region += r0["den_region"]
            den_dist += r0["den_dist"]
            station_n += r0["station_n"]

        frame = {"times": np.array(common), "groups": names, "sse": sse, "den": den,
                 "den_season": den_season, "den_latband": den_latband,
                 "den_region": den_region, "den_dist": den_dist, "station_n": station_n,
                 **strata}
        pooled = ev.summarize(frame, stats["loss_weights"], stats["physical_std"], CHANNELS)
        boot = {}
        for block in [int(b) for b in args.bootstrap_blocks.split(",") if b]:
            boot[f"block{block}"] = ev.bootstrap_paired(frame, names, channel=2,
                                                       n_boot=args.n_boot, block_days=block)
        out = BASE / "final" / f"{year}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison.json").write_text(json.dumps({
            "year": year, "cycles": len(common), "period": [common[0], common[-1]],
            "arms": found, "groups": names, **pooled,
            "bootstrap_t2m": boot,
        }, indent=1) + "\n")

        # ---- markdown tables ----
        bg = pooled["surface_rmse"]["background"]
        lines = [f"# {year}: multi-arm independent single-cycle comparison", "",
                 f"{len(common)} cycles ({common[0]} .. {common[-1]}), "
                 "identical backgrounds, reference fields, area weights and metric definitions.",
                 "",
                 "| arm | T2M | vs bg | U10 | V10 | MSLP | 82ch score |",
                 "|---|---:|---:|---:|---:|---:|---:|",
                 f"| background | {bg['t2m']:.4f} | — | {bg['u10']:.4f} | {bg['v10']:.4f} | "
                 f"{bg['mslp']:.2f} | {pooled['score']['background']:.6f} |"]
        for name in found:
            s = pooled["surface_rmse"][name]
            lines.append(f"| {name} | {s['t2m']:.4f} | {(s['t2m']/bg['t2m']-1)*100:+.2f}% | "
                         f"{s['u10']:.4f} | {s['v10']:.4f} | {s['mslp']:.2f} | "
                         f"{pooled['score'][name]:.6f} |")
        lines += ["", "Paired T2M differences vs background, sign `bg - arm` (positive = arm better):", "",
                  "| arm | delta | 95% CI | p |", "|---|---:|---|---:|"]
        for pair, v in boot["block14"]["paired"].items():
            if pair.startswith("background-"):
                lines.append(f"| {pair.split('-', 1)[1]} | {v['point']:+.5f} | "
                             f"[{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] | {v['p_two_sided']:.4f} |")
        lines += ["", "Station-space T2M (context / held-out) and distance-to-observation T2M:", "",
                  "| arm | ctx | held | 0-300 km | 300-600 | 600-1000 | 1000+ |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            st = pooled["station_rmse"][name]
            d = pooled["dist_rmse"][name]
            vals = list(d.values())
            lines.append(f"| {name} | {st['context']['t2m']:.4f} | {st['heldout']['t2m']:.4f} | "
                         + " | ".join(f"{v['t2m']:.4f}" for v in vals) + " |")
        lines += ["", "Seasonal and region T2M:", "",
                  "| arm | DJF | MAM | JJA | SON | Europe | N.America | E.Asia | other |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            se = pooled["season_rmse"][name]
            rg = pooled["region_rmse"][name]
            lines.append(f"| {name} | " + " | ".join(f"{se[k]['t2m']:.4f}" for k in ("DJF", "MAM", "JJA", "SON"))
                         + " | " + " | ".join(f"{rg[k]['t2m']:.4f}" for k in
                                             ("europe", "north_america", "east_asia", "other")) + " |")
        lines += ["", "Latitude-band T2M:", "",
                  "| arm | 90-60N | 60-30N | 30-0N | 0-30S | 30-60S | 60-90S |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            lb = pooled["latband_rmse"][name]
            lines.append(f"| {name} | " + " | ".join(f"{v['t2m']:.3f}" for v in lb.values()) + " |")
        (out / "comparison.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:14]))
    # figures
    if (BASE / "final" / str(args.year[-1]) / "comparison.json").exists():
        print("run figures.py separately for plots")


if __name__ == "__main__":
    main()
