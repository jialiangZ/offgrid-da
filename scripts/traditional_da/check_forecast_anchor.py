#!/usr/bin/env python3
"""Verify the frozen forecast runner reproduces cached backgrounds (geoarches env).

Run: experiments/archesweather-reproduction/geoarches/.venv/bin/python \
        scripts/traditional_da/check_forecast_anchor.py [--device cuda:0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import read_state  # noqa: E402
from offgrid_da.traditional.forecast import FrozenArchesForecast, load_era5_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    manifest = json.loads((ROOT / "outputs/single_da_05_input82_ablation/backgrounds/manifest.json").read_text())
    rows = manifest["samples"]
    picks = [rows[100], rows[2000], rows[5000]][: args.n]

    t0 = time.perf_counter()
    model = FrozenArchesForecast(device=args.device, batch_size=4)
    print(f"model load: {time.perf_counter()-t0:.1f}s", flush=True)

    for row in picks:
        valid = pd.Timestamp(row["valid_utc"]).tz_convert("UTC").tz_localize(None)
        init = valid - pd.Timedelta(hours=6)
        prev = valid - pd.Timedelta(hours=12)
        s_prev = load_era5_state(prev)[None]
        s_init = load_era5_state(init)[None]
        ts = int(init.timestamp())
        t0 = time.perf_counter()
        out = model.propagate(s_prev, s_init, ts)[0]
        dt = time.perf_counter() - t0
        ref = read_state(ROOT / "outputs/single_da_05_input82_ablation/backgrounds" / row["file"], row["sha256"])
        diff = np.abs(out - ref)
        rel = diff.max() / max(np.abs(ref).max(), 1e-9)
        print(f"{valid}: step {dt:.2f}s  max_abs_diff={diff.max():.3e} rel={rel:.3e} "
              f"T2M_rms_diff={np.sqrt((diff[2]**2).mean()):.3e}", flush=True)
        assert rel < 1e-4, "forecast anchor mismatch"

    # batch timing with k=32 (ensemble propagation cost estimate)
    k = 32
    s_prev = np.repeat(load_era5_state(pd.Timestamp(picks[0]["valid_utc"]).tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=12))[None], k, axis=0)
    s_init = np.repeat(load_era5_state(pd.Timestamp(picks[0]["valid_utc"]).tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=6))[None], k, axis=0)
    t0 = time.perf_counter()
    model.propagate(s_prev, s_init, ts)
    dt = time.perf_counter() - t0
    print(f"k=32 propagation: {dt:.2f}s ({dt/k*1000:.0f} ms/member)", flush=True)
    print("FORECAST ANCHOR OK")


if __name__ == "__main__":
    main()
