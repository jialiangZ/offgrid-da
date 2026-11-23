#!/usr/bin/env python3
"""Calibrate static B and R from the TRAINING period only (2018-2020).

B: centered background-error statistics (bias kept as diagnostic, not applied).
R: effective observation error from (y - H(x_ref))^2 per variable -- includes
   measurement + representativeness + time-approximation + reference error;
   this is an effective error, NOT pure instrument noise (PROTOCOL §5).

Outputs: outputs/traditional_da_v1/calibration/{b_statistics.npz, r_calibration.json,
         provenance.json}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.data.metar_multivar import SPECS  # noqa: E402
from offgrid_da.traditional.background_error import fit_statistics  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402

OUT = ROOT / "outputs/traditional_da_v1/calibration"
TRAIN_YEARS = (2018, 2019, 2020)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cd = CycleData()
    latw = np.maximum(np.cos(np.deg2rad(np.linspace(90, -90, 121))), 0)

    items = [it for y in TRAIN_YEARS for it in cd.rows(y)]
    print(f"training cycles: {len(items)}", flush=True)
    if len(items) != 4384:
        raise ValueError(f"expected 4384 training cycles, got {len(items)}")

    # ---- R statistics accumulators (per variable) ----
    rsum = {v: 0.0 for v in (0, 1, 2, 4)}
    rcount = {v: 0 for v in (0, 1, 2, 4)}
    rmean = {v: 0.0 for v in (0, 1, 2, 4)}
    mslp_hi_sum, mslp_hi_n = 0.0, 0
    mslp_lo_sum, mslp_lo_n = 0.0, 0
    innov_bg_sum = {v: 0.0 for v in (0, 1, 2, 4)}

    def error_gen():
        nonlocal mslp_hi_sum, mslp_hi_n, mslp_lo_sum, mslp_lo_n
        t0 = time.perf_counter()
        for n, item in enumerate(items):
            valid = cd.valid_time(item[1])
            bg = cd.background(item).astype(np.float64)
            ref = cd.reference(valid).astype(np.float64)
            # R statistics from y - H(ref)
            sample = cd.observation_sample(valid)
            obs = context_fourvar(sample)
            if len(obs["variables"]):
                H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
                href = H.forward(ref)
                hbg = H.forward(bg)
                d = obs["values"] - href
                for v in (0, 1, 2, 4):
                    m = obs["variables"] == v
                    if m.any():
                        rsum[v] += float((d[m] ** 2).sum())
                        rmean[v] += float(d[m].sum())
                        rcount[v] += int(m.sum())
                        innov_bg_sum[v] += float(((obs["values"][m] - hbg[m]) ** 2).sum())
                m4 = obs["variables"] == 4
                if m4.any():
                    hi = obs["elevation"][m4] > 1500.0
                    mslp_hi_sum += float((d[m4][hi] ** 2).sum()); mslp_hi_n += int(hi.sum())
                    mslp_lo_sum += float((d[m4][~hi] ** 2).sum()); mslp_lo_n += int((~hi).sum())
            yield bg - ref
            if (n + 1) % 400 == 0:
                print(f"  {n+1}/{len(items)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    stats = fit_statistics(error_gen(), latw)
    np.savez_compressed(OUT / "b_statistics.npz",
                        bias=stats["bias"], std=stats["std"], std_lat=stats["std_lat"],
                        corr=stats["corr"],
                        n_cycles=np.array(stats["n_cycles"]), channel_names=np.array(CHANNELS))

    r = {}
    for v in (0, 1, 2, 4):
        name = SPECS[v]["name"]
        sigma_eff = float(np.sqrt(rsum[v] / rcount[v]))
        r[str(v)] = {
            "name": name, "unit": SPECS[v]["unit"],
            "sigma_effective": sigma_eff,
            "mean_y_minus_href": rmean[v] / rcount[v],
            "n_obs": rcount[v],
            "rms_innovation_vs_background": float(np.sqrt(innov_bg_sum[v] / rcount[v])),
            "cached_instrument": SPECS[v]["instrument"],
            "cached_representativeness": SPECS[v]["representativeness"],
            "cached_quadrature": float(np.hypot(SPECS[v]["instrument"], SPECS[v]["representativeness"])),
        }
    r["mslp_elevation"] = {
        "gt_1500m": {"sigma_effective": float(np.sqrt(mslp_hi_sum / max(mslp_hi_n, 1))), "n": mslp_hi_n},
        "le_1500m": {"sigma_effective": float(np.sqrt(mslp_lo_sum / max(mslp_lo_n, 1))), "n": mslp_lo_n},
    }
    (OUT / "r_calibration.json").write_text(json.dumps(r, indent=1) + "\n")

    prov = {
        "train_years": list(TRAIN_YEARS), "n_cycles": len(items),
        "manifest_sha256": {k: digest(v[0] / "manifest.json") for k, v in cd.manifests.items()},
        "token_signature": cd.mm.token_signature,
        "era5_dir": str(cd.era5.dir),
        "b_source": "centered x_b - x_ref, area-weighted pooled; bias NOT applied",
        "r_source": "mean (y - H(x_ref))^2 per variable, context obs; effective error incl. reference error",
        "code_sha256": {p.name: digest(p) for p in [
            Path(__file__), ROOT / "src/offgrid_da/traditional/background_error.py",
            ROOT / "src/offgrid_da/traditional/cycledata.py",
            ROOT / "src/offgrid_da/traditional/obsops.py"]},
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")

    print("\nB std (surface):", dict(zip(CHANNELS[:4], stats["std"][:4].round(4))))
    print("B bias (surface):", dict(zip(CHANNELS[:4], stats["bias"][:4].round(4))))
    for v in (0, 1, 2, 4):
        print(f"R {SPECS[v]['name']}: sigma_eff={r[str(v)]['sigma_effective']:.4f} "
              f"(cached {r[str(v)]['cached_quadrature']:.4f}), n={r[str(v)]['n_obs']}")
    print("MSLP elevation split:", r["mslp_elevation"])
    print("CALIBRATION DONE")


if __name__ == "__main__":
    main()
