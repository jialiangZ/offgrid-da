#!/usr/bin/env python3
"""Training-period climatological mean background error (diagnostic only).

Computes mean(x_b - x_ref) per channel and grid point over 2018-2020. This is a
STATIC BIAS diagnostic: it is NOT part of the main 3D-Var/LETKF priors (PROTOCOL
§5 forbids silently adding a second bias correction). It is used to
(a) disclose the magnitude of systematic background error, and
(b) quantify, as a labelled supplementary sensitivity arm, how much of the
    neural no-observation correction (NC) could be reproduced by a trivial
    training-climatology bias map.

Output: outputs/traditional_da_v1/calibration/bias_field_2018_2020.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData  # noqa: E402

OUT = ROOT / "outputs/traditional_da_v1/calibration"


def main():
    cd = CycleData()
    acc = np.zeros((82, 121, 240), dtype=np.float64)
    n = 0
    for y in (2018, 2019, 2020):
        for item in cd.rows(y):
            valid = cd.valid_time(item[1])
            acc += cd.background(item).astype(np.float64) - cd.reference(valid).astype(np.float64)
            n += 1
    if n != 4384:
        raise ValueError(f"expected 4384 training cycles, got {n}")
    bias = (acc / n).astype(np.float32)
    latw = np.maximum(np.cos(np.deg2rad(np.linspace(90, -90, 121))), 0)
    rms = np.sqrt((bias.astype(np.float64) ** 2 * latw[None, :, None]).sum((1, 2)) / (latw.sum() * 240))
    np.savez_compressed(OUT / "bias_field_2018_2020.npz", bias=bias, n_cycles=n,
                        channel_names=np.array(CHANNELS), bias_rms_by_channel=rms)
    print("bias rms surface (U10,V10,T2M,MSLP):", rms[:4].round(4))
    print("bias rms T850, Z500:", round(float(rms[53]), 4), round(float(rms[13]), 4))
    print(f"wrote {OUT/'bias_field_2018_2020.npz'}")


if __name__ == "__main__":
    main()
