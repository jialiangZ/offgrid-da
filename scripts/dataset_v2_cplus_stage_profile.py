#!/usr/bin/env python3
"""D3 stage profiler — times the steps of the old background chain on one shard pair (AIFS venv).

Run with ``experiments/aifs-background/v1.1/.venv/bin/python`` (anemoi-inference 0.6.3, earthkit-regrid 0.4.0).  The steps replicate
``run_aifs_background.py`` exactly (zstd load → 0.25°→N320 linear regrid → SimpleRunner 6 h with bf16 autocast → N320→0.25° linear
+ 7×7 box mean → ``np.savez_compressed``); it is a *timing instrument only* — the compared pilot backgrounds come from the unmodified
script.  Two passes: pass 1 reads the shards from the HDD for the first time (cold page cache for these files), pass 2 re-reads them
(warm).  Writes one small JSON; scratch output goes to ``<out>/stage_profile/`` on the HDD.

    CUDA_VISIBLE_DEVICES=<uuid> <aifs venv python> scripts/dataset_v2_cplus_stage_profile.py \
        --inputs <staging>/2019 --out <run>/pilot/stage_profile.json --stamps 2019011418 2019011500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AIFS_EXP = ROOT / "experiments/aifs-background"
sys.path.insert(0, str(AIFS_EXP))
import zstd_io  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stamps", nargs=2, required=True, help="t-6h and t shard stamps")
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    in_dir = Path(a.inputs); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(a.scratch) if a.scratch else out.parent / "stage_profile"; scratch.mkdir(parents=True, exist_ok=True)

    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    CKPT = str(AIFS_EXP / "v1.1" / "aifs-single-mse-1.1.ckpt")
    _orig = _R.Runner.run
    _R.Runner.run = lambda self, *x, **k: _torch_autocast(_orig, self, x, k)

    def _torch_autocast(f, self, x, k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return f(self, *x, **k)

    rec = {"device": a.device, "stamps": a.stamps, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None}
    t = time.time(); z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear"); z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    rec["regrid_matrix_load_s"] = round(time.time() - t, 3)
    t = time.time(); runner = SimpleRunner(CKPT, device=a.device); rec["model_load_s"] = round(time.time() - t, 2)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    names = ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"] + [f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)]
    SURFACE = ["10u", "10v", "2t", "msl"]; LV = ["z", "u", "v", "t", "q", "w"]; PR = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
    out_names = SURFACE + [f"{b}_{lv}" for b in LV for lv in PR]
    consts = zstd_io.load_array(zstd_io.resolve(in_dir.parent, "constants_0p25", "npy"))
    consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([v, v]) for n, v in zip(("lsm", "z", "slor", "sdor"), consts_n320)}
    LAT = np.linspace(90, -90, 121); LON = np.arange(240) * 1.5; P = np.array(PR)

    def box7_stride6(arr):
        p = np.pad(arr, ((0, 0), (3, 3), (3, 3)), mode="edge"); o = np.zeros((arr.shape[0], 121, 240), dtype=np.float64)
        for di in range(7):
            for dj in range(7):
                o += p[:, di:di + 721:6, dj:dj + 1440:6]
        return (o / 49).astype(np.float32)

    def one_pass(tag):
        import datetime as dt
        st = a.stamps[1]; tstamp = dt.datetime(int(st[:4]), int(st[4:6]), int(st[6:8]), int(st[8:10]))
        r = {}
        t0 = time.time(); f_prev = zstd_io.resolve(in_dir, a.stamps[0], "npy"); f_cur = zstd_io.resolve(in_dir, a.stamps[1], "npy")
        prev = zstd_io.load_array(f_prev); t1 = time.time(); r["zstd_load_t-6h_s"] = round(t1 - t0, 2); r["bytes_t-6h"] = f_prev.stat().st_size
        cur = zstd_io.load_array(f_cur); t2 = time.time(); r["zstd_load_t_s"] = round(t2 - t1, 2); r["bytes_t"] = f_cur.stat().st_size
        flat = np.empty((180, 721 * 1440), dtype=np.float32); flat[0::2] = prev.reshape(90, -1); flat[1::2] = cur.reshape(90, -1); del prev, cur
        t3 = time.time(); n320 = (z_in @ flat.T).T; r["regrid_in_s"] = round(time.time() - t3, 2); del flat
        fields = {n: n320[2 * i:2 * i + 2].copy() for i, n in enumerate(names)}; fields.update(const_fields); del n320
        t4 = time.time()
        if a.device == "cuda":
            torch.cuda.synchronize()
        result = list(runner.run(input_state=dict(date=tstamp, fields=fields), lead_time="6h"))[-1]
        if a.device == "cuda":
            torch.cuda.synchronize()
        r["inference_s"] = round(time.time() - t4, 2); r["peak_vram_MiB"] = int(torch.cuda.max_memory_allocated() / 2 ** 20) if a.device == "cuda" else None
        arr = np.stack([np.asarray(result["fields"][n], dtype=np.float32) for n in out_names]); del result, fields
        t5 = time.time(); grid = box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440)); r["regrid_out_box_s"] = round(time.time() - t5, 2); del arr
        surface = grid[:4].reshape(4, 1, 121, 240); level = grid[4:].reshape(6, 13, 121, 240); assert np.isfinite(grid).all()
        dest = scratch / f"profile_{tag}_{a.stamps[1]}.npz"; t6 = time.time(); np.savez_compressed(dest, surface=surface, level=level, latitude=LAT, longitude=LON, pressure_hpa=P); r["write_s"] = round(time.time() - t6, 2); r["write_bytes"] = dest.stat().st_size
        r["total_s"] = round(time.time() - t0, 2); r["pass"] = tag
        return r, dest

    rec["pass1_cold"], d1 = one_pass("cold")
    rec["pass2_warm"], d2 = one_pass("warm")
    rec["replay_consistency"] = {"bitwise_equal_cold_vs_warm": bool(np.array_equal(np.load(d1)["surface"], np.load(d2)["surface"]) and np.array_equal(np.load(d1)["level"], np.load(d2)["level"]))}
    d1.unlink(); d2.unlink()
    rec["note"] = "timing only; cold = first read of these shards in this process (HDD, page cache not pre-warmed by this process), warm = second read"
    out.write_text(json.dumps(rec, indent=1) + "\n"); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
