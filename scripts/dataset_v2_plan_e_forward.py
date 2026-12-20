#!/usr/bin/env python3
"""Plan E forward runner (AIFS venv): N independent +6 h AIFS forwards of one cycle with the *production* steps of
``experiments/aifs-background/run_aifs_background.py`` (0.25°→N320 linear regrid, SimpleRunner with the bf16 autocast patch, N320→0.25°
linear + 7×7 box mean, 82 channels, 121×240).  Each repeat is written in the production npz layout (``run<k>.npz``) plus a record
JSON: stamps, frame sha256, checkpoint sha256, regrid weight-matrix sha256, valid time, software / GPU / TF32 / seed, timings.
Used by R2 (calibration: 2 repeats in process A, 1 in a fresh process B) and by the monthly replay checks.  Timing / artefact only —
no tolerance logic lives here.

    CUDA_VISIBLE_DEVICES=<uuid> <aifs venv python> scripts/dataset_v2_plan_e_forward.py --inputs <dir>/2019 --stamps 2019010412 2019010418 --out <scratch> --repeats 2
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AIFS_EXP = ROOT / "experiments/aifs-background"
sys.path.insert(0, str(AIFS_EXP))
import zstd_io  # noqa: E402

SURFACE = ["10u", "10v", "2t", "msl"]; LEVEL_VARS = ["z", "u", "v", "t", "q", "w"]; PRESSURES = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LATITUDE = np.linspace(90, -90, 121); LONGITUDE = np.arange(240) * 1.5


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sparse_sha(m) -> str:
    csr = m.tocsr(); h = hashlib.sha256()
    h.update(np.ascontiguousarray(csr.data).tobytes()); h.update(np.ascontiguousarray(csr.indices).tobytes()); h.update(np.ascontiguousarray(csr.indptr).tobytes()); h.update(str(csr.shape).encode())
    return h.hexdigest()


def box7_stride6(a):
    p = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge"); o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    return (o / 49).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--stamps", nargs=2, required=True, help="t-12h (prev) and t-6h (cur) frame stamps")
    ap.add_argument("--out", required=True); ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--device", default="cuda"); ap.add_argument("--label", default="run")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); in_dir = Path(a.inputs)
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    import anemoi.inference, earthkit.regrid
    CKPT = str(AIFS_EXP / "v1.1" / "aifs-single-mse-1.1.ckpt")
    orig = _R.Runner.run

    def run_bf16(self, *x, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, *x, **k)
    _R.Runner.run = run_bf16
    f_prev = zstd_io.resolve(in_dir, a.stamps[0], "npy"); f_cur = zstd_io.resolve(in_dir, a.stamps[1], "npy")
    for f in (f_prev, f_cur):
        if not f.exists():
            raise SystemExit(f"missing frame {f}")
    frame_sha = [sha_file(f_prev), sha_file(f_cur)]
    ckpt_sha = sha_file(Path(CKPT))
    z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear"); z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    wm = {"in_0p25_to_n320_linear": sparse_sha(z_in), "out_n320_to_0p25_linear": sparse_sha(z_025)}
    t0 = time.time(); runner = SimpleRunner(CKPT, device=a.device); load_s = time.time() - t0
    consts = zstd_io.load_array(zstd_io.resolve(in_dir.parent, "constants_0p25", "npy")); consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([v, v]) for n, v in zip(("lsm", "z", "slor", "sdor"), consts_n320)}
    names = ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"] + [f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in PRESSURES]
    out_names = SURFACE + [f"{b}_{lv}" for b in LEVEL_VARS for lv in PRESSURES]
    prev = zstd_io.load_array(f_prev); cur = zstd_io.load_array(f_cur)
    flat = np.empty((180, 721 * 1440), dtype=np.float32); flat[0::2] = np.asarray(prev, dtype=np.float32).reshape(90, -1); flat[1::2] = np.asarray(cur, dtype=np.float32).reshape(90, -1); del prev, cur
    n320 = (z_in @ flat.T).T; del flat
    fields = {n: n320[2 * i:2 * i + 2].copy() for i, n in enumerate(names)}; fields.update(const_fields); del n320
    tstamp = dt.datetime(int(a.stamps[1][:4]), int(a.stamps[1][4:6]), int(a.stamps[1][6:8]), int(a.stamps[1][8:10]))
    valid = tstamp + dt.timedelta(hours=6)
    pressure_hpa = np.array(PRESSURES)
    times = []; outputs = []
    for k in range(a.repeats):
        if a.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        result = list(runner.run(input_state=dict(date=tstamp, fields=fields), lead_time="6h"))[-1]
        if a.device == "cuda":
            torch.cuda.synchronize()
        times.append(round(time.time() - t1, 3))
        arr = np.stack([np.asarray(result["fields"][n], dtype=np.float32) for n in out_names])
        grid = box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440))
        if not np.isfinite(grid).all():
            raise ValueError("non-finite forecast")
        dest = out / f"{a.label}{k}.npz"
        np.savez_compressed(dest, surface=grid[:4].reshape(4, 1, 121, 240), level=grid[4:].reshape(6, 13, 121, 240), latitude=LATITUDE, longitude=LONGITUDE, pressure_hpa=pressure_hpa)
        outputs.append({"file": dest.name, "sha256": sha_file(dest)})
        del result, arr, grid
    rec = {"label": a.label, "stamps": list(a.stamps), "frame_sha256": frame_sha, "valid_utc": valid.strftime("%Y-%m-%dT%H:%M:%SZ"), "init_utc": tstamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "checkpoint_sha256": ckpt_sha, "weight_matrices": wm, "repeats": a.repeats, "outputs": outputs, "forward_seconds": times, "model_load_s": round(load_s, 3), "regrid_and_load_s": round(time.time() - t0 - sum(times) - load_s, 3),
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "anemoi_inference": anemoi.inference.__version__, "earthkit_regrid": earthkit.regrid.__version__, "numpy": np.__version__,
                   "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                   "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "seed": torch.initial_seed(), "bf16_autocast": True, "pid": os.getpid()}}
    (out / f"{a.label}_record.json").write_text(json.dumps(rec, indent=1) + "\n"); print(json.dumps(rec))


if __name__ == "__main__":
    main()
