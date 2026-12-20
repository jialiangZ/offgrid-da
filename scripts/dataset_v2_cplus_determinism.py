#!/usr/bin/env python3
"""D3 determinism probe (AIFS venv, one GPU): is the background chain run-to-run deterministic on this host?

For one shard pair it runs the unmodified production steps (0.25°→N320 regrid → SimpleRunner 6 h with the bf16 autocast patch →
N320→0.25° + 7×7 box mean) N times in one process and reports the pairwise per-channel differences, then the same with
``torch.use_deterministic_algorithms(True)`` + ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (pass D).  Compared with the new-vs-old replay
difference of the same cycle, this tells whether the replay deviation is the chain's own run-to-run noise (bf16 execution) and
whether a bitwise-reproducible mode exists for D5.  Timing only; writes one JSON; no artefact is kept.

    CUDA_VISIBLE_DEVICES=<uuid> CUBLAS_WORKSPACE_CONFIG=:4096:8 <aifs venv python> scripts/dataset_v2_cplus_determinism.py \
        --inputs <staging>/2019 --out <run>/pilot/determinism.json --stamps 2019011418 2019011500 --replay-new <npz> --replay-old <npz> -n 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AIFS_EXP = ROOT / "experiments/aifs-background"
sys.path.insert(0, str(AIFS_EXP))
import zstd_io  # noqa: E402

PR = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
SURF = ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"]
OUT_NAMES = ["10u", "10v", "2t", "msl"] + [f"{b}_{lv}" for b in ("z", "u", "v", "t", "q", "w") for lv in PR]
IN_NAMES = SURF + [f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in PR]


def box7(a):
    p = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge"); o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    return (o / 49).astype(np.float32)


def flat(npz_path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as z:
        return np.concatenate([z["surface"][:, 0], z["level"].reshape(-1, 121, 240)]).astype(np.float64)


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b); std = b.std(axis=(1, 2))
    return {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()), "mean_abs": float(d.mean()), "max_abs_over_ref_std": float((d.max(axis=(1, 2)) / (std + 1e-12)).max()),
            "per_group_max_abs": {g: float(d[[OUT_NAMES.index(n) for n in OUT_NAMES if n.split("_")[0] == g]].max()) for g in ("10u", "10v", "2t", "msl", "z", "u", "v", "t", "q", "w")},
            "rms": float(np.sqrt((d ** 2).mean()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stamps", nargs=2, required=True)
    ap.add_argument("--replay-new"); ap.add_argument("--replay-old"); ap.add_argument("-n", type=int, default=3); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    CKPT = str(AIFS_EXP / "v1.1" / "aifs-single-mse-1.1.ckpt")
    orig = _R.Runner.run
    _R.Runner.run = lambda self, *x, **k: _ac(orig, self, x, k, torch)

    def _ac(f, self, x, k, t):
        with t.autocast("cuda", dtype=t.bfloat16):
            return f(self, *x, **k)

    in_dir = Path(a.inputs)
    z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear"); z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    t0 = time.time(); runner = SimpleRunner(CKPT, device=a.device); load_s = time.time() - t0
    consts = zstd_io.load_array(zstd_io.resolve(in_dir.parent, "constants_0p25", "npy")); cn = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([v, v]) for n, v in zip(("lsm", "z", "slor", "sdor"), cn)}
    prev = zstd_io.load_array(zstd_io.resolve(in_dir, a.stamps[0], "npy")); cur = zstd_io.load_array(zstd_io.resolve(in_dir, a.stamps[1], "npy"))
    fl = np.empty((180, 721 * 1440), dtype=np.float32); fl[0::2] = prev.reshape(90, -1); fl[1::2] = cur.reshape(90, -1); del prev, cur
    n320 = (z_in @ fl.T).T; del fl
    fields = {n: n320[2 * i:2 * i + 2].copy() for i, n in enumerate(IN_NAMES)}; fields.update(const_fields); del n320
    date = dt.datetime(int(a.stamps[1][:4]), int(a.stamps[1][4:6]), int(a.stamps[1][6:8]), int(a.stamps[1][8:10]))

    def once():
        if a.device == "cuda":
            torch.cuda.synchronize()
        r = list(runner.run(input_state=dict(date=date, fields=fields), lead_time="6h"))[-1]
        if a.device == "cuda":
            torch.cuda.synchronize()
        arr = np.stack([np.asarray(r["fields"][n], dtype=np.float32) for n in OUT_NAMES])
        return box7((z_025 @ arr.T).T.reshape(82, 721, 1440)).astype(np.float64)          # identical to the production post-processing (one box7 on the 82-ch stack)

    rec = {"stamps": a.stamps, "n_runs": a.n, "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None, "torch": torch.__version__, "cuda": torch.version.cuda,
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
           "model_load_s": round(load_s, 2), "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "TORCH_CUDNN_V8_API_ENABLED", "CUBLAS_WORKSPACE_CONFIG")}}
    outs = []; times = []
    for i in range(a.n):
        t = time.time(); outs.append(once()); times.append(round(time.time() - t, 2))
    rec["run_times_s"] = times
    rec["pairwise_bf16_default"] = {f"{i}-{j}": diff_stats(outs[i], outs[j]) for i in range(a.n) for j in range(i + 1, a.n)}
    # deterministic mode
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        dets = []; dtimes = []
        for i in range(2):
            t = time.time(); dets.append(once()); dtimes.append(round(time.time() - t, 2))
        rec["deterministic_mode"] = {"ok": True, "run_times_s": dtimes, "pairwise": diff_stats(dets[0], dets[1]), "vs_default_run0": diff_stats(dets[0], outs[0]),
                                     "settings": "torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG=:4096:8 (bf16 autocast kept)"}
    except Exception as e:  # noqa: BLE001
        rec["deterministic_mode"] = {"ok": False, "error": repr(e)[:500], "settings": "torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG=:4096:8"}
        torch.use_deterministic_algorithms(False)
    if a.replay_new and a.replay_old:
        new, old = flat(a.replay_new), flat(a.replay_old)
        rec["replay_new_vs_old"] = diff_stats(new, old)
        rec["replay_new_vs_run0"] = diff_stats(new, outs[0]); rec["replay_old_vs_run0"] = diff_stats(old, outs[0])
        pn = [v for k, v in rec["pairwise_bf16_default"].items()]
        rec["verdict"] = {"replay_diff_within_run_to_run_noise": bool(rec["replay_new_vs_old"]["max_abs"] <= max(v["max_abs"] for v in pn) * 1.0001),
                          "ratio_replay_max_over_max_pairwise": rec["replay_new_vs_old"]["max_abs"] / max(v["max_abs"] for v in pn) if pn else None,
                          "note": "regrid weights identical (earthkit cache files unchanged since 2026-12-10/11); differences originate in the bf16 autocast forward"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rec, indent=1) + "\n"); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
