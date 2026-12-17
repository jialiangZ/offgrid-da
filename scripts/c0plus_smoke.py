#!/usr/bin/env python
"""Phase C0+ §3 engineering driver: C1 configs with the frozen neighbour policy, Meta/Wind real-batch smokes (B0 / selected Full
re-verified), resume test for a Meta arm, and the two-card data-loading test.  Everything under ``outputs/obs_selection_h6/c0plus/``;
GPU 2 / 3 only, one arm per card; run inside tmux.

  python scripts/c0plus_smoke.py configs [--max-tokens-aircraft 12 --max-tokens-drifter 12 --selection nearest]
  CUDA_VISIBLE_DEVICES=2,3 python scripts/c0plus_smoke.py smoke --gpus 2 3 --arms a_meta a_wind d_meta ad_meta a_full d_full ad_full --loader-workers 4
  CUDA_VISIBLE_DEVICES=2 python scripts/c0plus_smoke.py resume --gpu 2 --arm ad_meta
  python scripts/c0plus_smoke.py io --n-files 40                 # cold-read throughput (page cache evicted with posix_fadvise), 1 vs 2 concurrent readers
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
import obs_time_lib as olib  # noqa: E402
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

PREPARATION = ROOT / "outputs/obs_time_pilot/preparation.json"
CONFIGS = CP.C0PLUS_DIR / "configs"; RUNS = CP.C0PLUS_DIR / "runs"; LOGS = CP.C0PLUS_DIR / "logs"
ARMS_ALL = ("b0", "a_full", "a_meta", "a_wind", "d_full", "d_meta", "ad_full", "ad_meta")


def policy(a):
    return dict(max_tokens=int(getattr(a, "max_tokens_aircraft", 12)), max_tokens_drifter=int(getattr(a, "max_tokens_drifter", 12)), selection=getattr(a, "selection", "nearest"))


def cmd_configs(a):
    CONFIGS.mkdir(parents=True, exist_ok=True)
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    for k, v in idx.items():
        if k.endswith("_json") or k in ("fit_2018_2019_train_split", "validation_2020_train_split", "pilot_2021_val_split"):
            (CONFIGS / f"{k.replace('_split', '')}_indices.json").write_text(json.dumps(v))
    for arm in ARMS_ALL:
        for seed in (42, 43):
            cfg = hlib.build_config(arm, seed, loader_workers=a.loader_workers, **policy(a))
            cfg["phase"] = "C1"; cfg["name"] = f"obs_selection_h6_c1_{arm}_s{seed}"
            cfg["frozen"] = {"neighbour_policy": cfg["neighbour_policy"], "land_sea_mask": str((CP.MASK / "era5_lsm_1p5.npz").relative_to(ROOT)),
                             "pre_registration": "docs/experiment_logs/<C1 pre-registration file>", "plan": "docs/OBSERVATION_SELECTION_PLAN.md @ c8f69b1 §C1/§D"}
            (CONFIGS / f"{arm}_s{seed}.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str) + "\n")
    print("configs:", len(ARMS_ALL) * 2, "| policy", policy(a), "| cache signatures", {k: v[:12] for k, v in hlib.cache_signatures().items()})


def _cmd(arm, seed, out, extra, workers):
    return [str(ROOT / ".venv/bin/python"), "scripts/train_h6_sources.py", "--config", str(CONFIGS / f"{arm}_s{seed}.json"), "--preparation", str(PREPARATION), "--output", str(out),
            "--arm", arm, "--loader-workers", str(workers), *extra]


def _launch(arm, seed, gpu, out, extra, workers, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)); out.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    f = (LOGS / log).open("a"); f.write(f"# {timestamp()} CUDA_VISIBLE_DEVICES={gpu} {' '.join(_cmd(arm, seed, out, extra, workers))}\n"); f.flush()
    return subprocess.Popen(_cmd(arm, seed, out, extra, workers), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT), f


def cmd_smoke(a):
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    tri = CONFIGS / "smoke_train_indices.json"; vai = CONFIGS / "smoke_val_indices.json"
    tri.write_text(json.dumps(idx["fit_2018_2019_train_split"])); vai.write_text(json.dumps(idx["validation_2020_train_split"]))
    common = ["--trial", "--val-split", "train", "--val-indices-json", str(vai), "--train-indices-json", str(tri)]
    pending = list(a.arms); running = {}; results = {}; t0 = time.time()
    while pending or running:                                            # one arm per card
        busy = {v[2] for v in running.values()}; free = [g for g in a.gpus if g not in busy]
        while pending and free:
            arm = pending.pop(0); g = free.pop(0); out = RUNS / arm / f"seed{a.seed}"
            prc, f = _launch(arm, a.seed, g, out, common, a.loader_workers, f"smoke_{arm}_s{a.seed}.log"); running[arm] = (prc, out, g, f)
            print(f"{timestamp()} START {arm} on GPU {g}", flush=True)
        time.sleep(5)
        for arm in [k for k in running]:
            prc, out, g, f = running[arm]
            if prc.poll() is not None:
                f.close(); res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
                results[arm] = {"rc": prc.returncode, "gpu": g, "loader_workers": a.loader_workers, "result": res}
                print(f"{timestamp()} END {arm} rc {prc.returncode} GPU {g}", "score", res["selected_validation"]["score"] if res else None,
                      "compute s", round(res["training_compute_seconds"]) if res else None, "data wait s", round(res["data_wait_seconds"], 1) if res else None,
                      "checks", {k: v for k, v in (res or {}).get("checks", {}).items() if isinstance(v, bool)} if res else None, flush=True)
                del running[arm]
    cfg = json.loads((CONFIGS / f"{a.arms[0]}_s{a.seed}.json").read_text()) if (CONFIGS / f"{a.arms[0]}_s{a.seed}.json").exists() else {}
    prev = CP.C0PLUS_DIR / f"smoke_results_s{a.seed}.json"
    merged = json.loads(prev.read_text())["runs"] if prev.exists() else {}
    merged.update(results)
    atomic_json(prev, {"generated": timestamp(), "git_head": git_head(), "gpus": a.gpus, "loader_workers": a.loader_workers, "arms": sorted(merged), "last_batch_arms": a.arms,
                       "policy": cfg.get("neighbour_policy", policy(a)), "cache_signatures": hlib.cache_signatures(), "parallel_wall_seconds_last_batch": round(time.time() - t0), "runs": merged})


def cmd_resume(a):
    out = RUNS / f"{a.arm}_resume" / f"seed{a.seed}"
    if out.exists():
        import shutil; shutil.rmtree(out)
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    common = ["--trial", "--val-split", "train", "--val-indices-json", str(CONFIGS / "smoke_val_indices.json"), "--train-indices-json", str(CONFIGS / "smoke_train_indices.json")]
    rc = []
    for extra, log in ((["--stop-after-steps", "100"], f"resume_{a.arm}_s{a.seed}_part1.log"), (["--resume", str(out / "last.pt")], f"resume_{a.arm}_s{a.seed}_part2.log")):
        prc, f = _launch(a.arm, a.seed, a.gpu, out, common + extra, a.loader_workers, log); prc.wait(); f.close(); rc.append(prc.returncode)
    full = RUNS / a.arm / f"seed{a.seed}"
    c1 = torch_load(out / "last.pt"); c2 = torch_load(full / "last.pt")
    same = c1["step"] == c2["step"]; diff = max(float((c1["model"][k].float() - c2["model"][k].float()).abs().max()) for k in c2["model"] if c2["model"][k].dtype.is_floating_point) if same else None
    r1 = json.loads((out / "result.json").read_text())["selected_validation"]["score"]; r2 = json.loads((full / "result.json").read_text())["selected_validation"]["score"]
    res = {"arm": a.arm, "rc": rc, "same_final_step": same, "final_step": c2["step"], "max_param_abs_diff": diff, "validation_score_resumed": r1, "validation_score_uninterrupted": r2,
           "run_to_run_nondeterminism_baseline_max_abs_w": 4.5e-6, "note": "bitwise equality is not attainable (GPU kernels); the C0 baseline for two uninterrupted identical runs is 4.4-4.5e-6"}
    atomic_json(CP.C0PLUS_DIR / f"resume_{a.arm}_s{a.seed}.json", res); print(res)


def torch_load(p):
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)


def _reader(ids_path, out_path):
    """Child (separate process): load the listed sample indices and dump per-sample seconds (no CUDA; no forked xarray state)."""
    import json as _json
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import h6_sources_lib as _hlib
    _hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}; ds = _hlib.SourceExpData(ROOT, "train")
    ids = _json.loads(Path(ids_path).read_text()); t0 = time.time(); per = []
    for i in ids:
        t1 = time.time(); ds[i]; per.append(time.time() - t1)
    Path(out_path).write_text(_json.dumps({"n": len(ids), "wall": time.time() - t0, "per": per}))


def cmd_io(a):
    """Cold-read throughput of the per-cycle inputs: background npz files (HDD) evicted from the page cache with posix_fadvise(DONTNEED),
    then the cached cycles (fit 2018–2019 + validation 2020 design cycles, which all have source caches) loaded by 1 and by 2 concurrent
    reader processes, each on its own subset (like two trainings on two cards)."""
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}; ds = hlib.SourceExpData(ROOT, "train")
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text()); ids = [int(i) for i in idx["fit_2018_2019_train_split"] + idx["validation_2020_train_split"]]
    rng = np.random.default_rng(0); ids = [ids[k] for k in rng.permutation(len(ids))][:a.n_files]
    files = [(i, ROOT / f"outputs/single_da_12_aifs_background/backgrounds/background_{pd.Timestamp(ds.valid_time(i)).strftime('%Y%m%dT%H')}.npz") for i in ids]
    files = [(i, b) for i, b in files if b.exists()]; evict = [str(b) for _, b in files]

    def _evict(paths):
        for pth in paths:
            fd = os.open(pth, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    def run(nproc):
        _evict(evict); time.sleep(2)
        chunks = [files[k::nproc] for k in range(nproc)]; tmp = CP.PROFILE / "io_tmp"; tmp.mkdir(parents=True, exist_ok=True)
        procs = []; paths = []
        for j, c in enumerate(chunks):
            ip = tmp / f"ids_{nproc}_{j}.json"; op = tmp / f"out_{nproc}_{j}.json"; ip.write_text(json.dumps([i for i, _ in c])); op.unlink(missing_ok=True); paths.append(op)
            procs.append(subprocess.Popen([str(ROOT / ".venv/bin/python"), __file__, "_reader", str(ip), str(op)], cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}))
        t0 = time.time(); rcs = [p.wait() for p in procs]; wall = time.time() - t0
        outs = [json.loads(p.read_text()) for p in paths]; per = [x for o in outs for x in o["per"]]; total = sum(b.stat().st_size for _, b in files)
        return {"n_processes": nproc, "rcs": rcs, "n_files": len(files), "background_MiB": total / 2 ** 20, "wall_s": wall, "s_per_sample_median": float(np.median(per)), "s_per_sample_p95": float(np.percentile(per, 95)),
                "samples_per_s": len(files) / wall, "background_MiB_per_s": total / 2 ** 20 / wall}

    res = {"generated": timestamp(), "note": "background npz evicted from the page cache before each run (posix_fadvise DONTNEED); METAR/source caches (NVMe) and the ERA5 reference not evicted; readers are separate processes with 4 threads",
           "runs": [run(1), run(2), run(1), run(2)]}
    atomic_json(CP.PROFILE / "io_cold_read.json", res); print(json.dumps(res, indent=1))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_reader":
        _reader(sys.argv[2], sys.argv[3]); return
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs"); p.add_argument("--max-tokens-aircraft", type=int, default=12); p.add_argument("--max-tokens-drifter", type=int, default=12); p.add_argument("--selection", default="nearest", choices=("nearest", "stratified"))
    p.add_argument("--loader-workers", type=int, default=4); p.set_defaults(fn=cmd_configs)
    p = sub.add_parser("smoke"); p.add_argument("--gpus", type=int, nargs="+", default=[2]); p.add_argument("--seed", type=int, default=42); p.add_argument("--arms", nargs="+", default=["a_meta", "a_wind", "d_meta", "ad_meta"])
    p.add_argument("--loader-workers", type=int, default=4); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("resume"); p.add_argument("--gpu", type=int, default=2); p.add_argument("--seed", type=int, default=42); p.add_argument("--arm", default="ad_meta"); p.add_argument("--loader-workers", type=int, default=4); p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("io"); p.add_argument("--n-files", type=int, default=40); p.set_defaults(fn=cmd_io)
    if len(sys.argv) > 1 and sys.argv[1] == "_reader":
        _reader(sys.argv[2], sys.argv[3]); return
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
