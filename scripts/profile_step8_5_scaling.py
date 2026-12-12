"""Resource profile for one Step 8.5 (scale, arm): warm-up, >=50 measured steps, validation estimate.

Writes <out>/profile.json.  Launched as a separate process per combo by run_step8_5_scaling.py --stage profile
so that GPU/CPU memory readings are clean.  The HDD-concurrency test launches the NC and DA procs of the
same scale simultaneously on one GPU and compares against the single-task numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import step8_5_scaling_lib as lib  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from offgrid_da.data.multivar_dataset import multivar_collate  # noqa: E402
from error_balanced import balanced_loss  # noqa: E402
import error_balanced_trainer as trainer  # noqa: E402
import train_step8_5_scaling as tst  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
COMBOS = [(s, a) for s in lib.SCALES for a in ("nc", "da")] + [("base", "nc_wide"), ("base", "da_metadata")]


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def profile_one(scale, arm, out: Path, warmup=10, steps=60, val_cycles=16, loader_workers=4, tag=""):
    torch.manual_seed(42); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0")
    lib.bind_experiment()
    stats = lib.loss_statistics()
    t_setup = time.time()
    train = lib.ExpData(ROOT, "train"); val = lib.ExpData(ROOT, "val")
    setup_seconds = time.time() - t_setup
    wide = json.loads((lib.OUT / "audit/nc_wide_search.json").read_text())[scale]["chosen"]["dim"] if arm == "nc_wide" else None
    model = lib.make_model(arm, scale, 42, wide_dim=wide).to(dev)
    params = lib.parameter_report(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    order = lib.sample_order(42, 0)[: warmup + steps]
    loader_args = {"batch_size": 1, "collate_fn": multivar_collate, "num_workers": loader_workers, "pin_memory": True,
                   "multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 2} if loader_workers else \
                  {"batch_size": 1, "collate_fn": multivar_collate, "num_workers": 0, "pin_memory": True}
    loader = DataLoader(Subset(train, order), shuffle=False, generator=torch.Generator().manual_seed(42), **loader_args)
    torch.cuda.reset_peak_memory_stats()
    step_ms, data_ms, first_batch_s = [], [], None
    t0 = time.time(); t_meas0 = None
    for i, batch in enumerate(loader):
        t_data = time.perf_counter()
        x, obs, y = trainer.pack(batch, dev); obs = lib.prepare_batch_obs(arm, obs)
        if first_batch_s is None:
            first_batch_s = time.time() - t0
        if i == warmup and t_meas0 is None:
            torch.cuda.synchronize(); t_meas0 = time.perf_counter()
        torch.cuda.synchronize(); begin = time.perf_counter()
        model.train(); opt.zero_grad(set_to_none=True)
        loss = balanced_loss(model(x, obs)["analysis"], y, stats["loss_weights"]); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        torch.cuda.synchronize(); elapsed = time.perf_counter() - begin
        if i >= warmup:
            step_ms.append(elapsed * 1e3); data_ms.append((begin - t_data) * 1e3)
    torch.cuda.synchronize(); train_seconds = time.perf_counter() - t_meas0  # measured window only (post-warmup)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20; peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    # validation estimate on fixed cycles (forward only, inference mode, fresh loader with 2 workers)
    val_args = dict(loader_args); val_args["num_workers"] = 2
    vloader = DataLoader(Subset(val, list(range(0, len(val), len(val) // val_cycles))[:val_cycles]), shuffle=False, **val_args)
    model.eval(); vms = []
    with torch.inference_mode():
        for j, batch in enumerate(vloader):
            torch.cuda.synchronize(); begin = time.perf_counter()
            x, obs, y = trainer.pack(batch, dev); obs = lib.prepare_batch_obs(arm, obs); model(x, obs)
            torch.cuda.synchronize()
            if j >= 2:
                vms.append((time.perf_counter() - begin) * 1e3)
    ck = out / "_tmp_ckpt.pt"; trainer.atomic_checkpoint(ck, {"model": model.state_dict(), "optimizer": opt.state_dict()})
    ck_bytes = ck.stat().st_size; ck.unlink()
    step_ms = np.array(step_ms); data_ms = np.array(data_ms)
    res = {"scale": scale, "arm": arm, "tag": tag, "parameters": params["total"], "wide_dim": wide, "loader_workers": loader_workers,
           "warmup": warmup, "measured_steps": int(len(step_ms)),
           "step_ms_median": float(np.median(step_ms)), "step_ms_p95": float(np.percentile(step_ms, 95)), "step_ms_mean": float(step_ms.mean()),
           "pack_ms_median": float(np.median(data_ms)), "pack_ms_p95": float(np.percentile(data_ms, 95)),
           "loader_wait_ms_derived": float(1e3 / res_wps - np.median(step_ms) - np.median(data_ms)) if (res_wps := len(step_ms) / train_seconds) else None,
           "throughput_steps_per_s": float(len(step_ms) / (step_ms.sum() / 1e3 + data_ms.sum() / 1e3)),
           "wall_steps_per_s": float(len(step_ms) / train_seconds),
           "gpu_peak_allocated_MiB": peak_alloc, "gpu_peak_reserved_MiB": peak_reserved,
           "cpu_rss_GiB": rss_gib(), "setup_seconds": setup_seconds, "first_batch_seconds": first_batch_s,
           "val_forward_ms_median": float(np.median(vms)), "val_cycles_measured": len(vms),
           "estimated_full_validation_minutes_1460": float(np.median(vms) * 1460 / 60e3),
           "checkpoint_bytes": ck_bytes, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    # wall-clock based budget: measured loop throughput (compute + any residual data wait) x 131,520 steps,
    # plus 30 full validations; checkpoint writes (2 per 1000 steps) are included in the loop measurement.
    res["estimated_train_hours_131520_steps"] = float(lib.EPOCHS * lib.TRAIN_CYCLES / res["wall_steps_per_s"] / 3600)
    res["estimated_validation_hours_30x1460"] = float(res["val_forward_ms_median"] * 1460 * lib.EPOCHS / 3.6e6)
    res["estimated_run_hours_30_epochs"] = res["estimated_train_hours_131520_steps"] + res["estimated_validation_hours_30x1460"]
    res["estimated_checkpoint_disk_GiB_132_saves_x2"] = ck_bytes * 2 * (lib.EPOCHS * lib.TRAIN_CYCLES // 1000 + 1) / 2**30
    (out / f"profile_{scale}_{arm}{tag}.json").write_text(json.dumps(res, indent=1))
    print("PROFILE", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    return res


def _child(scale, arm, out, tag, workers):
    cmd = [PY, "-u", __file__, "--combo", f"{scale}:{arm}", "--out", str(out), "--tag", tag, "--loader-workers", str(workers)]
    log = open(out / f"profile_{scale}_{arm}{tag}.log", "ab")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT)), log


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", default=None, help="scale:arm for a single child process")
    ap.add_argument("--out", type=Path, default=lib.OUT / "profile")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--loader-workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--concurrency-only", action="store_true")
    ap.add_argument("--skip-single", action="store_true")
    a = ap.parse_args(args)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.combo:
        scale, arm = a.combo.split(":")
        profile_one(scale, arm, a.out, steps=a.steps, loader_workers=a.loader_workers, tag=a.tag)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    rows = []
    if not a.concurrency_only and not a.skip_single:
        for scale, arm in COMBOS:
            p, lf = _child(scale, arm, a.out, "", a.loader_workers)
            rc = p.wait(); lf.close()
            if rc != 0:
                print(f"PROFILE FAILED {scale}/{arm} rc={rc}"); rows.append({"scale": scale, "arm": arm, "tag": "", "failed": rc}); continue
            rows.append(json.loads((a.out / f"profile_{scale}_{arm}.json").read_text()))
    # HDD / GPU concurrency: NC and DA of the same scale simultaneously on ONE GPU (as the queue does)
    conc = []
    if not a.skip_single or a.concurrency_only:
        for scale in ("tiny", "small", "base"):
            procs = []
            for arm in ("nc", "da"):
                p, lf = _child(scale, arm, a.out, "_conc", a.loader_workers); procs.append((arm, p, lf))
            for arm, p, lf in procs:
                rc = p.wait(); lf.close()
                if rc == 0:
                    r = json.loads((a.out / f"profile_{scale}_{arm}_conc.json").read_text()); r.update(concurrent_with=[x for x in ("nc", "da") if x != arm]); conc.append(r)
                else:
                    conc.append({"scale": scale, "arm": arm, "tag": "_conc", "failed": rc})
    # CSV
    keys = ["scale", "arm", "tag", "parameters", "loader_workers", "measured_steps", "step_ms_median", "step_ms_p95", "pack_ms_median", "loader_wait_ms_derived",
            "wall_steps_per_s", "gpu_peak_allocated_MiB", "gpu_peak_reserved_MiB", "cpu_rss_GiB", "val_forward_ms_median", "estimated_full_validation_minutes_1460",
            "checkpoint_bytes", "estimated_run_hours_30_epochs", "gpu", "torch"]
    allrows = rows + conc
    lines = [",".join(keys)]
    for r in allrows:
        lines.append(",".join(str(round(r.get(k, ""), 3)) if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys))
    (a.out / "profile.csv").write_text("\n".join(lines) + "\n")
    (a.out / "profile_all.json").write_text(json.dumps({"single": rows, "concurrent": conc, "gpu_index": a.gpu}, indent=1))
    print("wrote", a.out / "profile.csv")


if __name__ == "__main__":
    main()
