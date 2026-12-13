#!/usr/bin/env python3
"""obs_time_pilot Phase D-METAR driver: prepare / smoke / profile / queue / status for the M1 / L6 / H6 arms.

  python scripts/run_obs_time.py --stage prepare                 # configs + preparation.json (needs the full cache)
  python scripts/run_obs_time.py --stage smoke --gpu 3 --arm h6 --seed 42
  python scripts/run_obs_time.py --stage profile --gpu 3
  python scripts/run_obs_time.py --stage queue --gpu 3           # claims unclaimed runs (one process per GPU)
  python scripts/run_obs_time.py --stage status

The queue is designed for TWO independent single-GPU processes (GPU 2 and GPU 3): each scans the plan in order and
atomically claims the first run that has neither ``result.json`` nor a live lock, so no run is executed twice and no
GPU waits for the other.  Small/Base/NC-Wide/DA-Metadata and radiosonde arms are not part of this plan.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import obs_time_lib as olib  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
OUT = olib.OUT
PLAN = [(arm, seed) for seed in olib.SEEDS for arm in olib.ARMS]   # m1 s42, l6 s42, h6 s42, m1 s43, l6 s43, h6 s43


_LOGFILE = None


def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    if _LOGFILE is not None:
        with open(_LOGFILE, "a") as f:
            f.write(line + "\n")


def stage_prepare(a):
    man = olib.cache_manifest()
    if man["problems"]:
        raise SystemExit(f"cache has {len(man['problems'])} problem cycles; fix before prepare")
    sigs = olib.dataset_signatures()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs").mkdir(exist_ok=True)
    prep = {"complete": True, "signatures": sigs, "loss_statistics_sha256": olib.lib.sha256_file(olib.lib.LOSS_STATS), "cache_signature": olib.CACHE_SIG,
            "cache_manifest_sha256": olib.lib.sha256_file(olib.CACHE_DIR / "manifest.json"), "cache_cycles": man["cycles"], "alias_excluded": man["alias_excluded"],
            "plan": [f"{arm}_s{seed}" for arm, seed in PLAN], "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    olib.lib.atomic_json(OUT / "preparation.json", prep)
    for arm, seed in PLAN:
        cfg = olib.build_config(arm, seed)
        olib.lib.atomic_json(OUT / "configs" / f"{arm}_s{seed}.json", cfg)
    log(json.dumps(prep, indent=1))


def _train_cmd(arm, seed, output, resume=None, trial=False, steps=None, val_indices=None, train_indices=None):
    cfg = OUT / "configs" / f"{arm}_s{seed}.json"
    if trial and steps:   # smoke: trial budget = steps, so the trainer runs its final checks and writes result.json
        c = json.loads(Path(cfg).read_text()); c["trial_steps"] = int(steps); c["trial_validate_every"] = int(steps)
        cfg = Path(output) / "config_smoke.json"; Path(output).mkdir(parents=True, exist_ok=True); Path(cfg).write_text(json.dumps(c, indent=1))
    cmd = [PY, "-u", str(ROOT / "scripts/train_obs_time.py"), "--config", str(cfg), "--preparation", str(OUT / "preparation.json"), "--output", str(output), "--arm", arm]
    if trial:
        cmd += ["--trial"]
    if val_indices:
        cmd += ["--val-indices-json", str(val_indices)]
    if train_indices:
        cmd += ["--train-indices-json", str(train_indices)]
    if resume:
        cmd += ["--resume", str(resume)]
    return cmd


def stage_smoke(a):
    out = OUT / "smoke" / f"{a.arm}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    cmd = _train_cmd(a.arm, a.seed, out, trial=True, steps=a.steps, val_indices=(Path(a.val_indices) if a.val_indices else None), train_indices=(Path(a.train_indices) if a.train_indices else None))
    log(" ".join(cmd))
    rc = subprocess.call(cmd, env=env, cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(rc)
    r = json.loads((out / "result.json").read_text())
    hist = r["validation_history"]
    log(f"smoke {a.arm} s{a.seed}: loss trend {hist[0]['score'] if hist else None} -> {hist[-1]['score']}, checks {r['checks']}, parameters {r['parameters']}")
    print(json.dumps({"checks": r["checks"], "parameters": r["parameters"], "convolution_sha256": r["convolution_sha256"], "history": hist}, indent=1))


def stage_profile(a):
    """Step-time / memory of each arm on real cached samples (forward+backward), a few dozen steps; no checkpoints kept."""
    import torch
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    from torch.utils.data import DataLoader, Subset
    import error_balanced_trainer as trainer
    from error_balanced import balanced_loss
    stats = olib.lib.loss_statistics()
    rows = {}
    for arm in olib.ARMS:
        olib.ExpData.arm = arm
        ds = olib.ExpData(ROOT, "train")
        idx = [i for i in range(len(ds)) if (olib.CACHE_DIR / (ds.valid_time(i).strftime("%Y%m%dT%H") + ".pt")).exists()]
        idx = idx[:: max(1, len(idx) // 6)][:6]                       # 6 cached cycles spread over the available range
        loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, collate_fn=olib.collate, num_workers=2, multiprocessing_context="spawn")
        model = olib.make_model(arm, 42).to(device); opt = torch.optim.AdamW(model.parameters(), lr=0.)
        times = []; torch.cuda.reset_peak_memory_stats()
        n = 0
        for batch in loader:
            x, obs, hist, y = olib.pack(batch, device)
            if n >= 2:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = balanced_loss(model(x, obs, hist)["analysis"], y, stats["loss_weights"]); loss.backward(); opt.step()
            torch.cuda.synchronize()
            if n >= 2:
                times.append(time.perf_counter() - t0)
            n += 1
        rows[arm] = {"step_ms_median": 1e3 * sorted(times)[len(times) // 2], "step_ms_all": [round(1e3 * t) for t in times], "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20,
                     "parameters": sum(p.numel() for p in model.parameters()), "tokens_batch": int(obs["observation_mask"].sum()),
                     "history_visible_fraction": float(hist["mask"].sum() / hist["mask"].numel())}
        del model, opt, loader, ds
        torch.cuda.empty_cache()
        log(f"profile {arm}: {rows[arm]}")
    olib.lib.atomic_json(OUT / "profile" / f"profile_gpu{a.gpu}.json", {"rows": rows, "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": torch.cuda.get_device_name(0)})
    print(json.dumps(rows, indent=1))


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except Exception:  # noqa: BLE001
        return False


def stage_queue(a):
    global _LOGFILE
    OUT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    _LOGFILE = OUT / "logs" / f"queue_gpu{a.gpu}.log"
    qlock = OUT / f"queue_gpu{a.gpu}.lock"
    if qlock.exists() and _pid_alive(qlock.read_text().strip()):
        log(f"queue on gpu {a.gpu} already running pid={qlock.read_text().strip()}"); return 0
    qlock.write_text(str(os.getpid()))
    status_path = OUT / "queue_status.json"
    state = json.loads(status_path.read_text()) if status_path.exists() else {"runs": []}
    try:
        for arm, seed in PLAN:
            rd = olib.run_dir(arm, seed)
            if (rd / "result.json").exists():
                continue
            lock = rd / "queue.lock"
            if lock.exists():
                pid = lock.read_text().strip()
                if _pid_alive(pid):
                    log(f"{arm}_s{seed} claimed by pid {pid}; skip"); continue
            rd.mkdir(parents=True, exist_ok=True)
            # atomic claim: O_EXCL create
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
            except FileExistsError:
                continue
            resume = rd / "last.pt" if (rd / "last.pt").exists() else None
            lp = OUT / "logs" / f"{arm}_s{seed}.log"; lf = open(lp, "ab")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
            cmd = _train_cmd(arm, seed, rd, resume=resume)
            entry = {"run": f"{arm}_s{seed}", "gpu": a.gpu, "queue_pid": os.getpid(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resume": bool(resume)}
            state["runs"].append(entry); olib.lib.atomic_json(status_path, state)
            log(f"spawn {arm}_s{seed} on gpu {a.gpu} resume={bool(resume)}")
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
            while True:
                time.sleep(60)
                rc = p.poll()
                if rc is not None:
                    break
            lf.close()
            entry.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "rc": rc}); olib.lib.atomic_json(status_path, state)
            log(f"done {arm}_s{seed} rc={rc}")
            lock.unlink(missing_ok=True)
            if rc != 0:
                # one automatic retry from last.pt (same rule as Step 8.5)
                resume = rd / "last.pt" if (rd / "last.pt").exists() else None
                lf = open(lp, "ab"); entry = {"run": f"{arm}_s{seed}", "gpu": a.gpu, "queue_pid": os.getpid(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resume": bool(resume), "retry": True}
                state["runs"].append(entry); olib.lib.atomic_json(status_path, state)
                p = subprocess.Popen(_train_cmd(arm, seed, rd, resume=resume), env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
                rc = p.wait(); lf.close()
                entry.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "rc": rc}); olib.lib.atomic_json(status_path, state)
                log(f"retry done {arm}_s{seed} rc={rc}")
                if rc != 0:
                    (rd / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        log("no runnable arms left for this queue process")
    finally:
        qlock.unlink(missing_ok=True)


def stage_status(a):
    rows = []
    for arm, seed in PLAN:
        rd = olib.run_dir(arm, seed)
        r = {"run": f"{arm}_s{seed}", "complete": (rd / "result.json").exists(), "failed": (rd / "FAILED").exists()}
        if (rd / "result.json").exists():
            res = json.loads((rd / "result.json").read_text())
            r.update(best_step=res["best_step"], score=res["selected_validation"]["score"], t2m=res["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"], wall_h=round(res["wall_seconds"] / 3600, 2))
        elif (rd / "epochs.jsonl").exists():
            ep = [json.loads(l) for l in (rd / "epochs.jsonl").read_text().splitlines()]
            r.update(epochs_done=len(ep), step=ep[-1]["step"], last_score=ep[-1]["validation_score"], last_t2m=ep[-1]["validation_t2m_rmse_K"])
        lock = rd / "queue.lock"
        r["claimed_by"] = (lock.read_text().strip() if lock.exists() and _pid_alive(lock.read_text().strip()) else None)
        rows.append(r)
    print(json.dumps(rows, indent=1))
    if (OUT / "queue_status.json").exists():
        print(json.dumps(json.loads((OUT / "queue_status.json").read_text())["runs"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("prepare", "smoke", "profile", "queue", "status"))
    ap.add_argument("--gpu", type=int, default=3); ap.add_argument("--arm", default="h6", choices=olib.ARMS); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=60); ap.add_argument("--val-indices", default=None, help="smoke: JSON list of val indices (e.g. a day whose cache exists)"); ap.add_argument("--train-indices", default=None, help="smoke: JSON list of train indices")
    a = ap.parse_args()
    {"prepare": stage_prepare, "smoke": stage_smoke, "profile": stage_profile, "queue": stage_queue, "status": stage_status}[a.stage](a)


if __name__ == "__main__":
    main()
