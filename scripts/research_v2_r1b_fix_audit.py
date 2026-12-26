#!/usr/bin/env python3
"""Research V2 · R1b-fix · F1 — statistics replay, physical-feature equivalence, sensitivity, META reuse, held-out identity audit and the
resource gate (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md §3; resume protocol docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md §2–§3).
One process per phase, on one pinned GPU 2 / 3 (GPU phases) or CUDA-hidden (CPU phases), in tmux.

    export OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_audit.py stats-cpu      # CPU: B1 numpy + independent float64 operator path
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_audit.py replay           # GPU: META full 2021 replay + held-out identity
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_audit.py bench            # GPU: 128-step timing + F2 / F3 projection
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_audit.py close           # CPU: f1/ready.json → F1_READY_FOR_S42 | F1_BLOCKED

Entry (resume protocol §2.2 / §2.3): the run must sit in ``F1_RESUMED`` with a verified ``resume_authorization.json`` (fail-closed: run id,
plans, code tree, historical evidence + ledger prefix, archived block); every GPU phase first checks that its planned occupancy fits the
stage's remaining allowance (new F1 ≤ 720 GPU·s; cumulative ≤ 6 h with F2 / F3 reserved) and re-checks live at part boundaries.  GPU seconds
are ledgered per process (whole wall clock, one event); CPU phases ledger ``gpu_seconds = 0``.

Phases (each ledgers its GPU seconds):
  ``xc-dump``   GPU — the 288 fixed 2018–2020 cycles: A0 analysis xc (the exact B1 construction, float32 state → float64) stored losslessly
                as float32 for the CPU statistics pass (no GPU is reserved while the float64 CPU path runs).
  ``stats-cpu`` CPU — (a) the B1 numpy path must reproduce the locked observation statistics bitwise (content sha f17ca2d6…); (b) an independent
                float64 accumulation through the model's physical operator (``Points`` via ``PreparedSource(knn=False)``: interpolation points only,
                no neighbour search, no output cast) must agree per source × variable (n / mean / std of y and d, rtol / atol 1e-6 per physical
                unit); (c) diagnostic: the same through ``_hxc_phys`` whose float32 output cast was located as the whole residual of the earlier
                attempts (not a gate).
  ``equiv``     GPU — on the 16 locked smoke ids the ACTUAL encoder inputs (y_norm / d_norm / h_norm) against the V1 float64 ``state_equiv``.
  ``sens``      GPU — after 3 warm-up steps on the train smoke ids: ∂L/∂y_phys per source, REAL response to a unit measurement perturbation,
                META bitwise invariance, A0 untouched; warm-up weights discarded.
  ``replay``    GPU — the original META s42 EMA best: SHA, pinned-vs-fixed bitwise forward / gradients / 3-step optimizer trajectory, the full
                1,460-cycle 2021 replay through the FIXED code reproducing the old selected per-cycle SSE bitwise (NC anchor = plan score), and
                in the same pass the held-out TRUE-station identity audit (roster / roles / aliases / overlaps / denominators vs the old
                report-weighted record / the 5,150 local-index error reproduced).  Per-cycle partials persist → a restart continues, never skips.
  ``bench``     GPU — 128-step REAL timing on the fixed sample order + the conservative F2 / F3 projection (weights discarded).
  ``smoke``     GPU — fixed smoke ids only (counted in new F1): xc-dump ×3 → stats ×3 → replay ×3 → F3 final ×3 (stand-in REAL weights, results
                discarded) → trainer 8 steps + resume round-trip → one equivalence row reproduced bitwise; the gate before any full run.
  ``close``     CPU — f1/ready.json bound to the authorization + evidence SHAs → R1BFIX_READY_FOR_S42 (state F1_READY_FOR_S42) or F1_BLOCKED.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

T_IMPORT0 = time.time()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v1.operator import state_equiv, bilinear  # noqa: E402
from offgrid_da.dataset_v1 import metar_view as V1M  # noqa: E402
from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402
import torch  # noqa: E402

F = X.R1BFIX; OLD = X.OLD_R1B_RUN_DIR; SEED = 42; RS = X.RESUME; RS2 = X.RESUME2
HELDOUT = {0: ("T2M", 2), 1: ("U10", 0), 2: ("V10", 1), 4: ("MSLP", 3)}                                      # METAR variable id → (name, surface channel); Td (3) unscored
ARMS_H = ("bg", "nc", "META_ema"); HVARS = ("T2M", "U10", "V10", "MSLP")
GPU_PHASES = ("smoke", "xc-dump", "replay", "bench", "equiv", "sens"); CPU_PHASES = ("stats-cpu", "close")
PLAN_EST = {"smoke": 200.0, "xc-dump": 150.0, "replay": 480.0, "bench": 240.0, "equiv": 60.0, "sens": 60.0}   # conservative GPU-seconds for the pre-reservation check (bench: F3 two-point cost probe + 128 steps + resume round-trip)
PHASE_DEADLINE = {"smoke": 300.0, "xc-dump": 420.0, "replay": 1500.0, "bench": 720.0, "equiv": 300.0, "sens": 300.0}   # whole-process wall-clock deadlines (HangGuard never heartbeated; an outer `timeout` backs them up)


def f1_dir() -> Path:
    d = X.RUN_DIR / "f1"; d.mkdir(parents=True, exist_ok=True); return d


OUT_TAG = "smoke"                                                                                                          # GPU smoke → f1/smoke (cleared first); CPU preflight → f1/preflight_cpu


def smoke_dir() -> Path:
    d = f1_dir() / OUT_TAG; d.mkdir(parents=True, exist_ok=True); return d


def setup(cuda: bool):
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    if cuda:
        return R.device_guard(), torch.device("cuda:0")
    return {"note": "CPU-only phase / preflight (CUDA hidden)"}, torch.device("cpu")


def _first(items):
    """collate for single-item batches with spawn workers (a lambda is not picklable)."""
    return items[0]


def _loader(ds, workers: int, ctx_mode: str | None):
    """workers>0: the given start method (spawn: GPU processes; fork: CPU-only processes); batch 1; no shuffle."""
    kw = {"multiprocessing_context": ctx_mode, "worker_init_fn": D.worker_init_fn} if workers else {}
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=_first, **kw)


# ---------------------------------------------------------------------------------------------- hang guard (engineering fix 3 diagnostics)
class HangGuard:
    """Arms ``faulthandler.dump_traceback_later`` + a daemon timer around a span that MUST make progress (first batch of a loader, a
    phase deadline).  If no ``heartbeat()`` arrives within ``seconds``, every thread's stack is dumped to the trace file, the GPU seconds
    spent so far (whole process wall) are ledgered as a HANG event, and the process group is killed — a hang never occupies the card
    silently and never costs more than the registered window (FINAL_RESUME_PLAN §2.2: ≤ 90 GPU·s short checks, 30–60 s first-batch
    window).  A timeout is a DIAGNOSTIC outcome, never a scientific failure."""

    def __init__(self, seconds: float, label: str, phase: str, trace_path: Path):
        self.seconds = float(seconds); self.label = label; self.phase = phase; self.trace_path = Path(trace_path); self.timer = None; self.fired = False

    def _fire(self):
        if self.fired:
            return
        self.fired = True
        try:
            import faulthandler
            with self.trace_path.open("a") as f:
                f.write(f"\n===== HANG {self.label}: no progress for {self.seconds:.0f} s at {R.timestamp()} =====\n"); f.flush()
                faulthandler.dump_traceback(file=f, all_threads=True)
        except Exception:  # noqa: BLE001
            pass
        try:
            X.ledger_add("inference", phase="F1", stage=f"F1-{self.phase}-HANG", gpu_seconds=round(time.time() - T_IMPORT0, 1), ok=False, error=f"HANG: no progress in {self.label} for {self.seconds:.0f} s (faulthandler stacks in {self.trace_path.name})",
                         note="diagnostic outcome (FINAL_RESUME_PLAN §2.2): the process group is killed; not a scientific failure", git_head=R.git_head(), device=os.environ.get("CUDA_VISIBLE_DEVICES"))
        except Exception:  # noqa: BLE001
            pass
        print(f"HANGGUARD FIRED: {self.label} no progress for {self.seconds:.0f} s — exiting", flush=True)
        os.killpg(os.getpgrp(), 9)

    def _arm(self):
        if self.timer is not None:
            self.timer.cancel()
        self.timer = threading.Timer(self.seconds, self._fire); self.timer.daemon = True; self.timer.start()

    def __enter__(self):
        self.trace_path.parent.mkdir(parents=True, exist_ok=True); self._arm(); print(f"HANGGUARD armed: {self.label} window {self.seconds:.0f} s", flush=True); return self

    def heartbeat(self):
        if not self.fired:
            self._arm()

    def __exit__(self, *exc):
        if self.timer is not None:
            self.timer.cancel()
        return False


# ---------------------------------------------------------------------------------------------- shared system
class Ctx:
    def __init__(self, device):
        self.device = device; self.stats = ST.decade_stats(); self.static = ST.StaticFields(); self.obs = D.load_obs_stats(OLD / "b1/obs_stats_s42.json", SEED)
        self.sys_real = TR.System(SEED, "REAL", device, self.obs, self.static); self.sys_meta = TR.System(SEED, "META", device, self.obs, self.static)
        self.g = self.static.tensor().to(device); self.w = torch.as_tensor(self.stats["weights"], dtype=torch.float32, device=device)
        self.mean64 = np.asarray(self.stats["mean"], np.float64); self.std64 = np.asarray(self.stats["std"], np.float64)


def a0(ctx, x):
    return B.a0_forward(ctx.sys_real.base, x, ctx.g)


# ---------------------------------------------------------------------------------------------- 1a. xc dump (GPU): the exact B1 construction
def xc_dump(ctx, workers, limit: int | None = None, smoke: bool = False, hang=None) -> dict:
    ids = stats_cycle_ids(); ids = ids[:limit] if limit else ids; t0 = time.time()
    ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids); loader = _loader(ds, workers, "spawn")
    mean_t = torch.as_tensor(ctx.stats["mean"], dtype=torch.float32, device=ctx.device)[None, :, None, None]; std_t = torch.as_tensor(ctx.stats["std"], dtype=torch.float32, device=ctx.device)[None, :, None, None]
    out = (smoke_dir() if smoke else f1_dir()) / ("xc32_smoke.npy" if smoke else "xc32_stats288.npy")
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(len(ids), 82, 121, 240)); lossless = True; per = []
    for i, it in enumerate(loader):
        xb = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None]
        with torch.no_grad():
            xc_n = ctx.sys_real.base(xb, ctx.g.expand(1, -1, -1, -1))["analysis"]
        xc64 = (xc_n[0] * std_t[0] + mean_t[0]).cpu().numpy().astype(np.float64)                                   # exactly fit_obs_stats' construction (float32 state → float64)
        x32 = xc64.astype(np.float32); lossless &= bool(np.array_equal(x32.astype(np.float64), xc64))             # float32 values are exactly representable
        arr[i] = x32; per.append({"sample_id": it["sample_id"], "sha256_float32": R.sha256_array(x32)})
        if hang:
            hang.heartbeat()
    arr.flush(); del arr
    assert len(per) == len(ids)
    doc = {"ids": ids, "ids_sha256": X.ids_sha(ids), "n": len(ids), "path": str(out), "file_sha256": R.sha256_file(out), "lossless_float32": lossless, "per_cycle": per,
           "construction": "xc_n = A0(background_normalized)['analysis'] (float32, deterministic kernels); xc64 = (xc_n * std + mean).astype(float64) as in fit_obs_stats / the F1 replays of 2026-12-25 16:00 / 16:06",
           "a0_sha256": ctx.sys_real.base_info["sha256"], "state_stats_sha256": ctx.stats["state_stats_sha256"], "git_head": R.git_head(), "seconds": round(time.time() - t0, 1), "device": str(ctx.device)}
    doc["ok"] = bool(lossless and doc["n"] == (limit or 288))
    R.atomic_json((smoke_dir() if smoke else f1_dir()) / ("xc_dump_smoke.json" if smoke else "xc_dump.json"), doc); return doc


# ---------------------------------------------------------------------------------------------- 1b. statistics (CPU): B1 numpy path + independent float64 operator path
def operator_float64(ps, src, xc64_t):
    """The model's physical operator (``Points``: periodic-longitude bilinear, ACARS log-p between the bracketing levels, 1050 hPa clamp)
    evaluated in float64 WITHOUT the ``.float()`` output cast of ``_hxc_phys``.  Located on 2026-12-25 (resume preflight): that cast — the
    model's own float32 numerics — was the ENTIRE residual of the 16:00 / 16:06 'independent' paths (float32 rounding of h_phys, ≤ 0.004 Pa on a
    1e5 Pa field, systematic enough to move a 288-cycle mean by 1e-5 Pa); with the cast removed the operator reproduces the V1 numpy
    ``state_equiv`` bitwise for every source × variable.  Returns {var: (h [1, N] float64, ok [1, N])}; Td has no operator."""
    out = {}
    with torch.no_grad():
        if src in ("metar", "drifter"):
            for var in (OB.METAR_VARS.values() if src == "metar" else OB.DRIFTER_VARS):
                if var == "Td":
                    continue
                v = ps.points.bilinear(xc64_t[:, M.SURF_CH[var]]); out[var] = (v, ps.points.inside[None] & torch.isfinite(v))
        else:
            for var in OB.ACARS_VARS:
                v, ok, _ = ps.points.level(xc64_t, M.LEVEL_CH[{"T": "t", "U": "u", "V": "v"}[var]]); out[var] = (v, ok)
    return out


def stats_cpu(workers, smoke: bool = False) -> dict:
    xc_doc = json.loads(((smoke_dir() if smoke else f1_dir()) / ("xc_dump_smoke.json" if smoke else "xc_dump.json")).read_text())
    if not xc_doc["ok"] or not xc_doc["lossless_float32"] or R.sha256_file(Path(xc_doc["path"])) != xc_doc["file_sha256"]:
        raise PermissionError("xc dump missing / not lossless / file changed since the dump")
    ids = stats_cycle_ids(); ids = ids[:xc_doc["n"]] if smoke else ids
    if ids != xc_doc["ids"]:
        raise PermissionError("xc dump ids differ from the 288 statistics ids")
    arr = np.load(xc_doc["path"], mmap_mode="r"); ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids); loader = _loader(ds, workers, "spawn"); t0 = time.time()     # spawn (never fork): safe with or without a CUDA context
    obs = D.load_obs_stats(OLD / "b1/obs_stats_s42.json", SEED); static = ST.StaticFields(); stats = ST.decade_stats()
    u = M.ObsIncrement(static.raw, obs, SEED, stats["mean"], stats["std"])                                        # CPU only — never moved to a device
    acc_np: dict = {}; acc_t64: dict = {k: D._Acc() for k in obs["keys"]}; acc_t32: dict = {k: D._Acc() for k in obs["keys"]}; acc_y_t: dict = {k: D._Acc() for k in obs["keys"]}; n = 0; n_tok = 0; t_ind = 0.0; h32_max = 0.0
    def _acc(hp, hp32, src, toks):                                                                                        # (b) float64 operator → gated; (c) the model's _hxc_phys (float32 output) → diagnostic
        mx = 0.0
        if src == "metar":
            var = toks["variable"]
            for vid, var_ in OB.METAR_VARS.items():
                sel = var == vid
                if not sel.any():
                    continue
                vals = toks["slot_values"][sel]; acc_y_t[f"metar/{var_}"].add(vals[toks["slot_mask"][sel]])   # y for every variable incl. Td
                if not OB.SUPPORTED[(src, var_)]:
                    continue                                                                                   # Td: no operator → no innovation (locked statistics have d.n = 0)
                h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); m = toks["slot_mask"][sel] & ok[sel][:, None]
                acc_t64[f"metar/{var_}"].add((vals - h[sel][:, None])[m])
                h3, _ = hp32[var_]; h3 = h3[0].numpy()[sel][:, None]; h_s = h[sel][:, None]; acc_t32[f"metar/{var_}"].add((vals - h3)[m])
                dif = np.abs(h3[:, 0] - h_s[:, 0]); mx = max(mx, float(dif[m.any(1)].max()) if m.any() else 0.0)
            return mx
        for var_ in (OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS):
            m = toks["masks"][var_]
            if not m.any():
                continue
            h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); vals = toks["values"][var_]
            acc_y_t[f"{src}/{var_}"].add(vals[m]); mm = m & ok; acc_t64[f"{src}/{var_}"].add((vals - h)[mm])
            h3, _ = hp32[var_]; h3 = h3[0].numpy(); acc_t32[f"{src}/{var_}"].add((vals - h3)[mm]); mx = max(mx, float(np.abs(h3 - h)[mm].max()) if mm.any() else 0.0)
        return mx
    for i, it in enumerate(loader):
        xc64 = np.asarray(arr[i], dtype=np.float64)
        for src in X.SOURCES:                                                                                      # (a) the B1 numpy path (V1 state_equiv, float64)
            D._accumulate_source(acc_np, src, it["observations"][src], xc64)
        ta = time.time()
        xc64_t = torch.as_tensor(xc64, dtype=torch.float64, device="cpu")[None]
        for src in X.SOURCES:                                                                                      # (b) independent float64 path through the model's physical operator
            toks = it["observations"][src]
            if not toks.get("n"):
                continue
            n_tok += int(toks["n"])
            with torch.no_grad():
                fake = M.PreparedSource(src, toks, "cpu", u.static_raw, u.q_unit, knn=False)                        # interpolation points only: no neighbour search
                hp = operator_float64(fake, src, xc64_t); hp32 = u._hxc_phys(xc64_t, fake)
            h32_max = max(h32_max, _acc(hp, hp32, src, toks))
        t_ind += time.time() - ta; n += 1
    assert n == len(ids)
    keys = {}
    for k in sorted(acc_np):
        a = acc_np[k]; keys[k] = {"y": a["y"].out(), "d": a["d"].out(), "supported": OB.SUPPORTED[tuple(k.split("/"))], "innovation_valid": bool(OB.SUPPORTED[tuple(k.split("/"))] and a["d"].n > 0),
                                  "n_valid_records": a["n_valid"], "age_h_mean": a["age"].s / a["age"].n if a["age"].n else None, "latency_min_mean": a["latency"].s / a["latency"].n if a["latency"].n else None,
                                  "n_negative_latency": a["n_negative_latency"]}
    body = {k: obs[k] for k in obs if k not in ("sha256", "elapsed_s")}
    rep = dict(body); rep["keys"] = keys; rep_sha = D.obs_stats_sha(rep) if n == 288 else None
    locked = obs["keys"]; np_match = {k: {"n_y": keys[k]["y"]["n"] == locked[k]["y"]["n"], "n_d": keys[k]["d"]["n"] == locked[k]["d"]["n"], "mean_y_bitwise": keys[k]["y"]["mean"] == locked[k]["y"]["mean"],
                                          "std_y_bitwise": keys[k]["y"]["std"] == locked[k]["y"]["std"], "mean_d_bitwise": keys[k]["d"]["mean"] == locked[k]["d"]["mean"], "std_d_bitwise": keys[k]["d"]["std"] == locked[k]["d"]["std"]} for k in keys}
    ind = {}
    def _close(x, r):                                                                                                          # plan: rtol ≤ 1e-6, atol ≤ 1e-6 (each physical unit): |x−r| ≤ atol + rtol·|r|
        return abs(x - r) <= 1e-6 + 1e-6 * abs(r)
    for k in sorted(acc_t64):
        a = acc_t64[k]; y = acc_y_t[k]; m_, s_ = (a.s / a.n, math.sqrt(max(a.s2 / a.n - (a.s / a.n) ** 2, 0.0))) if a.n else (0.0, 1.0)
        my_, sy_ = (y.s / y.n, math.sqrt(max(y.s2 / y.n - (y.s / y.n) ** 2, 0.0))) if y.n else (0.0, 1.0)
        ind[k] = {"n_d": a.n, "n_y": y.n, "mean_d": m_, "std_d": s_, "mean_y": my_, "std_y": sy_,
                  "abs_diff": {"mean_d": abs(m_ - locked[k]["d"]["mean"]), "std_d": abs(s_ - locked[k]["d"]["std"]), "mean_y": abs(my_ - locked[k]["y"]["mean"]), "std_y": abs(sy_ - locked[k]["y"]["std"])},
                  "bitwise_vs_locked": {"mean_d": m_ == locked[k]["d"]["mean"], "std_d": s_ == locked[k]["d"]["std"], "mean_y": my_ == locked[k]["y"]["mean"], "std_y": sy_ == locked[k]["y"]["std"]}}
        ind[k]["allclose"] = {"mean_d": _close(m_, locked[k]["d"]["mean"]), "std_d": _close(s_, locked[k]["d"]["std"]), "mean_y": _close(my_, locked[k]["y"]["mean"]), "std_y": _close(sy_, locked[k]["y"]["std"])}
        ind[k]["ok"] = bool(a.n == locked[k]["d"]["n"] and y.n == locked[k]["y"]["n"] and all(ind[k]["allclose"].values()))
    diag = {}                                                                                                                # (c) the model's own float32 operator output (diagnostic, not gated)
    for k in sorted(acc_t32):
        a = acc_t32[k]; b_ = acc_t64[k]
        if a.n:
            m_, s_ = a.s / a.n, math.sqrt(max(a.s2 / a.n - (a.s / a.n) ** 2, 0.0)); m64, s64 = b_.s / b_.n, math.sqrt(max(b_.s2 / b_.n - (b_.s / b_.n) ** 2, 0.0))
            diag[k] = {"n": a.n, "mean_d": m_, "std_d": s_, "abs_diff_vs_locked": {"mean_d": abs(m_ - locked[k]["d"]["mean"]), "std_d": abs(s_ - locked[k]["d"]["std"])}, "abs_diff_vs_float64_operator": {"mean_d": abs(m_ - m64), "std_d": abs(s_ - s64)},
                       "allclose_vs_locked_1e-6": _close(m_, locked[k]["d"]["mean"]) and _close(s_, locked[k]["d"]["std"])}
        else:
            diag[k] = {"n": 0}
    out = {"n_cycles": n, "ids_sha256": X.ids_sha(ids), "locked_content_sha256": obs["sha256"], "b1_numpy_path_content_sha256": rep_sha, "b1_path_reproduces_locked_sha": (rep_sha == obs["sha256"]) if n == 288 else None,
           "b1_path_bitwise": np_match, "independent_float64_operator_path": ind, "independent_path_device": "cpu (Points operator in float64 without the _hxc_phys float32 output cast; reproduces the V1 numpy operator bitwise)",
           "knn_false_skips_neighbour_search_only": True, "n_tokens_independent_path": n_tok, "independent_path_seconds": round(t_ind, 1),
           "model_float32_operator_path_hxc_phys_diagnostic": {"note": "the model's _hxc_phys returns float32 (its own numerics); the float32 rounding of h_phys is the whole residual of the 2026-12-25 16:00 / 16:06 attempts (not CUDA FMA); covered by the F0 equivalence tolerance; NOT a gate here",
                                                               "max_abs_h_float32_minus_float64_per_cycle_max": h32_max, "per_key": diag, "n_keys_not_within_1e-6_of_locked": [k for k, v in diag.items() if v.get("n") and not v["allclose_vs_locked_1e-6"]]}, "xc_dump": {k: xc_doc[k] for k in ("ids_sha256", "file_sha256", "lossless_float32", "a0_sha256", "state_stats_sha256")},
           "units": {"metar/T2M": "K", "metar/U10": "m/s", "metar/V10": "m/s", "metar/MSLP": "Pa", "aircraft/T": "K", "aircraft/U": "m/s", "aircraft/V": "m/s", "drifter/T2M": "K", "drifter/MSLP": "Pa"},
           "tolerance": {"b1_path": "bitwise (n / mean / std) + content sha", "independent_path": "rtol/atol 1e-6 per physical unit"}, "seconds": round(time.time() - t0, 1), "git_head": R.git_head(), "cpu_only": True,
           "max_abs_diff": {k: max(v["abs_diff"].values()) for k, v in ind.items()}, "b1_path_keys": keys, "b1_path_content_sha256_replayed": rep_sha,
           "historical_b1_reproductions": sorted(p.name for p in f1_dir().glob("obs_stats_replay_attempt*.json") if json.loads(p.read_text()).get("b1_path_reproduces_locked_sha") is True)}
    full = n == 288
    out["ok"] = bool(full and out["b1_path_reproduces_locked_sha"] and all(all(vv for kk, vv in v.items()) for v in np_match.values()) and all(v["ok"] for v in ind.values()))
    R.atomic_json((smoke_dir() if smoke else f1_dir()) / ("obs_stats_replay_smoke.json" if smoke else "obs_stats_replay.json"), out); return out


# ---------------------------------------------------------------------------------------------- 2. physical feature equivalence on the smoke ids
def equivalence_rows(ctx, datasets) -> tuple[list, dict]:
    u = ctx.sys_real.u; mean64 = ctx.mean64; std64 = ctx.std64; rows = []; dn_all = defaultdict(list); hp_err = {"abs": 0.0, "rel": 0.0}; hn_err = {"abs": 0.0}; worst_d = {"abs": 0.0, "rel": 0.0}
    for ds, role in datasets:
        for i in range(len(ds)):
            it = ds[i]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None]
            with torch.no_grad():
                a = a0(ctx, x); xc_n = a["xc_norm"]; xc_phys = xc_n * ctx.sys_real.std_t + ctx.sys_real.mean_t
            xc64 = xc_phys[0].cpu().numpy().astype(np.float64)
            for src in X.SOURCES:
                toks = it["observations"][src]
                if not toks.get("n"):
                    continue
                with torch.no_grad():
                    ps = M.PreparedSource(src, toks, ctx.device, u.static_raw, u.q_unit); hn = u._hxc(xc_phys, ps); hp = u._hxc_phys(xc_phys, ps)
                    x_in = u._metar_inputs(ps, hn, True, hp) if src == "metar" else (u._report_inputs(ps, hn, True, OB.ACARS_VARS, [ps.p_ratio[:, None], ps.p_source, ps.p_gt_1000, ps.below_orog, ps.ialt_orog, ps.ialt_ok], hp) if src == "aircraft" else u._report_inputs(ps, hn, True, OB.DRIFTER_VARS, [ps.elev[:, None], (ps.elev - ps.orog / 1000.0)[:, None], ps.elev_ok], hp))
                lat = toks["lat"].astype(np.float64); lon = toks["lon"].astype(np.float64); p = toks["p_hpa"].astype(np.float64) if src == "aircraft" else None
                ref = state_equiv(xc64, src, lat, lon, p, mode="logp", surface_clamp_hpa=1050.0)
                xcn = (xc64 - mean64[:, None, None]) / std64[:, None, None]; refn = state_equiv(xcn, src, lat, lon, p, mode="logp", surface_clamp_hpa=1050.0)
                if src == "metar":
                    for vid, var in OB.METAR_VARS.items():
                        sel = toks["variable"] == vid
                        if not sel.any() or var == "Td":
                            continue
                        hpv, ok = hp[var]; r = ref[var]; m = r["valid"][sel]
                        e_abs = float(np.abs(hpv[0].cpu().numpy()[sel][m] - r["value"][sel][m]).max()); e_rel = e_abs / max(1e-12, float(np.abs(r["value"][sel][m]).max()))
                        hp_err = {"abs": max(hp_err["abs"], e_abs), "rel": max(hp_err["rel"], e_rel)}
                        hn_val = hn[var][0][0].double().cpu().numpy()[sel]; e_n = float(np.abs(hn_val[m] - refn[var]["value"][sel][m]).max()); hn_err["abs"] = max(hn_err["abs"], e_n)
                        st = ctx.obs["keys"][f"metar/{var}"]; my, sy = st["y"]["mean"], st["y"]["std"]; md, sd = st["d"]["mean"], st["d"]["std"]
                        y_ref = (toks["slot_values"][sel] - my) / sy; d_ref = ((toks["slot_values"][sel] - np.nan_to_num(r["value"][sel], nan=0.0)[:, None] - md) / sd) * toks["slot_mask"][sel]
                        xn = x_in[sel].cpu().numpy(); da = float(np.abs(xn[:, :, 1] - d_ref).max()); dr = float((np.abs(xn[:, :, 1] - d_ref) / np.maximum(np.abs(d_ref), 1e-6)).max())
                        worst_d = {"abs": max(worst_d["abs"], da), "rel": max(worst_d["rel"], dr)}
                        ya = float(np.abs(xn[:, :, 0] - y_ref).max())
                        rows.append({"sample_id": it["sample_id"], "role": role, "source": src, "variable": var, "n": int(sel.sum()), "h_phys_max_abs_err": e_abs, "h_phys_max_rel_err": e_rel, "h_norm_max_abs_err": e_n, "y_norm_max_abs_err": ya, "d_norm_max_abs_err": da, "d_norm_max_rel_err": dr})
                        dn_all[f"metar/{var}"].append(xn[:, :, 1][toks["slot_mask"][sel]])
                else:
                    for j, var in enumerate((OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS)):
                        m_ = toks["masks"][var]; r = ref[var]; mm = m_ & r["valid"]
                        hpv, ok = hp[var]; e_abs = float(np.abs(hpv[0].cpu().numpy()[mm] - r["value"][mm]).max()); e_rel = e_abs / max(1e-12, float(np.abs(r["value"][mm]).max()))
                        hp_err = {"abs": max(hp_err["abs"], e_abs), "rel": max(hp_err["rel"], e_rel)}
                        st = ctx.obs["keys"][f"{src}/{var}"]; my, sy = st["y"]["mean"], st["y"]["std"]; md, sd = st["d"]["mean"], st["d"]["std"]
                        d_ref = ((toks["values"][var] - np.nan_to_num(r["value"], nan=0.0) - md) / sd) * mm; y_ref = (toks["values"][var] - my) / sy * m_
                        xn = x_in.cpu().numpy(); da = float(np.abs(xn[:, 4 * j + 1] - d_ref).max()); dr = float((np.abs(xn[:, 4 * j + 1] - d_ref) / np.maximum(np.abs(d_ref), 1e-6)).max()); ya = float(np.abs(xn[:, 4 * j] - y_ref).max())
                        worst_d = {"abs": max(worst_d["abs"], da), "rel": max(worst_d["rel"], dr)}
                        rows.append({"sample_id": it["sample_id"], "role": role, "source": src, "variable": var, "n": int(mm.sum()), "h_phys_max_abs_err": e_abs, "h_phys_max_rel_err": e_rel, "h_norm_max_abs_err": None, "y_norm_max_abs_err": ya, "d_norm_max_abs_err": da, "d_norm_max_rel_err": dr})
                        dn_all[f"{src}/{var}"].append(xn[:, 4 * j + 1][mm])
    return rows, {"dn": dn_all, "hp": hp_err, "hn": hn_err, "d": worst_d}


def equivalence(ctx, workers) -> dict:
    t0 = time.time()
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE); val = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE)
    rows, parts = equivalence_rows(ctx, ((fit, "da_train"), (val, "validation"))); dn_all = parts["dn"]; hp_err = parts["hp"]; hn_err = parts["hn"]; worst_d = parts["d"]
    dist = {}
    for k, parts_ in dn_all.items():
        v = np.concatenate(parts_) if parts_ else np.array([]); v = v[np.isfinite(v)]
        dist[k] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None, "std": float(v.std()) if len(v) else None, "q": {f"p{q}": float(np.percentile(v, q)) for q in (0.1, 1, 50, 99, 99.9)} if len(v) else {}, "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None,
                   "frac_abs_gt_10": float((np.abs(v) > 10).mean()) if len(v) else None, "frac_abs_gt_50": float((np.abs(v) > 50).mean()) if len(v) else None}
    out = {"ids": {"train": TRAIN_SMOKE, "eval": EVAL_SMOKE}, "rows": rows, "h_phys_vs_v1_float64": hp_err, "h_norm_vs_v1_float64": hn_err, "d_norm_vs_v1_float64": worst_d,
           "y_norm_max_abs_err": max(r["y_norm_max_abs_err"] for r in rows), "d_norm_distribution_REAL": dist, "tolerances": {"h_phys": "rtol 2e-6 / atol 1e-5", "d_norm": "rtol 1e-5 / atol 2e-3"},
           "old_formula_note": "the original R1b fed (y_phys − h_norm − μ_d)/σ_d; by construction that column is NOT produced any more (tests/test_research_v2_r1b_fix.py shows it fails the tolerance)",
           "seconds": round(time.time() - t0, 1), "git_head": R.git_head()}
    out["ok"] = bool(hp_err["rel"] <= 2e-6 and worst_d["abs"] <= 2e-3 and out["y_norm_max_abs_err"] <= 2e-3)
    R.atomic_json(f1_dir() / "physical_feature_equivalence.json", out); return out


# ---------------------------------------------------------------------------------------------- 3. sensitivity / gradients (train smoke ids only)
def sensitivity(ctx) -> dict:
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE); t0 = time.time(); sysr = ctx.sys_real; sysm = ctx.sys_meta; u = sysr.u
    items = [fit[i] for i in range(len(fit))]; xs = [torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None] for it in items]; ys = [torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(ctx.device)[None] for it in items]
    opt = torch.optim.AdamW(u.parameters(), lr=3e-4)                                                                     # warm-up weights are DISCARDED after this part
    for step in range(3):
        for x, y, it in zip(xs, ys, items):
            opt.zero_grad(); TR.balanced_loss(sysr.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); opt.step()
    assert float(u.head_surface[-1].weight.abs().max()) > 0
    rec = {"warmup_steps": 3, "head_moved": True, "per_cycle": []}
    for x, y, it in zip(xs, ys, items):
        prep = M.prepare_batch(it["observations"], ctx.device, u.static_raw, u.q_unit)
        for s in X.SOURCES:                                                                                             # measurement tensors become leaves
            if prep[s].n == 0:
                continue
            if s == "metar":
                prep[s].slot_values = prep[s].slot_values.clone().requires_grad_(True)
            else:
                for v in prep[s].values:
                    prep[s].values[v] = prep[s].values[v].clone().requires_grad_(True)
        with torch.no_grad():
            a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysr.std_t + sysr.mean_t
        u.zero_grad(); out = u(a["features"], xc, xc_phys, prep, "REAL"); loss = TR.balanced_loss(out["analysis"], y, ctx.w); loss.backward()
        gy = {}
        for s in X.SOURCES:
            if prep[s].n == 0:
                continue
            if s == "metar":
                g_ = prep["metar"].slot_values.grad; m_ = prep["metar"].slot_mask; g = g_[m_].abs()
            else:
                g = torch.cat([prep[s].values[v].grad[prep[s].masks[v]].abs() for v in prep[s].values])
            gy[s] = {"n": int(g.numel()), "q50": float(g.median()) if g.numel() else None, "q90": float(g.quantile(0.9)) if g.numel() else None, "q99": float(g.quantile(0.99)) if g.numel() else None, "max": float(g.max()) if g.numel() else None, "frac_zero": float((g == 0).float().mean()) if g.numel() else None}
        enc_grads = {name: sum(float(p.grad.abs().sum()) for p in u.get_submodule(name).parameters() if p.grad is not None) for name in ("metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "query", "fuse", "head_surface", "head_upper")}
        with torch.no_grad():                                                                                          # unit perturbation of every valid measurement: REAL must respond, META must not
            obs_p = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in it["observations"].items()}
            for s in obs_p:
                for k in ("values", "slot_values"):
                    if k in obs_p[s]:
                        if isinstance(obs_p[s][k], dict):
                            for v_ in obs_p[s][k]:
                                obs_p[s][k][v_] = np.where(obs_p[s][k][v_] != 0, obs_p[s][k][v_].astype(np.float64) + 1.0, obs_p[s][k][v_])
                        else:
                            a_ = obs_p[s][k]; obs_p[s][k] = np.where(a_ != 0, a_.astype(np.float64) + 1.0, a_)
            real0 = sysr.forward(x, it["observations"], want_diagnostics=True); meta0 = sysm.forward(x, it["observations"])
            real1 = sysr.forward(x, obs_p); meta1 = sysm.forward(x, obs_p)
            d_real = float((real1["analysis"] - real0["analysis"]).abs().max()); d_meta = float((meta1["analysis"] - meta0["analysis"]).abs().max()); d_real_rel = d_real / max(1e-12, float(real0["analysis"].abs().max()))
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); gm1 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, obs_p)["analysis"], y, ctx.w).backward(); gm2 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        meta_grads_bitwise = all(torch.equal(gm1[k], gm2[k]) for k in gm1) and gm1.keys() == gm2.keys()
        rec["per_cycle"].append({"sample_id": it["sample_id"], "dL_dy": gy, "encoder_grad_sums": enc_grads, "real_delta_max": d_real, "real_delta_rel": d_real_rel, "meta_delta_max": d_meta, "finite": bool(torch.isfinite(real1["analysis"]).all()),
                                 "meta_grads_bitwise_invariant": meta_grads_bitwise, "tokens": real0["diagnostics"]["n_tokens"], "inc_rms_norm": real0["diagnostics"]["increment_rms_norm"]})
    rec["base_untouched"] = bool(sysr.base_unchanged() and all(p.grad is None for p in sysr.base.parameters()))
    rec["all_real_respond"] = all(r["real_delta_max"] > 0 and r["finite"] for r in rec["per_cycle"]); rec["all_meta_invariant"] = all(r["meta_delta_max"] == 0.0 and r["meta_grads_bitwise_invariant"] for r in rec["per_cycle"])
    rec["all_dL_dy_nonzero"] = all(all(v["frac_zero"] is not None and v["frac_zero"] < 1.0 and v["max"] > 0 for v in r["dL_dy"].values()) for r in rec["per_cycle"])
    rec["all_encoder_grads_nonzero"] = all(all(v > 0 for v in r["encoder_grad_sums"].values()) for r in rec["per_cycle"])
    # discard the warm-up weights: fresh systems with the original seed init for everything that follows
    ctx.sys_real = TR.System(SEED, "REAL", ctx.device, ctx.obs, ctx.static); ctx.sys_meta = TR.System(SEED, "META", ctx.device, ctx.obs, ctx.static)
    rec["init_sha_after_reset"] = ctx.sys_real.u_init_sha256; rec["reset_ok"] = bool(ctx.sys_real.u_init_sha256 == ctx.sys_meta.u_init_sha256)
    rec["ok"] = bool(rec["base_untouched"] and rec["all_real_respond"] and rec["all_meta_invariant"] and rec["all_dL_dy_nonzero"] and rec["all_encoder_grads_nonzero"] and rec["reset_ok"])
    rec["seconds"] = round(time.time() - t0, 1); rec["git_head"] = R.git_head()
    R.atomic_json(f1_dir() / "sensitivity_gradients.json", rec); return rec


# ---------------------------------------------------------------------------------------------- held-out identity audit accumulators (pure functions — unit-tested)
def heldout_accumulators() -> dict:
    return {"station_acc": defaultdict(lambda: [0.0, 0]), "local_acc": defaultdict(lambda: [0.0, 0]), "per_day": defaultdict(lambda: [0.0, 0]), "per_var_counts": defaultdict(int)}


def heldout_interpolate(fields: dict, lat, lon, var) -> tuple[dict, np.ndarray]:
    """V1 bilinear of every arm's PHYSICAL surface field at the held-out stations at t: {arm: values [n]} and the common validity [n]."""
    n = len(var); mv = {k: np.full(n, np.nan, np.float64) for k in fields}; ok = np.zeros(n, bool)
    for vid, (vname, ch) in HELDOUT.items():
        sv = var == vid
        if not sv.any():
            continue
        for k_, f in fields.items():
            m, o = bilinear(f[0, ch].cpu().numpy().astype(np.float64), lat[sv], lon[sv]); mv[k_][sv] = m; ok[sv] = o
    return mv, ok


def heldout_accumulate(acc: dict, var, val_, gids, local_idx, day, mv: dict, ok) -> None:
    """Accumulate the squared errors of one cycle's held-out reports from the pre-interpolated arm values.  ``gids`` = stable ids from the frozen
    stations.csv (−1 unknown), ``local_idx`` = the per-cycle LOCAL positions (the original scorer's erroneous cross-cycle key)."""
    for vid, (vname, ch) in HELDOUT.items():
        sv = var == vid
        if not sv.any():
            continue
        acc["per_var_counts"][vname] += int(sv.sum())
        for k_ in ARMS_H:
            se = (mv[k_][sv] - val_[sv]) ** 2; good = ok[sv] & np.isfinite(se)
            da = acc["per_day"][f"{day}:{vname}:{k_}"]; da[0] += float(se[good].sum()); da[1] += int(good.sum())
            for g_, e_ in zip(gids[sv][good], se[good]):
                sa = acc["station_acc"][(int(g_), vname, k_)]; sa[0] += float(e_); sa[1] += 1
            for li, e_ in zip(local_idx[sv][good], se[good]):
                la_ = acc["local_acc"][(int(li), vname, k_)]; la_[0] += float(e_); la_[1] += 1


def heldout_summaries(acc: dict, tbl: dict) -> dict:
    station_acc = acc["station_acc"]; inv = {v: k for k, v in tbl["gid"].items()}
    station_eq = {f"{vname}:{k_}": (math.sqrt(np.mean([sa[0] / sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_])) if any(True for (g_, vv, k2) in station_acc if vv == vname and k2 == k_) else None) for vname in HVARS for k_ in ARMS_H}
    report_eq = {f"{vname}:{k_}": (math.sqrt(sum(sa[0] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_) / sum(sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_)) if any(True for (g_, vv, k2) in station_acc if vv == vname and k2 == k_) else None) for vname in HVARS for k_ in ARMS_H}
    counts = {f"{vname}:{k_}": sum(sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_) for vname in HVARS for k_ in ARMS_H}
    local_eq = {f"{vname}:{k_}": (math.sqrt(np.mean([la_[0] / la_[1] for (li, vv, k2), la_ in acc["local_acc"].items() if vv == vname and k2 == k_])) if any(True for (li, vv, k2) in acc["local_acc"] if vv == vname and k2 == k_) else None) for vname in HVARS for k_ in ARMS_H}
    names_by_var = {v: sorted({inv[g_] for (g_, vv, k_) in station_acc if vv == v and k_ == "META_ema"}) for v in HVARS}; all_names = set().union(*[set(v) for v in names_by_var.values()])
    return {"station_equal": station_eq, "report_equal": report_eq, "counts": counts, "local_index_equal_historical_error": local_eq, "n_local_idx": len({li for (li, vv, k2) in acc["local_acc"]}),
            "n_stations_gid": len({g_ for (g_, vv, k2) in acc["station_acc"]}), "names_by_var": names_by_var, "all_names": all_names}


# ---------------------------------------------------------------------------------------------- 4+5. META reuse (full 2021 replay) + held-out identity audit
def meta_replay(ctx, workers, limit: int | None = None, smoke: bool = False, guard=None, hang=None) -> tuple[dict, dict]:
    t0 = time.time(); sysm = ctx.sys_meta; dev = ctx.device; u = sysm.u; outd = smoke_dir() if smoke else f1_dir(); tag = "_smoke" if smoke else ""
    best_p = OLD / "b3/META_s42/best.pt"; sha = R.sha256_file(best_p); ok_sha = sha == F["old_meta_s42_best_sha256"]; last_p = OLD / "b3/META_s42/last.pt"; sha_last = R.sha256_file(last_p)
    ck = torch.load(best_p, map_location="cpu", weights_only=False); shadow = ck["ema"]["shadow"]
    old_res = json.loads((OLD / "b3/META_s42/result.json").read_text()); last_res_sha = {"best_pt_sha256_recorded": old_res.get("best_pt_sha256"), "last_pt_sha256_recorded": old_res.get("last_pt_sha256")}
    # (b) pinned-vs-fixed bitwise on the 16 smoke ids with the OLD EMA weights loaded into both (forward + h_norm features)
    old_mod = fixref.load_pinned_model_module(); u_pin = old_mod.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    u_fix = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    u_pin.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_fix.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_pin.eval(); u_fix.eval()
    ds_ctx = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE); ds_fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE)
    bitwise = {"forward": True, "h_norm_features": True, "n_samples": 0, "grads": None, "optimizer_trajectory_3_steps": None}
    for ds in (ds_ctx, ds_fit):
        for i in range(len(ds) if not limit else min(2, len(ds))):
            it = ds[i]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(dev)[None]
            with torch.no_grad():
                a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], dev, u_fix.static_raw, u_fix.q_unit)
                o_n = u_fix(a["features"], xc, xc_phys, prep, "META"); o_o = u_pin(a["features"], xc, xc_phys, prep, "META")
                bitwise["forward"] &= bool(torch.equal(o_n["analysis"], o_o["analysis"]) and torch.equal(o_n["obs_increment"], o_o["obs_increment"]))
                for src in X.SOURCES:
                    if prep[src].n:
                        hn = u_fix._hxc(xc_phys, prep[src]); hn_o = u_pin._hxc(xc_phys, prep[src])
                        for var in hn:
                            if hn[var][0].numel():
                                bitwise["h_norm_features"] &= bool(torch.equal(hn[var][0], hn_o[var][0]) and torch.equal(hn[var][1], hn_o[var][1]))
            bitwise["n_samples"] += 1
    # gradients and a 3-step AdamW trajectory on ONE smoke batch, both implementations from the ORIGINAL seed-42 init
    it = ds_ctx[0]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(dev)[None]; y = torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(dev)[None]
    u_pin_i = old_mod.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev); u_fix_i = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    assert TR.param_sha(u_pin_i) == TR.param_sha(u_fix_i) == old_res["u_init_sha256"]
    with torch.no_grad():
        a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], dev, u_fix_i.static_raw, u_fix_i.q_unit)
    u_fix_i.zero_grad(); u_pin_i.zero_grad(); TR.balanced_loss(u_fix_i(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward(); TR.balanced_loss(u_pin_i(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward()
    bitwise["grads"] = bool(all(torch.equal(pn.grad, po.grad) for (kn, pn), (ko, po) in zip(u_fix_i.named_parameters(), u_pin_i.named_parameters()) if pn.grad is not None) and any(p.grad is not None for p in u_fix_i.parameters()))
    of = torch.optim.AdamW(u_fix_i.parameters(), lr=3e-4); oo = torch.optim.AdamW(u_pin_i.parameters(), lr=3e-4)
    for _ in range(3):
        for o_, uu in ((of, u_fix_i), (oo, u_pin_i)):
            o_.zero_grad(); TR.balanced_loss(uu(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward(); o_.step()
    bitwise["optimizer_trajectory_3_steps"] = bool(TR.param_sha(u_fix_i) == TR.param_sha(u_pin_i))
    del u_pin, u_fix, u_pin_i, u_fix_i, of, oo
    if hang:
        hang.heartbeat(); print(f"REPLAY bitwise part done ({bitwise['n_samples']} ids) t={time.time() - T_IMPORT0:.0f}s", flush=True)
    # (c) full 1,460-cycle replay through the FIXED code with the OLD META EMA best + (d) held-out identity audit in the same pass
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"))
    # engineering fix 3 (FINAL_RESUME_PLAN §2.2): the replay loader uses SPAWN like every other loader of this project — the fork context
    # after the parent had built its CUDA context / opened HDF5 handles is the prime suspect of the 2026-12-25 22:05 hang (314 GPU·s, no cycle).
    # Workers only decode numpy / xarray and never touch CUDA; collate_r1b / _first are module-level (picklable).
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if workers else {}
    loader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=D.collate_r1b, pin_memory=(dev.type == "cuda"), **kw)
    strata = ctx.static.strata(); latw = MT.lat_weights(dev); strat_t = {k: torch.as_tensor(v, device=dev) for k, v in strata.items()}
    mean = torch.as_tensor(ctx.stats["mean"], dtype=torch.float32, device=dev)[:, None, None]; std = torch.as_tensor(ctx.stats["std"], dtype=torch.float32, device=dev)[:, None, None]
    old_sel = {}
    for l in (OLD / "b3/META_s42/per_cycle_val_selected.jsonl").read_text().splitlines():
        r = json.loads(l); old_sel[r["sample_id"]] = r
    old_held = json.loads((OLD / "b4/heldout_s42.json").read_text())
    tbl = OB.load_station_table(); held_list = {n for n, r_ in tbl["role"].items() if r_ == "heldout"}; ctx_list = {n for n, r_ in tbl["role"].items() if r_ == "context"}
    # ---- partial persistence: a restart continues from the per-cycle records (no cycle is ever skipped or re-counted)
    pdir = outd / f"replay_partial{tag}"; pdir.mkdir(parents=True, exist_ok=True); pc_path = pdir / "per_cycle.jsonl"
    done = {}
    if pc_path.exists():
        for l in pc_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l); done[r["sample_id"]] = r
    sse_m = np.zeros(82); sse_nc = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; max_rel = 0.0; max_rel_nc = 0.0; strata_ok = True; n_resumed = 0
    id_rows = []; roles_bad = []; overlap = []; time_mismatch = []; alias_hits = []; ctx_roles_bad = []; ctx_names_all = set(); held_names_all = set(); status_counts = defaultdict(int)
    acc = heldout_accumulators(); t1 = time.time(); gpu_s = 0.0; n_gpu_cycles = 0
    def rebuild(r):
        nonlocal sse_m, sse_nc, sse_bg, den, n, max_rel, max_rel_nc, strata_ok, held_names_all, ctx_names_all
        sse_m += np.asarray(r["sse"]); sse_nc += np.asarray(r["sse_nc"]); sse_bg += np.asarray(r["sse_bg"]); den += float(r["den"]); n += 1; max_rel = max(max_rel, float(r["max_rel"])); max_rel_nc = max(max_rel_nc, float(r["max_rel_nc"])); strata_ok &= bool(r["strata_ok"])
        if (pdir / f"{r['sample_id']}.npz").exists():
            z = np.load(pdir / f"{r['sample_id']}.npz", allow_pickle=True)
            heldout_accumulate(acc, z["var"], z["val"], z["gid"], z["local"], int(z["day"]), {"bg": z["mv_bg"], "nc": z["mv_nc"], "META_ema": z["mv_ema"]}, z["ok"])
        ir = r["id_row"]; id_rows.append(ir); held_names_all |= set(ir["heldout_names"]); ctx_names_all |= set(ir["ctx_names"])
        if ir["roles_bad"]: roles_bad.append({"sample_id": r["sample_id"], "n": len(ir["roles_bad"])})
        if ir["intersection"]: overlap.append({"sample_id": r["sample_id"], "n": ir["intersection"]})
        if ir["alias_hits"]: alias_hits.append({"sample_id": r["sample_id"], "names": ir["alias_hits"]})
        if ir["ctx_roles_bad"]: ctx_roles_bad.append({"sample_id": r["sample_id"], "n": len(ir["ctx_roles_bad"])})
        status_counts[ir["status"]] += 1                                                                                    # the held-out view status string of the cycle
    for sid in sorted(done):
        rebuild(done[sid]); n_resumed += 1
    u_eval = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev); u_eval.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_eval.eval()
    u_raw = None                                                                                                         # RAW last: F3 only
    with torch.inference_mode():
        for vi, batch in enumerate(loader):
            sid = batch["sample_id"][0]
            if sid in done:
                continue
            if limit and n_gpu_cycles >= limit:
                break
            x = batch["background_normalized"].to(dev, non_blocking=True); y = batch["target_normalized"].to(dev, non_blocking=True)
            if dev.type == "cuda": torch.cuda.synchronize()
            ta = time.time()
            a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(batch["observations"], dev, u_eval.static_raw, u_eval.q_unit)
            o_ema = u_eval(a["features"], xc, xc_phys, prep, "META"); o_raw = o_ema                                                 # F1 replays the EMA best (plan §3); RAW-last is scored in F3
            if dev.type == "cuda": torch.cuda.synchronize()
            gpu_s += time.time() - ta; n_gpu_cycles += 1
            phys = lambda t_: t_ * std + mean  # noqa: E731
            xp, yp, ap, cp = phys(x), phys(y), phys(o_ema["analysis"]), phys(xc)
            s_m = MT.sse_channels(ap, yp, latw).cpu().numpy(); s_c = MT.sse_channels(cp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
            ref = np.asarray(old_sel[sid]["sse"]); mx = float(np.max(np.abs(s_m - ref) / np.maximum(np.abs(ref), 1e-30))); ref_nc = np.asarray(old_sel[sid]["sse_nc"]); mx_nc = float(np.max(np.abs(s_c - ref_nc) / np.maximum(np.abs(ref_nc), 1e-30)))
            cyc_strata_ok = True
            for sk, m_ in strat_t.items():
                e = MT.sse_masked(ap, yp, m_, latw).cpu().numpy(); e_ref = np.asarray(old_sel[sid]["strata"][sk]["sse"]); cyc_strata_ok &= bool(np.array_equal(e, e_ref))
            d_b = float(MT.DEN_UNIT)
            # ---- held-out identity audit (names, roles, aliases, time) and the report-weighted / station-equal / per-day accumulations
            h = held[vi]; ht = h["heldout"]
            if h["sample_id"] != sid or h["hour"] != int(batch["hour"][0]) or h["month"] != int(batch["month"]):
                time_mismatch.append(sid)
            ctx_names = set()
            if batch["observations"]["metar"]["n"]:
                with np.load(str(V1M.view_path(pd.Timestamp(f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}T{sid[9:11]}:00"))), allow_pickle=True) as zz:
                    z = {k: zz[k] for k in zz.files}
                ctx_names = {str(z["station_id"][int(k)]) for k in np.unique(batch["observations"]["metar"]["station_idx"])}
            held_names = set(ht["station_name"].tolist()) if ht["n"] else set()
            inter = ctx_names & held_names
            bad = [nm for nm in held_names if tbl["role"].get(nm) != "heldout"]; cbad = [nm for nm in ctx_names if tbl["role"].get(nm) != "context"]
            ali = sorted((ctx_names | held_names) & set(X.METAR_ALIAS_EXCLUDED))
            cyc_acc = heldout_accumulators()
            if ht["n"]:
                lat = ht["lat"].astype(np.float64); lon = ht["lon"].astype(np.float64); var = ht["variable"]; val_ = ht["value"]; age = ht["age_h"]; gids = ht["station_gid"]
                day = (_dt.date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - _dt.date(2021, 1, 1)).days
                fields = {"bg": xp, "nc": cp, "META_ema": ap}; mv, okv = heldout_interpolate(fields, lat, lon, var)
                heldout_accumulate(cyc_acc, var, val_, gids, ht["station_idx"], day, *heldout_interpolate(fields, lat, lon, var))
                np.savez(pdir / f"{sid}.npz", var=var, val=val_, gid=gids, local=ht["station_idx"], day=day, mv_bg=mv["bg"], mv_nc=mv["nc"], mv_ema=mv["META_ema"], ok=okv)
                for k_, v_ in cyc_acc["station_acc"].items(): acc["station_acc"][k_][0] += v_[0]; acc["station_acc"][k_][1] += v_[1]
                for k_, v_ in cyc_acc["local_acc"].items(): acc["local_acc"][k_][0] += v_[0]; acc["local_acc"][k_][1] += v_[1]
                for k_, v_ in cyc_acc["per_day"].items(): acc["per_day"][k_][0] += v_[0]; acc["per_day"][k_][1] += v_[1]
                for k_, v_ in cyc_acc["per_var_counts"].items(): acc["per_var_counts"][k_] += v_
            ir = {"sample_id": sid, "n_heldout_tokens": int(ht["n"]), "n_heldout_names": len(held_names), "n_context_names": len(ctx_names), "heldout_names": sorted(held_names), "ctx_names": sorted(ctx_names), "intersection": len(inter),
                  "roles_ok": not bad, "roles_bad": bad, "ctx_roles_bad": cbad, "alias_hits": ali, "roster_names_sha256_cycle": R.sha256_text("\n".join(sorted(held_names))), "status": h["source_status"]["metar_heldout"]}
            rec = {"sample_id": sid, "sse": s_m.tolist(), "sse_nc": s_c.tolist(), "sse_bg": s_b.tolist(), "den": d_b, "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "max_rel": mx, "max_rel_nc": mx_nc, "strata_ok": bool(cyc_strata_ok), "id_row": ir}
            with pc_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done[sid] = rec; rebuild(rec)
            if hang:
                hang.heartbeat()
            if n_gpu_cycles % 100 == 0:
                print(f"REPLAY progress {n_gpu_cycles} cycles (resumed {n_resumed}) t={time.time() - T_IMPORT0:.0f}s", flush=True)
            if guard and n_gpu_cycles % 200 == 0:
                guard()
    n_total_expected = limit or X.R1B["val_cycles"]
    w, sd = ctx.stats["weights"], ctx.stats["std"]
    score_m = MT.score_from_sse(sse_m, den, w, sd); score_nc = MT.score_from_sse(sse_nc, den, w, sd); score_bg = MT.score_from_sse(sse_bg, den, w, sd)
    full = not limit
    rep_ok = bool(n == n_total_expected and (not full or (max_rel == 0.0 and strata_ok and score_m == old_res["best_score"] and abs(score_nc - X.A0_BEST[SEED]["score_2021"]) < 1e-12 and abs(score_bg - X.BG_SCORE_2021) < 1e-12)))
    summ = heldout_summaries(acc, tbl); all_names = summ["all_names"]; names_by_var = summ["names_by_var"]; station_eq = summ["station_equal"]; report_eq = summ["report_equal"]
    old_counts = {k_: v["n"] for k_, v in old_held["all"].items()}
    new_counts = summ["counts"]; counts_match = all(new_counts[k_] == old_counts[k_] for k_ in new_counts if k_ in old_counts) and all(f"{v}:{k_}" in old_counts for v in HVARS for k_ in ARMS_H)
    old_rmse_match = all(abs(report_eq[k_] - old_held["all"][k_]["rmse"]) <= 1e-9 * max(1.0, old_held["all"][k_]["rmse"]) for k_ in report_eq if k_ in old_held["all"] and report_eq[k_] is not None)
    old_station_equal = old_held.get("station_equal", {}); old_se_t2m = {k: old_station_equal.get(k) for k in ("T2M:nc", "T2M:META_ema", "T2M:REAL_ema")}
    if full:
        R.atomic_json(outd / "meta_replay_per_cycle_2021.json", {"score": {"META_ema": score_m, "nc": score_nc, "bg": score_bg}, "cycles": n, "den": den, "per_cycle": [done[s] for s in sorted(done)]})
        R.atomic_json(outd / "heldout_per_day_2021.json", {k: {"se": v[0], "n": v[1]} for k, v in acc["per_day"].items()})
    out = {"old_best_pt_sha256": sha, "sha_ok": ok_sha, "old_last_pt_sha256": sha_last, "old_last_pt_sha256_matches_record": sha_last == old_res.get("last_pt_sha256"), "old_best_pt_sha256_matches_record": sha == old_res.get("best_pt_sha256"),
           "old_best_step": int(ck["best_step"]), "old_result_best_step": old_res["best_step"], "old_u_init_sha256": old_res["u_init_sha256"], "old_obs_stats_sha256": old_res.get("obs_stats_sha256"), "pinned_commit": fixref.PINNED, "pinned_model_source_sha256": fixref.pinned_model_sha(),
           "bitwise_pinned_vs_fixed": bitwise, "full_replay_2021": {"cycles": n, "expected": n_total_expected, "resumed_cycles_from_partial": n_resumed, "score_META_ema": score_m, "old_recorded_best": old_res["best_score"], "score_matches": score_m == old_res["best_score"], "score_nc": score_nc, "score_bg": score_bg,
                                                                     "score_META_raw_not_in_F1": "RAW-last scored in F3", "per_cycle_sse_max_rel_diff_vs_old_selected": max_rel, "per_cycle_nc_max_rel_diff": max_rel_nc, "strata_bitwise_vs_old_selected": bool(strata_ok),
                                                                     "seconds": round(time.time() - t1, 1), "gpu_seconds": round(gpu_s, 1), "seconds_per_cycle": round((time.time() - t1) / max(n_gpu_cycles, 1), 4), "gpu_seconds_per_cycle": round(gpu_s / max(n_gpu_cycles, 1), 4),
                                                                     "seconds_per_cycle_whole_pass": round((time.time() - t1) / max(n, 1), 4)},
           "verdict": None, "seconds": round(time.time() - t0, 1), "git_head": R.git_head(), "smoke": smoke, "limit": limit}
    out["verdict"] = "META_REUSE_VERIFIED" if (not limit and ok_sha and out["old_last_pt_sha256_matches_record"] and out["old_best_pt_sha256_matches_record"] and bitwise["forward"] and bitwise["h_norm_features"] and bitwise["grads"] and bitwise["optimizer_trajectory_3_steps"] and rep_ok) else "META_REUSE_FAILED"
    out["ok"] = out["verdict"] == "META_REUSE_VERIFIED"
    R.atomic_json(outd / f"meta_reuse{tag}.json", out)
    audit = {"stations_table": {k: tbl[k] for k in ("sha256", "path", "n", "n_heldout", "n_context")}, "cycles": len(id_rows), "time_mismatches": time_mismatch, "context_heldout_name_overlaps": overlap, "heldout_roles_not_in_frozen_list": roles_bad, "context_roles_not_in_frozen_list": ctx_roles_bad,
             "alias_excluded_names_observed": alias_hits, "alias_excluded_list": list(X.METAR_ALIAS_EXCLUDED), "source_status_counts": dict(status_counts),
             "roster": {"n_unique_heldout_names_reporting_2021": len(all_names), "per_variable": {v: len(names_by_var[v]) for v in names_by_var}, "sha256_sorted_names": R.sha256_text("\n".join(sorted(all_names))), "per_variable_sha256": {v: R.sha256_text("\n".join(names_by_var[v])) for v in names_by_var},
                        "subset_of_frozen_1137": all(tbl["role"].get(nm) == "heldout" for nm in all_names), "frozen_list_sha256_sorted_heldout": R.sha256_text("\n".join(sorted(held_list))), "n_frozen_heldout": len(held_list), "n_frozen_context": len(ctx_list),
                        "n_unique_context_names_observed_2021": len(ctx_names_all), "context_subset_of_frozen_4748": ctx_names_all <= ctx_list, "context_names_sha256": R.sha256_text("\n".join(sorted(ctx_names_all))),
                        "gid_minus1_names": sorted({nm for nm in all_names if tbl["gid"].get(nm) is None})},
             "local_index_error_reproduction": {"distinct_local_station_idx_across_2021": summ["n_local_idx"], "true_unique_stations_by_gid": summ["n_stations_gid"], "old_report_claimed_stations": 5150, "old_n_stations_with_reports_record": old_held.get("n_stations_with_reports"),
                                                "local_index_equal_rmse_historical_error": summ["local_index_equal_historical_error"], "note": "the original scorer aggregated by the per-cycle LOCAL station_idx: distinct local positions ≠ stations; the old station-equal numbers are history only"},
             "report_weighted_counts": {"new": new_counts, "old_record": old_counts, "match": counts_match, "per_variable_report_counts": dict(acc["per_var_counts"])}, "report_weighted_rmse_META_ema": report_eq, "old_report_weighted_rmse_match": old_rmse_match,
             "station_equal_rmse_by_gid": station_eq, "old_station_equal_T2M_history": old_se_t2m, "per_cycle_rows": id_rows, "window": "t−1h < obs ≤ t, receipt ≤ t+30 min, V1 bilinear at the station at t, same records for every arm", "seconds": round(time.time() - t0, 1), "smoke": smoke}
    audit["ok"] = bool(not time_mismatch and not overlap and not roles_bad and not ctx_roles_bad and not alias_hits and audit["roster"]["subset_of_frozen_1137"] and audit["roster"]["context_subset_of_frozen_4748"] and not audit["roster"]["gid_minus1_names"]
                       and counts_match and old_rmse_match and len(all_names) <= F["n_heldout_list"] and (not full or n == X.R1B["val_cycles"]))
    R.atomic_json(outd / f"heldout_identity_audit{tag}.json", audit)
    return out, audit


# ---------------------------------------------------------------------------------------------- 6. resource bench
# Engineering fix #4 (GPU_FINAL_EXECUTION_PLAN §2.2): the standalone bench phase must hand ``bench()`` its two MEASURED cost inputs — resolved and
# verified BEFORE the Trainer is built — instead of the two ``None`` defaults that raised after the 128 steps (resume_02 stop).
FRESH_REPLAY_TIMING = "f1/run1_replay_double_count/meta_reuse.json"                                   # the complete FRESH 1,460-cycle replay of resume_02 (run 1): its held-out counts were double-added (history), its timing is the whole-pass measurement
F3_STANDIN_RECORD = "f1/smoke_attempt1_bench_quantile_crash/f3/final_s42.json"                          # resume_01 attempt 1: the F3 code path on 3 cycles (stand-in weights)
F3_PROBE_LIMITS = (24, 48)                                                                             # two-point steady-state cost of the real four-arm scoring entry on the fixed eval sample
F3_STANDIN_MIN_CYCLES = 48                                                                             # below this the per-cycle figure is dominated by process / loader start-up → not comparable with the projection semantics


def fresh_replay_timing(tr: dict, n_cycles: int) -> tuple[bool, float | None]:
    """(usable, per-cycle whole-pass seconds) of a META replay record as a VALIDATION-COST measurement: a complete fresh pass over all
    ``n_cycles`` cycles (verdict verified, not smoke / limited, nothing resumed from the per-cycle partials, positive finite).  A record resumed
    from the partials covers the residual accumulation only — its wall ÷ 1,460 would under-estimate (counter-example)."""
    ft = tr.get("full_replay_2021", {}); vpc = ft.get("seconds_per_cycle_whole_pass")
    try:
        ok = bool(tr.get("verdict") == "META_REUSE_VERIFIED" and not tr.get("smoke") and not tr.get("limit") and ft.get("cycles") == n_cycles and ft.get("resumed_cycles_from_partial") == 0
                  and isinstance(vpc, (int, float)) and math.isfinite(vpc) and vpc > 0 and abs(float(ft.get("seconds_per_cycle")) - float(vpc)) <= 1e-9)
    except (TypeError, ValueError):
        ok = False
    return ok, (float(vpc) if ok else None)


def f3_standin_usable(s: dict) -> tuple[bool, float | None]:
    """(usable, per-cycle seconds) of an F3 stand-in record as a COST measurement: enough cycles to amortise start-up, positive finite."""
    v = s.get("seconds_per_cycle")
    try:
        ok = bool(s.get("stand_in") is True and int(s.get("cycles", 0)) >= F3_STANDIN_MIN_CYCLES and isinstance(v, (int, float)) and math.isfinite(v) and v > 0)
    except (TypeError, ValueError):
        ok = False
    return ok, (float(v) if ok else None)


def measured_cost(v, name: str) -> float:
    """A per-cycle cost must be a measured positive finite number — smoke defaults, anchors and guesses are refused."""
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0):
        raise PermissionError(f"the projection needs a MEASURED positive finite per-cycle cost for {name}, got {v!r} (sources: the complete fresh 2021 replay and the four-arm F3 scoring entry)")
    return float(v)


def replay_cost_input() -> dict:
    """The full-replay evidence (``f1/meta_reuse.json``: META_REUSE_VERIFIED on all 1,460 cycles) and a per-cycle time that represents the
    COMPLETE pass.  The resume_02 final record was resumed from the per-cycle partials (its wall time covers the residual accumulation only), so the
    timing comes from the preserved fresh full replay; the ledgered whole-process wall of that run is reported for reference."""
    ev_p = f1_dir() / "meta_reuse.json"; ev = json.loads(ev_p.read_text()); fe = ev.get("full_replay_2021", {}); n = X.R1B["val_cycles"]
    if not (ev.get("ok") and ev.get("verdict") == "META_REUSE_VERIFIED" and fe.get("cycles") == n and fe.get("score_matches") is True):
        raise PermissionError(f"{ev_p}: the full 2021 META replay is not verified (verdict {ev.get('verdict')!r}, cycles {fe.get('cycles')})")
    final_fresh, _ = fresh_replay_timing(ev, n)
    tp = X.RUN_DIR / FRESH_REPLAY_TIMING; tr = json.loads(tp.read_text()); fresh, vpc = fresh_replay_timing(tr, n)            # run-root-relative (provenance paths in the record)
    if not fresh:
        raise PermissionError(f"{tp}: not a complete fresh {n}-cycle replay timing (cycles {tr.get('full_replay_2021', {}).get('cycles')}, resumed {tr.get('full_replay_2021', {}).get('resumed_cycles_from_partial')}, whole-pass {vpc})")
    vpc = measured_cost(vpc, "validation (replay)")
    ft = tr["full_replay_2021"]
    wall = [e for e in X.ledger_events() if e.get("stage") == "F1-replay" and e.get("git_head") == tr.get("git_head") and e.get("ok") is False and float(e.get("gpu_seconds") or 0) > 0]
    return {"ok": True, "seconds_per_cycle": vpc, "evidence": {"path": "f1/meta_reuse.json", "sha256": R.sha256_file(ev_p), "verdict": ev["verdict"], "score_META_ema": fe.get("score_META_ema"), "cycles": fe.get("cycles"), "resumed_cycles_from_partial": fe.get("resumed_cycles_from_partial")},
            "timing_source": {"path": FRESH_REPLAY_TIMING, "sha256": R.sha256_file(tp), "git_head": tr.get("git_head"), "cycles": ft.get("cycles"), "resumed_cycles_from_partial": ft.get("resumed_cycles_from_partial"), "seconds": ft.get("seconds"), "gpu_seconds": ft.get("gpu_seconds"),
                              "seconds_per_cycle_whole_pass": vpc, "seconds_per_cycle_gpu_only": ft.get("gpu_seconds_per_cycle"), "ledger_whole_process_wall_s_of_that_run": max(wall, key=lambda e: float(e["gpu_seconds"]))["gpu_seconds"] if wall else None},
            "not_used": {"f1/meta_reuse.json (final record, resumed 1460 from partials)": fe.get("seconds_per_cycle_whole_pass"), "final_record_is_a_fresh_timing": final_fresh, "f1/smoke/meta_reuse_smoke.json (3 cycles)": None,
                         "reason": "the resumed record's wall covers the residual accumulation only and a 3-cycle smoke is start-up dominated — both would mis-estimate the per-cycle cost"},
            "measurement": "wall clock per cycle over the complete fresh pass (A0 + U forward, SSE ×3 arms + strata, held-out interpolation, per-cycle npz; spawn loader, 4 workers); the ledgered whole-process wall (incl. imports) is reported for reference; the F2 Trainer validation is lighter (no held-out audit) → conservative"}


def f3_cost_input(ctx) -> dict:
    """``f3_seconds_per_cycle`` for the projection (``60 s start-up + 1,460 × per-cycle × 1.15 + 120 s``): the resume_01 stand-in record is used only
    if it is comparable (≥ F3_STANDIN_MIN_CYCLES cycles); otherwise the real four-arm scoring entry is timed on the fixed eval sample at two points
    → steady-state per-cycle wall (the start-up is a separate term of the formula).  The stand-in REAL (old buggy REAL s42) is a COST PROBE only:
    nothing is ledgered as F3, no number enters the scientific scoring."""
    rejected = {"path": F3_STANDIN_RECORD, "reason": "missing"}; sp = X.RUN_DIR / F3_STANDIN_RECORD
    if sp.exists():
        s = json.loads(sp.read_text()); usable, v = f3_standin_usable(s)
        if usable:
            return {"ok": True, "seconds_per_cycle": measured_cost(v, "F3 (stand-in record)"), "source": {"kind": "resume_01 F3 stand-in record", "path": F3_STANDIN_RECORD, "sha256": R.sha256_file(sp), "cycles": s.get("cycles"), "seconds": s.get("seconds"), "seconds_per_cycle": v}}
        rejected = {"path": F3_STANDIN_RECORD, "cycles": s.get("cycles"), "seconds": s.get("seconds"), "seconds_per_cycle": s.get("seconds_per_cycle"), "gpu_seconds": s.get("gpu_seconds"),
                    "reason": f"only {s.get('cycles')} cycles (< {F3_STANDIN_MIN_CYCLES}): the per-cycle figure is dominated by process / loader start-up, not comparable with the projection semantics"}
    import research_v2_r1b_fix_score as SC
    from offgrid_da.consistency.guard import label_unchecked
    label_unchecked("F3 cost probe (resume_03): real four-arm scoring entry on the fixed eval sample with stand-in REAL weights — cost only, results discarded")
    runs = {}
    for nl in F3_PROBE_LIMITS:
        od = X.RUN_DIR / X.RESUME3["dir"] / "bench_evidence" / f"f3_cost_probe_limit{nl}"; t = time.time()
        r = SC.final(X.BUDGET["cpu_workers"], limit=nl, out_dir=od, real_dir=OLD / "b3/REAL_s42", device=ctx.device, stand_in=True)
        R.atomic_json(od / "DIAGNOSTIC_COST_PROBE_ONLY.json", {"note": "cost probe of the four-arm F3 scoring entry; stand-in REAL = old buggy REAL s42; nothing here is a scientific number", "limit": nl, "at": R.timestamp()})
        runs[nl] = {"limit": nl, "cycles": r["cycles"], "seconds": r["seconds"], "gpu_seconds": r["gpu_seconds"], "seconds_per_cycle_incl_startup": r["seconds_per_cycle"], "code_path_ok": r["smoke_ok"], "process_s": round(time.time() - t, 1),
                    "out_dir": str(od.relative_to(X.RUN_DIR)), "final_json_sha256": R.sha256_file(od / "final_s42.json")}
        print(f"F3_COST_PROBE limit={nl} cycles={r['cycles']} seconds={r['seconds']} gpu_seconds={r['gpu_seconds']} per_cycle_incl_startup={r['seconds_per_cycle']}", flush=True)
    (n1, a), (n2, b) = sorted(runs.items()); steady = (b["seconds"] - a["seconds"]) / max(n2 - n1, 1); startup = a["seconds"] - n1 * steady
    if not all(r_["cycles"] == r_["limit"] and r_["code_path_ok"] for r_ in runs.values()):
        raise PermissionError(f"F3 cost probe: the scoring entry did not complete its fixed sample {runs}")
    steady = measured_cost(steady, "F3 (two-point steady state)")
    return {"ok": True, "seconds_per_cycle": steady, "source": {"kind": "two-point steady-state probe of scripts/research_v2_r1b_fix_score.py::final (stand_in=True; cost only, results discarded)", "limits": list(F3_PROBE_LIMITS), "runs": runs,
            "startup_s_estimated": round(startup, 1), "upper_bound_per_cycle_incl_startup": b["seconds_per_cycle_incl_startup"], "rejected_stand_in_record": rejected, "device": str(ctx.device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "measurement": "steady-state wall per cycle = (T(48) − T(24)) / 24 on the fixed eval sample (its first 24 / 48 cycles), six arms BG/NC/META×2/REAL×2, spawn loader, 4 workers; the 60 s start-up is a separate term of the projection formula"}}


def bench(ctx, steps: int = 128, smoke: bool = False, replay_doc: dict | None = None, f3_per_cycle: float | None = None, costs: dict | None = None) -> dict:
    """128-step timing of the REAL Trainer (same Trainer / data order / loaders as F2), the 2-step exact-resume round-trip, the init-restored check and
    the projection (unchanged formula / thresholds).  ``costs`` (standalone phase, fix #4): the two verified cost inputs resolved BEFORE the Trainer
    was built, with their provenance.  The raw timing records are persisted under ``resume_03/bench_evidence`` BEFORE anything is cleaned up —
    also when a later step fails (the resume_02 stop deleted them first)."""
    t0 = time.time(); order = TR.sample_order(SEED, 0); all_train = sorted(c["sample_id"] for c in XB.R1bBinding("r1b_metadata").calendar_rows(role="da_train"))
    ids = [all_train[i] for i in order[:32]] * 4
    out = (smoke_dir() if smoke else f1_dir()) / "bench_run"; shutil.rmtree(out, ignore_errors=True)
    ev = None if smoke else X.RUN_DIR / X.RESUME3["dir"] / "bench_evidence"
    raw = {"steps_requested": steps, "train_ids": ids, "val_ids": EVAL_SMOKE[:1], "started_at": R.timestamp(), "git_head": R.git_head(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": str(ctx.device), "smoke": smoke}
    try:
        t_init = time.time()
        tr = TR.Trainer("REAL", SEED, out, guard=False, workers=4, trial=True, train_ids=ids, val_ids=EVAL_SMOKE[:1], verify_shards=False, obs_stats_path=OLD / "b1/obs_stats_s42.json", ledger_phase="F1")
        init_sha = tr.system.u_init_sha256; t_init = time.time() - t_init
        seg = tr.run(stop_after_steps=steps); hist = [json.loads(l) for l in (out / "training.jsonl").read_text().splitlines() if l.strip()]
        rows = [h for h in hist if h["step"] > 1] or hist                                                                     # training.jsonl logs every 20th step + step 1: a short smoke has only step 1
        step_med = float(np.median([h["step_s"] for h in rows])); step_p90 = float(np.quantile([h["step_s"] for h in rows], 0.9)); step_max = float(np.max([h["step_s"] for h in rows]))
        wait = float(np.mean([h["data_wait_s"] for h in rows])); wait_p90 = float(np.quantile([h["data_wait_s"] for h in rows], 0.9)); wait_max = float(np.max([h["data_wait_s"] for h in rows]))
        cold = max(0.0, seg["data_seconds"] / max(seg["step"], 1) - step_med)                                                     # data wait per step over the whole segment (first epoch = cold cache)
        per_cycle_train = (time.time() - t0 - t_init) / max(seg["step"], 1)                                                       # everything inside run(): steps + checkpoint saves
        # trainer resume round-trip (the exact-resume mechanics F2 depends on): 2 more steps from last.pt must continue the step count and the signature must match
        t_r = time.time(); tr2 = TR.Trainer("REAL", SEED, out, guard=False, workers=0, trial=True, train_ids=ids, val_ids=EVAL_SMOKE[:1], verify_shards=False, obs_stats_path=OLD / "b1/obs_stats_s42.json", ledger_phase="F1")
        assert tr2.sig == tr.sig; tr2.run(resume=out / "last.pt", stop_after_steps=2); resume_ok = bool(tr2.step == seg["step"] + 2); resume_s = time.time() - t_r
        # the step-0 validation of the bench trainer is a full validation on 1 cycle: its per-cycle cost
        vhist = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines() if l.strip()]; val_1 = vhist[0]["val_seconds"]
        # the bench weights are discarded; a fresh U must carry the original init SHA
        u_chk = M.ObsIncrement(tr.static.raw, tr.obs_stats, SEED, tr.mean, tr.std); init_restored = TR.param_sha(u_chk) == init_sha == json.loads((X.RUN_DIR / "f0/protocol.json").read_text())["branch_identity"]["init_sha256_new"]
        raw.update({"steps_done": seg["step"], "resume_roundtrip_ok": resume_ok, "init_restored_after_bench": init_restored, "init_sha256": init_sha, "segment": {k: seg[k] for k in ("status", "step", "train_seconds", "data_seconds", "wall_s", "peak_MiB")},
                    "training_rows": hist, "validation_rows": vhist, "trainer_init_s": t_init, "resume_roundtrip_s": resume_s, "signature": {k: tr.sig[k] for k in ("research_code_sha256", "innovation_contract") if k in tr.sig}})
        del tr, tr2, u_chk
    finally:
        if ev is not None:                                                                                                        # the raw timing records land on disk first — also on failure
            ev.mkdir(parents=True, exist_ok=True); rawdir = ev / "bench_run_raw"; rawdir.mkdir(exist_ok=True)
            for name in ("training.jsonl", "validation.jsonl", "config.json", "epochs.jsonl"):
                if (out / name).exists():
                    shutil.copy2(out / name, rawdir / name)
            raw["raw_files_sha256"] = {p.name: R.sha256_file(p) for p in sorted(rawdir.iterdir())}; raw["finished_at"] = R.timestamp()
            R.atomic_json(ev / "bench_timing_raw.json", raw)
    if costs is not None:                                                                                                         # the standalone phase: measured, verified, provenanced (fix #4)
        vpc = measured_cost(costs.get("val_seconds_per_cycle_replay"), "validation (replay)"); f3_vpc = measured_cost(costs.get("f3_seconds_per_cycle"), "F3"); prov = costs
    else:
        vpc = (replay_doc or {}).get("full_replay_2021", {}).get("seconds_per_cycle_whole_pass") if replay_doc else None; f3_vpc = f3_per_cycle; prov = None
        if smoke and (vpc is None or f3_vpc is None):
            vpc = vpc if vpc is not None else 0.5; f3_vpc = f3_vpc if f3_vpc is not None else 1.0                                                   # smoke defaults — mechanics only, never a projection of record
        vpc = measured_cost(vpc, "validation (replay)"); f3_vpc = measured_cost(f3_vpc, "F3")
    startup = 60.0; n_steps = X.R1B["max_updates"]; n_val = X.R1B["n_validations"]; margin = 1.15
    val_est = n_val * 1460 * vpc * margin + 1460 * vpc                                                                    # 10 validations + final_checks (one more full validation)
    f2_train = startup + n_steps * (step_p90 + max(wait_p90, cold)) / 1.0 + val_est + 120.0                                  # p90 step + p90 wait, checkpoint saves / result writing
    f2_anchor = 3.29                                                                                                           # the old s42 formal arms (cost anchor only, not a gate)
    f3_est = 60.0 + 1460 * f3_vpc * margin + 120.0
    b = X.resume_budget(); used_total = b["used_total_seconds"] + (time.time() - T_IMPORT0)
    proj = {"steps": seg["step"], "step_s_median": step_med, "step_s_p90": step_p90, "step_s_max": step_max, "data_wait_s_mean": wait, "data_wait_s_p90": wait_p90, "data_wait_s_max": wait_max,
            "segment_data_wait_s_per_step_minus_step": cold, "per_cycle_train_wall_s": per_cycle_train, "trainer_init_s": t_init, "resume_roundtrip_ok": resume_ok, "resume_roundtrip_s": resume_s, "validation_1cycle_s": val_1,
            "val_seconds_per_cycle_replay": vpc, "f3_seconds_per_cycle_smoke": f3_vpc, "cost_provenance": prov, "margin": margin, "peak_MiB": seg["peak_MiB"], "init_restored_after_bench": init_restored, "init_sha256": init_sha,
            "F2_real_s42_estimate_s": round(f2_train, 1), "F2_real_s42_estimate_h": round(f2_train / 3600, 3), "F3_estimate_s": round(f3_est, 1), "F3_estimate_h": round(f3_est / 3600, 3),
            "remaining_seconds_at_bench": {k: round(v, 1) for k, v in b["remaining"].items()}, "remaining_total_seconds_at_bench": round(b["remaining_total"] - (time.time() - T_IMPORT0), 1), "gpu_seconds_used_total_incl_this_process": round(used_total, 1),
            "caps_s": b["caps"], "reserve_s": RS["reserve_seconds"], "old_s42_arm_anchor_h": f2_anchor,
            "note": "conservative: p90 step time + p90 data wait (or the whole-segment cold-cache wait if larger) × 43,840 + 60 s start-up + 11 full 2021 validations × 1.15 + 120 s saves; F3 = 1,460 × measured per-cycle × 1.15 + 180 s; the old 3.29 h per arm is an anchor only; both per-cycle costs are measured (cost_provenance), never defaults"}
    proj["F2_fits"] = bool(f2_train + RS["reserve_seconds"]["F2_safe_exit"] <= b["remaining"]["F2"] - (time.time() - T_IMPORT0))
    proj["F3_fits"] = bool(f3_est + RS["reserve_seconds"]["F3_safe_exit"] <= min(b["remaining"]["F3"], b["remaining_total"] - (time.time() - T_IMPORT0) - f2_train))
    proj["total_fits"] = bool(used_total + f2_train + f3_est <= b["caps"]["total"] - RS["reserve_seconds"]["F2_safe_exit"])
    proj["ok"] = bool(((proj["F2_fits"] and proj["F3_fits"] and proj["total_fits"]) if not smoke else True) and resume_ok and init_restored and seg["step"] == steps and (prov is None or prov.get("ok") is True))   # the smoke bench checks the mechanics (resume round trip, init restored); the projection is judged from the full replay + bench only
    proj["seconds"] = round(time.time() - t0, 1); proj["git_head"] = R.git_head(); proj["smoke"] = smoke
    R.atomic_json((smoke_dir() if smoke else f1_dir()) / ("resource_bench_smoke.json" if smoke else "resource_bench.json"), proj)
    if ev is not None:
        R.atomic_json(ev / "resource_bench.json", proj)
    shutil.rmtree(out, ignore_errors=True)                                                                                    # only now are the trial weights discarded (the records are persisted)
    return proj


# ---------------------------------------------------------------------------------------------- 7. smoke (fixed smoke ids only; counted in new F1)
def smoke(ctx, workers) -> dict:
    import research_v2_r1b_fix_score as SC
    out = {"parts": {}}; t0 = time.time()
    xc = xc_dump(ctx, workers, limit=3, smoke=True); out["parts"]["xc_dump"] = {k: xc[k] for k in ("ok", "n", "lossless_float32", "seconds")}
    st = stats_cpu(workers, smoke=True); out["parts"]["stats"] = {"n_cycles": st["n_cycles"], "seconds": st["seconds"], "independent_path_seconds": st["independent_path_seconds"]}
    # the 3-cycle statistics cannot be compared with the locked 288-cycle record; the smoke checks the two paths against each other per cycle
    b1 = st["b1_path_keys"]; ind = st["independent_float64_operator_path"]; agree = {}
    for k in b1:
        agree[k] = {"n_y": b1[k]["y"]["n"] == ind[k]["n_y"], "n_d": b1[k]["d"]["n"] == ind[k]["n_d"], "y_mean_bitwise": b1[k]["y"]["mean"] == ind[k]["mean_y"], "y_std_bitwise": b1[k]["y"]["std"] == ind[k]["std_y"],
                    "d_mean_bitwise": b1[k]["d"]["mean"] == ind[k]["mean_d"], "d_std_bitwise": b1[k]["d"]["std"] == ind[k]["std_d"]}
    out["parts"]["stats"]["b1_vs_independent_per_key"] = agree; out["parts"]["stats"]["ok"] = all(all(v.values()) for v in agree.values())
    s4, s5 = meta_replay(ctx, workers, limit=3, smoke=True, guard=None); out["parts"]["replay"] = {"verdict_smoke": s4["verdict"], "bitwise": s4["bitwise_pinned_vs_fixed"], "cycles": s4["full_replay_2021"]["cycles"], "per_cycle_sse_bitwise_vs_old": s4["full_replay_2021"]["per_cycle_sse_max_rel_diff_vs_old_selected"] == 0.0,
                                                                                                 "seconds_per_cycle": s4["full_replay_2021"]["seconds_per_cycle_whole_pass"], "heldout_audit_smoke": {k: s5[k] for k in ("cycles", "time_mismatches", "context_heldout_name_overlaps", "heldout_roles_not_in_frozen_list", "context_roles_not_in_frozen_list", "alias_excluded_names_observed")},
                                                                                                 "roster_smoke": {k: s5["roster"][k] for k in ("n_unique_heldout_names_reporting_2021", "subset_of_frozen_1137", "context_subset_of_frozen_4748", "gid_minus1_names")}, "seconds": s4["seconds"]}
    cuda = ctx.device.type == "cuda"
    out["parts"]["replay"]["ok"] = bool(s4["bitwise_pinned_vs_fixed"]["forward"] and s4["bitwise_pinned_vs_fixed"]["h_norm_features"] and s4["bitwise_pinned_vs_fixed"]["grads"] and s4["bitwise_pinned_vs_fixed"]["optimizer_trajectory_3_steps"]
                                        and (out["parts"]["replay"]["per_cycle_sse_bitwise_vs_old"] if cuda else True) and s5["cycles"] == 3 and not s5["time_mismatches"] and not s5["context_heldout_name_overlaps"]
                                        and not s5["heldout_roles_not_in_frozen_list"] and not s5["context_roles_not_in_frozen_list"] and not s5["alias_excluded_names_observed"])
    f3 = SC.final(workers, limit=3, out_dir=smoke_dir() / "f3", real_dir=OLD / "b3/REAL_s42", device=ctx.device, stand_in=True)
    out["parts"]["replay"]["bitwise_vs_old_record_is_a_cuda_kernel_property"] = "gated on the GPU; on the CPU the float32 kernels differ in the last bits (recorded above, not gated)"
    out["parts"]["f3_final"] = {"ok": bool(f3["cycles"] == 3 and (f3["smoke_ok"] if cuda else True)), "meta_per_cycle_bitwise_vs_old": f3["selected_records_reproduced_bitwise"]["META_ema"], "cycles": f3["cycles"], "seconds_per_cycle": f3["seconds_per_cycle"], "seconds": f3["seconds"], "note": "stand-in REAL weights = old buggy REAL s42 (diagnostic only; smoke of the code path, results discarded); the META per-cycle bitwise reproduction is gated on the GPU only"}
    if ctx.device.type == "cuda":
        bn = bench(ctx, steps=8, smoke=True, replay_doc=s4, f3_per_cycle=f3["seconds_per_cycle"]); out["parts"]["bench"] = {k: bn[k] for k in ("ok", "steps", "step_s_median", "data_wait_s_mean", "resume_roundtrip_ok", "init_restored_after_bench", "seconds", "step_s_p90")}
    else:
        out["parts"]["bench"] = {"ok": True, "skipped": "Trainer is CUDA-only; the bench smoke runs on the GPU"}
    # one equivalence row (per source × variable) recomputed on 1 train + 1 eval smoke id must reproduce the recorded rows bitwise (same card, same code)
    rec = json.loads((f1_dir() / "physical_feature_equivalence.json").read_text()); rec_rows = {(r["sample_id"], r["source"], r["variable"]): r for r in rec["rows"]}
    fit1 = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE[:1]); val1 = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE[:1])
    rows, _ = equivalence_rows(ctx, ((fit1, "da_train"), (val1, "validation"))); fields = ("n", "h_phys_max_abs_err", "h_phys_max_rel_err", "h_norm_max_abs_err", "y_norm_max_abs_err", "d_norm_max_abs_err", "d_norm_max_rel_err")
    eq_rows = [{"key": [r["sample_id"], r["source"], r["variable"]], "n_rows_recomputed": len(rows), "bitwise": all(r[k] == rec_rows[(r["sample_id"], r["source"], r["variable"])][k] for k in fields) if (r["sample_id"], r["source"], r["variable"]) in rec_rows else None} for r in rows]
    n_rec = sum(1 for r in rec["rows"] if r["sample_id"] in (TRAIN_SMOKE[0], EVAL_SMOKE[0]))
    out["parts"]["equiv_row_reproduction"] = {"rows": len(rows), "recorded_rows_same_ids": n_rec, "all_bitwise": all(e["bitwise"] for e in eq_rows) and len(rows) > 0, "recorded_ok": rec["ok"], "recorded_git_head": rec.get("git_head"),
                                              "ok": bool(len(rows) > 0 and len(rows) == n_rec and (all(e["bitwise"] for e in eq_rows) if cuda else True))}
    out["ok"] = bool(all(p.get("ok") for k, p in out["parts"].items() if k != "replay") and out["parts"]["replay"]["ok"]); out["seconds"] = round(time.time() - t0, 1); out["git_head"] = R.git_head()
    out["device"] = str(ctx.device); out["device_info"] = ctx.device_info if hasattr(ctx, "device_info") else None
    R.atomic_json(smoke_dir() / "smoke.json", out); return out


# ---------------------------------------------------------------------------------------------- 8. close (CPU)
def _evidence_sha(name: str) -> str:
    return R.sha256_file(f1_dir() / name)


def close() -> dict:
    names = ("obs_stats_replay.json", "physical_feature_equivalence.json", "sensitivity_gradients.json", "meta_reuse.json", "heldout_identity_audit.json", "resource_bench.json", "xc_dump.json")
    parts = {}
    for name in names:
        p = f1_dir() / name
        if not p.exists():
            raise SystemExit(f"F1 part missing: {p}")
        parts[name] = json.loads(p.read_text())
    auth = X.resume_authorization(); b = X.resume_budget(); caps = b["caps"]
    X.refuse_decision_scope(auth, "F1 close (re-writing the F1 certificate)")
    if auth.get("mode", "formal") != "formal":                                                                                   # resume_03: the diagnostic state never signs the ready certificate
        raise SystemExit(f"F1 close requires the formal authorisation mode (found {auth.get('mode')!r}): complete rev5 after the formal consistency gate bound the pinned-GPU bench evidence")
    f0 = json.loads((X.RUN_DIR / "f0/f0_close.json").read_text()) if (X.RUN_DIR / "f0/f0_close.json").exists() else {"n_passed": 0, "failed": 1}
    pre = json.loads((X.RUN_DIR / RS["dir"] / "preflight.json").read_text()) if (X.RUN_DIR / RS["dir"] / "preflight.json").exists() else {}
    pre2 = json.loads((X.RUN_DIR / RS2["dir"] / "preflight.json").read_text()) if (X.RUN_DIR / RS2["dir"] / "preflight.json").exists() else {}
    # ---- resume_01 GPU evidence (smoke attempt 1 of 2026-12-25 21:46; dependencies unchanged — code-identity proof + SHAs bound in the authorization)
    a1 = X.RUN_DIR / "f1/smoke_attempt1_bench_quantile_crash"
    def _j(p):
        return json.loads(p.read_text()) if p.exists() else {}
    a1_rep = _j(a1 / "meta_reuse_smoke.json"); a1_aud = _j(a1 / "heldout_identity_audit_smoke.json"); a1_f3 = _j(a1 / "f3/final_s42.json"); a1_xc = _j(a1 / "xc_dump_smoke.json"); a1_st = _j(a1 / "obs_stats_replay_smoke.json")
    bw = a1_rep.get("bitwise_pinned_vs_fixed", {}); fr = a1_rep.get("full_replay_2021", {}); ind1 = a1_st.get("independent_float64_operator_path", {}); b11 = a1_st.get("b1_path_keys", {})
    def _b1_eq(k):
        v = ind1[k]; q = b11[k]
        return b11[k]["d"]["mean"] == v["mean_d"] and q["d"]["std"] == v["std_d"] and q["y"]["mean"] == v["mean_y"] and q["y"]["std"] == v["std_y"] and q["d"]["n"] == v["n_d"] and q["y"]["n"] == v["n_y"]
    a1_ok = bool(bw and all(bw.get(k) is True for k in ("forward", "h_norm_features", "grads", "optimizer_trajectory_3_steps")) and fr.get("per_cycle_sse_max_rel_diff_vs_old_selected") == 0.0 and fr.get("per_cycle_nc_max_rel_diff") == 0.0
                 and fr.get("strata_bitwise_vs_old_selected") is True and a1_f3.get("selected_records_reproduced_bitwise", {}).get("META_ema") is True and a1_xc.get("lossless_float32") is True and a1_xc.get("ok") is True
                 and bool(ind1) and bool(b11) and all(_b1_eq(k) for k in ind1 if k in b11)
                 and not (a1_aud.get("time_mismatches") or a1_aud.get("context_heldout_name_overlaps") or a1_aud.get("heldout_roles_not_in_frozen_list") or a1_aud.get("context_roles_not_in_frozen_list") or a1_aud.get("alias_excluded_names_observed"))
                 and a1_aud.get("roster", {}).get("subset_of_frozen_1137") is True and a1_aud.get("roster", {}).get("context_subset_of_frozen_4748") is True)
    a1_files = {rel: sha for rel, sha in auth.get("historical_evidence", {}).get("files", {}).items() if rel.startswith("f1/smoke_attempt1")}
    a1_bound = bool(a1_files) and all(R.sha256_file(X.RUN_DIR / rel) == sha for rel, sha in a1_files.items())
    # ---- resume_02 short GPU check after the process-type switch (spawn): the replay of the fixed smoke subset must again be bitwise
    s2 = _j(f1_dir() / "smoke/meta_reuse_smoke.json"); fr2 = s2.get("full_replay_2021", {}); bw2 = s2.get("bitwise_pinned_vs_fixed", {})
    s2_ok = bool(fr2.get("cycles", 0) >= 1 and fr2.get("per_cycle_sse_max_rel_diff_vs_old_selected") == 0.0 and fr2.get("per_cycle_nc_max_rel_diff") == 0.0 and all(bw2.get(k) is True for k in ("forward", "h_norm_features", "grads", "optimizer_trajectory_3_steps")))
    try:
        from offgrid_da.consistency.guard import require_pass_record
        rec = require_pass_record(auth.get("consistency", {}).get("record"), repo_root=R.ROOT, quiet=True); rec_ok = rec.get("status") == "PASS"
    except Exception as e:  # noqa: BLE001
        rec_ok = False; rec = {"error": str(e)[:200]}
    F1_cap = caps["F1"]
    checks = {"resume_authorization_valid": auth["ok"], "consistency_record_valid_for_launch": bool(rec_ok), "f0_regression_passed": bool(f0.get("n_passed", 0) > 0 and f0.get("failed", 1) == 0 and not f0.get("failed_names")),
              "stats_replay": parts["obs_stats_replay.json"]["ok"] and parts["xc_dump.json"]["ok"], "physical_feature_equivalence": parts["physical_feature_equivalence.json"]["ok"], "sensitivity": parts["sensitivity_gradients.json"]["ok"],
              "equiv_sens_reuse_code_identity_proof": bool(pre.get("reuse_proof", {}).get("ok") or pre2.get("reuse_proof", {}).get("ok")),
              "resume_01_gpu_evidence_valid_and_sha_bound": bool(a1_ok and a1_bound), "resume_02_short_gpu_check_bitwise_after_spawn": bool(s2_ok),
              "meta_reuse": parts["meta_reuse.json"]["ok"], "meta_verdict": parts["meta_reuse.json"]["verdict"], "heldout_identity": parts["heldout_identity_audit.json"]["ok"], "resource": parts["resource_bench.json"]["ok"],
              "F1_new_within_cap": bool(b["used_seconds"]["F1"] <= F1_cap + 1e-9), "cumulative_within_6h": bool(b["used_total_seconds"] <= caps["total"] - RS["reserve_seconds"]["F2_safe_exit"]),
              "F2_F3_fit_remaining": bool(parts["resource_bench.json"]["F2_fits"] and parts["resource_bench.json"]["F3_fits"] and parts["resource_bench.json"]["total_fits"]),
              "authorization_mode_formal": auth.get("mode", "formal") == "formal", "resource_bench_cost_provenance": bool((parts["resource_bench.json"].get("cost_provenance") or {}).get("ok") is True and parts["resource_bench.json"].get("steps") == 128 and not parts["resource_bench.json"].get("smoke"))}
    deviations = {"F0_stage_cap_exceeded_h": round(X.gpu_hours_used("F0") - F["budget_gpu_h"]["F0"], 4), "historical_F1_engineering_attempts": 7, "historical_F0_F1_gpu_seconds": auth["historical_gpu_seconds"]["total"],
                  "historical_blocks": "F1_BLOCKED / BLOCKED_RESOURCE of 2026-12-25 18:22 (resume_01/history_snapshot) and of 22:11 (resume_02/BLOCKED_RESOURCE.archived) — history kept; not retroactively compliant",
                  "engineering_fixes_resume_01": 2, "engineering_fix_resume_02": 1, "engineering_fix_resume_03": max(0, int(auth.get("engineering_fixes_so_far", 3)) - 3), "resume_01_used_seconds_at_stop": auth.get("resume_02", {}).get("resume_01_used_seconds_at_stop"),
                  "resume_02_used_seconds_at_stop": auth.get("resume_03", {}).get("resume_02_used_seconds_at_stop"), "resume_03_block": "F1_BLOCKED / BLOCKED_F1 of 2026-12-26 00:32 archived as resume_03/BLOCKED_F1.archived (the bench cost-input stop) — history kept"}
    ready = {"experiment_id": F["exp_id"], "stage": "F1", "resumed": True, "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "checks": checks, "deviations": deviations,
             "resume_authorization_sha256": R.sha256_file(X.resume_authorization_path()), "resume_id": auth.get("resume_id", "resume_01"), "authorization_mode": auth.get("mode", "formal"), "authorization_revision": auth.get("revision"), "research_code_sha256": X.research_code_sha256()["sha256"], "evidence_sha256": {n: _evidence_sha(n) for n in names},
             "short_check_sha256": R.sha256_file(f1_dir() / "smoke/meta_reuse_smoke.json") if (f1_dir() / "smoke/meta_reuse_smoke.json").exists() else None,
             "consistency_record": {"record": auth.get("consistency", {}).get("record"), "sha256": auth.get("consistency", {}).get("sha256"), "require_pass_record_ok": rec_ok, "code_fingerprint": rec.get("code_fingerprint")},
             "gpu_seconds": {"used_since_first_authorization": {k: round(v, 1) for k, v in b["used_seconds"].items()}, "resume_01_used_at_stop": auth.get("resume_02", {}).get("resume_01_used_seconds_at_stop"), "historical": round(b["historical_seconds"], 1), "used_total": round(b["used_total_seconds"], 1),
                             "caps": caps, "remaining": {k: round(v, 1) for k, v in b["remaining"].items()}},
             "summary": {"stats_replay": {"b1_path_reproduces_locked_sha": parts["obs_stats_replay.json"]["b1_path_reproduces_locked_sha"], "max_abs_diff_independent": parts["obs_stats_replay.json"]["max_abs_diff"], "independent_device": parts["obs_stats_replay.json"]["independent_path_device"]},
                         "equivalence": {k: parts["physical_feature_equivalence.json"][k] for k in ("h_phys_vs_v1_float64", "h_norm_vs_v1_float64", "d_norm_vs_v1_float64", "y_norm_max_abs_err")},
                         "d_norm_REAL": parts["physical_feature_equivalence.json"]["d_norm_distribution_REAL"],
                         "sensitivity": {k: parts["sensitivity_gradients.json"][k] for k in ("base_untouched", "all_real_respond", "all_meta_invariant", "all_dL_dy_nonzero", "all_encoder_grads_nonzero", "reset_ok", "init_sha_after_reset")},
                         "meta_reuse": {k: parts["meta_reuse.json"][k] for k in ("verdict", "bitwise_pinned_vs_fixed", "full_replay_2021")},
                         "heldout": {k: parts["heldout_identity_audit.json"][k] for k in ("roster", "local_index_error_reproduction", "report_weighted_counts", "station_equal_rmse_by_gid")}, "resource": parts["resource_bench.json"]},
             "budget_snapshot": X.budget_snapshot()}
    ready["ok"] = bool(all(v is True or v == "META_REUSE_VERIFIED" for v in checks.values()))
    R.atomic_json(f1_dir() / "ready.json", ready)
    if ready["ok"]:
        X.set_state("F1_READY_FOR_S42", ready_sha256=R.sha256_file(f1_dir() / "ready.json"))
    else:
        why = [k for k, v in checks.items() if v is not True and v != "META_REUSE_VERIFIED"]
        X.set_state("F1_BLOCKED", ready_sha256=R.sha256_file(f1_dir() / "ready.json"), failed_checks=why)
        X.mark_blocked("BLOCKED_RESOURCE" if any(k in ("F1_new_within_cap", "cumulative_within_6h", "F2_F3_fit_remaining") for k in why) else "BLOCKED_F1", f"F1 gate failed — see f1/ready.json ({why})")
    return ready


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("smoke", "xc-dump", "stats-cpu", "equiv", "sens", "replay", "bench", "close")); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=128); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); ap.add_argument("--cpu", action="store_true", help="preflight only: run the phase on the CPU (CUDA hidden)")
    ap.add_argument("--gap-timeout", type=float, default=60.0, help="HangGuard: no progress (no heartbeat) for this many seconds → stack dump + ledger + kill (diagnostic, not a science verdict)")
    ap.add_argument("--phase-timeout", type=float, default=0.0, help="HangGuard whole-phase deadline in seconds (0 → PHASE_DEADLINE[phase]; --limit runs: 120 s)")
    a = ap.parse_args(); X.require_run_id(); X.ensure_run_root(); pre = bool(a.cpu)                                                   # --cpu = CPU preflight: smoke outputs only, no ledgered GPU seconds
    if X.blocked() and not pre:
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    st = X.read_state(); outcome = {"ok": False, "error": None}; gpu = a.phase in GPU_PHASES and not pre; smoke_outputs = bool(a.limit) or pre
    stage = f"F1-{a.phase}" + (f"-limit{a.limit}" if a.limit else "") + ("-smoke" if a.phase == "smoke" else "") + ("-cpu" if pre else "")
    global OUT_TAG
    try:
        if pre:
            OUT_TAG = "preflight_cpu"; dev, device = setup(False)                                                       # preflight: no authorization needed (nothing real is written)
        else:
            auth = X.resume_authorization()                                                                             # fail-closed: run id / plans / code / history / ledger prefix / archived block
            X.refuse_decision_scope(auth, f"F1 {a.phase}")                                                                                                                                            # rev6: decision-only — no F1 / GPU phase at all
            mode = auth.get("mode", "formal")                                                                            # resume_03: 'diagnostic' = the F1 bench only (before the formal gate of the changed tree); rev ≤ 4 are 'formal'
            if st.get("state") == "F1_RESUMED":
                pass
            elif st.get("state") == "F1_READY_FOR_S42" and a.phase == "close":
                pass
            else:
                raise SystemExit(f"F1 (resumed) requires state F1_RESUMED (close may re-run from F1_READY_FOR_S42), found {st.get('state')!r}")
            if mode == "diagnostic" and (a.phase != "bench" or a.limit):
                raise SystemExit(f"diagnostic authorisation ({auth.get('resume_id')}): only the standalone F1 bench phase is allowed (no --limit, no other phase, no close) — found {a.phase} --limit {a.limit}")
            if gpu:
                X.check_resume_budget("F1", PLAN_EST[a.phase] * (0.5 if a.limit else 1.0))                                          # the planned occupancy must fit the remaining new-F1 allowance
                if a.limit or mode == "diagnostic":
                    from offgrid_da.consistency.guard import label_unchecked                                             # a short diagnostic check / a pre-gate bench is labelled, never cited as a result (AGENTS.md rule 3)
                    label_unchecked(f"diagnostic short check {a.phase} --limit {a.limit}" if a.limit else f"resume_03 diagnostic authorisation: F1 {a.phase} on the pinned GPU before the formal gate of this tree — pinned-GPU evidence for the gate, not a formal result")
                else:                                                                                                          # formal phases: the v3 record must be valid for THIS tree (launch_guarded.py checks the same)
                    from offgrid_da.consistency.guard import enforce_formal_launch
                    enforce_formal_launch(auth.get("consistency", {}).get("record"), repo_root=R.ROOT, what=f"F1 {a.phase}")
                dev, device = setup(True); X.ledger_add("note", stage=f"{stage}-start", device=dev, git_head=R.git_head(), code_sha256=X.research_code_sha256()["sha256"], authorization_sha256=R.sha256_file(X.resume_authorization_path()), limit=a.limit, authorization_mode=mode)
        if a.phase == "close":
            g = close(); print("F1_CLOSE", json.dumps({"ok": g["ok"], "checks": g["checks"], "gpu_seconds": g["gpu_seconds"]}, default=str)); return 0 if g["ok"] else 1
        if a.phase == "stats-cpu":
            s1 = stats_cpu(a.workers, smoke=smoke_outputs); print("STATS", json.dumps({"ok": s1["ok"], "sha_reproduced": s1["b1_path_reproduces_locked_sha"], "max_abs_diff": s1["max_abs_diff"], "bitwise": all(all(v["bitwise_vs_locked"].values()) for v in s1["independent_float64_operator_path"].values()), "seconds": s1["seconds"]}), flush=True)
            outcome["ok"] = s1["ok"] if not smoke_outputs else True; return 0
        costs = None
        if a.phase == "bench" and gpu:                                                                                    # fix #4: the replay cost is resolved from the records BEFORE anything occupies the card
            costs = {"replay": replay_cost_input()}; costs["val_seconds_per_cycle_replay"] = costs["replay"]["seconds_per_cycle"]
            print("BENCH_COST_INPUTS replay", json.dumps({"seconds_per_cycle": costs["replay"]["seconds_per_cycle"], "timing_source": costs["replay"]["timing_source"]["path"], "fresh_cycles": costs["replay"]["timing_source"]["cycles"], "seconds": costs["replay"]["timing_source"]["seconds"]}), flush=True)
        ctx = Ctx(device); ctx.device_info = dev
        def guard():
            X.resume_guard("F1", running_unledgered=time.time() - T_IMPORT0)
        hang = None
        if gpu:                                                                                                                # engineering fix 3: short windows, stacks, ledger, hard exit — a hang never occupies the card silently
            gap = a.gap_timeout; deadline = a.phase_timeout or (120.0 if a.limit else PHASE_DEADLINE[a.phase]); trace = X.RUN_DIR / "logs" / f"hang_{a.phase}{'_limit' if a.limit else ''}.trace"
            HangGuard(deadline, f"{a.phase}: whole-phase deadline", a.phase, trace).__enter__()
            if a.phase != "bench":                                                                                           # the bench (Trainer, spawn loaders of its own) has no heartbeat points → deadline only
                hang = HangGuard(gap, f"{a.phase}: start-up / first batch (then every batch)", a.phase, trace).__enter__()
        if a.phase == "smoke":
            shutil.rmtree(smoke_dir(), ignore_errors=True); smoke_dir()                                                 # every smoke starts from a clean smoke dir (never resumes stale partials)
            s = smoke(ctx, a.workers); print("SMOKE", json.dumps({"ok": s["ok"], "parts": {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in s["parts"].items()}, "seconds": s["seconds"]}), flush=True); outcome["ok"] = s["ok"]; return 0 if s["ok"] else 1
        if a.phase == "xc-dump":
            s = xc_dump(ctx, a.workers, limit=a.limit, hang=hang); print("XC_DUMP", json.dumps({k: s[k] for k in ("ok", "n", "lossless_float32", "file_sha256", "seconds")}), flush=True); outcome["ok"] = s["ok"]; return 0 if s["ok"] else 1
        if a.phase == "equiv":
            s = equivalence(ctx, a.workers); print("EQUIV", json.dumps({"ok": s["ok"], "h_phys": s["h_phys_vs_v1_float64"], "d": s["d_norm_vs_v1_float64"], "y": s["y_norm_max_abs_err"]}), flush=True); outcome["ok"] = s["ok"]; return 0 if s["ok"] else 1
        if a.phase == "sens":
            s = sensitivity(ctx); print("SENS", json.dumps({k: s[k] for k in ("ok", "base_untouched", "all_real_respond", "all_meta_invariant", "all_dL_dy_nonzero", "all_encoder_grads_nonzero", "reset_ok")}), flush=True); outcome["ok"] = s["ok"]; return 0 if s["ok"] else 1
        if a.phase == "replay":
            if not smoke_outputs and (f1_dir() / "meta_reuse.json").exists() and json.loads((f1_dir() / "meta_reuse.json").read_text()).get("ok"):
                s4 = json.loads((f1_dir() / "meta_reuse.json").read_text()); s5 = json.loads((f1_dir() / "heldout_identity_audit.json").read_text()); print("META_REUSE already verified (reused)", flush=True)
            else:
                s4, s5 = meta_replay(ctx, a.workers, limit=a.limit, smoke=smoke_outputs, guard=None if smoke_outputs else guard, hang=hang)
            print("META_REUSE", json.dumps({"verdict": s4["verdict"], "bitwise": s4["bitwise_pinned_vs_fixed"], "replay": {k: s4["full_replay_2021"][k] for k in ("cycles", "resumed_cycles_from_partial", "score_META_ema", "score_matches", "per_cycle_sse_max_rel_diff_vs_old_selected", "strata_bitwise_vs_old_selected", "seconds_per_cycle_whole_pass")}}), flush=True)
            print("HELDOUT", json.dumps({"ok": s5["ok"], "roster": {k: s5["roster"][k] for k in ("n_unique_heldout_names_reporting_2021", "per_variable", "subset_of_frozen_1137", "n_unique_context_names_observed_2021", "context_subset_of_frozen_4748", "gid_minus1_names")},
                                         "local_vs_true": s5["local_index_error_reproduction"], "counts_match": s5["report_weighted_counts"]["match"], "old_rmse_match": s5["old_report_weighted_rmse_match"], "station_equal_T2M": {k: v for k, v in s5["station_equal_rmse_by_gid"].items() if k.startswith("T2M")}}), flush=True)
            outcome["ok"] = bool(s4["ok"] and s5["ok"]) if not smoke_outputs else True; return 0
        if a.phase == "bench":
            if gpu:                                                                                                            # fix #4: the F3 cost is probed on the real four-arm entry (stand-in weights, cost only) before the Trainer is built
                costs["f3"] = f3_cost_input(ctx); costs["f3_seconds_per_cycle"] = costs["f3"]["seconds_per_cycle"]; costs["ok"] = True
            s6 = bench(ctx, steps=a.steps, costs=costs); guard(); print("BENCH", json.dumps({k: s6[k] for k in ("ok", "steps", "step_s_median", "step_s_p90", "data_wait_s_mean", "data_wait_s_p90", "val_seconds_per_cycle_replay", "f3_seconds_per_cycle_smoke", "F2_real_s42_estimate_h", "F3_estimate_h", "remaining_seconds_at_bench", "F2_fits", "F3_fits", "total_fits", "resume_roundtrip_ok", "init_restored_after_bench")}), flush=True)
            outcome["ok"] = s6["ok"]; return 0 if s6["ok"] else 1
        raise SystemExit(f"unknown phase {a.phase}")
    except SystemExit as e:
        outcome["error"] = f"SystemExit: {e}"; raise
    except Exception as e:  # noqa: BLE001
        import traceback; outcome["error"] = f"{type(e).__name__}: {e}"; traceback.print_exc(); raise
    finally:
        X.ledger_add("inference", phase="F1", stage=stage, gpu_seconds=round(time.time() - T_IMPORT0, 1) if gpu else 0.0, wall_seconds=round(time.time() - T_IMPORT0, 1), ok=outcome["ok"], error=outcome["error"],
                     git_head=R.git_head(), device=(os.environ.get("CUDA_VISIBLE_DEVICES") if gpu else "cpu"), smoke=smoke_outputs, preflight=pre, authorized=(st.get("state") == "F1_RESUMED" and not pre),
                     resume_id=(auth.get("resume_id") if not pre else None), authorization_mode=(auth.get("mode", "formal") if not pre else None), gap_timeout_s=a.gap_timeout, phase_timeout_s=(a.phase_timeout or (120.0 if a.limit else PHASE_DEADLINE.get(a.phase, 0.0))))


if __name__ == "__main__":
    sys.exit(main())
