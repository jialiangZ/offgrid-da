#!/usr/bin/env python3
"""Research V2 · R1a.4 · P0 — pre-registration, recovery and hard gates (plan §1).  Metadata only (numeric openers guarded).

    OFFGRID_DA_RESEARCH_V2_RUN_ID=<new UTC run id> .venv/bin/python scripts/research_v2_r1a4_prereg.py

Checks: D5.3b / R0 signatures and the 2023 seal chain (reused from the R0.0 audit, read-only), plan commit / content SHA, A0 EMA best.pt
SHAs and contract (CPU load only), the R1a.4 purpose gate on the real root with opener spies (r0_native / da refused before any path / IO;
2022 / 2023 / 2024+ and 2018–2020 numeric refused under every authorised purpose), resources / devices.  Writes ``r1a4/protocol_r1a4.json``
BEFORE any new numeric run and sets the state R1A4_PREREGISTERED.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import r1a4 as X  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


class _Guard:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC OPENER REACHED during P0: {path}")


@contextlib.contextmanager
def guards():
    import xarray as xr
    g = _Guard(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def guarded_rb(self):
        if self.suffix in RB.NUMERIC_SUFFIXES or self.name.endswith(RB.NUMERIC_SUFFIXES):
            return g(self)
        return real_rb(self)
    np.load = g; xr.open_dataset = g; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def gate_matrix() -> dict:
    """R1a.4 purpose gate on the real root: refusals must precede any path / IO (opener spy never reached)."""
    cal = C.active_calendar(); rows = []
    with guards() as g:
        def rec(purpose, kind, sid, expected, fn):
            n0 = len(g.calls)
            try:
                fn(); actual = "ALLOWED"
            except (RB.SealedYearError, RB.RoleError, RB.PathError, RB.StaleCacheError, RB.PurposeError, RB.AccessError) as e:
                actual = type(e).__name__
            except AssertionError as e:
                actual = f"OPENER REACHED: {e}"
            rows.append({"purpose": purpose, "kind": kind, "cycle": sid, "expected": expected, "actual": actual, "opener_calls": len(g.calls) - n0, "pass": (actual == expected) and len(g.calls) == n0})
        for purpose in X.REFUSED_PURPOSES:
            rec(purpose, "(any)", "-", "RoleError", lambda: X.R1a4Binding(purpose))
        rec("train_anything", "(any)", "-", "PurposeError", lambda: X.R1a4Binding("train_anything"))
        fit = X.R1a4Binding("research_nc_fit"); val = X.R1a4Binding("research_nc_val"); meta = X.R1a4Binding("research_metadata")
        for sid in ("20220101T00Z", "20230715T12Z", "20231231T18Z", "20240101T00Z", "20250715T12Z"):
            for kind in ("background", "era5"):
                rec("research_nc_fit", kind, sid, "SealedYearError", lambda: fit.bind(sid, kind))
                rec("research_nc_val", kind, sid, "SealedYearError", lambda: val.bind(sid, kind))
        for sid in ("20180101T00Z", "20190715T12Z", "20200105T00Z", "20201231T18Z"):                 # DA train: no numeric this round (r0_native whitelist NOT inherited)
            for kind in ("background", "era5"):
                rec("research_nc_fit", kind, sid, "RoleError", lambda: fit.bind(sid, kind))
                rec("research_nc_val", kind, sid, "RoleError", lambda: val.bind(sid, kind))
            for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint"):
                rec("research_nc_fit", kind, sid, "RoleError", lambda: fit.authorize(sid, kind))
        for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint", "metar_view", "nnja_raw"):
            rec("research_nc_fit", kind, "20080105T00Z", "RoleError", lambda: fit.authorize("20080105T00Z", kind))
        for sid in ("20080105T00Z", "20171220T18Z"):
            rec("research_nc_val", "background", sid, "RoleError", lambda: val.bind(sid, "background"))
            rec("research_nc_fit", "background", sid, "ALLOWED", lambda: fit.bind(sid, "background"))
        for sid in ("20210105T00Z", "20211220T18Z"):
            rec("research_nc_fit", "background", sid, "RoleError", lambda: fit.bind(sid, "background"))
            rec("research_nc_val", "background", sid, "ALLOWED", lambda: val.bind(sid, "background"))
        for kind in ("background", "era5"):
            rec("research_metadata", kind, "20080105T00Z", "RoleError", lambda: meta.authorize("20080105T00Z", kind))
        rec("research_metadata", "numeric path", "2008 background", "RoleError", lambda: meta.published_metadata(C.RUN_DIR / "months/2008-01/backgrounds/background_20080101T00.npz"))
        permit = RB.D5B.prep_permit(C.RUN_DIR)
    df = pd.DataFrame(rows)
    return {"checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()), "opener_calls_total": len(g.calls), "by_actual": {k: int(v) for k, v in df["actual"].value_counts().items()},
            "permit_2023": permit, "rows": rows}


def main() -> int:
    t0 = time.time()
    if R.RUN_ID == X.OLD_RUN_ID:
        raise SystemExit(f"a NEW run id is required (OFFGRID_DA_RESEARCH_V2_RUN_ID != {X.OLD_RUN_ID})")
    root = R.ensure_run_root(); out = X.out_dir()
    from research_v2_r0_prereg import version_audit                    # the R0.0 audit (metadata only, numeric openers guarded there)
    with guards() as g:
        va, cal = version_audit()                                            # D5.3b signatures / NC_READY / seal chain / OPEN / supervisor
        plan_file = ROOT / X.PLAN["path"]; plan_sha = R.sha256_file(plan_file)
        anc = subprocess.run(["git", "merge-base", "--is-ancestor", X.PLAN["commit"], "HEAD"], cwd=ROOT).returncode == 0
        head = R.git_head(); origin = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        a0 = {}
        for seed in (42, 43):
            m, info = X.load_a0_ema(seed, torch.device("cpu")); a0[str(seed)] = info
        gm = gate_matrix()
        cal_ids = X.calibration_ids(cal)
        fit192 = T.fit192(); smoke8 = sorted(fit192)[:8]
        old_a = {str(s): {"sha256": R.sha256_file(X.OLD_A[s]["path"]), "expected": X.OLD_A[s]["sha256"], "ok": R.sha256_file(X.OLD_A[s]["path"]) == X.OLD_A[s]["sha256"]} for s in (42, 43)}
        stats = ST.decade_stats()
        st = {"npz_sha256": json.loads((C.ROOT / "outputs/dataset_v1/static/manifest.json").read_text())["output_sha256"],
              "standardized_sha256": json.loads((C.ROOT / R.FROZEN["phase1a_static_standardization"]).read_text())["standardized_sha256"]}   # metadata only (the tensor itself is verified at first use)
        gpus = R.gpu_snapshot(); load = os.getloadavg(); mem = {l.split(":")[0]: int(l.split()[1]) / 2 ** 20 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemTotal", "MemAvailable", "SwapTotal"))}
        import shutil; hdd = shutil.disk_usage(R.HDD_MOUNT); nvr = shutil.disk_usage(ROOT)
        code = R.research_code_sha256()
    ok = bool(va["ok"] and plan_sha == X.PLAN["content_sha256"] and anc and gm["failed"] == 0 and gm["opener_calls_total"] == 0 and all(v["ok"] for v in old_a.values()) and head == origin)
    proto = {"experiment_id": R.EXP_ID, "stage": "R1a.4", "registered_at": R.timestamp(), "git_head": head, "origin_main": origin, "run_id": R.RUN_ID, "run_root": root, "old_run_dir": str(X.OLD_RUN_DIR),
             "plan": {**X.PLAN, "content_sha256_now": plan_sha, "commit_is_ancestor": anc}, "previous_delivery": X.PLAN["previous_delivery"],
             "version_audit": {k: va[k] for k in ("release", "nc_freeze", "stats_files", "months", "seal_2023", "processes", "ok")},
             "a0_bases": a0, "old_a_anchors": old_a, "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_actual", "permit_2023")}, "gate_matrix_rows": gm["rows"],
             "access_scope": {"allowed_purposes": X.ALLOWED_PURPOSES, "refused_purposes": X.REFUSED_PURPOSES,
                              "numeric": "NC train 2008–2017 (D1 fit-192 diagnosis, D2 960 calibration, D3 ≤1 decade pass/seed) and 2021 validation 1,460 (acceptance / fixed checkpoints / strata / diagnosis only)",
                              "da_train_2018_2020": "metadata only — NO numeric read, fit or teacher inference this round (R0 r0_native whitelist not inherited)", "2022_2023": "published manifests / signatures / negative tests only; no numeric open, re-hash, scoring or soft-unseal", "2024_2025": "not accessed",
                              "observations": "none (no METAR / ACARS / drifter / masks / coverage / time-ID features); AIFS inference: none; forecast loss: none"},
             "background": "AIFS-single-1.1 +6h, N320→0.25°→7×7 box→121×240 (1.5°), 82 channels; target ERA5 1.5°; decade normalisation (state_stats f5c5902a…, loss_weights 78468c70…); static 8 fields standardised (npz 42db6378…)",
             "targets": {"channels": X.TARGETS, "non_targets_bitwise_copy": X.NON_TARGETS, "masks": "frozen land/ocean (land_fraction ≥ 0.5) / high terrain (orography ≥ 1500 m) from the signed static fields; not data- or time-adaptive"},
             "D2": {"recipe": "A0-CAL", "formula": "x_new = xb + α_g(c,i)·d_c, d_c = σ_c·inc_norm,c (A0 EMA increment), r_c = ERA5_c − xb_c aligned in the signed normalised domain", "groups": X.GROUPS_CAL, "alpha_bounds": X.ALPHA_BOUNDS,
                    "alpha": "clip(B/A, 0.8, 1.2) with A=Σωd², B=Σωdr, C=Σωr² (float64; ω=cos-lat; the shared z group multiplies the frozen w_c)", "fit_ids": {"rule": "2008–2017 every year/month, days 5 and 20, 00/06/12/18Z", "n": len(cal_ids), "sha256": X.ids_sha(cal_ids), "first": cal_ids[0], "last": cal_ids[-1]},
                    "order": "s42 train-fit → lock scale SHA → 2021 full check → s42 gate; s43 only after s42 passes (same samples / rule)", "forbidden": "no 2021 fitting / threshold back-solving, no grid search, no hyperparameter choice from 2021"},
             "D3": {"recipe": "A0-HEAD", **X.HEAD, "structure": "6 zero-init Linear(96, 4) patch heads on detached decoder features (surface token 0 for 2t; upper tokens 1+level index for z_100…300); non-target channels copied bitwise; frozen A0 EMA eval/no_grad",
                    "order": "only after a D2 scientific failure; s42 → s43 only if s42 passes; at most one 14,612-update pass per seed; shuffle order sha preregistered per seed", "smoke_samples_first8_fit192_date_asc": smoke8},
             "D4": {"single_seed_gates": "R1a §7 unchanged: vs BG ≥ 0.1 %, vs same-seed old-A ≥ 0.1 %, U10/V10 not worse than BG and ≤ 0.5 % vs old-A, T2M/MSLP ≤ 0.5 % vs old-A, ocean×06/18Z U/V10 ≤ 1.0 % vs old-A, stability (D3) / determinism (D2), reload, 76-channel bitwise identity; target z group ≤ 1 % and no ≥3 adjacent z levels > 1 % required for PASS",
                    "t2m_hard_cap": X.T2M_HARD_CAP, "two_seed": "same recipe s42+s43 all gates; 7-day circular paired bootstrap 5000 @ 20261223, lower bound of the mean relative gain vs old-A > 0; 3/14-day sensitivity; vs BG and vs A0 diagnostic",
                    "verdicts": ["R1A4_CANDIDATE_PASS", "R1A4_MANUAL_REVIEW", "R1A4_FAIL", "R1A4_INCONCLUSIVE", "R1A4_BLOCKED"]},
             "thresholds": R.THRESHOLDS, "statistics": {"state_stats_sha256": stats["state_stats_sha256"], "loss_weights_sha256": stats["loss_weights_sha256"], "files": stats["files_sha256"], "static": st},
             "budget": {**X.BUDGET, "previous_run_gpu_hours": 22.525, "parallel_plan": "GPU 2 and GPU 3 only (never 0/1); parallel only for independent diagnostics (D1 s42/s43, old-A forwards); seeds with a scientific dependency are never started early to fill a card; ≤4 CPU workers per task (≤8 heavy total); HDD ≈ 50 MiB/s shared baseline (25 MiB/s per process when two run in parallel); MemoryHigh ≤ 48 GiB; no NVMe writes",
                        "gpu_snapshot_at_prereg": gpus, "loadavg": list(load), "mem_GiB": mem, "hdd_free_GiB": round(hdd.free / 2 ** 30, 1), "nvme_free_GiB": round(nvr.free / 2 ** 30, 1)},
             "recovery": {"interrupt": "exact resume only with the same configuration / data order / optimizer / EMA / RNG / step (signature-bound checkpoint); ≤ 2 engineering fixes per stage, resource-accounted, science unchanged", "stop": "touch <run>/STOP (safe boundary) ; BLOCKED_* needs a human; budget check before every GPU job"},
             "code_sha256": code["sha256"], "ok": ok, "wall_s": round(time.time() - t0, 1)}
    R.atomic_json(out / "protocol_r1a4.json", proto)
    R.set_state("R1A4_PREREGISTERED" if ok else "R1A4_BLOCKED", protocol_sha256=R.sha256_file(out / "protocol_r1a4.json"))
    print(json.dumps({"ok": ok, "version_audit": va["ok"], "plan_sha_ok": plan_sha == X.PLAN["content_sha256"], "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_actual")}, "a0": {s: {k: v[k] for k in ("sha256", "params", "tensors", "base_state_sha256")} for s, v in a0.items()}, "old_a": old_a, "fit_ids": proto["D2"]["fit_ids"], "head": proto["budget"] if False else X.HEAD["n_params"], "wall_s": proto["wall_s"]}, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
