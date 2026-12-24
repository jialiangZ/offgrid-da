#!/usr/bin/env python3
"""Research V2 · R1b · B0 — hard boundaries, signatures and pre-registration (plan §1).  Metadata only (numeric openers guarded).

    OFFGRID_DA_R1B_RUN_ID=<new UTC run id> .venv/bin/python scripts/research_v2_r1b_prereg.py

Checks: D5.3b / R0 signatures and the 2023 seal chain (the R0.0 audit, read-only), plan commit / content SHA / delivery SHA, A0 EMA
best.pt SHAs and contract (CPU load only), the R1b purpose gate on the real root with opener spies (old purposes, 2008–2017 numeric,
2022 / 2023 / 2024+, cross-purpose kinds, held-out kind under fit — all refused before any path / IO), the V1.0.1 freeze + view
manifests (metadata), the signed join 4,384 + 1,460 ↔ V1 backgrounds / ERA5 shards / three-source views (stat only), resources and
devices.  Writes ``prereg/protocol.json`` + ``prereg/version_scope.json`` BEFORE any new numeric read and sets B0_PREREGISTERED.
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
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


class _Guard:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC OPENER REACHED during B0: {path}")


@contextlib.contextmanager
def guards():
    import xarray as xr
    g = _Guard(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def guarded_rb(self):
        if self.suffix in XB.NUMERIC_SUFFIXES or self.name.endswith(XB.NUMERIC_SUFFIXES):
            return g(self)
        return real_rb(self)
    np.load = g; xr.open_dataset = g; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def gate_matrix(real_binding_kw: dict) -> dict:
    """R1b purpose gate on the real root: refusals must precede any path / IO (opener spy never reached)."""
    cal = C.active_calendar(); rows = []
    with guards() as g:
        def rec(purpose, kind, sid, expected, fn):
            n0 = len(g.calls)
            try:
                fn(); actual = "ALLOWED"
            except (XB.SealedYearError, XB.RoleError, XB.PathError, XB.StaleCacheError, XB.PurposeError, RB.AccessError, XB.EvalOnlyError, XB.BindingError) as e:
                actual = type(e).__name__
            except AssertionError as e:
                actual = f"OPENER REACHED: {e}"
            rows.append({"purpose": purpose, "kind": kind, "cycle": sid, "expected": expected, "actual": actual, "opener_calls": len(g.calls) - n0, "pass": (actual == expected) and len(g.calls) == n0})
        for p in XB.REFUSED_OLD_PURPOSES:
            rec(p, "(any)", "-", "PurposeError", lambda: XB.R1bBinding(p, calendar=cal, **real_binding_kw))
        rec("train_anything", "(any)", "-", "PurposeError", lambda: XB.R1bBinding("train_anything", calendar=cal, **real_binding_kw))
        fit = XB.R1bBinding("r1b_fit", calendar=cal, **real_binding_kw); val = XB.R1bBinding("r1b_eval_context", calendar=cal, **real_binding_kw)
        held = XB.R1bBinding("r1b_eval_heldout", calendar=cal, **real_binding_kw); meta = XB.R1bBinding("r1b_metadata", calendar=cal, **real_binding_kw)
        # sealed / absent years under every numeric purpose and kind
        for sid in ("20220101T00Z", "20220715T12Z", "20221231T18Z", "20230101T00Z", "20230715T12Z", "20231231T18Z", "20240101T00Z", "20250715T12Z", "20300101T00Z"):
            for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view"):
                for name, b in (("r1b_fit", fit), ("r1b_eval_context", val), ("r1b_eval_heldout", held)):
                    rec(name, kind, sid, "SealedYearError", lambda b=b, sid=sid, kind=kind: b.bind(sid, kind))
        # NC years: no numeric under any R1b purpose (2018–2021 contract only)
        for sid in ("20080101T00Z", "20120715T12Z", "20171231T18Z"):
            for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view"):
                rec("r1b_fit", kind, sid, "RoleError", lambda sid=sid, kind=kind: fit.bind(sid, kind))
                rec("r1b_eval_context", kind, sid, "RoleError", lambda sid=sid, kind=kind: val.bind(sid, kind))
                rec("r1b_eval_heldout", kind, sid, "RoleError", lambda sid=sid, kind=kind: held.bind(sid, kind))
        # cross-role: 2021 must never reach the fit purpose; 2018–2020 never the eval purposes
        for sid in ("20210105T00Z", "20210720T18Z", "20211231T18Z"):
            for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view"):
                rec("r1b_fit", kind, sid, "RoleError", lambda sid=sid, kind=kind: fit.bind(sid, kind))
        for sid in ("20180101T00Z", "20190715T12Z", "20201231T18Z"):
            for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view"):
                rec("r1b_eval_context", kind, sid, "RoleError", lambda sid=sid, kind=kind: val.bind(sid, kind))
                rec("r1b_eval_heldout", kind, sid, "RoleError", lambda sid=sid, kind=kind: held.bind(sid, kind))
        # kind whitelist: held-out purpose grants only the METAR view; old native / frame / checkpoint kinds are refused under every purpose
        for kind in ("background", "era5", "aircraft_view", "drifter_view"):
            rec("r1b_eval_heldout", kind, "20210105T00Z", "RoleError", lambda kind=kind: held.bind("20210105T00Z", kind))
        for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint", "nnja_raw", "canonical", "derived", "observation", "metar_heldout_view"):
            for name, b in (("r1b_fit", fit), ("r1b_eval_context", val), ("r1b_metadata", meta)):
                rec(name, kind, "20180105T00Z" if name == "r1b_fit" else "20210105T00Z", "RoleError", lambda b=b, kind=kind: b.authorize("20180105T00Z" if b.purpose == "r1b_fit" else "20210105T00Z", kind))
        for kind in ("background", "era5", "metar_view"):
            rec("r1b_metadata", kind, "20180105T00Z", "RoleError", lambda kind=kind: meta.authorize("20180105T00Z", kind))
        # forged ids: malformed, non-calendar, wrong phase
        for sid in ("20180105T03Z", "2018-01-05T00Z", "20180230T00Z", "20181305T00Z", "../20180105T00Z", " 20180105T00Z", "19990105T00Z", "20180105T00Zx"):
            rec("r1b_fit", "background", sid, "PathError", lambda sid=sid: fit.bind(sid, "background"))
        # held / forged Bound: wrong purpose, wrong role, wrong path, stale sha
        good = fit.bind("20180105T00Z", "background")                                        # resolution + pre-check only (no open)
        rec("r1b_fit", "background(forged purpose)", "20180105T00Z", "RoleError", lambda: fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, "r1b_eval_context", good.path, good.sha256)))
        rec("r1b_eval_context", "background(Bound of fit)", "20180105T00Z", "RoleError", lambda: val._precheck(good))
        rec("r1b_fit", "background(forged role)", "20180105T00Z", "RoleError", lambda: fit._precheck(XB.Bound(good.sample_id, good.valid, "validation", good.kind, good.purpose, good.path, good.sha256)))
        rec("r1b_fit", "background(forged path)", "20180105T00Z", "PathError", lambda: fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, good.purpose, good.path.with_name("background_20180106T00.npz"), good.sha256)))
        rec("r1b_fit", "background(no sha)", "20180105T00Z", "StaleCacheError", lambda: fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, good.purpose, good.path, None)))
        rec("r1b_fit", "background(Bound with a 2022 id)", "20220105T00Z", "SealedYearError", lambda: fit._precheck(XB.Bound("20220105T00Z", good.valid, good.role, good.kind, good.purpose, good.path, good.sha256)))
        rec("r1b_metadata", "numeric path", "2018 background", "RoleError", lambda: meta.published_metadata(good.path))
        rec("r1b_metadata", "era5 shard path", "2018 shard", "RoleError", lambda: meta.published_metadata(C.ERA5_ARCHES_DIR / "era5_240_2018_0h.nc"))
        # training-batch guards (no IO)
        rec("r1b_fit", "train batch: validation item", "20210105T00Z", "EvalOnlyError", lambda: XB.assert_train_batch([{"sample_id": "20210105T00Z", "role": "da_train"}], fit))
        rec("r1b_fit", "train batch: eval_only flag", "20180105T00Z", "EvalOnlyError", lambda: XB.assert_train_batch([{"sample_id": "20180105T00Z", "role": "da_train", "eval_only": True}], fit))
        rec("r1b_fit", "train batch: heldout block", "20180105T00Z", "EvalOnlyError", lambda: XB.assert_train_batch([{"sample_id": "20180105T00Z", "role": "da_train", "heldout": {}}], fit))
        rec("r1b_fit", "train batch: sealed id", "20220105T00Z", "SealedYearError", lambda: XB.assert_train_batch([{"sample_id": "20220105T00Z", "role": "da_train"}], fit))
        rec("r1b_eval_context", "train batch under eval binding", "20210105T00Z", "EvalOnlyError", lambda: XB.assert_train_batch([{"sample_id": "20210105T00Z", "role": "validation", "eval_only": True}], val))
    df = pd.DataFrame(rows)
    return {"checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()), "opener_calls_total": len(g.calls), "by_expected": {k: int(v) for k, v in df["expected"].value_counts().items()},
            "by_actual": {k: int(v) for k, v in df["actual"].value_counts().items()}, "rows": rows}


def join_audit(views: XB.ViewManifest, cal: dict) -> dict:
    """Signed join of the calendar roles with the V1.0.1 published pieces (stat only — no open): backgrounds, ERA5 shards, three views."""
    v1 = RB.V1Manifest(); out = {"v1_manifest": str(v1.path), "v1_manifest_sha256": v1.sha256, "v1_checkpoint_sha256": v1.checkpoint_sha256, "v1_downscale": v1.downscale}
    if v1.checkpoint_sha256 != R.FROZEN["aifs_checkpoint_sha256"]:
        raise PermissionError("V1.0.1 assembled backgrounds were not produced with the frozen AIFS-single-1.1 checkpoint")
    for role, n_exp, years in (("da_train", 4384, (2018, 2019, 2020)), ("validation", 1460, (2021,))):
        ids = sorted(c["sample_id"] for c in cal["cycles"] if c["role"] == role); rows = {c["sample_id"]: c for c in cal["cycles"] if c["sample_id"] in set(ids)}
        if len(ids) != n_exp:
            raise PermissionError(f"{role}: {len(ids)} cycles, expected {n_exp}")
        if sorted({int(s[:4]) for s in ids}) != list(years):
            raise PermissionError(f"{role}: years {sorted({int(s[:4]) for s in ids})} != {years}")
        miss_bg = [s for s in ids if s not in v1.by_id]; bad_file = [s for s in ids if s in v1.by_id and v1.by_id[s]["file"] != f"background_{s.replace('Z', '')}.npz"]
        no_sha = [s for s in ids if s in v1.by_id and not v1.by_id[s].get("sha256")]
        bg_present = {s: (v1.root / v1.by_id[s]["file"]).exists() for s in ids if s in v1.by_id}
        shards = sorted({f"era5_240_{rows[s]['year']}_{rows[s]['hour']}h.nc" for s in ids}); shard_present = {f: (C.ERA5_ARCHES_DIR / f).exists() for f in shards}
        shard_bytes = {f: (C.ERA5_ARCHES_DIR / f).stat().st_size for f in shards if (C.ERA5_ARCHES_DIR / f).exists()}
        views_ok = {src: {"present": sum(1 for s in ids if views.files[src][s]["path"].exists() if s in views.files[src]), "with_sha": sum(1 for s in ids if s in views.files[src] and views.files[src][s].get("sha256")),
                          "status": {k: int(v) for k, v in pd.Series([views.files[src][s]["status"] for s in ids if s in views.files[src]]).value_counts().items()}} for src in X.SOURCES}
        per_phase = {str(h): sum(1 for s in ids if rows[s]["hour"] == h) for h in (0, 6, 12, 18)}
        out[role] = {"n": len(ids), "ids_sha256": X.ids_sha(ids), "first": ids[0], "last": ids[-1], "per_phase": per_phase, "years": list(years), "missing_background": miss_bg, "bad_background_file": bad_file,
                     "background_without_sha": no_sha, "background_files_present": sum(bg_present.values()), "background_missing_on_disk": [s for s, ok in bg_present.items() if not ok],
                     "era5_shards": shard_present, "era5_shard_bytes": shard_bytes, "views": views_ok,
                     "ok": not miss_bg and not bad_file and not no_sha and all(bg_present.values()) and all(shard_present.values()) and all(views_ok[s]["with_sha"] == len(ids) and views_ok[s]["present"] == len(ids) for s in X.SOURCES)}
        v1_fmt = hashlib.sha256("\n".join(f"v1:{s[:4]}{s[4:6]}{s[6:8]}T{s[9:11]}" for s in sorted(ids)).encode()).hexdigest()   # the V1 freeze id format (freeze.py)
        frozen_split = views.freeze["splits"]["val" if role == "validation" else "train"]["sample_ids_sha256"]
        out[role]["frozen_split_ids_sha256"] = frozen_split; out[role]["ids_sha256_v1_format"] = v1_fmt
        out[role]["frozen_split_ids_sha256_match"] = frozen_split == v1_fmt
    out["join_total"] = out["da_train"]["n"] + out["validation"]["n"]
    out["ok"] = out["join_total"] == 5844 and out["da_train"]["ok"] and out["validation"]["ok"] and out["da_train"]["frozen_split_ids_sha256_match"] and out["validation"]["frozen_split_ids_sha256_match"]
    return out


def main() -> int:
    t0 = time.time()
    if not X.RUN_ID:
        raise SystemExit("OFFGRID_DA_R1B_RUN_ID (a NEW UTC run id) is required")
    if X.RUN_ID in (X.PREVIOUS_RUN_ID, "20261224T131854Z"):
        raise SystemExit(f"a NEW run id is required (got the previous {X.RUN_ID})")
    root = X.ensure_run_root(); out = X.RUN_DIR / "prereg"; out.mkdir(parents=True, exist_ok=True)
    from research_v2_r0_prereg import version_audit                                   # the R0.0 audit (metadata only; numeric openers guarded here)
    with guards() as g:
        va, cal = version_audit()
        plan = X.plan_checks()
        head = R.git_head(); origin = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        status_lines = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        tracked_dirty = [l for l in status_lines if not l.startswith("??")]                   # modified / staged tracked files (must be none at pre-registration)
        untracked = [l[3:] for l in status_lines if l.startswith("??")]                         # the new R1b files that this pre-registration commit adds
        status = "\n".join(status_lines)
        a0 = {}
        for seed in (42, 43):
            m, info = load_a0_contract(seed); a0[str(seed)] = info
        views = XB.ViewManifest(); vdesc = views.describe()
        if views.signatures != {"metar": X.V1_SIGNATURES["metar_view"], "aircraft": X.V1_SIGNATURES["aircraft_view"], "drifter": X.V1_SIGNATURES["drifter_view"]}:
            raise PermissionError("V1.0.1 view signatures differ from the plan's frozen signatures")
        if views.freeze["signatures"]["static_sha256"] != X.V1_SIGNATURES["static_sha256"]:
            raise PermissionError("V1.0.1 static sha differs from the plan")
        if sorted(views.alias_excluded) != X.METAR_ALIAS_EXCLUDED or views.freeze["splits"]["val"]["cycles"] != 1460 or views.freeze["splits"]["train"]["cycles"] != 4384:
            raise PermissionError("V1.0.1 alias list / split counts differ from the plan")
        if (views.metar_stations or {}).get("n_heldout") != X.METAR_HELDOUT_STATIONS or (views.metar_stations or {}).get("n_context") != X.METAR_CONTEXT_STATIONS:
            raise PermissionError("METAR station split (20 % held-out, seed 42) differs from the frozen list")
        if vdesc["aircraft"]["status_2021"] != X.V1_AIRCRAFT_2021:
            raise PermissionError(f"2021 aircraft archive status {vdesc['aircraft']['status_2021']} differs from the V1.0.1 freeze {X.V1_AIRCRAFT_2021}")
        join = join_audit(views, cal)
        gm = gate_matrix({})
        stats = ST.decade_stats()
        st_static = {"npz_sha256": json.loads((C.ROOT / "outputs/dataset_v1/static/manifest.json").read_text())["output_sha256"],
                     "standardized_sha256": json.loads((C.ROOT / R.FROZEN["phase1a_static_standardization"]).read_text())["standardized_sha256"]}
        gpus = R.gpu_snapshot(); load = os.getloadavg(); mem = {l.split(":")[0]: int(l.split()[1]) / 2 ** 20 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemTotal", "MemAvailable", "SwapTotal"))}
        import shutil; hdd = shutil.disk_usage(X.HDD_MOUNT); nvr = shutil.disk_usage(ROOT)
        tmux = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout.strip()
        ps = subprocess.run(["ps", "-eo", "pid,user,etime,args"], capture_output=True, text=True).stdout.splitlines()
        live = [l for l in ps if "research_v2" in l and "grep" not in l and "r1b_prereg" not in l]
        code = X.research_code_sha256()
    ok = bool(va["ok"] and plan["ok"] and gm["failed"] == 0 and gm["opener_calls_total"] == 0 and all(v["ok"] for v in a0.values()) and join["ok"] and head == origin
              and not live and not tracked_dirty and all(u.startswith(("scripts/research_v2_r1b_", "src/offgrid_da/research_v2/r1b/", "tests/test_research_v2_r1b", "docs/")) for u in untracked))
    proto = {"experiment_id": X.EXP_ID, "stage": "B0", "registered_at": R.timestamp(), "git_head": head, "origin_main": origin, "head_equals_origin": head == origin,
             "worktree": {"tracked_modified": tracked_dirty, "untracked_new_r1b_files": untracked, "clean_of_tracked_changes": not tracked_dirty}, "run_id": X.RUN_ID, "run_root": root,
             "plan": {**X.PLAN, **plan}, "previous_run": {"id": X.PREVIOUS_RUN_ID, "dir": str(X.PREVIOUS_RUN_DIR), "read_only": True}, "r1a4_run_dir": str(X.R1A4_RUN_DIR),
             "version_audit": {k: va[k] for k in ("release", "nc_freeze", "stats_files", "months", "seal_2023", "processes", "d5_ledger_gpu_hours", "ok")},
             "a0_bases": a0, "v1_views": vdesc, "join": join, "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_expected", "by_actual")}, "gate_matrix_rows": gm["rows"],
             "access_scope": {"allowed_purposes": {k: {"roles": sorted(v["roles"]), "years": sorted(v["years"]), "kinds": list(v["kinds"]), "eval_only": v["eval_only"]} for k, v in XB.R1B_PURPOSES.items()},
                              "refused_purposes": list(XB.REFUSED_OLD_PURPOSES),
                              "numeric": "da_train 2018–2020 (4,384): same-cycle AIFS background + ERA5 target + three-source CONTEXT views → U training / observation standardisation; validation 2021 (1,460): same for selection / evaluation; held-out METAR (2021, role=1, 1,137 stations) → independent scoring process only (B4)",
                              "nc_years_2008_2017": "published NC statistics / checkpoints read-only; NO numeric read", "2022_2023": "published manifests / signatures / negative tests only; no numeric open, re-hash, scoring or soft-unseal", "2024_2025": "not accessed",
                              "observations": "METAR H6 (context stations, alias-excluded removed) + ACARS (c0_track_10min_50hpa_cap24 thinning) + drifter (T / MSLP, wind masked); window t−6h < obs ≤ t, receipt ≤ t+30 min; no new source, no SYNOP / radiosonde / satellite",
                              "aifs": "no native write-back, no forecast call, no t+6 score, no cycling (R2 not authorised)"},
             "background": "AIFS-single-1.1 +6h (ckpt 6acedcd2…), N320→0.25°→7×7 box→1.5°, 82 channels; V1.0.1 assembled manifest (5,844 cycles 2018–2021); target ERA5 1.5° (WB2 shards); decade normalisation state_stats f5c5902a… / loss_weights 78468c70…; static 8 fields 42db6378… (Phase-1A standardisation a2e859ac…)",
             "fixed_base": {str(s): {"best_pt": v["path"], "sha256": v["sha256"], "load": "EMA shadow (never RAW)", "score_2021": v["score_2021"], "t2m_2021": v["t2m_2021"]} for s, v in X.A0_BEST.items()},
             "hypothesis": "H1: same frozen A0, same observation positions / times / validity masks, same capacity and training budget → REAL (measurement numerics) beats META (metadata only) and NC (no observations); conditional on common QC / availability",
             "arms": {"BG": "read-only background", "NC": "frozen A0 EMA (s42 / s43)", "META": "U branch, all measurement numeric fields zero in the normalised domain", "REAL": "U branch, true numerics"},
             "recipe": X.R1B, "thresholds": X.THRESHOLDS, "statistics": {"state_stats_sha256": stats["state_stats_sha256"], "loss_weights_sha256": stats["loss_weights_sha256"], "files": stats["files_sha256"], "static": st_static,
                                                                        "obs_stats": "fitted on 288 fixed cycles 2018–2020 (days 5 / 20 × 12 months × 4 phases), per seed (d = y − H(xc) with the seed's own A0), float64 per source × variable; y and d separately; held-out never",
                                                                        "obs_stats_ids_sha256": X.ids_sha(stats_cycle_ids(cal))},
             "budget": {**X.BUDGET, "parallel_plan": "GPU 2 and GPU 3 only (never 0/1); same-seed REAL/META pair in parallel (identical init SHA / sample order / files), then the s43 pair; ≤4 CPU workers per task (≤8 total); HDD ≈ 50 MiB/s shared (25 MiB/s per parallel process, measured from storage-layer reads); MemoryHigh ≤ 48 GiB; LRU research cache ≤ 12 GiB inside the ≤ 35 GiB HDD peak; NVMe 0; downloads 0",
                        "gpu_snapshot_at_prereg": gpus, "loadavg": list(load), "mem_GiB": mem, "hdd_free_GiB": round(hdd.free / 2 ** 30, 1), "nvme_free_GiB": round(nvr.free / 2 ** 30, 1), "tmux_sessions": tmux, "live_research_processes": live,
                        "previous_rounds_gpu_hours_not_reset": {"R0+R1a": 22.525, "R1a.4": 3.89}},
             "state_machine": ["B0_PREREGISTERED", "B1_DATA_PASS", "B2_READY_FOR_TRAINING", "B3_META+REAL_s42", "B3_META+REAL_s43", "B4_H1_DEV_PASS | B4_MANUAL_REVIEW | B4_H1_FAIL | B4_INCONCLUSIVE | B4_BLOCKED", "STOPPED"],
             "recovery": {"interrupt": "exact resume only with the same configuration / data order / optimizer / EMA / RNG / step (signature-bound checkpoint); one interruption per configuration allowed and accounted; no new recipe",
                          "engineering_fixes": "≤ 2 per stage without changing the scientific contract; beyond → stop and hand to the research side", "stop": "touch <run>/STOP (safe boundary); BLOCKED_* needs a human; budget check before every GPU job",
                          "stop_conditions": "non-finite loss / gradient, data-contract or signature drift, GPU budget exceeded, HDD peak exceeded, GPU 0/1 or a third card, 2022+ or 2008–2017 numeric read, held-out in a model batch"},
             "code_sha256": code, "ai_assist": {"date": R.timestamp()[:10], "artifact": "scripts/research_v2_r1b_prereg.py + src/offgrid_da/research_v2/r1b/{common,binding}.py", "assistance": "AI agent (OpenCode, glm-5.4) implemented the R1b gate / preregistration from the research-side plan",
                                                 "verification": "opener-spy gate matrix on the real root; SHA / contract checks of every frozen piece; independent research-side review of protocol.json before B3"},
             "ok": ok, "wall_s": round(time.time() - t0, 1)}
    R.atomic_json(out / "protocol.json", proto)
    R.atomic_json(out / "version_scope.json", {"registered_at": proto["registered_at"], "git_head": head, "origin_main": origin, "delivery_sha": X.PLAN["delivery_sha"], "plan": proto["plan"], "version_audit": proto["version_audit"],
                                               "v1_views": vdesc, "join": join, "a0_bases": a0, "statistics": proto["statistics"], "budget": proto["budget"], "code_sha256": code, "ok": ok})
    X.set_state("B0_PREREGISTERED" if ok else "B0_BLOCKED", protocol_sha256=R.sha256_file(out / "protocol.json"), version_scope_sha256=R.sha256_file(out / "version_scope.json"))
    if not ok:
        X.mark_blocked("BLOCKED_B0", "pre-registration checks failed — see prereg/protocol.json")
    X.ai_assist_log(R.timestamp()[:10], head, "B0 pre-registration implemented and executed by the AI agent from the plan", "opener-spy gate matrix + SHA checks; protocol.json to be reviewed by the research side")
    print(json.dumps({"ok": ok, "version_audit": va["ok"], "plan": {k: plan[k] for k in ("content_sha256_ok", "commit_is_ancestor_of_HEAD", "head_is_delivery_or_descendant")},
                      "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_expected")}, "a0": {s: {k: v[k] for k in ("sha256", "params", "tensors", "base_state_sha256", "best_score_recorded")} for s, v in a0.items()},
                      "join": {k: join[k] for k in ("join_total", "ok")}, "join_da": {k: join["da_train"][k] for k in ("n", "ids_sha256", "ok")}, "join_val": {k: join["validation"][k] for k in ("n", "ids_sha256", "ok")},
                      "views_2021_aircraft": vdesc["aircraft"]["status_2021"], "protocol_sha256": proto and R.sha256_file(out / "protocol.json"), "wall_s": proto["wall_s"]}, indent=1, default=str))
    return 0 if ok else 1


def load_a0_contract(seed: int) -> tuple[torch.nn.Module, dict]:
    """A0 EMA best (CPU load only): file sha == plan, 255 float32 tensors, 4,209,880 parameters, step 73,060, recorded best score == plan."""
    info = X.A0_BEST[seed]; sha = R.sha256_file(info["path"])
    if sha != info["sha256"]:
        raise PermissionError(f"A0 s{seed} best.pt sha {sha} differs from the plan's {info['sha256']}")
    ck = torch.load(info["path"], map_location="cpu", weights_only=False)
    shadow = ck["ema"]["shadow"]; model, _ = T.build_model(seed, droppath_max=None); model.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True)
    from offgrid_da.models import nc_static as models
    n = models.parameter_count(model); dt = {str(v.dtype) for v in shadow.values()}
    h = hashlib.sha256()
    for k in sorted(shadow):
        h.update(k.encode()); h.update(shadow[k].detach().cpu().contiguous().numpy().tobytes())
    ok = n == X.A0_PARAMS and len(shadow) == X.A0_TENSORS and dt == {"torch.float32"} and ck.get("step") == X.A0_STEP and abs(float(ck["best"]) - info["score_2021"]) < 1e-12 and ck["seed"] == seed and ck["recipe"] == "A0"
    if not ok:
        raise PermissionError(f"A0 s{seed} contract mismatch: params {n}, tensors {len(shadow)}, dtypes {dt}, step {ck.get('step')}, best {ck.get('best')}, recipe {ck.get('recipe')}, seed {ck.get('seed')}")
    return model, {"seed": seed, "path": str(info["path"]), "sha256": sha, "base_state_sha256": h.hexdigest(), "params": n, "tensors": len(shadow), "dtype": "float32", "step": ck["step"],
                   "best_score_recorded": float(ck["best"]), "plan_score_2021": info["score_2021"], "best_step": ck.get("best_step"), "model_config": model.config, "ok": True}


def stats_cycle_ids(cal: dict | None = None) -> list[str]:
    """The 288 observation-statistics cycles: 2018–2020, days 5 and 20 of every month, 00 / 06 / 12 / 18Z (3 × 12 × 2 × 4), sorted."""
    cal = cal or C.active_calendar()
    ids = sorted(c["sample_id"] for c in cal["cycles"] if c["role"] == "da_train" and c["day"] in X.R1B["stats_cycles"]["days"])
    if len(ids) != X.R1B["stats_cycles"]["n"]:
        raise PermissionError(f"observation-statistics ID set has {len(ids)} cycles, expected {X.R1B['stats_cycles']['n']}")
    return ids


if __name__ == "__main__":
    sys.exit(main())
