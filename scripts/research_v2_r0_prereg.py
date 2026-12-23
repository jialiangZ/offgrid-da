#!/usr/bin/env python3
"""Research V2 · R0.0 — seal / input-contract audit and pre-registration (metadata only; no numeric artefact is opened).

    .venv/bin/python scripts/research_v2_r0_prereg.py

Produces, under ``outputs/research_v2_r0_r1a/<run>/prereg/``:
  version_audit.json          D5.3b final main: READY_FOR_D5 signature, pipeline sha, terminal NC_READY, 14,612 / 120-month signatures,
                              statistics file SHAs, 2023 seal chain (SEALED / superseded / successor / CURRENT), OPEN absent, supervisor inactive
  calendar_audit.json         signed C+ calendar, role counts per year / phase, NC IDs = published month manifests, 2021 four phases complete,
                              V1.0.1 val 2021 = trusted calendar, DA 2018–2020 manifest presence (metadata)
  calendar_a_time_availability.csv / calendar_b_writeback.csv     the two eight-row tables of plan §4 (metadata)
  aifs_lock.json              AIFS-single-1.1 checkpoint, contract, runtime versions, N320 weight matrices, forcing, frame inventory (stat only)
  protocol.json               the pre-registration proper (plan / commits / signatures / seeds / budget / acceptance / state machine / recovery)
  preregistration.json        the record committed before any new validation or numeric run

Every numeric opener (``numpy.load``, ``xarray.open_dataset``, numeric ``Path.read_bytes``) is replaced by a guard that fails the run.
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

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402

NUMERIC = (".npz", ".nc", ".npy", ".zst", ".parquet", ".bufr_d.nr", ".zarr")


class _Guard:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC OPENER REACHED during pre-registration: {path}")


@contextlib.contextmanager
def numeric_guard():
    import numpy as np
    import xarray as xr
    g = _Guard(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def guarded_rb(self):
        if self.suffix in NUMERIC or self.name.endswith(NUMERIC):
            return g(self)
        return real_rb(self)
    np.load = g; xr.open_dataset = g; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def rows_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------- R0.0.1
def version_audit() -> dict:
    from offgrid_da.dataset_v2.plan_e import common as C, release as REL, loader as L, stats_freeze as SF, binding as B, prep2023 as P
    assert C.RUN_ID == R.D5_RUN_ID, C.RUN_ID
    rd = C.RUN_DIR; out = {"run_dir": str(rd), "realpath": str(rd.resolve()), "git_head": R.git_head(), "at": R.timestamp()}
    rel = C.read_json(rd / "release/release.json"); rdy = C.read_json(rd / "release/READY_FOR_D5.json")
    out["release"] = {"state": rel["state"], "signature": rel["signature"], "signature_expected": R.FROZEN["ready_for_d5_signature"],
                      "signature_ok": rel["signature"] == R.FROZEN["ready_for_d5_signature"], "run_code_sha256": rel["run_code_sha256"],
                      "pipeline_code_now": C.pipeline_code_sha256()["sha256"], "pipeline_ok": rel["run_code_sha256"] == R.FROZEN["pipeline_code_sha256"] == C.pipeline_code_sha256()["sha256"],
                      "ready_copy_equals_release": rdy == rel, "git_head_at_issue": rel["git_head_at_issue"], "n_history": len(rel["history"]), "reissue_reason": rel.get("reissue_reason"),
                      "require_ready_signature": REL.require_ready("R0.0 audit")["signature"]}
    st = C.read_json(rd / "freeze/NC_status.json"); ncr = C.read_json(rd / "freeze/NC_READY.json")
    out["nc_freeze"] = {"status": st["status"], "reload_ok": st.get("reload_ok"), "reload_pending": st.get("reload_pending", False), "terminal": L.nc_terminal(st, rd), "nc_ready_json_equals_status": ncr == st,
                        "n_samples": st["n_samples"], "per_phase": st["per_phase"], "counts_ok": st["counts_ok"], "ids_unique": st["ids_unique"], "cross_month_frame_continuity": st["cross_month_frame_continuity"],
                        "release_signature": st["release_signature"], "release_signature_expected": R.FROZEN["nc_freeze_release_signature"], "release_signature_ok": st["release_signature"] == R.FROZEN["nc_freeze_release_signature"],
                        "active_calendar_signature": st["active_calendar_signature"], "thresholds_e2_sha256": st["thresholds_e2_sha256"], "thresholds_ok": st["thresholds_e2_sha256"] == R.FROZEN["thresholds_e2_sha256"],
                        "n_month_manifests": len(st["month_manifest_sha256"]), "loader_signature": st["loader"]["signature"], "reload_in_new_process": st["reload_in_new_process"]}
    files = {"state_stats": rd / "stats/state_stats.json", "loss_weights": rd / "stats/loss_weights.json"}
    out["stats_files"] = {k: {"path": str(p), "sha256": R.sha256_file(p), "recorded_in_freeze": st["stats"]["files"][k]["sha256"]} for k, p in files.items()}
    out["stats_files"]["state_stats"]["ok"] = out["stats_files"]["state_stats"]["sha256"] == R.FROZEN["state_stats_sha256"] == out["stats_files"]["state_stats"]["recorded_in_freeze"]
    out["stats_files"]["loss_weights"]["ok"] = out["stats_files"]["loss_weights"]["sha256"] == R.FROZEN["loss_weights_sha256"] == out["stats_files"]["loss_weights"]["recorded_in_freeze"]
    ss = C.read_json(files["state_stats"]); lw = C.read_json(files["loss_weights"])
    out["stats_content"] = {"train_cycles": ss["train_cycles"], "fit_years": ss["fit_years"], "fit_scope": B.assert_fit_scope_years(ss["fit_years"], "nc"), "loss_cycles": lw["cycles"], "loss_fit_years": lw["fit_years"],
                            "n_channels": len(ss["channel_names"]), "channel_names_equal_plan_e": ss["channel_names"] == C.CHANNELS_SHORT, "n_weights": len(lw["loss_weights"]),
                            "weights_min": min(lw["loss_weights"]), "weights_max": max(lw["loss_weights"]), "denominator_cos_lat_sum": lw["denominator_cos_lat_sum"], "state_sha256_field": ss["sha256"], "loss_sha256_field": lw["sha256"]}
    # 120 month manifests: current file sha == the sha bound into the freeze; ID set = calendar nc_train
    cal = C.active_calendar(); man_ok = 0; ids = []; per_phase = {0: 0, 6: 0, 12: 0, 18: 0}; bad = []
    for key, sha in sorted(st["month_manifest_sha256"].items()):
        p = rd / "months" / key / "manifest.json"
        cur = R.sha256_file(p) if p.exists() else None
        if cur == sha:
            man_ok += 1
        else:
            bad.append({"month": key, "now": cur, "frozen": sha})
        m = C.read_json(p)
        if m.get("status") != "published" or not (rd / "months" / key / "PUBLISHED").exists():
            bad.append({"month": key, "problem": "not published"})
        for s in m["samples"]:
            ids.append(s["sample_id"]); per_phase[pd.Timestamp(s["valid_utc"].replace("Z", "")).hour] += 1
    cal_nc = [c["sample_id"] for c in cal["cycles"] if c["role"] == "nc_train"]
    out["months"] = {"n_manifests_sha_ok": man_ok, "n_expected": 120, "bad": bad, "n_ids": len(ids), "ids_unique": len(set(ids)) == len(ids), "per_phase": per_phase,
                     "ids_equal_calendar_nc_train": sorted(ids) == sorted(cal_nc), "calendar_nc_train_n": len(cal_nc), "ids_sha256": rows_sha(sorted(ids))}
    # 2023 seal chain
    p23 = rd / "prep2023"
    succ_p = rd / "closeout_d53b" / C.RUN_ID / "seal_successor_v1.json"; cur_p = p23 / "closeout/CURRENT.json"
    cur = C.read_json(cur_p) if cur_p.exists() else None
    succ_sha = R.sha256_file(succ_p) if succ_p.exists() else None
    sup = sorted(p23.glob("SEALED_superseded_*.json"))
    out["seal_2023"] = {"SEALED_sha256": R.sha256_file(p23 / "SEALED.json") if (p23 / "SEALED.json").exists() else None, "sealed_expected": R.FROZEN["sealed_2023_sha256"],
                        "superseded": {p.name: R.sha256_file(p) for p in sup}, "superseded_expected": R.FROZEN["sealed_superseded_sha256"],
                        "successor_sha256": succ_sha, "successor_expected": R.FROZEN["seal_successor_sha256"], "CURRENT": cur,
                        "current_points_to_successor": bool(cur and cur.get("certificate") == "seal_successor_v1.json" and cur.get("certificate_sha256") == succ_sha),
                        "current_predecessor_is_sealed": bool(cur and cur.get("predecessor_sealed_sha256") == R.sha256_file(p23 / "SEALED.json")),
                        "OPEN_exists": (p23 / "OPEN").exists(), "permit": B.prep_permit(rd), "nc_ready_terminal": SF.nc_ready()}
    out["seal_2023"]["ok"] = (out["seal_2023"]["SEALED_sha256"] == R.FROZEN["sealed_2023_sha256"] and out["seal_2023"]["superseded"].get("SEALED_superseded_1_20261223T172049.json") == R.FROZEN["sealed_superseded_sha256"]
                              and succ_sha == R.FROZEN["seal_successor_sha256"] and out["seal_2023"]["current_points_to_successor"] and out["seal_2023"]["current_predecessor_is_sealed"]
                              and not out["seal_2023"]["OPEN_exists"] and out["seal_2023"]["permit"]["sealed"] and not out["seal_2023"]["permit"]["open"])
    # supervisor / processes: nothing of the D5 chain may be running
    sysd = subprocess.run(["systemctl", "--user", "list-units", "--all", "--no-legend", "plan_e*"], capture_output=True, text=True).stdout.strip()
    ps = subprocess.run(["ps", "-eo", "pid,user,etime,args"], capture_output=True, text=True).stdout.splitlines()
    live = [l for l in ps if ("dataset_v2_plan_e" in l or "supervisor.sh" in l or "run_aifs_background" in l) and "grep" not in l and "research_v2" not in l]
    out["processes"] = {"systemd_units": sysd, "live_d5_processes": live, "supervisor_inactive": (not sysd) and not live}
    # ledger of the D5 run (read-only): GPU hours consumed by D5 so far, for the record
    out["d5_ledger_gpu_hours"] = C.budget_snapshot(measure_disk=False)["gpu_hours"]
    out["ok"] = bool(out["release"]["signature_ok"] and out["release"]["pipeline_ok"] and out["release"]["require_ready_signature"] == R.FROZEN["ready_for_d5_signature"]
                     and out["nc_freeze"]["terminal"] and out["nc_freeze"]["release_signature_ok"] and out["nc_freeze"]["thresholds_ok"] and out["nc_freeze"]["n_samples"] == 14612
                     and out["stats_files"]["state_stats"]["ok"] and out["stats_files"]["loss_weights"]["ok"] and man_ok == 120 and not bad and out["months"]["ids_equal_calendar_nc_train"]
                     and out["seal_2023"]["ok"] and out["processes"]["supervisor_inactive"])
    return out, cal


# ---------------------------------------------------------------------------------------------- R0.0.2
def calendar_audit(cal: dict) -> dict:
    from offgrid_da.dataset_v2.plan_e import common as C
    full = C.load_calendar()
    df = pd.DataFrame(cal["cycles"])
    by_year = df.groupby(["year", "role"]).size().reset_index(name="n")
    per_phase = {str(h): int((df[df.role == "nc_train"].hour == h).sum()) for h in (0, 6, 12, 18)}
    v = df[df.role == "validation"]; vdays = v.groupby(v.valid_utc.str[:10]).hour.nunique()
    nc = df[df.role == "nc_train"]; ncdays = nc.groupby(nc.valid_utc.str[:10]).hour.nunique()
    da = df[df.role == "da_train"]; dadays = da.groupby(da.valid_utc.str[:10]).hour.nunique()
    # V1.0.1 val 2021 vs trusted calendar
    av = pd.read_csv(ROOT / "outputs/dataset_v1/audit/availability.csv")
    avv = av[(av.split == "val")].sort_values("valid")
    v1_ids = [f"v1:{t[:4]}{t[5:7]}{t[8:10]}T{t[11:13]}" for t in avv.valid]
    v101 = R.read_json(ROOT / R.FROZEN["v1_0_1_manifest"])
    da_manifest = ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json"
    dam = R.read_json(da_manifest) if da_manifest.exists() else None
    da_ids = sorted(pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ") for s in dam["samples"]) if dam else []
    da_cal = sorted(da.sample_id)
    av_times = sorted(pd.Timestamp(t).strftime("%Y%m%dT%HZ") for t in avv.valid); cal_times = sorted(v.sample_id)
    out = {"full_calendar": {"signature": full["signature"], "signature_expected": R.FROZEN["calendar_signature"], "ok": full["signature"] == R.FROZEN["calendar_signature"], "n_cycles": full["n_cycles"], "version": full["version"]},
           "active_calendar": {"signature": cal["signature"], "n_cycles": cal["n_cycles"], "role_counts": cal["role_counts"], "per_phase": cal["per_phase"], "parent": cal["parent_calendar_signature"]},
           "by_year_role": by_year.to_dict("records"), "nc_train": {"n": len(nc), "per_phase": per_phase, "all_days_4_phases": bool((ncdays == 4).all()), "n_days": int(len(ncdays)), "first": nc.sample_id.min(), "last": nc.sample_id.max()},
           "validation_2021": {"n": len(v), "per_phase": {str(h): int((v.hour == h).sum()) for h in (0, 6, 12, 18)}, "all_days_4_phases": bool((vdays == 4).all()), "n_days": int(len(vdays)), "first": v.sample_id.min(), "last": v.sample_id.max(),
                               "ids_sha256": rows_sha(cal_times), "v1_0_1_val_ids_equal_calendar": av_times == cal_times, "v1_0_1_val_n": len(av_times), "v1_0_1_val_sha_recorded": v101["splits"]["val"]["sample_ids_sha256"],
                               "v1_0_1_val_sha_recomputed_equal": rows_sha(v1_ids) == v101["splits"]["val"]["sample_ids_sha256"],
                               "v1_0_1_status": v101["status"]},
           "da_train": {"n": len(da), "per_phase": {str(h): int((da.hour == h).sum()) for h in (0, 6, 12, 18)}, "all_days_4_phases": bool((dadays == 4).all()), "assembled_manifest_present": dam is not None,
                        "assembled_manifest_n": len(da_ids), "assembled_manifest_contains_2018_2020_exactly": sorted(s for s in da_ids if s[:4] in ("2018", "2019", "2020")) == da_cal, "assembled_manifest_sha256": R.sha256_file(da_manifest) if dam else None,
                        "d42b_recorded_assembled_manifest_sha256": "a9ba025acb4b1d7e69c53d3b19f05b592c33f2cd89d4cc3b5b93815d7205550d", "contract_pinned_sha256": "ac9738c3d0b40ec64139670f4d88d0850e51231f757b722c35c2bd15d9b7b482 (pre-12-11 regeneration; superseded, see D4.2b)", "numeric_access_this_round": "none (R1b defines its own loader permit)"},
           "historical_2022": {"n": int((df.role == "historical").sum()), "numeric_access_this_round": 0, "note": "metadata only"},
           "primary_test_2023": {"n": int((df.role == "primary_test").sum()), "sealed": True, "numeric_access_this_round": 0}}
    out["ok"] = bool(out["full_calendar"]["ok"] and len(nc) == 14612 and all(x == 3653 for x in per_phase.values()) and out["nc_train"]["all_days_4_phases"] and len(v) == 1460 and out["validation_2021"]["all_days_4_phases"]
                     and all(x == 365 for x in out["validation_2021"]["per_phase"].values()) and out["validation_2021"]["v1_0_1_val_ids_equal_calendar"] and len(da) == 4384)
    return out, df


def eight_row_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table A (time availability, metadata) and Table B (write-back samples) from the trusted calendar; the ERA5 window follows the ECMWF
    ERA5 documentation (12-h 4D-Var windows 09–21 UTC and 21–09 UTC; Hersbach et al. 2020 §2.2)."""
    rows_a = []
    for sid in R.R0_TABLE_A:
        c = df[df.sample_id == sid].iloc[0]
        t = pd.Timestamp(c.valid_utc.replace("Z", "")); f6 = t - pd.Timedelta(hours=6); f12 = t - pd.Timedelta(hours=12)
        def win(x):  # ERA5 4D-Var window containing time x: [09,21) or [21,09) next day (ECMWF ERA5 documentation; Hersbach et al. 2020 §2.2)
            h = x.hour
            if 9 <= h < 21:
                return (x.replace(hour=9, minute=0), x.replace(hour=21, minute=0))
            if h >= 21:
                return (x.replace(hour=21, minute=0), (x + pd.Timedelta(days=1)).replace(hour=9, minute=0))
            return ((x - pd.Timedelta(days=1)).replace(hour=21, minute=0), x.replace(hour=9, minute=0))
        w6 = win(f6); w_t = win(t)
        rows_a.append({"cycle_id": sid, "valid_t_utc": c.valid_utc, "phase_utc": int(c.hour), "role": c.role,
                       "background_init_utc(t-6h)": f6.strftime("%Y-%m-%dT%H:%MZ"), "background_prev_frame_utc(t-12h)": f12.strftime("%Y-%m-%dT%H:%MZ"), "calendar_aifs_frames": "|".join(c.aifs_frames),
                       "background_source": "AIFS-single-1.1 (ckpt 6acedcd2…) +6 h from ARCO 0.25° frames [t−12h, t−6h]; N320→0.25° linear→7×7 box mean→stride 6→1.5° (121×240); 82 ch",
                       "era5_target_source": "ERA5 6-hourly analysis (Hersbach et al. 2020), WB2 conservative 1.5° shards era5_240 (read-only binding)",
                       "era5_window_of_target_t": f"{w_t[0]:%m-%dT%H}Z→{w_t[1]:%m-%dT%H}Z", "era5_window_close_rel_to_t_h": int((w_t[1] - t).total_seconds() // 3600),
                       "era5_window_of_input_frame_t-6h": f"{w6[0]:%m-%dT%H}Z→{w6[1]:%m-%dT%H}Z", "input_frame_window_close_rel_to_t_h": int((w6[1] - t).total_seconds() // 3600),
                       "input_frame_window_closes_after_t": bool(w6[1] > t), "era5_actual_availability": "UNKNOWN in real time; RETROSPECTIVE (final ERA5 released with a delay of months; ERA5T ~5 d) — never available at t",
                       "obs_window_utc(calendar)": f"[{c.obs_window_utc[0]}, {c.obs_window_utc[1]}] (lower open; rule only — no bulletin read)", "obs_receipt_deadline_utc(calendar)": c.receipt_deadline_utc,
                       "analysis_issue_time": "retrospective; NC analysis at t is a computation at valid time t (no real-time availability claimed)", "first_forecast_valid_time": (t + pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%MZ"),
                       "classification": "RETROSPECTIVE (metadata audit)"})
    rows_b = []
    for sid in R.R0_TABLE_B:
        c = df[df.sample_id == sid].iloc[0]; t = pd.Timestamp(c.valid_utc.replace("Z", ""))
        rows_b.append({"cycle_id": sid, "valid_t_utc": c.valid_utc, "phase_utc": int(c.hour), "role": c.role, "month": int(c.month), "aifs_frame_t-12h": c.aifs_frames[0], "aifs_frame_t-6h": c.aifs_frames[1],
                       "continuation_frames": f"[{c.aifs_frames[1]} (real ARCO t−6h), xb(t) native (possibly corrected)]", "forecast_valid_t+6h": (t + pd.Timedelta(hours=6)).strftime("%Y%m%dT%H%M%SZ"),
                       "e_v2_whitelist_subset": True, "d5_background_published_at_t": f"outputs/dataset_v2_plan_e/{R.D5_RUN_ID}/months/{t:%Y-%m}/backgrounds/background_{t:%Y%m%dT%H}.npz (diagnostic comparison only)"})
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


# ---------------------------------------------------------------------------------------------- R0.0.3
def aifs_lock() -> dict:
    from offgrid_da.dataset_v2.plan_e import common as C, months as M
    ck = C.AIFS_CKPT; contract = ROOT / R.FROZEN["aifs_contract"]; cj = R.read_json(contract)
    in20 = ROOT / R.FROZEN["aifs_inputs_2020"]; meta = R.read_json(in20 / "meta.json")
    # D4.2b validation (2020, 32 cycles ⊇ our 8): forward records carry the frame sha256, weight matrices and environment for exactly these inputs
    d42b = C.read_json(C.RUN_DIR / "d42b/validation_2020.json") if (C.RUN_DIR / "d42b/validation_2020.json").exists() else None
    frames = {}; recs = {}
    for sid in R.R0_TABLE_B:
        rp = C.RUN_DIR / "calibration_2020" / sid / "A" / "A_record.json"; rec = C.read_json(rp) if rp.exists() else None
        recs[sid] = {"record": str(rp), "exists": rec is not None, "weight_matrices": rec["weight_matrices"] if rec else None, "frame_sha256": rec["frame_sha256"] if rec else None,
                     "stamps": rec["stamps"] if rec else None, "outputs": rec["outputs"] if rec else None, "env": rec["env"] if rec else None}
        t = pd.Timestamp(sid.replace("T", " ").replace("Z", ""))
        for i, off in enumerate((12, 6)):
            st = C.frame_stamp(t - pd.Timedelta(hours=off)); p = in20 / f"{st}.npy.zst"
            frames[st] = {"path": str(p), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else None, "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)) if p.exists() else None,
                          "realpath": str(p.resolve()) if p.exists() else None, "for_cycle": sid, "offset_h": off, "sha256_recorded_d42b": rec["frame_sha256"][i] if rec else None,
                          "sha_note": "recorded sha from the D4.2b forward record of the same frames; re-hashed at the R0.2 forward and compared"}
    wms = {v["weight_matrices"]["in_0p25_to_n320_linear"] + "/" + v["weight_matrices"]["out_n320_to_0p25_linear"] for v in recs.values() if v["weight_matrices"]}
    chain = M.chain_signature()
    code = ("import json,torch,anemoi.inference,anemoi.models,earthkit.regrid,numpy,platform,numcodecs;"
            "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'anemoi_inference':anemoi.inference.__version__,'anemoi_models':anemoi.models.__version__,"
            "'earthkit_regrid':earthkit.regrid.__version__,'numpy':numpy.__version__,'python':platform.python_version(),'numcodecs':numcodecs.__version__,"
            "'allow_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'allow_tf32_cudnn':torch.backends.cudnn.allow_tf32}))")
    try:
        venv_now = json.loads(subprocess.check_output([str(C.AIFS_VENV_PY), "-c", code], text=True, stderr=subprocess.PIPE, timeout=300))
    except subprocess.CalledProcessError as e:
        venv_now = {"error": (e.stderr or "")[-400:]}
    rec_env = next((v["env"] for v in recs.values() if v["env"]), {})
    out = {"checkpoint": {"path": str(ck), "sha256": R.sha256_file(ck), "expected": R.FROZEN["aifs_checkpoint_sha256"], "bytes": ck.stat().st_size},
           "contract": {"path": str(contract), "sha256": R.sha256_file(contract), "profile": cj["profile"], "checkpoint_sha256_in_contract": cj["checkpoint"]["sha256"], "runtime": cj["runtime"], "time": cj["time"], "downscale": cj["da_background"]["downscale"]},
           "runtime_env_now": {"aifs_venv": venv_now, "repo_env": {k: v for k, v in C.env_versions().items() if k != "aifs_venv" and k != "aifs_venv_error"}}, "runtime_env_d42b_records": rec_env,
           "runtime_env_equal_on_science_relevant": {k: (rec_env.get(k) == venv_now.get(k)) for k in ("torch", "cuda", "anemoi_inference", "earthkit_regrid", "numpy", "python", "allow_tf32_matmul", "allow_tf32_cudnn")} if venv_now and "error" not in venv_now else None,
           "weight_matrices": {"unique_over_8_cycles": sorted(wms), "n_unique": len(wms), "e_v1_calibration_2019": (C.read_json(C.OLD_RUN / "calibration/20190105T00Z/A_record.json")["weight_matrices"] if (C.OLD_RUN / "calibration/20190105T00Z/A_record.json").exists() else None),
                               "d42b_validation_present": d42b is not None, "d42b_verdict": d42b.get("verdict") if d42b else None, "d42b_thresholds_sha256": d42b.get("thresholds_sha256") if d42b else None, "month_chain_weight_matrices": chain["weight_matrices"]},
           "chain_scripts": {"old_chain_sha256": chain["old_chain_sha256"], "prepare_script_sha256": chain["prepare_script_sha256"], "forward_script_sha256": chain["forward_script_sha256"], "chain_signature": chain["signature"]},
           "input_channels": {"n": len(meta["channels"]), "channels": meta["channels"], "equal_to_run_aifs_background_order": meta["channels"] == ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"] + [f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in C.PRESSURES],
                              "layout": meta["layout"], "arco": meta["arco"]},
           "constants_forcing": {"path": str(C.CONSTANTS), "sha256": R.sha256_file(C.CONSTANTS), "bytes": C.CONSTANTS.stat().st_size, "fields": {"lsm": "land_sea_mask", "z": "geopotential_at_surface", "slor": "slope_of_sub_gridscale_orography", "sdor": "standard_deviation_of_orography"}},
           "frames_2020_r0": frames, "n_frames": len(frames), "all_frames_present": all(f["exists"] for f in frames.values()), "d42b_forward_records": recs,
           "aifs_venv_python": str(C.AIFS_VENV_PY), "aifs_venv_exists": C.AIFS_VENV_PY.exists()}
    out["checkpoint"]["ok"] = out["checkpoint"]["sha256"] == R.FROZEN["aifs_checkpoint_sha256"] == cj["checkpoint"]["sha256"]
    out["ok"] = bool(out["checkpoint"]["ok"] and out["input_channels"]["equal_to_run_aifs_background_order"] and out["all_frames_present"] and len(wms) == 1 and out["aifs_venv_exists"]
                     and all(v["exists"] for v in recs.values()) and all(f["sha256_recorded_d42b"] for f in frames.values()))
    return out


# ---------------------------------------------------------------------------------------------- protocol + preregistration
def build_protocol(va: dict, ca: dict, al: dict, cal: dict, ta: pd.DataFrame, tb: pd.DataFrame) -> dict:
    from offgrid_da.dataset_v2.plan_e import common as C
    plan = R.plan_checks(); root = R.ensure_run_root()
    seeds = {"A0": R.R1A["seeds"]["A0"], "A1": R.R1A["seeds"]["A1"], "A_star": R.R1A["seeds"]["A_star"]}
    boot = {"n": R.R1A["boot_n"], "seed": R.R1A["boot_seed"], "block_days": R.R1A["boot_block_days"], "sensitivity_days": list(R.R1A["boot_sensitivity"])}
    gates = {"R0": ["version_audit ok (R0.0.1)", "calendar audit ok, 14,612 / 1,460 / 4,384, 2021 four phases complete (R0.0.2)", "AIFS lock ok (R0.0.3)", "research binding negative + positive tests, zero opener on 2022/2023/2024+ (R0.1)",
                    "96-sample physical reconciliation direct vs adapter (R0.1)", "8/8 write-back identity + noise within E-v2 thresholds, 6 continuations each (R0.2)", "preflight checks + offline regression (R0.3)"],
             "R1a.0": ["smoke: 32 warm-up + 128 timed steps on 8 fixed NC train cycles, finite / decreasing loss, identity head at step 0", "resource bench: worst-case 3 formal runs + validations + old-A reference within §1 budget", "matched old-A reference (s42 / s43 best, read-only) established"],
             "single_seed_gate": ["100*(B−J*)/B ≥ 0.1 % and 100*(J_s−J*_s)/J_s ≥ 0.1 %", "U10 / V10 each not worse than BG; each ≤ 0.5 % worse than old-A; T2M / MSLP ≤ 0.5 % vs old-A; ocean×06/18Z U10 / V10 ≤ 1.0 % vs old-A",
                                  "last EMA within 0.3 % of best; else INCONCLUSIVE if still improving ≥ 0.1 %", "groups > 1 % vs old-A or ≥ 3 adjacent levels > 1 % → MANUAL_REVIEW", "best EMA reloadable, finite"],
             "two_seed": ["same recipe passes for s42 (A0, else A1) and s43 (A*)", "7-day circular block bootstrap (5000, seed 20261223) of the two-seed mean relative improvement vs old-A: lower bound > 0, else INCONCLUSIVE"]}
    states = {"chain": "PREREGISTERED → R0_PASS/READY_FOR_R1A → R1a.0_PASS → A0_s42 → [optional_A1_s42] → A*_s43 → R1A_CANDIDATE_PASS | MANUAL_REVIEW | INCONCLUSIVE | BLOCKED",
              "rules": ["any R0 failure stops before R1a", "A1 only if A0 fails the single-seed gate for scientific reasons (engineering failures are repaired first, ≤ 2 fixes per stage)", "s43 only after a passing s42 recipe; no further seeds", "R1b / R2–R5 / DA / forecast-skill scoring are not authorised"]}
    jobs = {"tmux": "each long job in its own tmux session <exp>_<task> with set -o pipefail, exit code recorded, log tee'd under <run>/logs/", "gpu": "CUDA_VISIBLE_DEVICES pinned to physical GPU 2 or 3 (index or UUID), device_guard verifies cuda:0 UUID; never 0/1",
            "recovery": {"training": "last.pt every save_every steps (2,000) and at every validation; resume = exact (model / optimizer / scheduler / step / EMA / RNG incl. DropPath generator / data signature / sample position); signature or device mismatch refuses",
                         "writeback": "per-cycle artefacts skip-existing after sha check; at most one engineering re-test", "evaluation": "per-cycle SSE jsonl resumable by cycle id"},
            "stop": "touch <run>/STOP pauses at the next safe boundary (validation / save); BLOCKED_* needs a human; budget check before every GPU job", "max_engineering_fixes_per_stage": 2}
    return {"experiment_id": R.EXP_ID, "plan": plan, "plan_index_commit": R.PLAN_INDEX_COMMIT, "research_baseline": R.RESEARCH_BASELINE, "git_head_at_prereg": R.git_head(), "git_dirty_at_prereg": R.git_dirty(),
            "run_id": R.RUN_ID, "run_root": root, "d5_run_id": R.D5_RUN_ID, "d5_run_dir": str(C.RUN_DIR),
            "access_scope": {"numeric_train": "2008–2017 background + ERA5 target (research_nc_fit via the terminal D5 NC loader)", "numeric_val": "2021 background + ERA5 (research_nc_val; V1.0.1 manifest ↔ trusted calendar 1:1; eval-only, no fitting)",
                             "numeric_r0": "8 fixed 2020 cycles: frames t−12h / t−6h, constants, published 2020 background for diagnostics (research_r0_native); no ERA5 at t in the forecast path; no t+6h reference read",
                             "da_2018_2020": "manifest audit only; no numeric", "2022": "0 numeric reads", "2023": "SEALED; 0 numeric reads; no OPEN", "2024_2025": "not accessed", "observations": "none (no METAR / ACARS / drifter / masks / coverage as input)",
                             "old_checkpoints": "no initialisation / teacher / target / resume; old A s42 / s43 best.pt read-only forward only for the matched reference"},
            "data_signatures": {"ready_for_d5": R.FROZEN["ready_for_d5_signature"], "pipeline_code": R.FROZEN["pipeline_code_sha256"], "nc_freeze_release_signature": R.FROZEN["nc_freeze_release_signature"],
                                "state_stats_sha256": va["stats_files"]["state_stats"]["sha256"], "loss_weights_sha256": va["stats_files"]["loss_weights"]["sha256"], "calendar": ca["full_calendar"]["signature"], "active_calendar": cal["signature"],
                                "nc_ids_sha256": va["months"]["ids_sha256"], "val_2021_ids_sha256": ca["validation_2021"]["ids_sha256"], "thresholds_e2": R.FROZEN["thresholds_e2_sha256"],
                                "aifs_checkpoint": al["checkpoint"]["sha256"], "aifs_contract_sha256": al["contract"]["sha256"], "constants_sha256": al["constants_forcing"]["sha256"], "weight_matrices": al["weight_matrices"]["unique_over_8_cycles"],
                                "static_npz_sha256": R.FROZEN["static_npz_sha256"], "static_standardization": R.FROZEN["phase1a_static_standardization"]},
            "tables": {"A_time_availability": ta.to_dict("records"), "B_writeback": tb.to_dict("records")},
            "seeds": seeds, "model": R.R1A["model_config"], "expected_parameters": R.R1A["expected_parameters"], "recipe": {k: R.R1A[k] for k in R.R1A if k not in ("seeds", "model_config")},
            "thresholds": R.THRESHOLDS, "bootstrap": boot, "budget": R.BUDGET, "gates": gates, "states": states, "jobs": jobs, "evaluation": {"metric": "score = sqrt(Σ_c w_c · SSE_c / den / σ_c²); SSE cos-lat weighted, pooled over the 1,460 cycles, single sqrt; w = decade loss_weights (10 groups × 0.1)",
                                                                                                                                       "denominator": "cos-lat area weights over 121×240 per cycle, summed; identical for BG / old-A / new A", "strata": ["seed", "phase", "season", "land/ocean", "high terrain ≥ 1500 m", "pressure level", "ocean×06/18Z wind", "U10/V10/T2M/MSLP guards"]},
            "ai_assist": "see ledger/ai_assist.jsonl (date, artifact/commit, assistance, verification)"}


def main() -> int:
    with numeric_guard() as g:
        root = R.ensure_run_root(); out = R.RUN_DIR / "prereg"; out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        va, cal = version_audit(); ca, df = calendar_audit(cal); ta, tb = eight_row_tables(df); al = aifs_lock()
        proto = build_protocol(va, ca, al, cal, ta, tb)
        for name, doc in (("version_audit.json", va), ("calendar_audit.json", ca), ("aifs_lock.json", al)):
            R.atomic_json(out / name, doc)
        ta.to_csv(out / "calendar_a_time_availability.csv", index=False); tb.to_csv(out / "calendar_b_writeback.csv", index=False)
        R.atomic_json(out / "protocol.json", proto)
        ok = bool(va["ok"] and ca["ok"] and al["ok"] and proto["plan"]["ok"])
        prereg = {"experiment_id": R.EXP_ID, "registered_at": R.timestamp(), "git_head": R.git_head(), "git_dirty": R.git_dirty(), "plan": proto["plan"], "run_id": R.RUN_ID, "run_root": root,
                  "version_audit_ok": va["ok"], "calendar_audit_ok": ca["ok"], "aifs_lock_ok": al["ok"], "numeric_opener_calls": len(g.calls), "ok": ok,
                  "protocol_sha256": R.sha256_file(out / "protocol.json"), "tables": {"A": str(out / "calendar_a_time_availability.csv"), "B": str(out / "calendar_b_writeback.csv")},
                  "rule": "committed before any new validation, numeric run or training; not edited after results are seen", "wall_s": round(time.time() - t0, 1)}
        R.atomic_json(out / "preregistration.json", prereg)
        R.set_state("PREREGISTERED", prereg_sha256=prereg["protocol_sha256"])
        R.ledger_add("note", stage="R0.0-prereg", ok=ok, numeric_opener_calls=len(g.calls))
    print(json.dumps({"ok": ok, "version_audit": va["ok"], "calendar": ca["ok"], "aifs": al["ok"], "numeric_opener_calls": len(g.calls), "seal_ok": va["seal_2023"]["ok"], "months_sha_ok": va["months"]["n_manifests_sha_ok"],
                      "nc_ids_equal": va["months"]["ids_equal_calendar_nc_train"], "val2021": ca["validation_2021"]["v1_0_1_val_ids_equal_calendar"], "protocol_sha256": prereg["protocol_sha256"]}, indent=1))
    if not ok:
        print(json.dumps({"va": {k: v for k, v in va.items() if k.endswith("ok") or k in ("months", "seal_2023", "processes")}, "ca": {k: v for k, v in ca.items() if k != "by_year_role"}, "al": {k: v for k, v in al.items() if k.endswith("ok")}}, default=str)[:3000])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
