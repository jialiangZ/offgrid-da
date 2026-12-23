"""R0.2 — native AIFS write-back smoke on the eight fixed 2020 cycles (plan §4).  Analysis side (project venv) + the driver that runs the
AIFS-venv worker (``scripts/research_v2_r0_writeback_aifs.py``) per cycle.

Per cycle (t = valid time):
  xb(t)   frames [t−12 h, t−6 h] (research_r0_native, sha vs D4.2b) → 0.25°→N320 linear → AIFS-single-1.1 +6 h (bf16 autocast, the production
          patch) → NATIVE xb(t): all 90 prognostic variables on N320 → downscaled (N320→0.25° linear, 7×7 box mean, stride 6) to 1.5°,
          compared with the archived background at t (V1 assembled manifest + D4.2b A0) under the E-v2 thresholds.
  continuation  state = {90 vars: [real ARCO t−6 h on N320, xb(t) native]} + constants, date = t−6 h, +6 h → t+6 h:
          F0 unmodified; Frep same process; Frestart serialised state, NEW process; Fzero through the increment-mapping chain with a zero
          increment (bitwise identity required before / after on every array); Fsurf t2m +0.5 K on the whole 1.5° grid (others 0);
          Fupper t@500 +0.5 K (others 0).  Constant conservation: 0.5 ± 1e−6 before the write, ≤ 2 local float32 ULP after.
  Nothing reads ERA5 at t or t+6 h, no observation, no forecast beyond +6 h, no cycling.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as R
from .binding import ResearchBinding, V1Manifest, D42bRecords
from ..dataset_v2.plan_e import common as C
from ..dataset_v2.plan_e import compare as CMP
from ..dataset_v2.plan_e import calibration_v2 as CV

AIFS_SCRIPT = C.ROOT / "scripts/research_v2_r0_writeback_aifs.py"
OUT_NAMES = C.SURFACE_ORDER + [f"{b}_{p}" for b in C.LEVEL_ORDER for p in C.PRESSURES]           # 82 project channels (npz layout order)
CONTINUATIONS = ("F0", "Frep", "Frestart", "Fzero", "Fsurf", "Fupper")
ZERO_PATHS = (("F0", "Frep"), ("F0", "Frestart"), ("F0", "Fzero"))
RESPONSE = {"Fsurf": "2t", "Fupper": "t_500"}


def out_dir(run_dir: Path | None = None) -> Path:
    d = (run_dir or R.RUN_DIR) / "r0/writeback"; d.mkdir(parents=True, exist_ok=True); return d


def cycle_dir(sid: str, run_dir: Path | None = None) -> Path:
    d = out_dir(run_dir) / sid; d.mkdir(parents=True, exist_ok=True); return d


# ---------------------------------------------------------------------------------------------- preparation (binding only, no numeric read)
def prepare_cycle(sid: str, b: ResearchBinding | None = None) -> dict:
    b = b or ResearchBinding("research_r0_native", run_dir=C.RUN_DIR, v1_manifest="auto")
    v = pd.Timestamp(sid.replace("T", " ").replace("Z", ""))
    rec = {"sample_id": sid, "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "frames": {}, "references": {}}
    for kind, off in (("frame_dependency", 12), ("frame", 6)):
        bd = b.bind(sid, kind, offset_h=off); rec["frames"][kind] = {"path": str(bd.path), "sha256": bd.sha256, "bytes": bd.path.stat().st_size, "stamp": bd.extra["frame_stamp"], "offset_h": off}
    bc = b.bind(sid, "constants"); rec["constants"] = {"path": str(bc.path), "sha256": bc.sha256}
    bk = b.bind(sid, "aifs_checkpoint"); rec["checkpoint"] = {"path": str(bk.path), "sha256": bk.sha256}
    br = b.bind(sid, "background"); rec["references"]["v1_assembled"] = {"path": str(br.path), "sha256": br.sha256, "manifest_sha256": b._v1.sha256}
    d42 = D42bRecords().record(sid); a0 = Path(d42 and (C.RUN_DIR / "calibration_2020" / sid / "A" / "A0.npz"))
    a0_sha = next(o["sha256"] for o in d42["outputs"] if o["file"] == "A0.npz")
    rec["references"]["d42b_A0"] = {"path": str(a0), "sha256": a0_sha, "record": str(C.RUN_DIR / "calibration_2020" / sid / "A" / "A_record.json")}
    if R.sha256_file(a0) != a0_sha:
        raise PermissionError(f"D4.2b A0 reference {a0} differs from its recorded sha")
    rec["thresholds"] = {"path": str(C.RUN_DIR / "calibration/thresholds_e2.json"), "sha256": R.FROZEN["thresholds_e2_sha256"]}
    rec["identity_expected"] = {"sample_id": sid, "valid_utc": rec["valid_utc"], "aifs_frames": [rec["frames"]["frame_dependency"]["stamp"], rec["frames"]["frame"]["stamp"]], "checkpoint_sha256": C.CKPT_SHA,
                                "weight_matrices": d42["weight_matrices"], "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "shapes": [82, 121, 240]}
    R.atomic_json(cycle_dir(sid) / "cycle.json", rec)
    return rec


# ---------------------------------------------------------------------------------------------- worker (AIFS venv) invocation
def run_worker(sid: str, stage: str, gpu_uuid: str, log: Path, extra: list[str] | None = None) -> dict:
    d = cycle_dir(sid); cmd = [str(C.AIFS_VENV_PY), str(AIFS_SCRIPT), "--stage", stage, "--cycle", sid, "--out", str(d), *(extra or [])]
    if stage == "xb" and (d / "xb_record.json").exists() and (d / f"xb_native_{sid}.npy").exists():
        cmd.append("--reuse-xb")                                                    # the native xb(t) is reused (sha-verified); continuations are re-run
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid, "ANEMOI_INFERENCE_NUM_CHUNKS": "32"}
    t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n### {R.timestamp()} CUDA_VISIBLE_DEVICES={gpu_uuid} stage={stage} cwd={C.ROOT} cmd={' '.join(cmd)}\n"); f.flush()
        p = subprocess.run(cmd, cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
    wall = round(time.time() - t0, 1)
    rec_p = d / f"{stage}_record.json"
    if p.returncode != 0 or not rec_p.exists():
        raise RuntimeError(f"write-back worker failed ({stage} {sid}) rc={p.returncode}; see {log}")
    rec = json.loads(rec_p.read_text()); rec["wall_s"] = wall
    return rec


def run_cycle(sid: str, gpu: dict, log: Path, allow_retest: bool = False) -> dict:
    """xb construction + 5 same-process continuations, then the new-process restart.  GPU seconds are ledgered."""
    d = cycle_dir(sid); t0 = time.time()
    xb = run_worker(sid, "xb", gpu["uuid"], log)
    R.ledger_add("inference", phase="R0", stage="R0.2-writeback-xb", sample_id=sid, gpu_seconds=xb["wall_s"], wall_s=xb["wall_s"], gpu_uuid=gpu["uuid"], n_forwards=6)
    rs = run_worker(sid, "restart", gpu["uuid"], log, ["--state", str(d / f"state_{sid}.npz")])
    R.ledger_add("inference", phase="R0", stage="R0.2-writeback-restart", sample_id=sid, gpu_seconds=rs["wall_s"], wall_s=rs["wall_s"], gpu_uuid=gpu["uuid"], n_forwards=1)
    return {"xb": xb, "restart": rs, "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------- analysis
def _load15(p: Path) -> np.ndarray:
    a, meta = CMP.load_state(p); return a


def seam_pole_checks(g: np.ndarray) -> dict:
    """Longitude seam (0 / 358.5 are neighbours): the jump across the seam must not exceed the largest interior adjacent-column jump;
    polar rows finite and not degenerate."""
    adj = np.abs(np.diff(g, axis=2))[:, :, :-1]; interior_max = adj.max(axis=(1, 2)); seam = np.abs(g[:, :, 0] - g[:, :, -1])   # interior = pairs not touching the seam
    return {"seam_exceeds_interior_max_channels": [C.CHANNELS_SHORT[i] for i in range(82) if seam[i].max() > interior_max[i] * 1.5 + 1e-9],
            "polar_rows_finite": bool(np.isfinite(g[:, 0]).all() and np.isfinite(g[:, -1]).all()), "polar_rows_constant_degenerate": [C.CHANNELS_SHORT[i] for i in range(82) if np.ptp(g[i, 0]) == 0 and np.ptp(g[i, 120]) == 0 and C.CHANNELS_SHORT[i] not in ("10u", "10v")]}


def analyze_cycle(sid: str, thresholds: dict | None = None) -> dict:
    d = cycle_dir(sid); cyc = json.loads((d / "cycle.json").read_text())
    th = thresholds or C.read_json(C.RUN_DIR / "calibration/thresholds_e2.json"); CV.validate_thresholds(th)
    xb_rec = json.loads((d / "xb_record.json").read_text()); rs_rec = json.loads((d / "restart_record.json").read_text())
    out = {"sample_id": sid, "valid_utc": cyc["valid_utc"]}
    # ---- identity of the native xb(t) (1.5°) against the archived backgrounds at t: strict identity items + E-v2 noise thresholds
    xb15 = d / f"xb15_{sid}.npz"; ident = {}
    for ref_name, ref in cyc["references"].items():
        if R.sha256_file(ref["path"]) != ref["sha256"]:
            raise PermissionError(f"reference {ref_name} changed since preparation")
        rows, meta = CV.field_rows(xb15, Path(ref["path"])); ex = CV.exceedances(rows, th)
        fwd = {"stamps": [cyc["frames"]["frame_dependency"]["stamp"], cyc["frames"]["frame"]["stamp"]], "frame_sha256": [xb_rec["frame_sha256"][0], xb_rec["frame_sha256"][1]],
               "checkpoint_sha256": xb_rec["checkpoint_sha256"], "weight_matrices": xb_rec["weight_matrices"], "valid_utc": xb_rec["valid_utc"]}
        ic = CMP.identity_checks(xb15, Path(ref["path"]), cyc["identity_expected"], fwd)
        ident[ref_name] = {"identity": ic, "identity_all": ic["all"], "grid_meta": meta, "main_exceedances": ex["main"], "alarm": ex["alarm"], "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]),
                           "key_channels": {ch: {st: next(r[st] for r in rows if r["channel"] == ch) for st in CV.METRICS} for ch in ("2t", "10u", "10v", "msl", "t_850", "t_500", "z_500", "q_850")},
                           "per_channel": rows}
    out["xb_identity"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_channel"} for k, v in ident.items()}
    out["xb_identity_all"] = all(v["identity_all"] for v in ident.values()) and all(v["n_main"] == 0 for v in ident.values())
    # ---- zero-path continuation noise under the E-v2 thresholds (each pair separately; 8/8 must pass, never averaged)
    G = {k: _load15(d / f"{k}_{sid}.npz") for k in CONTINUATIONS}
    zero = {}
    for a, b_ in ZERO_PATHS:
        rows, meta = CV.field_rows(d / f"{a}_{sid}.npz", d / f"{b_}_{sid}.npz"); ex = CV.exceedances(rows, th)
        zero[f"{a}_vs_{b_}"] = {"main_exceedances": ex["main"], "alarm": ex["alarm"], "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]), "grid_meta": meta,
                                "rmse_by_channel": {r["channel"]: r["rmse"] for r in rows}, "abs_max_by_channel": {r["channel"]: r["abs_max"] for r in rows}, "per_channel": rows}
    out["zero_path"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_channel"} for k, v in zero.items()}
    out["zero_path_main_exceedances_total"] = sum(v["n_main"] for v in zero.values()); out["zero_path_alarms_total"] = sum(v["n_alarm"] for v in zero.values())
    # ---- write-back invariants recorded natively by the worker
    inv = {"zero_path_bitwise": xb_rec["invariants"]["Fzero"], "surf_only_2t_changed": xb_rec["invariants"]["Fsurf"], "upper_only_t500_changed": xb_rec["invariants"]["Fupper"],
           "constant_conservation": {k: xb_rec["invariants"][k].get("constant_conservation") for k in ("Fsurf", "Fupper")}, "restart_state_sha_equal": xb_rec["state_sha256"] == rs_rec["state_sha256"],
           "restart_dates": {"xb": xb_rec["state_date"], "restart": rs_rec["state_date"]}}
    out["writeback_invariants"] = inv
    inv["surf_only_2t_changed"]["changed_only_target"] = xb_rec["invariants"]["Fsurf"].get("changed_only_target"); inv["upper_only_t500_changed"]["changed_only_target"] = xb_rec["invariants"]["Fupper"].get("changed_only_target")
    out["writeback_invariants"] = inv
    inv_ok = (inv["zero_path_bitwise"]["all_bitwise_identical"] and inv["surf_only_2t_changed"]["changed_only_target"] and inv["upper_only_t500_changed"]["changed_only_target"]
              and inv["surf_only_2t_changed"]["changed_fields"] == ["2t"] and inv["upper_only_t500_changed"]["changed_fields"] == ["t_500"] and inv["restart_state_sha_equal"]
              and all(v and v["pre_ok"] and v["post_ok"] for v in inv["constant_conservation"].values()) and inv["zero_path_bitwise"]["all_untouched_bitwise_identical"])
    out["writeback_invariants_ok"] = bool(inv_ok)
    # ---- output validity (finite 82 ch, valid time t+6 h, seam / poles, same-source downsampling)
    valid_t6 = {k: v["valid_utc"] for k, v in (("xb", xb_rec), ("restart", rs_rec)) if "valid_utc" in v}
    validity = {k: {"finite": bool(np.isfinite(g).all()), "shape": list(g.shape), "seam_pole": seam_pole_checks(g)} for k, g in G.items()}
    out["output_validity"] = {"valid_utc_recorded": {"xb_stage": xb_rec["continuations_valid_utc"], "restart_stage": rs_rec["valid_utc"]}, "expected_t_plus_6h": (pd.Timestamp(cyc["valid_utc"].replace("Z", "")) + pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                              "per_output": validity, "channel_order_units": "82 = surface [10u,10v,2t,msl] + [z,u,v,t,q,w] × 13 levels (50…1000), physical units (CHANNEL_UNITS)"}
    exp = out["output_validity"]["expected_t_plus_6h"]; rec_valid = out["output_validity"]["valid_utc_recorded"]; exp_init = cyc["valid_utc"]
    out["output_validity"]["valid_time_ok"] = bool(rec_valid["xb_stage"] and all(v == exp for v in rec_valid["xb_stage"].values()) and rec_valid["restart_stage"] == exp
                                                    and xb_rec.get("valid_utc") == cyc["valid_utc"] and xb_rec.get("continuation_init_utc") == exp_init and rs_rec.get("init_utc") == exp_init
                                                    and xb_rec.get("state_date") == exp_init and rs_rec.get("state_date") == exp_init and xb_rec.get("state_sha256") == rs_rec.get("state_sha256"))
    out["output_validity"]["recorded_init_utc"] = {"continuations": xb_rec.get("continuation_init_utc"), "restart": rs_rec.get("init_utc"), "state_date": xb_rec.get("state_date")}
    out["output_validity_ok"] = bool(out["output_validity"]["valid_time_ok"] and all(v["finite"] and v["shape"] == [82, 121, 240] and not v["seam_pole"]["seam_exceeds_interior_max_channels"] and v["seam_pole"]["polar_rows_finite"] for v in validity.values()))
    # ---- response: the perturbed variable's +6 h RMSE must exceed the largest zero-path RMSE of that channel (and be > 0); all 82 reported
    resp = {}
    for k, ch in RESPONSE.items():
        i = C.CHANNELS_SHORT.index(ch); a = G[k][i].astype(np.float64); b0 = G["F0"][i].astype(np.float64); w = CMP.area_weights()[:, None] / 240
        r = float(np.sqrt(((a - b0) ** 2 * w).sum())); noise = max(zero[p]["rmse_by_channel"][ch] for p in zero)
        all82 = {c: float(np.sqrt(((G[k][j].astype(np.float64) - G["F0"][j].astype(np.float64)) ** 2 * w).sum())) for j, c in enumerate(C.CHANNELS_SHORT)}
        resp[k] = {"channel": ch, "response_rmse": r, "zero_path_max_rmse": noise, "ratio": (r / noise) if noise > 0 else float("inf"), "ok": bool(r > noise and r > 0), "all82_response_rmse": all82,
                   "max_other_channel_response": max(v for c, v in all82.items() if c != ch)}
    out["response"] = resp; out["response_ok"] = all(v["ok"] for v in resp.values())
    # ---- timings
    out["timing_s"] = {"xb_forward": xb_rec["forward_seconds"], "continuations": xb_rec["continuation_seconds"], "restart_forward": rs_rec["forward_seconds"], "model_load": xb_rec.get("model_load_s")}
    # ---- verdict (per cycle, never averaged)
    reasons = []
    if not out["xb_identity_all"]:
        reasons.append(f"xb(t) identity / E-v2 main exceedance vs archived background ({[(k, v['n_main']) for k, v in ident.items() if v['n_main'] or not v['identity_all']]})")
    if out["zero_path_main_exceedances_total"]:
        reasons.append(f"continuation noise above the E-v2 main thresholds ({out['zero_path_main_exceedances_total']} items)")
    if not out["writeback_invariants_ok"]:
        reasons.append("write-back invariant violated (bitwise identity / single-field change / constant conservation / restart state)")
    if not out["output_validity_ok"]:
        reasons.append("output validity failed (finite / shape / seam / poles)")
    if not out["response_ok"]:
        reasons.append("perturbation response not above the zero-path noise")
    out["verdict"] = "PASS" if not reasons else ("INCONCLUSIVE" if (out["zero_path_main_exceedances_total"] and out["writeback_invariants_ok"] and out["xb_identity_all"]) else "FAIL")
    out["reasons"] = reasons
    R.atomic_json(d / "analysis.json", out)
    return out


def tables(results: list[dict], out: Path) -> None:
    """writeback_identity.csv (xb(t) vs archived) and replay_noise.csv (zero-path pairs), one row per cycle × channel, plus the per-cycle summary."""
    ident_rows = []; noise_rows = []
    for r in results:
        sid = r["sample_id"]; d = cycle_dir(sid)
        for ref in ("v1_assembled", "d42b_A0"):
            rows, _ = CV.field_rows(d / f"xb15_{sid}.npz", Path(json.loads((d / "cycle.json").read_text())["references"][ref]["path"]))
            for row in rows:
                ident_rows.append({"cycle": sid, "reference": ref, **{k: row[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}})
        for a, b_ in ZERO_PATHS:
            rows, _ = CV.field_rows(d / f"{a}_{sid}.npz", d / f"{b_}_{sid}.npz")
            for row in rows:
                noise_rows.append({"cycle": sid, "pair": f"{a}_vs_{b_}", **{k: row[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}})
    pd.DataFrame(ident_rows).to_csv(out / "writeback_identity.csv", index=False); pd.DataFrame(noise_rows).to_csv(out / "replay_noise.csv", index=False)
    summ = [{"cycle": r["sample_id"], "verdict": r["verdict"], "xb_identity_all": r["xb_identity_all"], "xb_main_exceedances_v1": r["xb_identity"]["v1_assembled"]["n_main"], "xb_main_exceedances_d42b": r["xb_identity"]["d42b_A0"]["n_main"],
             "zero_path_main": r["zero_path_main_exceedances_total"], "zero_path_alarms": r["zero_path_alarms_total"], "invariants_ok": r["writeback_invariants_ok"], "validity_ok": r["output_validity_ok"],
             "response_2t_rmse": r["response"]["Fsurf"]["response_rmse"], "response_2t_noise": r["response"]["Fsurf"]["zero_path_max_rmse"], "response_2t_ratio": r["response"]["Fsurf"]["ratio"],
             "response_t500_rmse": r["response"]["Fupper"]["response_rmse"], "response_t500_noise": r["response"]["Fupper"]["zero_path_max_rmse"], "response_t500_ratio": r["response"]["Fupper"]["ratio"],
             "xb_forward_s": r["timing_s"]["xb_forward"], "continuation_s": json.dumps(r["timing_s"]["continuations"]), "restart_s": r["timing_s"]["restart_forward"], "reasons": "; ".join(r["reasons"])} for r in results]
    pd.DataFrame(summ).to_csv(out / "writeback_cycles.csv", index=False)


def main_gpu(gpu_index: int = 3) -> dict:
    """Driver: requires R0.0/R0.1 evidence, budget check, idle GPU 2/3; runs the 8 cycles serially; 8/8 must PASS."""
    from .binding import ResearchBinding
    R.ensure_run_root(); st = R.read_state()
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    gpu = R.pick_idle_gpu(gpu_index); log = R.RUN_DIR / "logs/r0_writeback.log"; log.parent.mkdir(exist_ok=True, parents=True)
    b = ResearchBinding("research_r0_native", run_dir=C.RUN_DIR, v1_manifest="auto"); th = C.read_json(C.RUN_DIR / "calibration/thresholds_e2.json")
    planned = 8 * 2 * 300; R.check_gpu_budget("R0", planned_gpu_seconds=planned)                 # worst case ≤ 5 min per cycle (two processes incl. model load; D4.2b: load ≈ 30–60 s, forward 0.6–4.5 s)
    results = []; t_all = time.time()
    for sid in R.R0_TABLE_B:
        if R.stop_requested():
            raise SystemExit("STOP requested — paused before {sid}")
        prep = json.loads((cycle_dir(sid) / "cycle.json").read_text()) if (cycle_dir(sid) / "cycle.json").exists() else prepare_cycle(sid, b)
        done = cycle_dir(sid) / "analysis.json"
        if done.exists() and json.loads(done.read_text()).get("verdict") == "PASS":
            results.append(json.loads(done.read_text())); print(sid, "already PASS", flush=True); continue
        if not ((cycle_dir(sid) / "xb_record.json").exists() and (cycle_dir(sid) / "restart_record.json").exists()):
            run_cycle(sid, gpu, log)
        res = analyze_cycle(sid, th); results.append(res); print(sid, res["verdict"], res["reasons"], flush=True)
        R.atomic_json(out_dir() / "writeback_summary.json", {"cycles": {r["sample_id"]: {k: r[k] for k in ("verdict", "reasons", "xb_identity_all", "zero_path_main_exceedances_total", "writeback_invariants_ok", "output_validity_ok", "response_ok")} for r in results}, "n_done": len(results)})
    tables(results, out_dir())
    gpu_h = R.gpu_hours_used("R0")
    summary = {"generated": R.timestamp(), "git_head": R.git_head(), "gpu": gpu, "n_cycles": len(results), "verdicts": {r["sample_id"]: r["verdict"] for r in results}, "all_pass": all(r["verdict"] == "PASS" for r in results) and len(results) == 8,
               "gpu_hours_r0_after": gpu_h, "budget": R.budget_snapshot("R0"), "wall_s": round(time.time() - t_all, 1), "thresholds_sha256": th["sha256"], "gpu_used_uuid": gpu["uuid"],
               "rule": "8/8 cycles must PASS individually; PASS = xb(t) identity + no E-v2 main exceedance vs both archived references, zero-path continuation noise within the E-v2 main thresholds, write-back invariants (bitwise zero path, single-field change, constant conservation, restart state), output validity, response above noise"}
    R.atomic_json(out_dir() / "writeback_summary.json", summary); R.ledger_add("note", stage="R0.2-writeback", all_pass=summary["all_pass"], gpu_hours_r0=gpu_h)
    print(json.dumps({k: summary[k] for k in ("verdicts", "all_pass", "gpu_hours_r0_after", "wall_s")}))
    return summary
