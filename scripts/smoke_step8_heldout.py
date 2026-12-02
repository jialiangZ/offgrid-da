#!/usr/bin/env python3
"""Smoke checks for Step 8 (heldout-station verification + dewpoint masking), 2026-12-02.

Runs on three 2022 daily-00Z cycles with the real checkpoints and cache; writes only into
<out>/smoke/. Checks:
  1. checkpoint identity (kind / config sha / weight sha) for the four models;
  2. dewpoint masking masks exactly the var-3 tokens, keeps shapes, and is equivalent to the
     physical token removal used by traditional_da/run_neural.py (same DA output);
  3. full DA != dewpoint-masked DA when dewpoint tokens exist; NC is invariant; all finite;
  4. heldout stations never appear among the context (input) stations; heldout T2M reports obey
     the QC policy (range, time window, quality codes);
  5. H is the bilinear operator (returns the grid value at grid points); distances are finite
     and dist_any <= dist_t2m;
  6. grid SSE of nc/da arms equal the Step 7 per-cycle records for the same cycles;
  7. the script itself: --limit 3 run, resume without double counting, overwrite guard;
  8. 2022 daily-00Z cycle list = 365 unique days.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_heldout_station_da12 as ev  # noqa: E402
import eval_independent_2022_da12 as ev7  # noqa: E402
import smoke_nc_gain_da12 as sk7  # noqa: E402
from offgrid_da.data.alignment import sample_background_at_obs  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.data.multivar_dataset import multivar_collate  # noqa: E402
from offgrid_da.data.stations import station_role  # noqa: E402
from offgrid_da.data.variables import DD_QUALITY_CODE  # noqa: E402
from step3_obs_content_diag import OBS_KEYS, load_model  # noqa: E402

OUT = ROOT / "outputs/step8_heldout_station_td_mask_da12/smoke"
N = 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"device": str(device)}

    # ---- 1. checkpoint identity ----
    ident = {}
    for g in ("da12_s42", "da12_s43", "nc12_s42", "nc12_s43"):
        p = ev.CKPTS[g]
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ident[g] = {"sha256": sha256_file(p), "kind": ck["signature"]["kind"], "step": ck["step"],
                    "config_sha_matches": digest(p.parent / "config.json") == ck["signature"]["config_sha256"]}
    report["checkpoints"] = ident
    assert all(v["config_sha_matches"] for v in ident.values())

    models = {f"da12_s{s}": load_model(ev.CKPTS[f"da12_s{s}"], device) for s in (42, 43)}
    models.update({f"nc12_s{s}": ev.load_nc_model(ev.CKPTS[f"nc12_s{s}"], device) for s in (42, 43)})

    # ---- 8. cycle list ----
    ds = ev.AIFSTestYearDataset(2022)
    info, idxs = sk7.check_year_list(ds, 4, 0)
    report["year_list"] = info
    assert info["ok"]
    cache_hits = sum((ds.mm.cache / (pd.Timestamp(ds.rows[i]["valid_utc"]).strftime("%Y%m%dT%H") + ".pt")).is_file() for i in idxs)
    report["obs_cache_hits"] = f"{cache_hits}/{len(idxs)}"
    assert cache_hits == len(idxs)

    allowed_q = set(int(k) for k in DD_QUALITY_CODE.values()) if isinstance(DD_QUALITY_CODE, dict) else None
    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    phys_std = np.array(stats["physical_std"])
    step7 = {}
    p7 = ROOT / "outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl"
    if p7.exists():
        for line in p7.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                step7[r["sample_id"]] = r
    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5
    mean_t, std_t = ds.mean.to(device), ds.std.to(device)
    ch = ev.CH_T2M
    checks = []
    with torch.inference_mode():
        for i in idxs[:N]:
            sample = ds[i]
            batch = multivar_collate([sample])
            c = {"valid_utc": sample["valid_time"].isoformat(), "sample_id": sample["sample_id"]}
            # 4. split integrity + QC policy
            c["heldout_disjoint_from_context"] = not (set(batch["context_station_ids"][0]) & set(batch["heldout_station_ids"][0]))
            c["roles_consistent"] = all(station_role(s) == "heldout" for s in batch["heldout_station_ids"][0]) and \
                all(station_role(s) == "context" for s in batch["context_station_ids"][0])
            h = ev.heldout_t2m(batch)
            c["n_heldout_t2m"] = int(len(h["t_obs"]))
            c["t_obs_in_range"] = bool(((h["t_obs"] >= 180) & (h["t_obs"] <= 340)).all())
            c["toff_in_window"] = bool(((h["toff"] > -60) & (h["toff"] <= 0)).all())
            c["quality_codes"] = sorted(int(q) for q in np.unique(h["quality"]))
            c["stations_unique_per_cycle"] = len(set(h["station"])) == len(h["station"])
            c["quality_codes_known"] = allowed_q is None or set(c["quality_codes"]) <= allowed_q
            assert c["heldout_disjoint_from_context"] and c["roles_consistent"] and c["t_obs_in_range"] and c["toff_in_window"]
            x = batch["background_normalized"].to(device)
            y = batch["reference_normalized"].to(device)
            obs = {k: batch[k].to(device) for k in OBS_KEYS}
            # 2. masking bookkeeping
            obs_td = ev.mask_dewpoint(obs)
            var = obs["obs_variables"][0]
            n_td = int((var == ev.TD_VAR).sum())
            c["n_td_tokens"], c["n_td_masked"] = n_td, int(obs["observation_mask"].sum() - obs_td["observation_mask"].sum())
            c["mask_exactly_td"] = bool((obs_td["observation_mask"][0] == (obs["observation_mask"][0].bool() & (var != ev.TD_VAR))).all())
            c["shapes_preserved"] = all(obs_td[k].shape == obs[k].shape for k in obs)
            assert c["mask_exactly_td"] and c["shapes_preserved"] and n_td == c["n_td_masked"]
            out = {}
            for s in (42, 43):
                out[f"nc12_s{s}"] = models[f"nc12_s{s}"](x)["analysis"]
                out[f"da12_s{s}"] = models[f"da12_s{s}"](x, obs)["analysis"]
                out[f"da12td_s{s}"] = models[f"da12_s{s}"](x, obs_td)["analysis"]
                out[f"da12rm_s{s}"] = models[f"da12_s{s}"](x, ev.remove_dewpoint(obs))["analysis"]
                c[f"s{s}_mask_equals_removal_max_abs_K"] = float(((out[f"da12td_s{s}"] - out[f"da12rm_s{s}"]).abs() * std_t)[0, ch].max())
                c[f"s{s}_td_mask_changes_output_max_abs_K"] = float(((out[f"da12_s{s}"] - out[f"da12td_s{s}"]).abs() * std_t)[0, ch].max())
                c[f"s{s}_td_mask_changes_output_rms_K"] = float(((out[f"da12_s{s}"] - out[f"da12td_s{s}"]).abs() * std_t)[0, ch].pow(2).mean().sqrt())
                assert c[f"s{s}_mask_equals_removal_max_abs_K"] < 1e-3 and c[f"s{s}_td_mask_changes_output_max_abs_K"] > 1e-3
            # 3. NC invariance + finiteness
            c["nc_invariant_to_masking"] = all(torch.equal(models[f"nc12_s{s}"](x, obs_td)["analysis"], out[f"nc12_s{s}"]) for s in (42, 43))
            c["all_finite"] = all(bool(torch.isfinite(v).all()) for v in out.values())
            assert c["nc_invariant_to_masking"] and c["all_finite"]
            # 5. H operator sanity + distances
            bg_phys = (x * std_t + mean_t)[0, ch].cpu().numpy().astype(np.float64)
            c["H_identity_at_grid_points_max_abs"] = float(np.abs(sample_background_at_obs(
                bg_phys, latg, long, np.repeat(latg[:5], 5), np.tile(long[:5], 5)) - bg_phys[:5, :5].ravel()).max())
            hv = {g: sample_background_at_obs((f * std_t + mean_t)[0, ch].cpu().numpy().astype(np.float64), latg, long, h["lat"], h["lon"]) for g, f in out.items() if not g.startswith("da12rm")}
            c["H_finite_all_reports"] = bool(all(np.isfinite(v).all() for v in hv.values()))
            d_any = ev.nearest_input_km(batch, h["lat"], h["lon"])
            d_t2m = ev.nearest_input_km(batch, h["lat"], h["lon"], True)
            c["dist_any_km_min_max"] = [float(d_any.min()), float(d_any.max())]
            c["dist_any_le_dist_t2m"] = bool((d_any <= d_t2m + 1e-9).all())
            assert c["H_identity_at_grid_points_max_abs"] < 1e-9 and c["H_finite_all_reports"] and c["dist_any_le_dist_t2m"]
            # 6. grid SSE vs Step 7 per-cycle records
            latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
            c["grid_sse_vs_step7"] = {}
            for g in ("nc12_s42", "nc12_s43", "da12_s42", "da12_s43"):
                mine = float(((out[g].double() - y.double()).square() * latw[None, None, :, None]).sum((2, 3)).cpu().numpy()[0][ch] * phys_std[ch] ** 2)
                theirs = step7[sample["sample_id"]]["t2m_sse"][g] if sample["sample_id"] in step7 else None
                c["grid_sse_vs_step7"][g] = None if theirs is None else abs(mine - theirs) / theirs
            # quick heldout-METAR preview (3 cycles only; NOT a result)
            c["preview_rmse_vs_metar_3cycles"] = {g: float(np.sqrt(np.mean((v - h["t_obs"]) ** 2))) for g, v in hv.items()}
            checks.append(c)
    report["cycle_checks"] = checks
    if step7:
        worst = max(v for c in checks for v in c["grid_sse_vs_step7"].values() if v is not None)
        report["grid_sse_vs_step7_max_rel"] = worst
        assert worst < 1e-9

    # ---- 7. the script itself ----
    scratch = OUT / "scratch"
    cmd = [sys.executable, str(ROOT / "scripts/eval_heldout_station_da12.py"), "--year", "2022", "--limit", str(N),
           "--out", str(scratch), "--overwrite"]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT / "smoke_eval.log").write_text(run.stdout + "\n--- stderr ---\n" + run.stderr)
    assert run.returncode == 0, run.stderr[-3000:]
    recs = [json.loads(l) for l in (scratch / "per_cycle_2022_o0.jsonl").read_text().splitlines() if l.strip()]
    res = json.loads((scratch / "results_2022_o0.json").read_text())
    report["script"] = {"n_records": len(recs), "arms": res["arms"], "n_heldout_t2m_reports": res["n_heldout_t2m_reports"],
                        "grid_t2m_rmse_3cycles": {g: res["global_surface_rmse"][g]["t2m"] for g in ev.ARMS}}
    assert len(recs) == N and res["arms"] == ev.ARMS
    # in-script grid SSE for the first cycle equals the Step 7 record for the same cycle
    r0 = next(r for r in recs if r["sample_id"] == checks[0]["sample_id"])
    if step7 and r0["sample_id"] in step7:
        report["script_grid_sse_vs_step7_first_cycle"] = {
            g: abs(r0["t2m_sse"][g] - step7[r0["sample_id"]]["t2m_sse"][g]) / step7[r0["sample_id"]]["t2m_sse"][g]
            for g in ("nc12_s42", "nc12_s43", "da12_s42", "da12_s43")}
        assert max(report["script_grid_sse_vs_step7_first_cycle"].values()) < 1e-9
    run2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT / "smoke_eval_resume.log").write_text(run2.stdout + "\n--- stderr ---\n" + run2.stderr)
    lines2 = [l for l in (scratch / "per_cycle_2022_o0.jsonl").read_text().splitlines() if l.strip()]
    report["resume"] = {"lines_after_rerun": len(lines2), "mentions_resume": "resume:" in run2.stdout}
    assert run2.returncode == 0 and len(lines2) == N and report["resume"]["mentions_resume"]
    guard = subprocess.run(cmd[:-1], cwd=ROOT, capture_output=True, text=True)
    report["overwrite_guard"] = {"returncode": guard.returncode, "refused": "exists" in guard.stderr + guard.stdout}
    assert guard.returncode != 0 and report["overwrite_guard"]["refused"]

    report["ok"] = True
    (OUT / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("checkpoints", "year_list", "obs_cache_hits", "cycle_checks", "grid_sse_vs_step7_max_rel",
                                             "script", "script_grid_sse_vs_step7_first_cycle", "resume", "overwrite_guard", "ok")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
