#!/usr/bin/env python3
"""Smoke checks for the da_12 NC/DA observation-marginal evaluation (2026-12-02).

Run before the full 2022/2021 evaluation. Uses a handful of daily-00Z cycles and
the real checkpoints / backgrounds / reference fields / observation cache, but
never writes into historical directories. Checks (plan §2):

  1. checkpoint identity: kind, config sha, weight sha, paired initialisation,
     DA s42 != DA s43 and NC s42 != NC s43 (seed -> weight mapping);
  2. observation cache hit for every selected cycle (no new extraction);
  3. year lists for 2021 / 2022 at stride 4 offset 0: 365 unique 00Z cycles
     read from the actual valid times, full-year coverage, no gaps/duplicates;
  4. background identity, NC invariance to observation content / absence,
     DA sensitivity to observation content, finiteness of every output;
  5. per-cycle sufficient statistics sum to the global aggregate (T2M RMSE and
     82-channel score) for the smoke subset.

Writes outputs/step7_nc_gain_da12/smoke/{smoke_report.json, ...}.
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

import eval_independent_2022_da12 as ev  # noqa: E402
from eval_independent_2022 import CH  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.data.multivar_dataset import multivar_collate  # noqa: E402
from step3_obs_content_diag import OBS_KEYS  # noqa: E402
from error_balanced import metrics  # noqa: E402

OUT = ROOT / "outputs/step7_nc_gain_da12/smoke"
FIVE = ["background", "da12_s42", "da12_s43", "nc12_s42", "nc12_s43"]
SMOKE_CYCLES = 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_year_list(ds, stride, offset):
    """Validate the selected cycle list from the dataset's actual valid times (not from stride arithmetic)."""
    idxs = list(range(offset, len(ds), stride))
    times = [pd.Timestamp(ds.rows[i]["valid_utc"]) for i in idxs]
    year = ds.year
    stamps = [t.strftime("%Y-%m-%dT%H") for t in times]
    unique = set(stamps)
    hours = sorted({t.hour for t in times})
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    covered = {t.strftime("%Y-%m-%d") for t in times}
    expected = {d.strftime("%Y-%m-%d") for d in days}
    info = {"n_selected": len(idxs), "n_unique": len(unique), "hours": hours,
            "first": stamps[0], "last": stamps[-1],
            "all_00z": hours == [0], "n_days_expected": len(expected),
            "n_days_covered": len(covered & expected),
            "missing_days": sorted(expected - covered)[:10], "extra_days": sorted(covered - expected)[:10],
            "duplicates": len(stamps) - len(unique),
            "monotonic": all(a < b for a, b in zip(times, times[1:]))}
    ok = (len(idxs) == 365 and len(unique) == 365 and info["all_00z"] and covered == expected
          and info["duplicates"] == 0 and info["monotonic"])
    info["ok"] = ok
    return info, idxs


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"device": str(device), "torch": torch.__version__}

    # ---- 1. checkpoint identity --------------------------------------------------
    ident = {}
    for g in ev.ALL_GROUPS:
        if g == "background":
            continue
        p = ev.CKPTS[g]
        ck = torch.load(p, map_location="cpu", weights_only=False)
        res = json.loads((p.parent / "result.json").read_text())
        ident[g] = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "step": ck["step"],
                    "kind": ck["signature"]["kind"], "best_score_val2021": ck["best"],
                    "config_sha256": ck["signature"]["config_sha256"],
                    "config_sha_matches_file": digest(p.parent / "config.json") == ck["signature"]["config_sha256"],
                    "data_signature": ck["signature"]["data"],
                    "paired_init_convolution_sha256": res.get("convolution_sha256"),
                    "n_state_tensors": len(ck["model"])}
    for s in (42, 43):
        da, nc = ident[f"da12_s{s}"], ident[f"nc12_s{s}"]
        da[f"paired_init_same_as_nc{s}"] = da["paired_init_convolution_sha256"] == nc["paired_init_convolution_sha256"]
    report["checkpoints"] = ident
    assert all(v["kind"] == ("da" if g.startswith("da12") else "neural_correction") for g, v in ident.items())
    assert all(v["config_sha_matches_file"] for v in ident.values())
    assert all(ident[f"da12_s{s}"][f"paired_init_same_as_nc{s}"] for s in (42, 43))

    models = {g: (ev.load_nc_model(ev.CKPTS[g], device) if g in ev.NC_GROUPS else ev.load_model(ev.CKPTS[g], device))
              for g in FIVE if g != "background"}
    # a DA checkpoint must be rejected by the NC loader
    try:
        ev.load_nc_model(ev.CKPTS["da12_s42"], device)
        raise AssertionError("NC loader accepted a DA checkpoint")
    except ValueError as e:
        report["nc_loader_rejects_da"] = str(e)
    # strictness: dropping one key must fail
    try:
        import copy
        bad = copy.deepcopy(models["nc12_s42"])
        sd = bad.state_dict()
        sd.pop("output.bias")
        bad.load_state_dict(sd, strict=True)
        raise AssertionError("strict load accepted a missing key")
    except RuntimeError as e:
        report["nc_loader_strict"] = "missing key rejected"

    # ---- 2./3. year lists + cache hits ---------------------------------------------
    years = {}
    for year in (2022, 2021):
        ds = ev.AIFSTestYearDataset(year)
        info, idxs = check_year_list(ds, 4, 0)
        cache = ds.mm.cache
        hits = sum((cache / (pd.Timestamp(ds.rows[i]["valid_utc"]).strftime("%Y%m%dT%H") + ".pt")).is_file() for i in idxs)
        info["obs_cache_dir"] = str(cache.relative_to(ROOT))
        info["obs_cache_hits"] = f"{hits}/{len(idxs)}"
        info["background_dir"] = str(ds.background_dir.relative_to(ROOT))
        years[year] = info
        assert info["ok"], info
        assert hits == len(idxs), "observation cache incomplete - evaluation would extract data"
    report["year_lists"] = years

    # ---- 4./5. model behaviour + aggregate consistency on a smoke subset -------------
    ds = ev.AIFSTestYearDataset(2022)
    idxs = list(range(0, len(ds), 4))[:SMOKE_CYCLES]
    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    loss_w, phys_std = stats["loss_weights"], np.array(stats["physical_std"])
    records, checks = [], []
    with torch.inference_mode():
        for i in idxs:
            sample = ds[i]
            batch = multivar_collate([sample])
            x = batch["background_normalized"].to(device)
            y = batch["reference_normalized"].to(device)
            obs = {k: batch[k].to(device) for k in OBS_KEYS}
            out = {"background": x}
            for g in FIVE[1:]:
                out[g] = models[g](x, obs)["analysis"]
            c = {"valid_utc": sample["valid_time"].isoformat(), "n_obs_valid": int(batch["observation_mask"][0].sum())}
            c["background_identity"] = bool(torch.equal(out["background"], x))
            c["all_finite"] = all(bool(torch.isfinite(v).all()) for v in out.values())
            c["analysis_shape_ok"] = all(tuple(v.shape) == tuple(x.shape) for v in out.values())
            altered = {k: v.clone() for k, v in obs.items()}
            altered["obs_values_normalized"] = altered["obs_values_normalized"] + 1.0
            for s in (42, 43):
                da, nc = models[f"da12_s{s}"], models[f"nc12_s{s}"]
                nc_a, nc_b, nc_none = nc(x, obs)["analysis"], nc(x, altered)["analysis"], nc(x)["analysis"]
                c[f"nc{s}_invariant_to_obs_values"] = bool(torch.equal(nc_a, nc_b))
                c[f"nc{s}_invariant_to_obs_absence"] = bool(torch.equal(nc_a, nc_none))
                da_a, da_b = da(x, obs)["analysis"], da(x, altered)["analysis"]
                c[f"da{s}_sensitive_to_obs_values"] = float((da_a - da_b).abs().max()) > 0
                c[f"da{s}_changed_fraction"] = float((da_a - da_b).abs().gt(0).double().mean())
                c[f"da{s}_not_equal_nc{s}"] = not torch.equal(da_a, nc_a)
            c["da42_not_equal_da43"] = not torch.equal(out["da12_s42"], out["da12_s43"])
            c["nc42_not_equal_nc43"] = not torch.equal(out["nc12_s42"], out["nc12_s43"])
            preds = torch.stack([out[g] for g in FIVE])
            err_n = preds.double() - y.double()
            latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
            sse = (err_n.square() * latw[None, None, None, :, None]).sum((1, 3, 4)).cpu().numpy()
            den = float(latw.sum()) * x.shape[-1]
            c["t2m_rmse_direct"] = {g: float(np.sqrt(sse[gi, 2] / den) * phys_std[2]) for gi, g in enumerate(FIVE)}
            records.append({"valid_utc": c["valid_utc"], "sample_id": sample["sample_id"], "year": 2022,
                            "den": den, "t2m_w": den, "n_obs_valid": c["n_obs_valid"],
                            "sse_n": {g: sse[gi].tolist() for gi, g in enumerate(FIVE)},
                            "t2m_sse": {g: float(sse[gi, 2] * phys_std[2] ** 2) for gi, g in enumerate(FIVE)},
                            "dist_sse": {g: [[0.0] * 3] * 4 for g in FIVE}, "dist_den": [[0.0] * 3] * 4,
                            "st_sse": {g: [[0.0] * 3] * 2 for g in FIVE}, "st_n": [0, 0]})
            checks.append(c)
    report["cycle_checks"] = checks
    for c in checks:
        assert c["background_identity"] and c["all_finite"] and c["analysis_shape_ok"]
        assert c["da42_not_equal_da43"] and c["nc42_not_equal_nc43"]
        for s in (42, 43):
            assert c[f"nc{s}_invariant_to_obs_values"] and c[f"nc{s}_invariant_to_obs_absence"]
            assert c[f"da{s}_sensitive_to_obs_values"] and c[f"da{s}_not_equal_nc{s}"]

    # aggregate rebuilt from the per-cycle records (the function used by the eval script)
    sse_global, den_global, *_ = ev.aggregate(records, FIVE)
    agg_rmse = {g: float(np.sqrt(sse_global[gi, 2] / den_global) * phys_std[2]) for gi, g in enumerate(FIVE)}
    agg_score = {g: float(metrics(sse_global[gi], den_global, loss_w, phys_std, CHANNELS)["score"]) for gi, g in enumerate(FIVE)}
    # sequential accumulation as in the frozen core
    seq = np.zeros_like(sse_global)
    for r in records:
        seq += np.stack([r["sse_n"][g] for g in FIVE])
    direct = {g: float(np.sqrt(seq[gi, 2] / (den * len(records))) * phys_std[2]) for gi, g in enumerate(FIVE)}
    report["aggregate_consistency"] = {"t2m_rmse_from_records": agg_rmse, "t2m_rmse_sequential": direct,
                                       "max_abs_diff": float(max(abs(agg_rmse[g] - direct[g]) for g in FIVE)),
                                       "score_from_records": agg_score}
    assert report["aggregate_consistency"]["max_abs_diff"] < 1e-12

    # ---- 5b. the script itself on the same subset, in a scratch directory -----------
    scratch = OUT / "scratch"
    cmd = [sys.executable, str(ROOT / "scripts/eval_independent_2022_da12.py"), "--year", "2022",
           "--groups", ",".join(FIVE), "--limit", str(SMOKE_CYCLES), "--out", str(scratch),
           "--per-cycle", str(scratch), "--overwrite"]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT / "smoke_eval.log").write_text(run.stdout + "\n--- stderr ---\n" + run.stderr)
    assert run.returncode == 0, run.stderr[-2000:]
    res = json.loads((scratch / "results_2022_o0.json").read_text())
    script_rmse = {g: res["global_surface_rmse"][g]["t2m"] for g in FIVE}
    per_cycle = [json.loads(l) for l in (scratch / "per_cycle_2022_o0.jsonl").read_text().splitlines() if l.strip()]
    # the first cycle's record must equal the direct computation above
    first = next(r for r in per_cycle if r["sample_id"] == records[0]["sample_id"])
    report["script_vs_direct"] = {
        "script_t2m_rmse": script_rmse, "in_process_t2m_rmse": agg_rmse,
        "max_abs_diff_rmse": float(max(abs(script_rmse[g] - agg_rmse[g]) for g in FIVE)),
        "first_cycle_t2m_sse_script": first["t2m_sse"], "first_cycle_t2m_sse_direct": records[0]["t2m_sse"],
        "first_cycle_max_rel_diff_sse": float(max(abs(first["t2m_sse"][g] - records[0]["t2m_sse"][g]) / records[0]["t2m_sse"][g]
                                                  for g in FIVE)),
        "groups_order_in_results": res["groups"], "limit_recorded": res.get("limit")}
    assert res["groups"] == FIVE and res["cycles"] == SMOKE_CYCLES

    # ---- 5c. resume: re-running the same command must skip, not double count ---------
    before = (scratch / "per_cycle_2022_o0.jsonl").read_text()
    run2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT / "smoke_eval_resume.log").write_text(run2.stdout + "\n--- stderr ---\n" + run2.stderr)
    assert run2.returncode == 0, run2.stderr[-2000:]
    after = [l for l in (scratch / "per_cycle_2022_o0.jsonl").read_text().splitlines() if l.strip()]
    res2 = json.loads((scratch / "results_2022_o0.json").read_text())
    report["resume"] = {"lines_before": len([l for l in before.splitlines() if l.strip()]), "lines_after": len(after),
                        "stdout_mentions_resume": "resume:" in run2.stdout,
                        "rmse_identical": res2["global_surface_rmse"] == res["global_surface_rmse"]}
    assert report["resume"]["lines_before"] == report["resume"]["lines_after"] == SMOKE_CYCLES
    assert report["resume"]["stdout_mentions_resume"] and report["resume"]["rmse_identical"]

    # ---- 5d. overwrite guard protects existing results -------------------------------
    guard = subprocess.run(cmd[:-1], cwd=ROOT, capture_output=True, text=True)  # without --overwrite
    report["overwrite_guard"] = {"returncode": guard.returncode, "refused": "exists" in guard.stderr + guard.stdout}
    assert guard.returncode != 0 and report["overwrite_guard"]["refused"]

    report["ok"] = True
    (OUT / "smoke_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("checkpoints", "year_lists", "aggregate_consistency", "script_vs_direct",
                                             "resume", "overwrite_guard", "ok")}, indent=1))


if __name__ == "__main__":
    main()
