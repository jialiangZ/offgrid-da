#!/usr/bin/env python3
"""Research V2 · R1a.4 · D1 — degradation localisation (plan §2).  Read-only forwards; no training.

    CUDA_VISIBLE_DEVICES=3 OFFGRID_DA_RESEARCH_V2_RUN_ID=<run> .venv/bin/python scripts/research_v2_r1a4_diagnose.py [--workers 4] [--pace 50]

1. baseline replay: A0 EMA s42 / s43 on the full signed 2021 manifest → per-cycle physical SSE compared with the R1a final corrected
   records (per_cycle_val_selected.jsonl); identity / denominators must agree (else STOP).
2. one pass over 2021 (and the fixed fit-192 training subset for A0): per cycle × stratum {global, land, ocean, high, low} × channel the
   float64 sums Σωe, Σωe², Σωe_bg², Σωinc², Σωr², Σωinc·r for A0 s42/s43, old-A s42/s43 (its own 2018–2020 normalisation, physical output) and BG.
3. tables: 2t by stratum (bias, RMSE, BG RMSE, increment / residual RMS, ΔSSE, correlation / sign), land share of the excess T2M SSE vs old-A
   and the land RMSE that would be needed if the ocean were unchanged (recomputed from unrounded sums), all 13 z levels + w_1000, the
   82-channel A0-vs-old-A differences, train-side (fit-192) vs 2021 scale comparison and the published 2018–2020 / 2008–2017 background
   statistics (indicative only — different normalisations), effective loss coefficients w_c/σ_c² and error contributions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import r1a4 as X  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

STRATA = ("global", "land", "ocean", "high_terrain", "low_terrain")
STATS = ("s_e", "s_e2", "s_ebg2", "s_inc2", "s_r2", "s_incr")
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def mask_tensors(device) -> list[torch.Tensor]:
    m = X.masks(device); ones = torch.ones_like(m["land"])
    return [ones, m["land"], m["ocean"], m["high_terrain"], m["low_terrain"]]


def cycle_stats(analysis_phys, inc_phys, xb_phys, y_phys, masks, latw64) -> np.ndarray:
    """[5 masks, 82, 6 stats] float64: Σωe, Σωe², Σωe_bg², Σωinc², Σωr², Σωinc·r (physical units, float64)."""
    e = (analysis_phys.double() - y_phys.double())[0]; eb = (xb_phys.double() - y_phys.double())[0]; inc = inc_phys.double()[0]; r = -eb
    out = np.zeros((len(masks), 82, len(STATS)))
    for k, m in enumerate(masks):
        w = latw64[0, 0, :, 0].double()[:, None] * m.double()                    # [121,240]
        out[k, :, 0] = (w * e).sum(dim=(1, 2)).cpu().numpy(); out[k, :, 1] = (w * e * e).sum(dim=(1, 2)).cpu().numpy(); out[k, :, 2] = (w * eb * eb).sum(dim=(1, 2)).cpu().numpy()
        out[k, :, 3] = (w * inc * inc).sum(dim=(1, 2)).cpu().numpy(); out[k, :, 4] = (w * r * r).sum(dim=(1, 2)).cpu().numpy(); out[k, :, 5] = (w * inc * r).sum(dim=(1, 2)).cpu().numpy()
    return out


def run_2021(device, gpu_info, workers: int, pace: float | None, out: Path) -> dict:
    stats = ST.decade_stats(); mean = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[:, None, None]
    g = X.static_tensor(device); masks = mask_tensors(device); latw64 = MT.lat_weights(device); m = X.masks(device)
    arms = {}
    for s in (42, 43):
        a0, a0_info = X.load_a0_ema(s, device); arms[f"A0_s{s}"] = {"model": a0, "info": a0_info, "mean": mean, "std": std, "kind": "a0"}
        oa, om, os_, oinfo = X.load_old_a(s, device); arms[f"oldA_s{s}"] = {"model": oa, "info": oinfo, "mean": om, "std": os_, "kind": "old"}
    train, val = X.datasets(workers=workers, pace_mib_s=pace)
    loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=RL.collate, pin_memory=True, worker_init_fn=RL.worker_init_fn,
                        **({"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4} if workers else {}))
    rec = {a: [] for a in arms}; sums = {a: np.zeros((len(masks), 82, len(STATS))) for a in arms}; bg_sums = np.zeros((len(masks), 82, len(STATS)))
    sse_a0 = {s: np.zeros(82) for s in (42, 43)}; sse_bg = np.zeros(82); den = 0.0; n = 0; t0 = time.time(); sign_pos = {s: 0 for s in (42, 43)}
    with torch.inference_mode():
        for batch in loader:
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); g1 = g.expand(1, -1, -1, -1)
            xp = X.to_phys(x, mean, std); yp = X.to_phys(y, mean, std)
            sse_bg += MT.sse_channels(xp, yp, latw64).cpu().numpy(); den += float(MT.DEN_UNIT); n += 1
            bg_sums += cycle_stats(xp, torch.zeros_like(xp), xp, yp, masks, latw64)                           # BG: analysis = xb, inc = 0
            for name, a in arms.items():
                if a["kind"] == "old":                                                           # old-A takes ITS OWN 2018–2020 normalisation of the same physical background
                    xn_old = (xp - a["mean"]) / a["std"]; o = a["model"](xn_old, g1)
                else:
                    o = a["model"](x, g1)
                incp = o["increment"] * a["std"]; anap = X.to_phys(o["analysis"], a["mean"], a["std"])
                st_ = cycle_stats(anap, incp, xp, yp, masks, latw64); sums[name] += st_
                rec[name].append({"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": float(MT.DEN_UNIT), "sse": MT.sse_channels(anap, yp, latw64).cpu().numpy().tolist()})
                if a["kind"] == "a0":
                    s = int(name[-2:]); sse_a0[s] += np.asarray(rec[name][-1]["sse"]); sign_pos[s] += int(st_[0, X.IDX["2t"], 5] > 0)
            if n % 200 == 0:
                print(f"2021 {n}/{len(val)} {time.time() - t0:.0f}s", flush=True)
    loader._iterator._shutdown_workers() if hasattr(loader, "_iterator") and loader._iterator is not None else None
    seconds = time.time() - t0
    np.savez_compressed(out / "d1_sums_2021.npz", bg=bg_sums, **sums)
    # per-cycle jsonl (physical SSE per channel) for every arm (used later for paired differences / bootstrap of A0 vs old-A)
    for name in arms:
        with (out / f"d1_cycle_sse_{name}.jsonl").open("w") as f:
            for r in rec[name]:
                f.write(json.dumps(r) + "\n")
    # ---- baseline replay: A0 per-cycle SSE vs the R1a final corrected records
    replay = {}
    for s in (42, 43):
        prev = EV.read_jsonl(X.A0_PER_CYCLE_SELECTED[s]); cur = rec[f"A0_s{s}"]
        same_ids = [p["sample_id"] for p in prev] == [c["sample_id"] for c in cur]
        max_abs = max(float(np.max(np.abs(np.asarray(p["sse"]) - np.asarray(c["sse"])))) for p, c in zip(prev, cur)) if same_ids else None
        bitwise = same_ids and all(np.array_equal(np.asarray(p["sse"]), np.asarray(c["sse"])) for p, c in zip(prev, cur))
        prev_sse, _ = EV.pooled(prev); cur_sse = np.asarray(sse_a0[s])
        replay[f"A0_s{s}"] = {"same_manifest_order": same_ids, "n": len(cur), "per_cycle_bitwise_equal": bool(bitwise), "max_abs_diff": max_abs, "pooled_score_now": MT.score_from_sse(cur_sse, den, stats["weights"], stats["std"]),
                              "pooled_score_prev": MT.score_from_sse(prev_sse, EV.pooled_den(prev), stats["weights"], stats["std"]), "recorded_best": json.loads((X.OLD_RUN_DIR / f"r1a/A0_s{s}/result.json").read_text())["best_score"]}
    bg_score = MT.score_from_sse(sse_bg, den, stats["weights"], stats["std"])
    old_ref = json.loads((X.OLD_RUN_DIR / "r1a/smoke_oldref/old_a_reference.json").read_text())
    replay["BG"] = {"score_now": bg_score, "score_prev": old_ref["seeds"]["42"]["B_new_contract"]}
    for s in (42, 43):
        old_rows = EV.read_jsonl(X.OLD_A_PER_CYCLE[s]); s_old, _ = EV.pooled(old_rows, key="sse_physical"); s_now = np.asarray([r["sse"] for r in rec[f"oldA_s{s}"]]).sum(0)
        replay[f"oldA_s{s}"] = {"pooled_score_now": MT.score_from_sse(s_now, den, stats["weights"], stats["std"]), "pooled_score_prev": MT.score_from_sse(s_old, den, stats["weights"], stats["std"]), "recorded": old_ref["seeds"][str(s)]["J_new_contract"],
                                "max_abs_diff": float(np.max(np.abs(s_now - s_old)))}
    # identity: A0 per-cycle bitwise with the R1a final records; BG / old-A reproduce the R1a.0 reference to fp32 round-trip noise (this round aligns every arm on the
    # inverse transform of the SIGNED normalised arrays; the R1a.0 old-A reference consumed the loader's raw float32 physical arrays → ≤ 1e-6 relative)
    for k, v in replay.items():
        if k.startswith("oldA"):
            v["rel_diff"] = abs(v["pooled_score_now"] - v["pooled_score_prev"]) / v["pooled_score_prev"]
    replay["BG"]["rel_diff"] = abs(bg_score - old_ref["seeds"]["42"]["B_new_contract"]) / bg_score
    ok = all(v.get("per_cycle_bitwise_equal", True) and abs(v.get("pooled_score_now", 0) - v.get("pooled_score_prev", 1)) < 1e-12 for k, v in replay.items() if k.startswith("A0")) \
        and replay["BG"]["rel_diff"] < 1e-6 and all(v["rel_diff"] < 1e-6 for k, v in replay.items() if k.startswith("oldA"))
    replay.update({"ok": ok, "den": den, "cycles": n, "seconds": round(seconds, 1), "note": "A0 EMA re-forward reproduces the R1a final corrected per-cycle physical SSE bitwise; BG and old-A pooled scores reproduce the R1a.0 reference"})
    R.atomic_json(out / "baseline_replay.json", replay)
    print("BASELINE_REPLAY", json.dumps({k: v for k, v in replay.items() if k != "note"}), flush=True)
    if not ok:
        raise SystemExit("STOP: baseline identity / denominator mismatch — D1 does not continue")
    return {"seconds": seconds, "cycles": n, "den": den, "sign_pos": sign_pos}


def run_fit192(device, workers: int, pace: float | None, out: Path) -> dict:
    """A0 s42 / s43 on the fixed fit-192 training subset (2008–2017): the same sums (train-side scale of residual / increment)."""
    stats = ST.decade_stats(); mean = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[:, None, None]
    g = X.static_tensor(device); masks = mask_tensors(device); latw64 = MT.lat_weights(device)
    ids = T.fit192(); train, _ = X.datasets(workers=workers, pace_mib_s=pace, train_ids=ids)
    loader = DataLoader(train, batch_size=1, shuffle=False, num_workers=workers, collate_fn=RL.collate, pin_memory=True, worker_init_fn=RL.worker_init_fn,
                        **({"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4} if workers else {}))
    models = {s: X.load_a0_ema(s, device)[0] for s in (42, 43)}; sums = {s: np.zeros((len(masks), 82, len(STATS))) for s in (42, 43)}; bg = np.zeros((len(masks), 82, len(STATS)))
    n = 0; t0 = time.time(); per = {s: [] for s in (42, 43)}
    with torch.inference_mode():
        for batch in loader:
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); g1 = g.expand(1, -1, -1, -1)
            xp = X.to_phys(x, mean, std); yp = X.to_phys(y, mean, std); bg += cycle_stats(xp, torch.zeros_like(xp), xp, yp, masks, latw64); n += 1
            for s in (42, 43):
                o = models[s](x, g1); st_ = cycle_stats(X.to_phys(o["analysis"], mean, std), o["increment"] * std, xp, yp, masks, latw64); sums[s] += st_
                per[s].append({"sample_id": batch["sample_id"][0], "month": int(batch["month"][0]), "hour": int(batch["hour"][0]), "den": float(MT.DEN_UNIT), "sse": MT.sse_channels(X.to_phys(o["analysis"], mean, std), yp, latw64).cpu().numpy().tolist()})
    loader._iterator._shutdown_workers() if hasattr(loader, "_iterator") and loader._iterator is not None else None
    np.savez_compressed(out / "d1_sums_fit192.npz", bg=bg, s42=sums[42], s43=sums[43])
    for s in (42, 43):
        with (out / f"d1_cycle_sse_fit192_A0_s{s}.jsonl").open("w") as f:
            for r in per[s]:
                f.write(json.dumps(r) + "\n")
    return {"cycles": n, "seconds": round(time.time() - t0, 1), "ids_sha": X.ids_sha(ids)}


def derive(sums: dict, bg: np.ndarray, den_mask: np.ndarray, cycles: int) -> dict:
    """Per arm × stratum × channel: bias, RMSE, BG RMSE, inc RMS, r RMS, ΔSSE, corr.  ``den_mask``: cos-lat denominator per mask × cycles."""
    out = {}
    for name, S in sums.items():
        d = den_mask[:, None]                                                              # [5,1]
        se, se2, sebg2, sinc2, sr2, sir = (S[..., k] for k in range(6))
        out[name] = {"bias": se / d, "rmse": np.sqrt(se2 / d), "rmse_bg": np.sqrt(sebg2 / d), "inc_rms": np.sqrt(sinc2 / d), "r_rms": np.sqrt(sr2 / d),
                     "sse": se2, "sse_bg": sebg2, "d_sse": se2 - sebg2, "corr": np.where(sinc2 * sr2 > 0, sir / np.sqrt(np.maximum(sinc2 * sr2, 1e-300)), np.nan), "s_incr": sir}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--pace", type=float, default=50.0); ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--reuse-2021", action="store_true", help="reuse a COMPLETE 2021 pass whose baseline replay passed (deterministic kernels: bitwise reproducible); no re-forward")
    a = ap.parse_args(); R.ensure_run_root(); out = X.out_dir(); t_all = time.time()
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    R.check_gpu_budget("D1", planned_gpu_seconds=1800)
    dev_info = X.gpu_guard(); device = torch.device("cuda:0")
    need = (out / "d1_sums_2021.npz", out / "baseline_replay.json", *[out / f"d1_cycle_sse_{n}.jsonl" for n in ("A0_s42", "A0_s43", "oldA_s42", "oldA_s43")])
    if a.reuse_2021 and all(p.exists() for p in need) and json.loads((out / "baseline_replay.json").read_text()).get("ok"):
        rp = json.loads((out / "baseline_replay.json").read_text()); r21 = {"seconds": 0.0, "cycles": rp["cycles"], "den": rp["den"], "sign_pos": {s: 0 for s in (42, 43)}, "reused": True}
        print("REUSE 2021 pass (baseline replay ok)", flush=True)
    else:
        r21 = run_2021(device, dev_info, a.workers, a.pace, out)
        R.ledger_add("inference", phase="D1", stage="D1-2021", gpu_seconds=r21["seconds"], device=dev_info["uuid"], arms=["A0_s42", "A0_s43", "oldA_s42", "oldA_s43", "BG"], pace_MiB_s=a.pace, workers=a.workers)
    rf = run_fit192(device, a.workers, a.pace, out)
    R.ledger_add("inference", phase="D1", stage="D1-fit192", gpu_seconds=rf["seconds"], device=dev_info["uuid"], pace_MiB_s=a.pace, workers=a.workers)
    # ---- derive
    stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]; m = ST.StaticFields().strata()   # numpy masks (X.masks caches device tensors)
    den_mask = np.array([MT.DEN_UNIT] + [MT.den_of_mask(m[k]) for k in STRATA[1:]]) * r21["cycles"]
    z = np.load(out / "d1_sums_2021.npz"); sums21 = {k: z[k] for k in z.files if k != "bg"}; D = derive(sums21, z["bg"], den_mask, r21["cycles"])
    zf = np.load(out / "d1_sums_fit192.npz"); den_f = np.array([MT.DEN_UNIT] + [MT.den_of_mask(m[k]) for k in STRATA[1:]]) * rf["cycles"]
    Df = derive({"A0_s42": zf["s42"], "A0_s43": zf["s43"]}, zf["bg"], den_f, rf["cycles"])
    i2 = X.IDX["2t"]; diag = {"generated": R.timestamp(), "git_head": R.git_head(), "device": dev_info, "cycles_2021": r21["cycles"], "cycles_fit192": rf["cycles"], "fit192_ids_sha": rf["ids_sha"],
                              "strata": list(STRATA), "stats": list(STATS), "denominators_2021": dict(zip(STRATA, den_mask.tolist())), "seeds": {}}
    # 2t per stratum for A0 / old-A / BG, both seeds; land share of the excess T2M SSE vs old-A; required land RMSE if the ocean were unchanged
    attr_rows = []; t2m_rows = []
    for s in (42, 43):
        a0, oa = D[f"A0_s{s}"], D[f"oldA_s{s}"]; b = D["BG"] if "BG" in D else derive({"BG": z["bg"]}, z["bg"], den_mask, r21["cycles"])["BG"]
        seed_rec = {"2t": {}, "z_levels": {}, "w_1000": {}, "channels_82": {}}
        for k, st_name in enumerate(STRATA):
            for arm, Dd in (("A0", a0), ("oldA", oa), ("BG", b)):
                t2m_rows.append({"seed": s, "stratum": st_name, "arm": arm, "n_cycles": r21["cycles"], "den": den_mask[k], "bias_K": float(Dd["bias"][k, i2]), "rmse_K": float(Dd["rmse"][k, i2]), "rmse_bg_K": float(Dd["rmse_bg"][k, i2]),
                                 "inc_rms_K": float(Dd["inc_rms"][k, i2]), "r_rms_K": float(Dd["r_rms"][k, i2]), "d_sse": float(Dd["d_sse"][k, i2]), "corr": float(Dd["corr"][k, i2]), "s_incr": float(Dd["s_incr"][k, i2])})
            seed_rec["2t"][st_name] = {arm: {kk: float(Dd[kk][k, i2]) for kk in ("bias", "rmse", "rmse_bg", "inc_rms", "r_rms", "d_sse", "corr")} for arm, Dd in (("A0", a0), ("oldA", oa), ("BG", b))}
        # time subsets (seasons / phases) from the per-cycle records
        rec_a0 = EV.read_jsonl(out / "d1_cycle_sse_A0_s42.jsonl") if s == 42 else EV.read_jsonl(out / "d1_cycle_sse_A0_s43.jsonl"); rec_oa = EV.read_jsonl(out / f"d1_cycle_sse_oldA_s{s}.jsonl")
        for season, months in SEASONS.items():
            for arm, rr in (("A0", rec_a0), ("oldA", rec_oa)):
                sub = [r for r in rr if r["month"] in months]; s_, n_ = EV.pooled(sub); seed_rec["2t"].setdefault(season, {})[arm] = {"rmse": EV.rmse(s_, MT.DEN_UNIT * n_, sd, "2t"), "n": n_}
        for h in (0, 6, 12, 18):
            for arm, rr in (("A0", rec_a0), ("oldA", rec_oa)):
                sub = [r for r in rr if r["hour"] == h]; s_, n_ = EV.pooled(sub); seed_rec["2t"].setdefault(f"phase_{h:02d}Z", {})[arm] = {"rmse": EV.rmse(s_, MT.DEN_UNIT * n_, sd, "2t"), "n": n_}
        # land share of the excess (A0 − old-A) T2M SSE and the required land RMSE at the hard cap with the ocean unchanged
        e_land = a0["sse"][1, i2] - oa["sse"][1, i2]; e_ocean = a0["sse"][2, i2] - oa["sse"][2, i2]; e_glob = a0["sse"][0, i2] - oa["sse"][0, i2]
        land_den, ocean_den, glob_den = den_mask[1], den_mask[2], den_mask[0]
        cap = X.T2M_HARD_CAP[s]; sse_ocean_a0 = a0["sse"][2, i2]
        land_rmse_needed = math.sqrt(max(cap ** 2 * glob_den - sse_ocean_a0, 0.0) / land_den)
        seed_rec["t2m_excess_attribution"] = {"excess_sse_A0_minus_oldA": e_glob, "land": e_land, "ocean": e_ocean, "land_share": e_land / e_glob if e_glob != 0 else None, "ocean_share": e_ocean / e_glob if e_glob != 0 else None,
                                              "sum_check": abs(e_land + e_ocean - e_glob) < 1e-6 * max(1, abs(e_glob)), "land_rmse_A0": float(a0["rmse"][1, i2]), "land_rmse_needed_if_ocean_unchanged": land_rmse_needed, "hard_cap": cap,
                                              "a0_global_rmse": float(a0["rmse"][0, i2]), "oldA_global_rmse": float(oa["rmse"][0, i2]), "sign_agreement_rate_2t_A0": (r21["sign_pos"][s] / r21["cycles"]) if not r21.get("reused") else None}
        # z levels (13) and w_1000: A0 vs old-A degradation
        for c in [f"z_{p}" for p in C.PRESSURES] + ["w_1000"]:
            i = X.IDX[c]; seed_rec["z_levels" if c.startswith("z_") else "w_1000"][c] = {"a0_rmse": float(a0["rmse"][0, i]), "oldA_rmse": float(oa["rmse"][0, i]), "bg_rmse": float(b["rmse_bg"][0, i]), "degradation_pct": 100 * (a0["rmse"][0, i] - oa["rmse"][0, i]) / oa["rmse"][0, i],
                                                                                         "corr_a0": float(a0["corr"][0, i]), "corr_oldA": float(oa["corr"][0, i]), "inc_rms_a0": float(a0["inc_rms"][0, i]), "inc_rms_oldA": float(oa["inc_rms"][0, i])}
        for c in C.CHANNELS_SHORT:
            i = X.IDX[c]; seed_rec["channels_82"][c] = {"a0_rmse": float(a0["rmse"][0, i]), "oldA_rmse": float(oa["rmse"][0, i]), "bg_rmse": float(b["rmse_bg"][0, i]), "degradation_vs_oldA_pct": 100 * (a0["rmse"][0, i] - oa["rmse"][0, i]) / oa["rmse"][0, i], "gain_vs_bg_pct": 100 * (b["rmse_bg"][0, i] - a0["rmse"][0, i]) / b["rmse_bg"][0, i]}
        # train-side (fit-192) vs 2021 for 2t: residual / increment scale and correlation (global + land / ocean)
        a0f = Df[f"A0_s{s}"]; seed_rec["train_vs_val_2t"] = {}
        for k, st_name in enumerate(STRATA):
            seed_rec["train_vs_val_2t"][st_name] = {"train_r_rms_K": float(a0f["r_rms"][k, i2]), "val_r_rms_K": float(a0["r_rms"][k, i2]), "train_inc_rms_K": float(a0f["inc_rms"][k, i2]), "val_inc_rms_K": float(a0["inc_rms"][k, i2]),
                                                     "train_corr": float(a0f["corr"][k, i2]), "val_corr": float(a0["corr"][k, i2]), "train_rmse_K": float(a0f["rmse"][k, i2]), "val_rmse_K": float(a0["rmse"][k, i2]), "train_bias_K": float(a0f["bias"][k, i2]), "val_bias_K": float(a0["bias"][k, i2])}
        diag["seeds"][str(s)] = seed_rec
    pd.DataFrame(t2m_rows).to_csv(out / "strata_attribution.csv", index=False)
    # ---- loss coefficients: w_c, σ_c, w_c/σ_c², group, within-group share, error-contribution share of score² for BG / old-A / A0 (s42)
    coef = []
    sse_bg = z["bg"][0, :, 1]; sse_a0 = sums21["A0_s42"][0, :, 1]; sse_oa = sums21["oldA_s42"][0, :, 1]
    mse_n_bg, mse_n_a0, mse_n_oa = sse_bg / den_mask[0] / sd ** 2, sse_a0 / den_mask[0] / sd ** 2, sse_oa / den_mask[0] / sd ** 2
    def group_members(i: int) -> list[int]:                                                 # the frozen 10 groups: 4 surface singletons + 6 variables × 13 levels
        return [i] if i < 4 else [4 + (i - 4) // 13 * 13 + k for k in range(13)]
    for i, c in enumerate(C.CHANNELS_SHORT):
        grp = C.SURFACE_ORDER[i] if i < 4 else C.LEVEL_ORDER[(i - 4) // 13]; gm = group_members(i)
        coef.append({"channel": c, "unit": C.CHANNEL_UNITS[c], "group": grp, "sigma": float(sd[i]), "w_c": float(w[i]), "w_over_sigma2": float(w[i] / sd[i] ** 2), "w_over_sigma2_rel_group": float((w[i] / sd[i] ** 2) / sum(w[j] / sd[j] ** 2 for j in gm)),
                     "w_rel_group": float(w[i] / sum(w[j] for j in gm)),
                     "bg_mse_norm": float(mse_n_bg[i]), "oldA_mse_norm_s42": float(mse_n_oa[i]), "A0_mse_norm_s42": float(mse_n_a0[i]), "contrib_share_bg": float(w[i] * mse_n_bg[i] / (w * mse_n_bg).sum()), "contrib_share_oldA_s42": float(w[i] * mse_n_oa[i] / (w * mse_n_oa).sum()), "contrib_share_A0_s42": float(w[i] * mse_n_a0[i] / (w * mse_n_a0).sum()),
                     "oldA_bg_rmse_norm": float(math.sqrt(mse_n_oa[i])), "a0_bg_rmse_norm": float(math.sqrt(mse_n_a0[i]))})
    pd.DataFrame(coef).to_csv(out / "loss_coefficients.csv", index=False)
    # ---- era scale comparison (indicative only): normalised background MSE per channel-group under each era's own σ
    old_ls = json.loads((C.ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text()); lw_dec = json.loads((C.RUN_DIR / "stats/loss_weights.json").read_text())
    era = []
    for i, c in enumerate(C.CHANNELS_SHORT):
        era.append({"channel": c, "bg_mse_norm_2018_2020_oldsigma": float(old_ls["training_normalized_background_mse"][i]), "bg_mse_norm_2008_2017_decade_sigma": float(lw_dec["normalized_background_mse"][i]), "bg_mse_norm_2021_decade_sigma": float(mse_n_bg[i]),
                    "bg_rmse_2021": float(math.sqrt(sse_bg[i] / den_mask[0])), "note": "2018–2020 under the OLD σ (old loss statistics, published); 2008–2017 and 2021 under the decade σ; indicative only — different normalisations / eras; no 2018–2020 field value read"})
    pd.DataFrame(era).to_csv(out / "era_scale_comparison.csv", index=False)
    diag["confounders"] = ["old-A was trained on 2018–2020 with the da_09 normalisation / loss weights; A0 on 2008–2017 with the decade normalisation / equal-group weights — different eras, scales and training calendars",
                           "A0 used EMA + warmup/cosine over 73,060 updates without early stop (best at the last step); old-A used the Phase-1A 30-epoch recipe", "2021 was reused for development selection in Phase 1A and R1a",
                           "correlations between increment and residual are diagnostic associations, not causal attribution of the T2M / z degradation"]
    diag["gpu_hours_D1"] = round((r21["seconds"] + rf["seconds"]) / 3600, 4); diag["wall_s"] = round(time.time() - t_all, 1)
    R.atomic_json(out / "diagnosis.json", diag)
    R.set_state("R1A4_D1_DONE", gpu_hours_D1=diag["gpu_hours_D1"])
    print(json.dumps({"D1": "done", "gpu_hours": diag["gpu_hours_D1"], "wall_s": diag["wall_s"], "t2m_excess_s42": diag["seeds"]["42"]["t2m_excess_attribution"], "z_s42": {c: round(v["degradation_pct"], 2) for c, v in diag["seeds"]["42"]["z_levels"].items()}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
