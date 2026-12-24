#!/usr/bin/env python3
"""Research V2 · R1a.4 · D2 — frozen A0 + three residual scales (recipe A0-CAL, plan §3).

    CUDA_VISIBLE_DEVICES=3 OFFGRID_DA_RESEARCH_V2_RUN_ID=<run> .venv/bin/python scripts/research_v2_r1a4_calibrate.py --seed 42 [--workers 4] [--pace 50]

Order (plan §3.2): (1) fit α on the fixed 960 training cycles (2008–2017, days 5 / 20, 00/06/12/18Z) → scale_s{seed}.json with its SHA
LOCKED; (2) only then the full 2021 check: the same frozen A0 forward yields the A0 and the new output; physical float32 transform,
float64 SSE; bitwise identity tests (α = 1 → all 82 channels; candidate → the 76 non-target channels; norm and physical; reload from the
scale file); audit of the predicted SSE change C − 2αB + α²A against the real output; (3) the unchanged R1a §7 single-seed gate + the
R1a.4 target-layer and identity requirements → d2_decision_s{seed}.json.  No 2021 sample enters the fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def reaudit_rows(alphas: dict, audit: dict, strat_acc: dict, sse_c, sse_a0, w, sd) -> list[dict]:
    """Audit (normalised units everywhere): SSE_after(α) = C − 2αB + α²A, SSE_after(1) = C − 2B + A → predicted change = (α²−1)A − 2(α−1)B;
    the actual change is taken from the REAL float32 outputs (physical SSE ÷ σ_c²; the z group weighted by the frozen w_c like its A/B/C)."""
    i2 = X.IDX["2t"]; iz = [X.IDX[c] for c in X.TARGET_Z]; rows = []
    for g_, al in alphas.items():
        A_, B_, C_ = audit[g_]["A"], audit[g_]["B"], audit[g_]["C"]; pred = (al ** 2 - 1) * A_ - 2 * (al - 1) * B_
        if g_ == "2t_land":
            act = float((strat_acc["land"]["sse"][i2] - strat_acc["land"]["sse_a0"][i2]) / sd[i2] ** 2)
        elif g_ == "2t_ocean":
            act = float((strat_acc["ocean"]["sse"][i2] - strat_acc["ocean"]["sse_a0"][i2]) / sd[i2] ** 2)
        else:
            act = float(sum(w[c] * (sse_c[c] - sse_a0[c]) / sd[c] ** 2 for c in iz))
        rows.append({"group": g_, "alpha": al, "A": A_, "B": B_, "C": C_, "sse_after_pred": C_ - 2 * al * B_ + al ** 2 * A_, "sse_after_alpha1_pred": C_ - 2 * B_ + A_,
                     "pred_change_normalised": pred, "actual_change_from_real_output_normalised": act, "abs_diff": abs(pred - act), "rel_diff_vs_abs_change": (abs(pred - act) / abs(act)) if act != 0 else None})
    return rows


def loader_of(ds, workers: int):
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=RL.collate, pin_memory=True, worker_init_fn=RL.worker_init_fn,
                      **({"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4} if workers else {}))


def shutdown(loader):
    if hasattr(loader, "_iterator") and loader._iterator is not None:
        loader._iterator._shutdown_workers()


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True, choices=(42, 43)); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--pace", type=float, default=50.0)
    ap.add_argument("--reaudit", action="store_true", help="recompute the audit of C−2αB+α²A from the saved decision (A/B/C) and the saved per-cycle npz; no forward")
    a = ap.parse_args(); R.ensure_run_root(); out = X.out_dir(); s = a.seed; t_all = time.time()
    if a.reaudit:
        dec = json.loads((out / f"d2_decision_s{s}.json").read_text()); stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]; strata = ST.StaticFields().strata()
        z = np.load(out / f"d2_cycle_sse_s{s}.npz"); per = EV.read_jsonl(out / f"d2_cycle_sse_s{s}.jsonl"); i2 = X.IDX["2t"]; iz = [X.IDX[c] for c in X.TARGET_Z]
        sse_c, sse_a0 = z["sse_candidate"].sum(0), z["sse_a0"].sum(0); strat_acc = {k: {"sse": np.asarray([p["strata"][k]["sse"] for p in per]).sum(0), "sse_a0": np.asarray([p["strata"][k]["sse_a0"] for p in per]).sum(0)} for k in strata}
        rec = {"alphas": dec["alphas"]}; audit = {r_["group"]: r_ for r_ in dec["audit"]}; rows = reaudit_rows(rec["alphas"], audit, strat_acc, sse_c, sse_a0, w, sd)
        pd.DataFrame(rows).to_csv(out / f"d2_audit_s{s}.csv", index=False); dec["audit"] = rows; dec["audit_note"] = "normalised units; predicted change (α²−1)A − 2(α−1)B vs the real float32 outputs (physical SSE ÷ σ²; z group × w_c)"
        R.atomic_json(out / f"d2_decision_s{s}.json", dec); print(json.dumps(rows, indent=1)); return 0
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    R.check_gpu_budget("D2", planned_gpu_seconds=2400)
    dev = X.gpu_guard(); device = torch.device("cuda:0"); stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]
    mean = torch.as_tensor(sd * 0 + stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(sd, dtype=torch.float32, device=device)[:, None, None]
    base, info = X.load_a0_ema(s, device); g = X.static_tensor(device); latw = MT.lat_weights(device); strata = ST.StaticFields().strata()
    train, val = X.datasets(workers=a.workers, pace_mib_s=a.pace, train_ids=X.calibration_ids())
    # ---- (1) fit on the 960 training cycles only
    ids = X.calibration_ids(); ids_sha = X.ids_sha(ids); t0 = time.time()
    if not (out / "calibration_fit_ids.csv").exists():
        pd.DataFrame({"sample_id": ids, "year": [int(i[:4]) for i in ids], "month": [int(i[4:6]) for i in ids], "day": [int(i[6:8]) for i in ids], "hour": [int(i[9:11]) for i in ids]}).to_csv(out / "calibration_fit_ids.csv", index=False)
    scale_p = out / f"scale_s{s}.json"
    if scale_p.exists():
        rec = X.load_scale(scale_p, s); cs = None; print(f"scale_s{s}.json exists — SHA {R.sha256_file(scale_p)} (reused, fit skipped)", flush=True)
    else:
        cs = X.CalSums(w, device); n = 0
        with torch.inference_mode():
            for batch in loader_of(train, a.workers):
                x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
                d = X.a0_forward(base, x, g)["inc_norm"]; r = y - x
                cs.add(d, r); n += 1
                if n % 160 == 0:
                    print(f"fit {n}/{len(train)} {time.time() - t0:.0f}s", flush=True)
        fit_s = time.time() - t0
        alphas = cs.alphas()
        fit_info = {"n_cycles": n, "ids_sha256": ids_sha, "first": ids[0], "last": ids[-1], "seconds": round(fit_s, 1), "gpu": dev["uuid"], "weights": "cos-lat; shared z group × frozen w_c", "domain": "signed decade-normalised increment d = inc_norm, residual r = y_norm − xb_norm (σ cancels in B/A)"}
        rec = X.scale_record(s, alphas, fit_info); R.atomic_json(scale_p, rec)
        pd.DataFrame([{"group": g_, **{k: v for k, v in alphas[g_].items()}} for g_ in X.GROUPS_CAL]).to_csv(out / f"calibration_sums_s{s}.csv", index=False)
        R.ledger_add("inference", phase="D2", stage="D2-fit", seed=s, gpu_seconds=fit_s, device=dev["uuid"], n_cycles=n, alphas=rec["alphas"], pace_MiB_s=a.pace)
    scale_sha = R.sha256_file(scale_p); print(f"SCALE LOCKED s{s}: sha256 {scale_sha} alphas {rec['alphas']}", flush=True)
    alphas = {g_: {"alpha": rec["alphas"][g_]} for g_ in X.GROUPS_CAL}
    cal = X.A0Cal(base, alphas, device)
    # ---- (2) identity tests (real validation batches): α = 1 → all 82 bitwise; candidate → 76 non-target bitwise (norm + physical); reload
    vloader = loader_of(val, a.workers); nt = [X.IDX[c] for c in X.NON_TARGETS]
    one = {g_: {"alpha": 1.0} for g_ in X.GROUPS_CAL}; cal1 = X.A0Cal(base, one, device)
    cal_reload = X.A0Cal(X.load_a0_ema(s, device)[0], {g_: {"alpha": X.load_scale(scale_p, s)["alphas"][g_]} for g_ in X.GROUPS_CAL}, device)
    ident = {"alpha1_all82_bitwise": True, "cand_76_bitwise_norm": True, "cand_76_bitwise_phys": True, "reload_bitwise_all82": True, "batches": 0}
    # ---- full 2021 check: same A0 forward → A0 and new outputs; physical float32; float64 SSE + strata; per-cycle records
    per = []; sse_c = np.zeros(82); sse_a0 = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; t1 = time.time(); sign_pos = 0
    strat_acc = {k: {"sse": np.zeros(82), "sse_bg": np.zeros(82), "sse_a0": np.zeros(82), "den": MT.den_of_mask(v, latw)} for k, v in strata.items()}
    strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    audit = {g_: {"A": 0.0, "B": 0.0, "C": 0.0} for g_ in X.GROUPS_CAL}                       # 2021 sums for the audit of C − 2αB + α²A (per target channel / group)
    m = X.masks(device); i2 = X.IDX["2t"]; iz = [X.IDX[c] for c in X.TARGET_Z]
    with torch.inference_mode():
        for batch in vloader:
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); g1 = g.expand(1, -1, -1, -1)
            o = cal(x, g1); ref = X.a0_forward(base, x, g)
            if ident["batches"] < 16:
                o1 = cal1(x, g1); orl = cal_reload(x, g1)
                ident["alpha1_all82_bitwise"] &= bool(torch.equal(o1["inc_norm"], ref["inc_norm"]) and torch.equal(o1["analysis_norm"], ref["analysis_norm"]))
                ident["cand_76_bitwise_norm"] &= bool(torch.equal(o["inc_norm"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(o["analysis_norm"][:, nt], ref["analysis_norm"][:, nt]))
                xp = X.to_phys(o["analysis_norm"], mean, std); xp0 = X.to_phys(ref["analysis_norm"], mean, std)
                ident["cand_76_bitwise_phys"] &= bool(torch.equal(xp[:, nt], xp0[:, nt]))
                ident["reload_bitwise_all82"] &= bool(torch.equal(orl["inc_norm"], o["inc_norm"]) and torch.equal(orl["analysis_norm"], o["analysis_norm"]))
                ident["batches"] += 1
            xp = X.to_phys(x, mean, std); yp = X.to_phys(y, mean, std); pp = X.to_phys(o["analysis_norm"], mean, std); pp0 = X.to_phys(o["analysis_norm_a0"], mean, std)
            s_c = MT.sse_channels(pp, yp, latw).cpu().numpy(); s_0 = MT.sse_channels(pp0, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
            sse_c += s_c; sse_a0 += s_0; sse_bg += s_b; den += float(MT.DEN_UNIT); n += 1
            rec_ = {"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": float(MT.DEN_UNIT), "sse": s_c.tolist(), "sse_a0": s_0.tolist(), "sse_bg": s_b.tolist(), "strata": {}}
            for k, mk in strat_t.items():
                e = MT.sse_masked(pp, yp, mk, latw).cpu().numpy(); e0 = MT.sse_masked(pp0, yp, mk, latw).cpu().numpy(); b_ = MT.sse_masked(xp, yp, mk, latw).cpu().numpy()
                strat_acc[k]["sse"] += e; strat_acc[k]["sse_a0"] += e0; strat_acc[k]["sse_bg"] += b_; rec_["strata"][k] = {"sse": e.tolist(), "sse_a0": e0.tolist(), "sse_bg": b_.tolist()}
            per.append(rec_)
            d = o["inc_norm_a0"][0].double(); r = (y - x)[0].double(); lat = latw[0, 0, :, 0].double()[:, None]
            for g_, mk in (("2t_land", m["land"]), ("2t_ocean", m["ocean"])):
                ww = lat * mk.double(); audit[g_]["A"] += float((ww * d[i2] ** 2).sum()); audit[g_]["B"] += float((ww * d[i2] * r[i2]).sum()); audit[g_]["C"] += float((ww * r[i2] ** 2).sum())
            wz = lat * torch.as_tensor(w[iz], dtype=torch.float64, device=device)[:, None, None]
            audit["z_100_300"]["A"] += float((wz * d[iz] ** 2).sum()); audit["z_100_300"]["B"] += float((wz * d[iz] * r[iz]).sum()); audit["z_100_300"]["C"] += float((wz * r[iz] ** 2).sum())
            sign_pos += int(float((lat * d[i2] * r[i2]).sum()) > 0)
            if n % 200 == 0:
                print(f"2021 {n}/{len(val)} {time.time() - t1:.0f}s", flush=True)
    shutdown(vloader)
    val_s = time.time() - t1
    R.ledger_add("inference", phase="D2", stage="D2-2021-check", seed=s, gpu_seconds=val_s, device=dev["uuid"], n_cycles=n, pace_MiB_s=a.pace)
    # audit: predicted vs actual SSE change per group (2021), from the real outputs
    audit_rows = reaudit_rows(rec["alphas"], audit, strat_acc, sse_c, sse_a0, w, sd)
    pd.DataFrame(audit_rows).to_csv(out / f"d2_audit_s{s}.csv", index=False)
    np.savez_compressed(out / f"d2_cycle_sse_s{s}.npz", sample_id=np.array([p_["sample_id"] for p_ in per]), hour=np.array([p_["hour"] for p_ in per]), month=np.array([p_["month"] for p_ in per]), den=np.array([p_["den"] for p_ in per]),
                         sse_candidate=np.array([p_["sse"] for p_ in per]), sse_a0=np.array([p_["sse_a0"] for p_ in per]), sse_bg=np.array([p_["sse_bg"] for p_ in per]))
    with (out / f"d2_cycle_sse_s{s}.jsonl").open("w") as f:
        for p_ in per:
            f.write(json.dumps(p_) + "\n")
    # ---- (3) decision: unchanged R1a §7 single-seed gate + R1a.4 requirements (identity, target layers)
    ident_ok = bool(ident["alpha1_all82_bitwise"] and ident["cand_76_bitwise_norm"] and ident["cand_76_bitwise_phys"] and ident["reload_bitwise_all82"])
    score_c = MT.score_from_sse(sse_c, den, w, sd); score_a0 = MT.score_from_sse(sse_a0, den, w, sd)
    dec = X.single_seed_decision(per, [{"step": 73060, "label": "d2_2021", "score": score_c, "score_raw": score_c, "score_bg": MT.score_from_sse(sse_bg, den, w, sd), "fit192_score": None, "fit192_score_raw": None, "t2m_rmse": float(np.sqrt(sse_c[i2] / den)), "lr": None}], s, "A0-CAL", stats, ident_ok,
                                 stability_note="not iteratively trained")
    sums_df = pd.read_csv(out / f"calibration_sums_s{s}.csv"); unclipped = {r_["group"]: (None if pd.isna(r_["alpha_unclipped"]) else float(r_["alpha_unclipped"])) for _, r_ in sums_df.iterrows()}
    dec.update({"identity_tests": ident, "identity_ok": ident_ok, "scale_sha256": scale_sha, "alphas": rec["alphas"], "alphas_unclipped": unclipped, "fit_sums": sums_df.to_dict("records"),
                "score_a0_replayed": score_a0, "audit": audit_rows, "sign_agreement_rate_2t_A0_2021": sign_pos / n, "cycles": n, "den": den, "seconds": {"fit": (rec["fit"] or {}).get("seconds"), "check_2021": round(val_s, 1)},
                "gpu_hours_this_process": round(((rec["fit"] or {}).get("seconds") or 0) + val_s, 1) / 3600, "device": dev, "git_head": R.git_head(), "at": R.timestamp(), "wall_s": round(time.time() - t_all, 1)})
    R.atomic_json(out / f"d2_decision_s{s}.json", dec)
    R.set_state("R1A4_D2_S42" if s == 42 else "R1A4_D2_DONE", d2_s=s, verdict=dec["verdict"], scale_sha256=scale_sha)
    print(json.dumps({"seed": s, "verdict": dec["verdict"], "hard_failures": dec["hard_failures"], "manual_review_flags": dec["manual_review_flags"], "alphas": rec["alphas"], "alphas_unclipped": dec["alphas_unclipped"], "score": dec["score"], "score_a0": dec["score_a0"], "score_old_a": dec["score_old_a"],
                      "t2m": dec["t2m"], "target_z": {k: dec["target_layer_review"][k] for k in ("z_group_degradation_pct", "z_group_flag", "z_adjacent_flag", "target_resolved", "w_1000_degradation_pct")}, "identity": ident, "audit": audit_rows, "sign_rate": sign_pos / n}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
