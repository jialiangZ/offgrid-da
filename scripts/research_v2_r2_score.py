#!/usr/bin/env python3
"""Research V2 · R2 scoring process (pinned GPU 2/3): reads saved 1.5° fields + ERA5(t)/ERA5(t+6) target only through
R2Binding("r2_eval_target"), computes float64 cos-lat pooled SSE per channel, true per-point WS10 speed-modulus SSE
(two independent calculation paths), strata SSE, field-noise / control E-v2 checks, D(B)/delta fidelity and the
archived-xb lead0 reconciliation against the frozen S43 full scoring records.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import compare as CMP  # noqa: E402
from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV  # noqa: E402

ARMS = R2.ARMS
CONTROL_ARMS = ("BG_zero", "BG_restart")


def load_grid_f32(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        if not {"surface", "level", "latitude", "longitude", "pressure_hpa"} <= set(z.files):
            raise B2.ContentError(f"{path}: not a state15 npz")
        s, l = z["surface"], z["level"]
        if s.shape != (4, 1, 121, 240) or l.shape != (6, 13, 121, 240) or str(s.dtype) != "float32":
            raise B2.ContentError(f"{path}: shape/dtype contract failed")
        a = np.concatenate([s[:, 0], l.reshape(78, 121, 240)]).astype(np.float32)
        meta = {"lat": np.array(z["latitude"]), "lon": np.array(z["longitude"]), "pressure": np.array(z["pressure_hpa"])}
    if not (np.array_equal(meta["lat"], np.linspace(90, -90, 121)) and np.array_equal(meta["lon"], np.arange(240) * 1.5)
            and meta["pressure"].tolist() == C.PRESSURES):
        raise B2.ContentError(f"{path}: grid coordinates differ")
    if not np.isfinite(a).all():
        raise B2.ContentError(f"{path}: non-finite field")
    return a, meta


def load_bg_bytes(data: bytes) -> np.ndarray:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float32)
    if bg.shape != (82, 121, 240) or not np.isfinite(bg).all():
        raise B2.ContentError("archived background malformed")
    return bg


def _cond_record(ctx: dict, *, sid: str, valid_utc: str, seed: int, arm: str, rep: int, lead: str, role: str,
                 sse: np.ndarray, ws1: float, ws2: float, strata: dict, src_file: str, src_sha: str, target_valid: str,
                 neigh: dict | None = None, ws_strata: dict | None = None) -> dict:
    rec = {
        "schema": "research_v2_r2.score_record/1", "cycle": sid, "sample_id": sid, "valid_utc": valid_utc, "seed": int(seed), "arm": arm,
        "replicate": int(rep), "lead": lead, "role": role, "den": float(MT.DEN_UNIT), "sse": np.asarray(sse, dtype=np.float64).tolist(),
        "sse_extra": {"ws10": float(ws1), "ws10_path2": float(ws2)},
        "strata": {k: {"sse": np.asarray(v, dtype=np.float64).tolist(), "ws10_sse": float((ws_strata or {}).get(k, float("nan")))} for k, v in strata.items()},
        "phase": int(ctx["hour"]), "valid_phase": int(pd.Timestamp(valid_utc.replace("Z", "")).hour),
        "season": ctx["season"], "month": int(ctx["month"]), "cluster": int(ctx["cluster"]),
        "status": ctx["status"], "acars_status": ctx["status"].get("aircraft", "?"),
        "source_file": src_file, "source_sha256": src_sha, "target_valid_utc": target_valid,
    }
    if neigh is not None:
        rec["neigh"] = neigh
    return rec


def _mechanism_rows(fields: dict[str, np.ndarray], lead: str, seed: int, cycle: str) -> list[dict]:
    w = (MT.LAT_W[:, None].astype(np.float64))[None, :, :]
    def rms(a: np.ndarray, b: np.ndarray):
        d = (a.astype(np.float64) - b.astype(np.float64))
        return np.sqrt((d * d * w).sum((1, 2)) / MT.DEN_UNIT)
    def wdot(a, b):
        return (a.astype(np.float64) * b.astype(np.float64) * w).sum((1, 2))
    bg, nc, mt, rl = fields["BG"], fields["NC"], fields["META"], fields["REAL"]
    r_nc = rms(nc, bg); r_mt = rms(mt, bg); r_rl = rms(rl, bg)
    r_rn = rms(rl, nc); r_mn = rms(mt, nc)
    a_rn = rl.astype(np.float64) - nc.astype(np.float64); a_mn = mt.astype(np.float64) - nc.astype(np.float64)
    rr = (a_rn * a_rn * w).sum((1, 2)); mm = (a_mn * a_mn * w).sum((1, 2)); rm = (a_rn * a_mn * w).sum((1, 2))
    cos = np.where((rr > 0) & (mm > 0), rm / np.sqrt(np.maximum(rr, 1e-300) * np.maximum(mm, 1e-300)), np.nan)
    ratio = np.where(mm > 0, np.sqrt(rr / np.maximum(mm, 1e-300)), np.nan)
    return [{"cycle": cycle, "lead": lead, "seed": seed, "channel": C.CHANNELS_SHORT[i], "rms_NC_BG": float(r_nc[i]), "rms_META_BG": float(r_mt[i]),
             "rms_REAL_BG": float(r_rl[i]), "rms_REAL_NC": float(r_rn[i]), "rms_META_NC": float(r_mn[i]),
             "cos_REAL_NC_vs_META_NC": (None if not np.isfinite(cos[i]) else float(cos[i])),
             "ratio_REAL_over_META_increment_rms": (None if not np.isfinite(ratio[i]) else float(ratio[i]))} for i in range(82)]


def _field_noise_rows(a: np.ndarray, b: np.ndarray, cycle: str, pair: str) -> list[dict]:
    rows = CMP.channel_stats(a.astype(np.float64), b.astype(np.float64))
    return [{"cycle": cycle, "pair": pair, **{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}} for r in rows]


def _corr_stats(x: np.ndarray, y: np.ndarray) -> dict:
    x = x.astype(np.float64).ravel(); y = y.astype(np.float64).ravel()
    sx, sy = float(x.std()), float(y.std())
    corr = float(np.corrcoef(x, y)[0, 1]) if sx > 0 and sy > 0 else None
    return {"corr": corr, "std_ratio_native_over_archived": (sx / sy if sy > 0 else None), "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
            "bias": float(np.mean(x - y)), "n": int(x.size)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", required=True, choices=("formal", "diag"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--lock", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    scope = a.scope; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R2.require_run_id()
    t_all = time.time()
    dev_info = R2.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    lock_path = Path(a.lock) if a.lock else (R2.RUN_DIR / "prereg/input_lock.json")
    lock = R2.read_json(lock_path)
    binding = B2.R2Binding("r2_eval_target", lock=lock, run_dir=R2.RUN_DIR)
    base = R2.RUN_DIR / scope
    ids = list(a.ids) if a.ids else list(R2.FIXED_IDS)
    cfg_by = {c["sample_id"]: c for c in R2.CYCLES}
    # verify frozen static/stats through the eval binding before ST objects read them
    for kind in ("static_npz", "static_manifest", "static_standardization", "state_stats", "loss_weights", "v1_freeze", "thresholds_e2"):
        binding.frozen_path_verified(kind)
    stats_d = ST.decade_stats(); static = ST.StaticFields()
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]
    std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    masks = {k: np.asarray(v, dtype=bool) for k, v in static.strata().items()}
    latw = MT.lat_weights(device); latw_np = MT.LAT_W[:, None]
    mask_t = {k: torch.as_tensor(v, device=device) for k, v in masks.items()}
    strata_den = {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in masks.items()}
    th = R2.read_json(R2.FROZEN_REF["thresholds_e2"]["path"])
    if R2.sha_file(R2.FROZEN_REF["thresholds_e2"]["path"]) != R2.FROZEN_REF["thresholds_e2"]["sha256"]:
        raise B2.ContentError("E-v2 thresholds file changed")
    CV.validate_thresholds(th)
    if th["sha256"] != R2.FROZEN_REF["thresholds_e2"]["content_sha256"]:
        raise B2.ContentError("E-v2 thresholds content sha differs from the frozen plan value")

    # ---------------------------------------------------------------- cached ERA5 openers (still time-coordinate checked per open)
    era5_handles = {}

    def open_era5(sid, kind):
        def opener(p):
            k = str(Path(p).resolve())
            if k not in era5_handles:
                import xarray as xr
                era5_handles[k] = xr.open_dataset(str(p))
            return era5_handles[k]
        ds, b = binding.open_era5(sid, kind, opener=opener)
        target = pd.Timestamp(b.extra["target_valid"])
        return ds, target

    def target_arr(ds, target):
        return RL._target_from_ds(ds, target)

    def target_tensor_frozen(targ_np: np.ndarray):
        """Frozen evaluation representation (same as S43 EvalPairs -> phys(y)): physical ERA5 -> decade normalize float32 ->
        torch float32 denormalise with the same std/mean; keeps archived lead0 SSE bitwise equal to the frozen S43 records."""
        tgn = ST.normalize(targ_np, stats_d["mean"], stats_d["std"])
        y = torch.from_numpy(np.ascontiguousarray(tgn)).to(device)[None]
        return y * std_t + mean_t

    def eval_field(field: np.ndarray, targ_t: torch.Tensor, out_name: str | None = None):
        pf = torch.from_numpy(np.ascontiguousarray(field)).to(device)[None]
        sse = MT.sse_channels(pf, targ_t, latw).cpu().numpy()
        # two independent WS10 paths
        u_p = field[MT.IDX["10u"]].astype(np.float64); v_p = field[MT.IDX["10v"]].astype(np.float64)
        u_t = targ_t[0, MT.IDX["10u"]].double().cpu().numpy(); v_t = targ_t[0, MT.IDX["10v"]].double().cpu().numpy()
        latw_grid = latw[0, 0, :, 0][:, None].expand(121, 240)
        e = torch.sqrt(pf[:, MT.IDX["10u"]].double() ** 2 + pf[:, MT.IDX["10v"]].double() ** 2) - torch.sqrt(targ_t[:, MT.IDX["10u"]].double() ** 2 + targ_t[:, MT.IDX["10v"]].double() ** 2)
        ws1 = float(((e * e) * latw_grid).sum().item())
        ws2 = float(W.speed_sse(u_p, v_p, u_t, v_t, latw_np))
        strata = {}; ws_strata = {}
        e2 = (e * e)
        for k, m in mask_t.items():
            strata[k] = MT.sse_masked(pf, targ_t, m, latw).cpu().numpy()
            ws_strata[k] = float((e2 * m.double()).sum().item())
        return sse, ws1, ws2, strata, ws_strata

    # ---------------------------------------------------------------- S43 archived lead0 reconciliation reference
    ref_records = {}; id_set = set(ids)
    for s in R2.SEEDS:
        p, sha = binding.frozen_path_verified(f"s43_jsonl_{s}")
        ref_records[s] = {}
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["sample_id"] in id_set:
                    ref_records[s][r["sample_id"]] = r
        if len(ref_records[s]) != len(ids):
            raise B2.ContentError(f"S43 records missing cycles for seed {s}: {len(ref_records[s])} vs {len(ids)}")
    anchor = {str(s): {"arms": {arm: {"n": 0, "bitwise_equal": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0} for arm in ("bg", "nc", "META_ema", "REAL_ema")},
                       "ws10": {arm: {"n": 0, "bitwise_equal": 0, "max_abs_diff": 0.0} for arm in ("bg", "nc", "META_ema", "REAL_ema")}} for s in R2.SEEDS}
    anchor_map = {("BG", 0, "bg"): "bg", ("NC", 42, "nc"): "nc", ("META", 42, "META_ema"): "META_ema", ("REAL", 42, "REAL_ema"): "REAL_ema",
                  ("NC", 43, "nc"): "nc", ("META", 43, "META_ema"): "META_ema", ("REAL", 43, "REAL_ema"): "REAL_ema"}
    CV.validate_thresholds(th)
    records = []; noise_rows = []; control_rows = []; control_checks = []; mechanism_rows = []; target_rt_max = 0.0
    regen_rows = []; mapping_rows = []; inc_rows = []; fid_summary = []
    per_cycle_summary = []; tfid = 0.0
    for ci, sid in enumerate(ids):
        if R2.stop_requested():
            raise SystemExit("STOP requested")
        cfg = cfg_by[sid]
        da_runs = {s: R2.RUN_DIR / scope / f"da/s{s}" for s in R2.SEEDS}
        aifs_dir = base / "aifs" / f"cycle_{sid}"
        # statuses from DA meta (context only; no obs values)
        meta42 = R2.read_json(da_runs[42] / f"meta_{sid}_s42.json")
        meta43 = R2.read_json(da_runs[43] / f"meta_{sid}_s43.json")
        status = meta42["source_status"]
        ctx = {"hour": cfg["hour"], "season": cfg["season"], "month": cfg["month"], "cluster": cfg["cluster"], "status": status}
        # targets (only here in the evaluation process)
        ds_t, t_t = open_era5(sid, "era5_t"); targ_t = target_arr(ds_t, t_t)
        ds_t6, t_t6 = open_era5(sid, "era5_t6"); targ_t6 = target_arr(ds_t6, t_t6)
        targ_t_t = target_tensor_frozen(targ_t); targ_t6_t = target_tensor_frozen(targ_t6)
        target_rtdiff = {"t": float((targ_t_t[0] - torch.from_numpy(np.ascontiguousarray(targ_t)).to(device)).abs().max().item()),
                         "t6": float((targ_t6_t[0] - torch.from_numpy(np.ascontiguousarray(targ_t6)).to(device)).abs().max().item())}
        target_rt_max = max(target_rt_max, target_rtdiff["t"], target_rtdiff["t6"])
        # archived background (also for BG archived lead0 and fidelity)
        bg_b = binding.bind(sid, "background"); bg_bytes = binding.read_bytes_checked(bg_b)
        xb = load_bg_bytes(bg_bytes)
        # archived lead0 fields
        archived = {}
        for s in R2.SEEDS:
            fp = da_runs[s] / f"archived_lead0_{sid}_s{s}.npz"
            exp_sha = meta42["archived_lead0_file"]["sha256"] if s == 42 else meta43["archived_lead0_file"]["sha256"]
            if R2.sha_file(fp) != exp_sha:
                raise B2.ContentError(f"archived lead0 SHA mismatch: {fp}")
            with np.load(fp, allow_pickle=False) as z:
                for k in ("NC", "META", "REAL"):
                    archived[(k, s)] = np.ascontiguousarray(z[k])
        # --- archived lead0 evaluation (BG archived follows the frozen normalized-state representation used by S43)
        xb_arch_eval = (torch.from_numpy(np.ascontiguousarray(ST.normalize(xb, stats_d["mean"], stats_d["std"]))).to(device)[None].float() * std_t + mean_t)[0].detach().cpu().numpy().astype(np.float32)
        for arm, seed, kind_key in (("BG", 0, None), ("NC", 42, "NC"), ("META", 42, "META"), ("REAL", 42, "REAL"),
                                     ("NC", 43, "NC"), ("META", 43, "META"), ("REAL", 43, "REAL")):
            field = xb_arch_eval if arm == "BG" else archived[(kind_key, seed)]
            sse, ws1, ws2, strata, ws_strata = eval_field(field, targ_t_t)
            arm_name = "BG" if arm == "BG" else f"{arm}{seed}"
            rec = _cond_record(ctx, sid=sid, valid_utc=cfg["valid_utc"], seed=seed, arm=arm_name, rep=1, lead="0_archived", role="main",
                               sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata, src_file=str((da_runs[seed] / f"archived_lead0_{sid}_s{seed}.npz").name) if seed else str(bg_b.path.name),
                               src_sha=R2.sha_file(da_runs[seed] / f"archived_lead0_{sid}_s{seed}.npz") if seed else bg_b.sha256, target_valid=cfg["valid_utc"])
            records.append(rec)
            # S43 archived-xb lead0 reproduction check
            if arm == "BG":
                seed_for_ref, ref_key = 42, "bg"
            else:
                seed_for_ref = seed; ref_key = {"NC": "nc", "META": "META_ema", "REAL": "REAL_ema"}[arm]
            rr = ref_records[seed_for_ref][sid]
            ref_sse = np.asarray(rr["sse"][ref_key], dtype=np.float64); diff = np.abs(sse - ref_sse)
            st_a = anchor[str(seed_for_ref)]["arms"][ref_key]; st_a["n"] += 1
            st_a["bitwise_equal"] += int(np.array_equal(sse, ref_sse)); st_a["max_abs_diff"] = max(st_a["max_abs_diff"], float(diff.max()))
            denom = np.maximum(np.abs(ref_sse), 1e-300); st_a["max_rel_diff"] = max(st_a["max_rel_diff"], float((diff / denom).max()))
            if "ws10" in rr.get("sse_extra", {}):
                ref_ws = float(rr["sse_extra"]["ws10"][ref_key]); d_ws = abs(ws1 - ref_ws)
                st_w = anchor[str(seed_for_ref)]["ws10"][ref_key]; st_w["n"] += 1; st_w["bitwise_equal"] += int(ws1 == ref_ws); st_w["max_abs_diff"] = max(st_w["max_abs_diff"], float(d_ws))
        # native lead0 fields
        native = {}
        for arm_name in ARMS:
            fp = aifs_dir / f"lead0_native_{sid}_{arm_name}.npz"
            if not fp.is_file():
                raise B2.ContentError(f"missing native lead0 field: {fp}")
            field, _ = load_grid_f32(fp); native[arm_name] = field
            sse, ws1, ws2, strata, ws_strata = eval_field(field, targ_t_t)
            seed = R2.ARM_INFO[arm_name]["seed"]
            records.append(_cond_record(ctx, sid=sid, valid_utc=cfg["valid_utc"], seed=seed, arm=arm_name, rep=1, lead="0_native", role="main",
                                        sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata, src_file=str(fp.name), src_sha=R2.sha_file(fp), target_valid=cfg["valid_utc"]))
        # lead6 fields (main arms reps1/2 + controls)
        lead6 = {}
        neigh_fp = da_runs[42] / f"neigh_{sid}.npz"
        with np.load(neigh_fp, allow_pickle=False) as zn:
            neigh_mask = np.asarray(zn["any"], dtype=bool)
        neigh_t = torch.as_tensor(neigh_mask, device=device)
        for arm_name in ARMS:
            for rep in (1, 2):
                fp = aifs_dir / f"pred_lead6_{sid}_{arm_name}_r{rep}.npz"
                if not fp.is_file():
                    raise B2.ContentError(f"missing lead6 field: {fp}")
                field, _ = load_grid_f32(fp); lead6[(arm_name, rep)] = field
                sse, ws1, ws2, strata, ws_strata = eval_field(field, targ_t6_t)
                seed = R2.ARM_INFO[arm_name]["seed"]
                neigh = None
                if rep == 1:
                    pf = torch.from_numpy(np.ascontiguousarray(field)).to(device)[None]
                    e_n = torch.sqrt(pf[0, MT.IDX["10u"]].double() ** 2 + pf[0, MT.IDX["10v"]].double() ** 2) - torch.sqrt(targ_t6_t[0, MT.IDX["10u"]].double() ** 2 + targ_t6_t[0, MT.IDX["10v"]].double() ** 2)
                    neigh = {"with_sse": MT.sse_masked(pf, targ_t6_t, neigh_t, latw).cpu().numpy().tolist(),
                             "without_sse": MT.sse_masked(pf, targ_t6_t, ~neigh_t, latw).cpu().numpy().tolist(),
                             "with_ws10_sse": float(((e_n * e_n) * neigh_t.double()).sum().item()),
                             "without_ws10_sse": float(((e_n * e_n) * (~neigh_t).double()).sum().item()),
                             "mask_source": "context KNN coverage union (any source, 1000 km; positions/flags only)",
                             "cells_with_coslat": float((latw_np * neigh_mask.astype(np.float64)).sum()),
                             "cells_without_coslat": float((latw_np * (~neigh_mask).astype(np.float64)).sum())}
                records.append(_cond_record(ctx, sid=sid, valid_utc=cfg["valid_t_plus_6_utc"], seed=seed, arm=arm_name, rep=rep, lead="6", role="main",
                                            sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata, src_file=str(fp.name), src_sha=R2.sha_file(fp), target_valid=cfg["valid_t_plus_6_utc"],
                                            neigh=neigh))
        for arm_name in CONTROL_ARMS:
            fp = aifs_dir / f"pred_lead6_{sid}_{arm_name}_r1.npz"
            if not fp.is_file():
                raise B2.ContentError(f"missing control field: {fp}")
            field, _ = load_grid_f32(fp); lead6[(arm_name, 1)] = field
            sse, ws1, ws2, strata, ws_strata = eval_field(field, targ_t6_t)
            records.append(_cond_record(ctx, sid=sid, valid_utc=cfg["valid_t_plus_6_utc"], seed=0, arm=arm_name, rep=1, lead="6", role="control",
                                        sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata, src_file=str(fp.name), src_sha=R2.sha_file(fp), target_valid=cfg["valid_t_plus_6_utc"]))
        # --- field-noise (rep1 vs rep2) and control E-v2 checks
        for arm_name in ARMS:
            rows = _field_noise_rows(lead6[(arm_name, 2)], lead6[(arm_name, 1)], sid, f"{arm_name}_r2_vs_r1")
            noise_rows.extend(rows)
        for pair, a_, b_ in (("BG_r2_vs_r1", lead6[("BG", 2)], lead6[("BG", 1)]),
                             ("BG_zero_vs_BG_r1", lead6[("BG_zero", 1)], lead6[("BG", 1)]),
                             ("BG_restart_vs_BG_r1", lead6[("BG_restart", 1)], lead6[("BG", 1)])):
            rows = _field_noise_rows(a_, b_, sid, pair)
            control_rows.extend(rows)
            ex = CV.exceedances([{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")} for r in rows], th)
            control_checks.append({"cycle": sid, "pair": pair, "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]), "main": ex["main"], "alarm": ex["alarm"]})
        # --- fidelity: D(B)-xb and D(B+Udelta)-x_arch (plus increment fidelity, T2M stratified)
        dB = native["BG"]
        rows_bg = CMP.channel_stats(dB.astype(np.float64), xb.astype(np.float64))
        for r in rows_bg:
            regen_rows.append({"cycle": sid, "comparison": "D(B)-xb", **{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}})
        for arm_name in ("NC42", "NC43", "META42", "META43", "REAL42", "REAL43"):
            seed = R2.ARM_INFO[arm_name]["seed"]; kind = R2.KIND_OF_ARM[arm_name]
            nat = native[arm_name]; arch = archived[(kind, seed)]
            rows = CMP.channel_stats(nat.astype(np.float64), arch.astype(np.float64))
            for r in rows:
                mapping_rows.append({"cycle": sid, "arm": arm_name, "seed": seed, "kind": kind, **{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}})
            native_inc = nat.astype(np.float64) - dB.astype(np.float64); arch_inc = arch.astype(np.float64) - xb.astype(np.float64)
            rows_i = CMP.channel_stats(native_inc, arch_inc)
            for r in rows_i:
                inc_rows.append({"cycle": sid, "arm": arm_name, "seed": seed, "kind": kind, **{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}})
            for ch in ("2t", "10u", "10v", "msl", "t_500", "q_700"):
                i = MT.IDX[ch]; cs = _corr_stats(native_inc[i], arch_inc[i])
                fid_summary.append({"cycle": sid, "arm": arm_name, "seed": seed, "kind": kind, "channel": ch, "scope": "all", **cs})
            i2 = MT.IDX["2t"]
            for mn, msk in masks.items():
                cs = _corr_stats(native_inc[i2][msk], arch_inc[i2][msk])
                fid_summary.append({"cycle": sid, "arm": arm_name, "seed": seed, "kind": kind, "channel": "2t", "scope": mn, **cs})
        # mechanism diagnostics per lead (same physical variable; no cross-variable causal claim)
        n0 = torch.from_numpy(np.ascontiguousarray(native["BG"])).to(device)[None]
        for lead_label, targ_tt, flds in (
            ("0_archived", targ_t_t, {"BG": xb, "NC": archived[("NC", 42)], "META": archived[("META", 42)], "REAL": archived[("REAL", 42)]}),
            ("0_native", targ_t_t, {"BG": native["BG"], "NC": native["NC42"], "META": native["META42"], "REAL": native["REAL42"]}),
            ("6", targ_t6_t, {"BG": lead6[("BG", 1)], "NC": lead6[("NC42", 1)], "META": lead6[("META42", 1)], "REAL": lead6[("REAL42", 1)]}),
        ):
            mechanism_rows.extend(_mechanism_rows(flds, lead_label, 42, sid))
            if lead_label == "0_archived":
                f43 = {"BG": xb, "NC": archived[("NC", 43)], "META": archived[("META", 43)], "REAL": archived[("REAL", 43)]}
            elif lead_label == "0_native":
                f43 = {"BG": native["BG"], "NC": native["NC43"], "META": native["META43"], "REAL": native["REAL43"]}
            else:
                f43 = {"BG": lead6[("BG", 1)], "NC": lead6[("NC43", 1)], "META": lead6[("META43", 1)], "REAL": lead6[("REAL43", 1)]}
            mechanism_rows.extend(_mechanism_rows(f43, lead_label, 43, sid))
        per_cycle_summary.append({"cycle": sid, "n_records_cycle": 30, "status": status, "n_tokens": {s: int(meta42.get("n_tokens", {}).get(s, 0)) for s in ("metar", "aircraft", "drifter")}})
        del lead6, native, archived, xb, targ_t_t, targ_t6_t
        if (ci + 1) % 4 == 0:
            print(f"SCORE {ci + 1}/{len(ids)} cycle={sid} wall={time.time() - t_all:.0f}s", flush=True)
    # ---------------------------------------------------------------- outputs
    rec_path = out / "records.jsonl"
    with rec_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    def dump_csv(rows, name):
        p = out / name; pd.DataFrame(rows).to_csv(p, index=False); return str(p)
    paths = {"records": str(rec_path), "field_noise_rep": dump_csv(noise_rows, "field_noise_rep.csv"),
             "field_noise_controls": dump_csv(control_rows, "field_noise_controls.csv"),
             "fidelity_regeneration": dump_csv(regen_rows, "fidelity_regeneration_BG.csv"),
             "fidelity_mapping": dump_csv(mapping_rows, "fidelity_mapping_native_vs_archived.csv"),
             "fidelity_increment_diff": dump_csv(inc_rows, "fidelity_increment_native_vs_archived.csv"),
             "fidelity_summary": dump_csv(fid_summary, "fidelity_increment_corr_summary.csv"),
             "mechanism": dump_csv(mechanism_rows, "mechanism_by_channel.csv")}
    for k in ("field_noise_rep", "field_noise_controls", "fidelity_regeneration", "fidelity_mapping", "fidelity_increment_diff", "fidelity_summary", "mechanism"):
        paths[k + "_sha256"] = R2.sha_file(paths[k])
    # control / anchor gates
    control_ok = all(c["n_main"] == 0 for c in control_checks)
    req_anchor_arms = ("nc", "META_ema", "REAL_ema")          # plan: archived xb NC/META/REAL lead0 reconciliation (BG shared diagnostic recorded too)
    anchor_ok = all(anchor[str(s)][grp][arm]["n"] == len(ids) and anchor[str(s)][grp][arm]["bitwise_equal"] == len(ids)
                    for s in R2.SEEDS for grp in ("arms", "ws10") for arm in req_anchor_arms)
    ws_cross_max = max(abs(r["sse_extra"]["ws10"] - r["sse_extra"]["ws10_path2"]) for r in records)
    summary = {
        "schema": "research_v2_r2.score_summary/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "scope": scope, "ids": ids, "n_cycles": len(ids),
        "n_records": len(records), "records_sha256": R2.sha_file(rec_path), "den_unit": float(MT.DEN_UNIT), "strata_den": strata_den,
        "ws10_crosscheck_max_abs_diff": ws_cross_max, "ws10_crosscheck_ok": bool(ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT)),
        "target_representation": "frozen S43 normalized-decade float32 -> torch float32 denorm (same evaluation contract); raw physical ERA5 target differs by <= target_roundtrip_max_abs",
        "target_roundtrip_max_abs": target_rt_max,
        "control_gate_ok": bool(control_ok), "control_checks": [{k: c[k] for k in ("cycle", "pair", "n_main", "n_alarm")} for c in control_checks],
        "control_checks_detail": str(out / "control_checks.json"), "anchor_s43_lead0": anchor, "anchor_s43_ok": bool(anchor_ok),
        "fidelity_files": paths, "n_anchor_records_expected": len(ids), "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"],
        "lock_sha256": R2.sha_file(lock_path), "device": dev_info, "wall_seconds": round(time.time() - t_all, 1), "at": R2.timestamp(),
        "binding_audit": binding.audit, "ok": bool(control_ok and anchor_ok and ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT)),
    }
    R2.atomic_json(out / "control_checks.json", control_checks)
    R2.atomic_json(out / "anchor_s43_lead0.json", {"scope": scope, "ids": ids, "anchor_by_seed": anchor, "bitwise_all": bool(anchor_ok), "rule": "R2 archived-xb lead0 SSE (BG/NC/META/REAL, seeds 42/43) reproduced against S43 full-scoring records; each array must be bitwise equal"})
    R2.atomic_json(out / "score_summary.json", summary)
    print("SCORE_DONE", json.dumps({"scope": scope, "cycles": len(ids), "records": len(records), "control_gate_ok": control_ok, "anchor_s43_ok": anchor_ok,
                                    "ws10_cross_max": ws_cross_max, "wall_s": summary["wall_seconds"]}), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
