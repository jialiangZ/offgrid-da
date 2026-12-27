#!/usr/bin/env python3
"""Research V2 · R2-ext streaming evaluator (pinned GPU 2/3; target only through R2ExtBinding("r2ext_eval_target")).

Modes:
  cycle  — evaluate one cycle's saved trajectory fields (7 arms ×12 leads + lead0 archived/native; diagnostic adds
           same-state replicate 2 + BG zero/restart fields and per-lead E-v2 field controls) and stream records/mechanism.
  merge  — CPU merge of all per-cycle records + S43 archived lead0 bitwise anchor + completeness / record semantics gates.

Never reads observations or model/checkpoint inputs.  Future ERA5 targets are opened only after the locked protocol/lock.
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
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_ext import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_ext import anchor as AN  # noqa: E402
from offgrid_da.research_v2.r2_ext import mechanism as ME  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import compare as CMP  # noqa: E402
from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV  # noqa: E402

ARMS = RX.ARMS
CONTROL_ARMS = RX.CONTROL_ARMS


def load_grid_f32(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        if not {"surface", "level", "latitude", "longitude", "pressure_hpa"} <= set(z.files):
            raise BX.ContentError(f"{path}: not a state15 npz")
        s, l = z["surface"], z["level"]
        if s.shape != (4, 1, 121, 240) or l.shape != (6, 13, 121, 240) or str(s.dtype) != "float32":
            raise BX.ContentError(f"{path}: shape/dtype contract failed")
        a = np.concatenate([s[:, 0], l.reshape(78, 121, 240)]).astype(np.float32)
        meta = {"lat": np.array(z["latitude"]), "lon": np.array(z["longitude"]), "pressure": np.array(z["pressure_hpa"])}
    if not (np.array_equal(meta["lat"], np.linspace(90, -90, 121)) and np.array_equal(meta["lon"], np.arange(240) * 1.5)
            and meta["pressure"].tolist() == C.PRESSURES):
        raise BX.ContentError(f"{path}: grid coordinates differ")
    if not np.isfinite(a).all():
        raise BX.ContentError(f"{path}: non-finite field")
    return a, meta


def load_bg_bytes(data: bytes) -> np.ndarray:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float32)
    if bg.shape != (82, 121, 240) or not np.isfinite(bg).all():
        raise BX.ContentError("archived background malformed")
    return bg


def _cond_record(ctx: dict, *, sid: str, init_utc: str, valid_utc: str, seed: int, arm: str, rep: int, lead: str, lead_h: int,
                 role: str, sse: np.ndarray, ws1: float, ws2: float, strata: dict, ws_strata: dict, src_file: str, src_sha: str,
                 target_valid: str) -> dict:
    return {
        "schema": "research_v2_r2_ext.score_record/1", "cycle": sid, "sample_id": sid, "init_utc": init_utc, "valid_utc": valid_utc,
        "target_valid_utc": target_valid, "seed": int(seed), "arm": arm, "replicate": int(rep), "lead": lead, "lead_h": int(lead_h), "role": role,
        "den": float(MT.DEN_UNIT), "sse": np.asarray(sse, dtype=np.float64).tolist(),
        "sse_extra": {"ws10": float(ws1), "ws10_path2": float(ws2)},
        "strata": {k: {"sse": np.asarray(v, dtype=np.float64).tolist(), "ws10_sse": float(ws_strata.get(k, float("nan")))} for k, v in strata.items()},
        "init_phase": int(ctx["hour"]), "phase": int(ctx["hour"]), "valid_phase": int(pd.Timestamp(valid_utc.replace("Z", "")).hour),
        "season": ctx["season"], "month": int(ctx["month"]), "cluster": int(ctx["cluster"]),
        "status": ctx["status"], "acars_status": ctx["status"].get("aircraft", "?"),
        "source_file": src_file, "source_sha256": src_sha,
    }


def _field_noise_rows(a: np.ndarray, b: np.ndarray, cycle: str, lead: int, pair: str) -> list[dict]:
    rows = CMP.channel_stats(a.astype(np.float64), b.astype(np.float64))
    return [{"cycle": cycle, "lead_h": int(lead), "pair": pair, **{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")}} for r in rows]


def _old_record_map(records_bytes: bytes) -> dict:
    out = {}
    for line in records_bytes.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[(r["sample_id"], str(r["lead"]), r["arm"], int(r["replicate"]))] = r
    return out


def _load_old_field(ref: dict, expected_path: Path | None = None) -> tuple[np.ndarray, str]:
    p = Path(ref["path"])
    if expected_path is not None and p.resolve() != expected_path.resolve():
        raise BX.PathError(f"old R2 reference path differs from expected: {p}")
    if not p.is_file():
        raise BX.PathError(f"old R2 reference field missing: {p}")
    actual = RX.sha_file(p)
    if actual != ref["sha256"]:
        raise BX.ContentError(f"old R2 reference field sha mismatch: {p}")
    a, _ = load_grid_f32(p)
    return a, actual


def _eval_field(field: np.ndarray, targ_t: torch.Tensor, latw: torch.Tensor, mask_t: dict, device) -> tuple:
    pf = torch.from_numpy(np.ascontiguousarray(field)).to(device)[None]
    sse = MT.sse_channels(pf, targ_t, latw).cpu().numpy()
    u_p = field[MT.IDX["10u"]].astype(np.float64); v_p = field[MT.IDX["10v"]].astype(np.float64)
    u_t = targ_t[0, MT.IDX["10u"]].double().cpu().numpy(); v_t = targ_t[0, MT.IDX["10v"]].double().cpu().numpy()
    latw_grid = latw[0, 0, :, 0][:, None].expand(121, 240)
    e = torch.sqrt(pf[:, MT.IDX["10u"]].double() ** 2 + pf[:, MT.IDX["10v"]].double() ** 2) - torch.sqrt(targ_t[:, MT.IDX["10u"]].double() ** 2 + targ_t[:, MT.IDX["10v"]].double() ** 2)
    ws1 = float(((e * e) * latw_grid).sum().item())
    ws2 = float(W.speed_sse(u_p, v_p, u_t, v_t, MT.LAT_W[:, None].astype(np.float64)))
    strata = {}; ws_strata = {}; e2 = e * e
    for k, m in mask_t.items():
        strata[k] = MT.sse_masked(pf, targ_t, m, latw).cpu().numpy()
        ws_strata[k] = float((e2 * m.double()).sum().item())
    return sse, ws1, ws2, strata, ws_strata


def _mech_rows(fields: dict[str, np.ndarray], target_np: np.ndarray, masks: dict[str, np.ndarray], dens: dict[str, float],
               weight: np.ndarray, sid: str, lead_h: int) -> list[dict]:
    rows = []
    for seed in RX.SEEDS:
        real = fields[f"REAL{seed}"]
        for ref_kind in ("META", "NC"):
            ref = fields[f"{ref_kind}{seed}"]
            comp = ME.mechanism_components(ref, real, target_np, weight, masks, dens, comparison=f"{ref_kind}{seed}_vs_REAL{seed}")
            for r in comp:
                rows.append({"cycle": sid, "lead_h": int(lead_h), "seed": seed, **r})
    return rows


def _anchor_archived_arrays(new_arch: dict, old_refs_arch: dict, sid: str) -> dict:
    out = {}; ok = True
    for s in RX.SEEDS:
        ref = old_refs_arch[str(s)]
        p = Path(ref["path"])
        if not p.is_file() or RX.sha_file(p) != ref["sha256"]:
            raise BX.ContentError(f"old R2 archived lead0 missing/sha mismatch: {p}")
        with np.load(p, allow_pickle=False) as zo:
            old = {k: np.ascontiguousarray(zo[k]) for k in ("NC", "META", "REAL")}
        for k in ("NC", "META", "REAL"):
            eq = bool(np.array_equal(new_arch[(k, s)], old[k]))
            md = float(np.max(np.abs(new_arch[(k, s)].astype(np.float64) - old[k].astype(np.float64))))
            out[f"{k}_{s}"] = {"bitwise_equal": eq, "max_abs_diff": md}
            ok = ok and eq
    return {"ok": bool(ok), "arrays": out}


def _anchor_native_or_lead6(new_field: np.ndarray, new_sse: np.ndarray, new_ws: float, old_field_ref: dict, old_record: dict,
                            th: dict, label: str) -> dict:
    old_field, old_sha = _load_old_field(old_field_ref)
    rows = CMP.channel_stats(new_field.astype(np.float64), old_field.astype(np.float64))
    ex = CV.exceedances([{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")} for r in rows], th)
    old_sse = np.asarray(old_record["sse"], dtype=np.float64)
    old_ws = float(old_record["sse_extra"]["ws10"])
    field_rmse = [float(r["rmse"]) for r in rows]
    ru = next(float(r["rmse"]) for r in rows if r["channel"] == "10u")
    rv = next(float(r["rmse"]) for r in rows if r["channel"] == "10v")
    ac = AN.anchor_native_contract(new_sse, old_sse, len(ex["main"]), field_rmse=field_rmse, ws_new=new_ws, ws_old=old_ws,
                                   ws_field_rmse_u=ru, ws_field_rmse_v=rv, max_main=RX.ANCHOR_E2_MAIN_MAX)
    ws_rel = abs(float(new_ws) - old_ws) / max(abs(old_ws), 1e-300)
    max_abs_field = float(np.max(np.abs(new_field.astype(np.float64) - old_field.astype(np.float64))))
    sse_rel = AN.sse_rel_error(new_sse, old_sse)
    ok = bool(ac["ok"])
    return {"label": label, "ok": ok, "field_e2_main_exceedances": len(ex["main"]), "field_e2_main": ex["main"][:8],
            "field_max_abs_diff": max_abs_field, "old_field_sha256": old_sha, "sse_rel_max": float(sse_rel),
            "n_channels_ok": ac["n_channels_ok"], "n_channels": ac["n_channels"],
            "max_cauchy_excess_ratio": ac["max_cauchy_excess_ratio"], "ws10_ok": ac["ws10_ok"],
            "ws10_abs_diff": ac["ws10_abs_diff"], "ws10_bound": ac["ws10_bound"], "ws10_excess_ratio": ac["ws10_excess_ratio"],
            "ws10_rel_diff": float(ws_rel), "old_sse_max_abs_diff": float(np.max(np.abs(new_sse - old_sse)))}


def score_cycle(scope: str, sid: str, out_root: Path, lock_path: Path, lock: dict) -> int:
    t_all = time.time(); R2X = RX; R2X.require_run_id()
    out = out_root / "cycles" / sid; out.mkdir(parents=True, exist_ok=True)
    dev_info = RX.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    binding = BX.R2ExtBinding("r2ext_eval_target", lock=lock, run_dir=RX.RUN_DIR)
    for kind in ("thresholds_e2", "state_stats", "loss_weights", "static_npz", "static_manifest", "static_standardization",
                 "v1_freeze", "v1_backgrounds_manifest", "r2_score_records"):
        binding.frozen_path_verified(kind)
    stats_d = ST.decade_stats(); static = ST.StaticFields()
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]
    std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    masks = {k: np.asarray(v, dtype=bool) for k, v in static.strata().items()}
    latw = MT.lat_weights(device); latw_np = MT.LAT_W[:, None].astype(np.float64)
    mask_t = {k: torch.as_tensor(v, device=device) for k, v in masks.items()}
    strata_den = {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in masks.items()}
    th = RX.read_json(RX.THRESHOLDS_E2["path"])
    if RX.sha_file(RX.THRESHOLDS_E2["path"]) != RX.THRESHOLDS_E2["sha256"]:
        raise BX.ContentError("E-v2 thresholds file changed")
    CV.validate_thresholds(th)
    if th["sha256"] != RX.THRESHOLDS_E2["content_sha256"]:
        raise BX.ContentError("E-v2 thresholds content sha differs from frozen plan value")
    # anchor refs / old R2 records (read-only locked)
    refs_e = lock.get("r2_anchor_refs") or {}
    refs = RX.read_json(refs_e["path"])
    if RX.sha_file(refs_e["path"]) != refs_e["sha256"]:
        raise BX.ContentError("r2_anchor_refs sha mismatch")
    old_records = _old_record_map(binding.frozen_bytes("r2_score_records"))
    sid_refs = refs["cycle_records"][sid]
    if RX.sha_file(sid_refs["path"]) != sid_refs["sha256"]:
        raise BX.ContentError(f"old R2 cycle record sha mismatch {sid}")
    cfg = RX.cycle_by_id(sid)
    da_runs = {s: RX.RUN_DIR / scope / f"da/s{s}" for s in RX.SEEDS}
    meta = {s: RX.read_json(da_runs[s] / f"meta_{sid}_s{s}.json") for s in RX.SEEDS}
    status = meta[42]["source_status"]
    ctx = {"hour": cfg["hour"], "season": cfg["season"], "month": cfg["month"], "cluster": cfg["cluster"], "status": status}
    # weights/masks for mechanism
    mech_masks = {"global": np.ones((121, 240), dtype=bool), "land": masks["land"], "ocean": masks["ocean"]}
    mech_dens = {"global": float((latw_np * np.ones((121, 240))).sum()), "land": float((latw_np * masks["land"]).sum()), "ocean": float((latw_np * masks["ocean"]).sum())}
    weight2d = np.broadcast_to(latw_np, (121, 240)).astype(np.float64)
    # trajectory record + restart (diag)
    aifs_dir = RX.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    trec = RX.read_json(aifs_dir / f"trajectory_record_{sid}.json")
    if not trec.get("ok") or trec.get("cycle") != sid or trec.get("scope") != scope:
        raise BX.ContentError(f"trajectory record not ok for {sid}")
    rrec = RX.read_json(aifs_dir / f"restart_{sid}.json") if scope == "diag" else None
    if scope == "diag" and (rrec is None or not rrec.get("ok")):
        raise BX.ContentError(f"diagnostic restart record missing/not ok for {sid}")
    # local ERA5 slider cache (binding checks exact target UTC on each open)
    era5_handles = {}
    def opener(p):
        k = str(Path(p).resolve())
        if k not in era5_handles:
            import xarray as xr
            era5_handles[k] = xr.open_dataset(k)
        return era5_handles[k]
    def get_target(lead: int):
        ds, b = binding.open_era5(sid, int(lead), opener=opener)
        target = pd.Timestamp(b.extra["target_valid"])
        targ_np = RL._target_from_ds(ds, target)
        tgn = ST.normalize(targ_np, stats_d["mean"], stats_d["std"])
        tt = torch.from_numpy(np.ascontiguousarray(tgn)).to(device)[None] * std_t + mean_t
        rtd = float((tt[0] - torch.from_numpy(np.ascontiguousarray(targ_np)).to(device)).abs().max().item())
        return targ_np, tt, rtd, target
    # archived lead0 from new DA
    archived = {}
    for s in RX.SEEDS:
        fp = da_runs[s] / f"archived_lead0_{sid}_s{s}.npz"
        exp = meta[s]["archived_lead0_file"]["sha256"]
        if RX.sha_file(fp) != exp:
            raise BX.ContentError(f"new archived lead0 SHA mismatch: {fp}")
        with np.load(fp, allow_pickle=False) as z:
            for k in ("NC", "META", "REAL"):
                archived[(k, s)] = np.ascontiguousarray(z[k])
    anchor_arch_arrays = _anchor_archived_arrays(archived, refs["archived_lead0"][sid], sid)
    # background xb
    bg_b = binding.bind(sid, "background"); bg_bytes = binding.read_bytes_checked(bg_b); xb = load_bg_bytes(bg_bytes)
    xb_arch_eval = (torch.from_numpy(np.ascontiguousarray(ST.normalize(xb, stats_d["mean"], stats_d["std"]))).to(device)[None].float() * std_t + mean_t)[0].detach().cpu().numpy().astype(np.float32)
    main_records = []; extra_records = []; lead0_records = []; mech_rows = []; noise_rows = []; control_rows = []; control_checks = []
    target_rt_max = 0.0
    # ---------------- lead 0 (archived and native)
    targ_np0, targ_t0, rtd0, target0 = get_target(0); target_rt_max = max(target_rt_max, rtd0)
    arch_anchor = {}; arch_anchor_ok = True
    for arm, seed, key in (("BG", 0, None), ("NC", 42, "NC"), ("META", 42, "META"), ("REAL", 42, "REAL"),
                           ("NC", 43, "NC"), ("META", 43, "META"), ("REAL", 43, "REAL")):
        field = xb_arch_eval if arm == "BG" else archived[(key, seed)]
        arm_name = "BG" if arm == "BG" else f"{arm}{seed}"
        sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t0, latw, mask_t, device)
        src_name = str(bg_b.path.name) if arm == "BG" else f"archived_lead0_{sid}_s{seed}.npz"
        src_sha = bg_b.sha256 if arm == "BG" else meta[seed]["archived_lead0_file"]["sha256"]
        rec = _cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=cfg["valid_utc"], seed=seed, arm=arm_name, rep=1,
                           lead="0_archived", lead_h=0, role="lead0_archived", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                           src_file=src_name, src_sha=src_sha, target_valid=cfg["valid_utc"])
        lead0_records.append(rec)
        oldr = old_records.get((sid, "0_archived", arm_name, 1))
        if oldr is None:
            raise BX.ContentError(f"old R2 archived record missing {sid} {arm_name}")
        ab = AN.anchor_archived_bitwise(sse, oldr["sse"], ws1, oldr["sse_extra"]["ws10"])
        arch_anchor[arm_name] = ab; arch_anchor_ok = arch_anchor_ok and ab["ok"]
    native_fields = {}; lead0_native_anchor = {}; native_anchor_ok = True
    for arm in ARMS:
        fp = aifs_dir / f"lead0_native_{sid}_{arm}.npz"
        exp_sha = trec["arms"][arm]["lead0_native"]["sha256"]
        if not fp.is_file() or RX.sha_file(fp) != exp_sha:
            raise BX.ContentError(f"new native lead0 missing/sha mismatch {fp}")
        field, _ = load_grid_f32(fp); native_fields[arm] = field
        sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t0, latw, mask_t, device)
        seed = RX.ARM_INFO[arm]["seed"]
        lead0_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=cfg["valid_utc"], seed=seed, arm=arm, rep=1,
                                          lead="0_native", lead_h=0, role="lead0_native", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                          src_file=fp.name, src_sha=exp_sha, target_valid=cfg["valid_utc"]))
        oldr = old_records.get((sid, "0_native", arm, 1))
        if oldr is None:
            raise BX.ContentError(f"old R2 native lead0 record missing {sid} {arm}")
        an = _anchor_native_or_lead6(field, sse, ws1, refs["cycle_records"][sid]["fields"][arm]["lead0_native"], oldr, th, f"0_native/{arm}")
        lead0_native_anchor[arm] = an; native_anchor_ok = native_anchor_ok and an["ok"]
    # native lead0 vs archived lead0 fidelity (T2M map RMSE + increment correlation, R2 fidelity contract)
    fidelity_rows = []
    dB = native_fields["BG"]; xb64 = xb.astype(np.float64)
    for arm in ("NC42", "NC43", "META42", "META43", "REAL42", "REAL43"):
        seed = RX.ARM_INFO[arm]["seed"]; kind = RX.KIND_OF_ARM[arm]
        nat = native_fields[arm]; arch = archived[(kind, seed)]
        rows_map = CMP.channel_stats(nat.astype(np.float64), arch.astype(np.float64))
        t2_row = next(r for r in rows_map if r["channel"] == "2t")
        nat_inc = nat.astype(np.float64) - dB.astype(np.float64)
        arch_inc = arch.astype(np.float64) - xb64
        i2 = MT.IDX["2t"]
        x = nat_inc[i2].ravel(); y = arch_inc[i2].ravel()
        sx, sy = float(x.std()), float(y.std())
        corr = float(np.corrcoef(x, y)[0, 1]) if sx > 0 and sy > 0 else None
        fidelity_rows.append({"cycle": sid, "arm": arm, "seed": seed, "kind": kind, "channel": "2t",
                              "t2m_map_rmse": float(t2_row["rmse"]), "t2m_inc_corr": corr,
                              "t2m_inc_std_ratio": (sx / sy if sy > 0 else None),
                              "t2m_inc_rmse": float(np.sqrt(np.mean((x - y) ** 2))),
                              "n": int(x.size)})
    RX.atomic_json(out / "fidelity.json", fidelity_rows)
    # mechanism at lead0 archived/native (META/NC vs REAL per seed)
    arch_fields_mech = {f"NC{42}": archived[("NC", 42)], "META42": archived[("META", 42)], "REAL42": archived[("REAL", 42)],
                        "NC43": archived[("NC", 43)], "META43": archived[("META", 43)], "REAL43": archived[("REAL", 43)]}
    mech_rows.extend(_mech_rows(arch_fields_mech, targ_t0[0].detach().cpu().numpy(), mech_masks, mech_dens, weight2d, sid, 0))
    # tag archived lead0 mechanism separately by adding a prefix? keep lead_h=0; analysis can use lead_h 0; record archived/native distinction via 'lead_kind'
    for r in mech_rows[-len(RX.SEEDS) * 2 * len(ME.COMPONENTS) * len(ME.REGIONS):]:
        r["lead_kind"] = "0_archived"
    mech_rows.extend(_mech_rows(native_fields, targ_t0[0].detach().cpu().numpy(), mech_masks, mech_dens, weight2d, sid, 0))
    for r in mech_rows[-len(RX.SEEDS) * 2 * len(ME.COMPONENTS) * len(ME.REGIONS):]:
        r["lead_kind"] = "0_native"
    # ---------------- leads 6..72
    anchor_lead6 = {}; lead6_anchor_ok = True
    for lead in RX.LEADS_FORECAST:
        targ_np, targ_t, rtd, target_t = get_target(lead); target_rt_max = max(target_rt_max, rtd)
        valid_utc = target_t.strftime("%Y-%m-%dT%H:%M:%SZ")
        fields_lead = {}
        # main rep1 arms
        for arm in ARMS:
            fmeta = trec["arms"][arm]["trajectories"]["r1"]["saved_fields"][str(lead)]
            fp = aifs_dir / fmeta["file"]
            if not fp.is_file() or RX.sha_file(fp) != fmeta["sha256"]:
                raise BX.ContentError(f"new trajectory field missing/sha mismatch {fp}")
            field, _ = load_grid_f32(fp); fields_lead[arm] = field
            sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
            seed = RX.ARM_INFO[arm]["seed"]
            main_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=seed, arm=arm, rep=1,
                                             lead=str(lead), lead_h=lead, role="main", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                             src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc))
            if lead == 6:
                oldr = old_records.get((sid, "6", arm, 1))
                if oldr is None:
                    raise BX.ContentError(f"old R2 +6 record missing {sid} {arm}")
                an = _anchor_native_or_lead6(field, sse, ws1, refs["cycle_records"][sid]["fields"][arm]["lead6_r1"], oldr, th, f"+6/{arm}")
                anchor_lead6[arm] = an; lead6_anchor_ok = lead6_anchor_ok and an["ok"]
        # diagnostic extra trajectories (rep2 arms + two controls)
        if scope == "diag":
            extra_fields = {}
            for arm in ARMS:
                fmeta = trec["arms"][arm]["trajectories"]["r2"]["saved_fields"][str(lead)]
                fp = aifs_dir / fmeta["file"]
                if not fp.is_file() or RX.sha_file(fp) != fmeta["sha256"]:
                    raise BX.ContentError(f"diag rep2 field missing/sha mismatch {fp}")
                field, _ = load_grid_f32(fp); extra_fields[(arm, 2)] = field
                sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
                extra_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=RX.ARM_INFO[arm]["seed"], arm=arm, rep=2,
                                                  lead=str(lead), lead_h=lead, role="diag_rep2", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                                  src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc))
                noise_rows.extend(_field_noise_rows(extra_fields[(arm, 2)], fields_lead[arm], sid, lead, f"{arm}_r2_vs_r1"))
            for ctrl in CONTROL_ARMS:
                if ctrl == "BG_zero":
                    fmeta = trec["zero_writeback_control"]["saved_fields"][str(lead)]
                else:
                    fmeta = rrec["trajectory"]["saved_fields"][str(lead)]
                fp = aifs_dir / fmeta["file"]
                if not fp.is_file() or RX.sha_file(fp) != fmeta["sha256"]:
                    raise BX.ContentError(f"diag control field missing/sha mismatch {fp}")
                field, _ = load_grid_f32(fp); extra_fields[(ctrl, 1)] = field
                sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
                extra_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=0, arm=ctrl, rep=1,
                                                  lead=str(lead), lead_h=lead, role="control", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                                  src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc))
            for pair, a_, b_ in (("BG_r2_vs_r1", extra_fields[("BG", 2)], fields_lead["BG"]),
                                 ("BG_zero_vs_BG_r1", extra_fields[("BG_zero", 1)], fields_lead["BG"]),
                                 ("BG_restart_vs_BG_r1", extra_fields[("BG_restart", 1)], fields_lead["BG"])):
                rows = _field_noise_rows(a_, b_, sid, lead, pair)
                control_rows.extend(rows)
                ex = CV.exceedances([{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")} for r in rows], th)
                control_checks.append({"cycle": sid, "lead_h": lead, "pair": pair, "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]), "main": ex["main"], "alarm": ex["alarm"]})
            del extra_fields
        # mechanism for main rep1 arms
        mech_fields = {k: fields_lead[k] for k in ("NC42", "NC43", "META42", "META43", "REAL42", "REAL43")}
        mrows = _mech_rows(mech_fields, targ_t[0].detach().cpu().numpy(), mech_masks, mech_dens, weight2d, sid, lead)
        for r in mrows:
            r["lead_kind"] = str(lead)
        mech_rows.extend(mrows)
        if (lead % 18 == 0):
            print(f"SCORE {scope} {sid} lead {lead} wall={time.time() - t_all:.0f}s", flush=True)
        del fields_lead, targ_np, targ_t
    # write per-cycle outputs
    def _write_jsonl(path, rows):
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return {"path": str(path), "sha256": RX.sha_file(path), "n": len(rows)}
    main_meta = _write_jsonl(out / "main_records.jsonl", main_records)
    lead0_meta = _write_jsonl(out / "lead0_records.jsonl", lead0_records)
    extra_meta = _write_jsonl(out / "diag_extra_records.jsonl", extra_records) if scope == "diag" else None
    pd.DataFrame(mech_rows).to_csv(out / "mechanism.csv", index=False)
    if scope == "diag":
        pd.DataFrame(noise_rows).to_csv(out / "field_noise_rep.csv", index=False)
        pd.DataFrame(control_rows).to_csv(out / "field_noise_controls.csv", index=False)
        RX.atomic_json(out / "control_checks.json", control_checks)
    ws_cross_max = max(abs(r["sse_extra"]["ws10"] - r["sse_extra"]["ws10_path2"]) for r in (main_records + extra_records + lead0_records))
    ws_ok = bool(ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT))
    control_main = sum(c["n_main"] for c in control_checks) if scope == "diag" else 0
    control_main_lead6 = sum(c["n_main"] for c in control_checks if int(c["lead_h"]) == 6) if scope == "diag" else 0
    # E2 main thresholds are calibrated at +6 h only; later leads' same-state BF16 divergence is recorded per lead,
    # not treated as an E2 gate failure (plan E1 item 4: diagnostic per-lead field noise, not a full-48 upper bound).
    control_ok = bool(control_main_lead6 == 0)
    anchor_ok = bool(anchor_arch_arrays["ok"] and arch_anchor_ok and native_anchor_ok and lead6_anchor_ok)
    anchor = {"cycle": sid, "scope": scope, "archived_arrays_bitwise_equal_old_r2": anchor_arch_arrays, "archived_lead0_records": arch_anchor,
              "native_lead0": lead0_native_anchor, "lead6": anchor_lead6,
              "archived_ok": bool(anchor_arch_arrays["ok"] and arch_anchor_ok), "native_ok": bool(native_anchor_ok), "lead6_ok": bool(lead6_anchor_ok),
              "ok": anchor_ok, "contract": refs["anchor_contract"]}
    RX.atomic_json(out / "anchor_cycle.json", anchor)
    cyc_sum = {"schema": "research_v2_r2_ext.score_cycle/1", "scope": scope, "cycle": sid, "ok": bool(anchor_ok and ws_ok and control_ok),
               "anchor_ok": anchor_ok, "ws10_crosscheck_max_abs_diff": ws_cross_max, "ws10_ok": ws_ok,
               "control_main_exceedances": control_main, "control_main_exceedances_lead6": control_main_lead6, "control_gate_ok": control_ok,
               "n_main_records": len(main_records), "n_extra_records": len(extra_records), "n_lead0_records": len(lead0_records),
               "n_mechanism_rows": len(mech_rows), "main_records": main_meta, "lead0_records": lead0_meta, "diag_extra_records": extra_meta,
               "mechanism_csv": {"path": str(out / "mechanism.csv"), "sha256": RX.sha_file(out / "mechanism.csv")},
               "target_roundtrip_max_abs": target_rt_max, "fidelity": fidelity_rows,
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"],
               "lock_sha256": RX.sha_file(lock_path), "device": dev_info, "wall_seconds": round(time.time() - t_all, 1), "at": RX.timestamp(),
               "binding_audit_count": len(binding.audit)}
    RX.atomic_json(out / "cycle_summary.json", cyc_sum)
    print("SCORE_CYCLE_DONE", json.dumps({"scope": scope, "cycle": sid, "ok": cyc_sum["ok"], "anchor_ok": anchor_ok, "ws_ok": ws_ok,
                                          "control_main": control_main, "wall_s": cyc_sum["wall_seconds"]}), flush=True)
    return 0 if cyc_sum["ok"] else 1


def merge(scope: str, out_root: Path, lock_path: Path, lock: dict) -> int:
    t_all = time.time(); RX.require_run_id()
    ids = list(RX.DIAG_IDS) if scope == "diag" else list(RX.FIXED_IDS)
    cyc_root = out_root / "cycles"
    main_all = []; extra_all = []; lead0_all = []; mech_dfs = []; noise_dfs = []; ctrl_dfs = []; ctrl_all = []; anchor_all = {}; cycle_summaries = {}; fidelity_all = []
    for sid in ids:
        d = cyc_root / sid
        sp = d / "cycle_summary.json"
        if not sp.is_file() or not RX.read_json(sp).get("ok"):
            raise SystemExit(f"cycle {sid} scoring summary missing/not ok — cannot merge")
        sm = RX.read_json(sp); cycle_summaries[sid] = sm
        if (d / "fidelity.json").is_file():
            fidelity_all.extend(RX.read_json(d / "fidelity.json"))
        main_all.extend(RX.read_jsonl(d / "main_records.jsonl"))
        lead0_all.extend(RX.read_jsonl(d / "lead0_records.jsonl"))
        if scope == "diag":
            extra_all.extend(RX.read_jsonl(d / "diag_extra_records.jsonl"))
            mech_dfs.append(pd.read_csv(d / "mechanism.csv"))
            noise_dfs.append(pd.read_csv(d / "field_noise_rep.csv"))
            ctrl_dfs.append(pd.read_csv(d / "field_noise_controls.csv"))
            ctrl_all.extend(RX.read_json(d / "control_checks.json"))
        else:
            mech_dfs.append(pd.read_csv(d / "mechanism.csv"))
        anchor_all[sid] = RX.read_json(d / "anchor_cycle.json")
    # completeness / record semantics
    exp_main_per_cycle = 7 * RX.N_FORECAST_LEADS
    if scope == "diag":
        exp_diag_total = len(ids) * RX.N_FORECAST_LEADS * 16
        records = main_all + extra_all
        # keep combined deterministic order: sort by (cycle order, lead, arm order, replicate)
        cyc_ord = {s: i for i, s in enumerate(ids)}; arm_ord = {a: i for i, a in enumerate(ARMS + CONTROL_ARMS)}
        records.sort(key=lambda r: (cyc_ord[r["sample_id"]], r["lead_h"], arm_ord.get(r["arm"], 99), r["replicate"]))
        if len(records) != exp_diag_total:
            raise SystemExit(f"diag record count {len(records)} != expected {exp_diag_total}")
    else:
        records = main_all
        records.sort(key=lambda r: (ids.index(r["sample_id"]), r["lead_h"], ARMS.index(r["arm"]), r["replicate"]))
        if len(records) != 48 * 7 * 12:
            raise SystemExit(f"formal main record count {len(records)} != 4032")
    if len(lead0_all) != len(ids) * 14:
        raise SystemExit(f"lead0 record count {len(lead0_all)} != {len(ids) * 14}")
    seen = set(); sem_bad = []
    for r in records:
        cfg = RX.cycle_by_id(r["sample_id"])
        arm_ok = (r["seed"] == 0 and r["role"] == "control") if r["arm"] in CONTROL_ARMS else RX.arm_binding_ok(r["arm"], int(r["seed"]))
        if not RX.record_time_semantics_ok(r, cfg) or not arm_ok or r["lead_h"] not in RX.LEADS_FORECAST:
            sem_bad.append({"sample_id": r["sample_id"], "lead": r.get("lead"), "arm": r.get("arm"), "seed": r.get("seed")})
        key = (r["sample_id"], r["lead_h"], r["arm"], r["seed"], r["replicate"], r["role"])
        if key in seen:
            sem_bad.append({"duplicate": key})
        seen.add(key)
    lead0_keys = set()
    for r in lead0_all:
        cfg = RX.cycle_by_id(r["sample_id"])
        if not RX.record_time_semantics_ok(r, cfg) or not RX.arm_binding_ok(r["arm"], int(r["seed"])):
            sem_bad.append({"lead0_bad": (r["sample_id"], r["lead"], r["arm"], r["seed"])})
        key = (r["sample_id"], r["lead"], r["arm"], r["replicate"])
        if key in lead0_keys:
            sem_bad.append({"lead0_duplicate": key})
        lead0_keys.add(key)
    if sem_bad:
        raise SystemExit(f"record semantics failure: {sem_bad[:5]}")
    def _write_jsonl(path, rows):
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return RX.sha_file(path)
    rec_path = out_root / ("records_diag.jsonl" if scope == "diag" else "records.jsonl")
    rec_sha = _write_jsonl(rec_path, records)
    l0_path = out_root / "lead0_records.jsonl"; l0_sha = _write_jsonl(l0_path, lead0_all)
    mech_df = pd.concat(mech_dfs, ignore_index=True) if mech_dfs else pd.DataFrame()
    mech_path = out_root / "mechanism.csv"; mech_df.to_csv(mech_path, index=False)
    fid_path = out_root / "fidelity.csv"; pd.DataFrame(fidelity_all).to_csv(fid_path, index=False)
    if scope == "diag":
        noise_df = pd.concat(noise_dfs, ignore_index=True) if noise_dfs else pd.DataFrame(); noise_path = out_root / "field_noise_rep.csv"; noise_df.to_csv(noise_path, index=False)
        ctrl_df = pd.concat(ctrl_dfs, ignore_index=True) if ctrl_dfs else pd.DataFrame(); ctrl_path = out_root / "field_noise_controls.csv"; ctrl_df.to_csv(ctrl_path, index=False)
        RX.atomic_json(out_root / "control_checks.json", ctrl_all)
    # S43 archived lead0 bitwise anchor (all cycles/arms)
    binding = BX.R2ExtBinding("r2ext_eval_target", lock=lock, run_dir=RX.RUN_DIR)
    s43_expected = {}; ids_set = set(ids)
    for s in RX.SEEDS:
        p, _ = binding.frozen_path_verified(f"s43_jsonl_{s}")
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["sample_id"] in ids_set:
                    s43_expected[(r["sample_id"], s)] = r
    s43_arm_map = {("BG", "bg"): 42, ("NC42", "nc"): 42, ("META42", "META_ema"): 42, ("REAL42", "REAL_ema"): 42,
                   ("NC43", "nc"): 43, ("META43", "META_ema"): 43, ("REAL43", "REAL_ema"): 43}
    s43_ok = True; s43_checked = 0; s43_max_diff = 0.0; s43_max_ws = 0.0
    lead0_by = {(r["sample_id"], r["arm"], r["lead"]): r for r in lead0_all}
    for sid in ids:
        for (arm, ref_key), seed in s43_arm_map.items():
            rec = lead0_by.get((sid, arm, "0_archived"))
            er = s43_expected.get((sid, seed))
            if rec is None or er is None:
                s43_ok = False; continue
            ref_sse = np.asarray(er["sse"][ref_key], dtype=np.float64)
            s43_checked += 1
            ok = bool(np.array_equal(np.asarray(rec["sse"], dtype=np.float64), ref_sse))
            md = float(np.max(np.abs(np.asarray(rec["sse"], dtype=np.float64) - ref_sse))); s43_max_diff = max(s43_max_diff, md)
            ws_ref = float(er["sse_extra"]["ws10"][ref_key]); ws_d = abs(float(rec["sse_extra"]["ws10"]) - ws_ref); s43_max_ws = max(s43_max_ws, ws_d)
            if not ok or ws_d != 0.0:
                s43_ok = False
    anchor_cycles_ok = all(a.get("ok") for a in anchor_all.values())
    ws_cross_max = max(abs(r["sse_extra"]["ws10"] - r["sse_extra"]["ws10_path2"]) for r in (records + lead0_all))
    ws_ok = bool(ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT))
    control_main = sum(c["n_main"] for c in ctrl_all) if scope == "diag" else 0
    control_main_lead6 = sum(c["n_main"] for c in ctrl_all if int(c["lead_h"]) == 6) if scope == "diag" else 0
    control_ok = bool(control_main_lead6 == 0) if scope == "diag" else True
    target_rt_max = max(float(cycle_summaries[s]["target_roundtrip_max_abs"]) for s in ids)
    ok = bool(anchor_cycles_ok and s43_ok and ws_ok and control_ok)
    summary = {"schema": "research_v2_r2_ext.score_summary/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": scope, "ids": ids, "n_cycles": len(ids),
               "n_records": len(records), "n_main_records": len(main_all), "n_extra_records": len(extra_all), "n_lead0_records": len(lead0_all),
               "records_path": str(rec_path), "records_sha256": rec_sha, "lead0_records_path": str(l0_path), "lead0_records_sha256": l0_sha,
               "mechanism_csv": str(mech_path), "mechanism_sha256": RX.sha_file(mech_path),
               "fidelity_csv": str(fid_path), "fidelity_sha256": RX.sha_file(fid_path),
               "field_noise_rep_csv": str(out_root / "field_noise_rep.csv") if scope == "diag" else None,
               "field_noise_rep_sha256": RX.sha_file(out_root / "field_noise_rep.csv") if scope == "diag" else None,
               "field_noise_controls_csv": str(out_root / "field_noise_controls.csv") if scope == "diag" else None,
               "field_noise_controls_sha256": RX.sha_file(out_root / "field_noise_controls.csv") if scope == "diag" else None,
               "den_unit": float(MT.DEN_UNIT), "strata_den": {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in ST.StaticFields().strata().items()},
               "ws10_crosscheck_max_abs_diff": ws_cross_max, "ws10_crosscheck_ok": ws_ok,
               "target_representation": "frozen R2/S43 normalized-decade float32 -> torch float32 denorm (same evaluation contract)",
               "target_roundtrip_max_abs": target_rt_max, "anchor_cycles_ok": anchor_cycles_ok,
               "anchor_s43_archived_lead0": {"ok": s43_ok, "checked": s43_checked, "max_abs_sse_diff": s43_max_diff, "max_abs_ws10_diff": s43_max_ws},
               "anchor_s43_ok": s43_ok, "control_main_exceedances": control_main, "control_main_exceedances_lead6": control_main_lead6, "control_gate_ok": control_ok,
               "control_checks": ctrl_all if scope == "diag" else [], "cycle_summaries": {s: {"ok": cycle_summaries[s]["ok"], "sha256": RX.sha_file(cyc_root / s / "cycle_summary.json")} for s in ids},
               "anchor_cycles": {s: {"ok": anchor_all[s]["ok"], "sha256": RX.sha_file(cyc_root / s / "anchor_cycle.json")} for s in ids},
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_path),
               "budget": RX.budget_snapshot(), "wall_seconds": round(time.time() - t_all, 1), "at": RX.timestamp(), "ok": ok}
    RX.atomic_json(out_root / "score_summary.json", summary)
    print("SCORE_MERGE_DONE", json.dumps({"scope": scope, "ok": ok, "records": len(records), "lead0": len(lead0_all),
                                          "anchor_cycles_ok": anchor_cycles_ok, "anchor_s43_ok": s43_ok, "ws_ok": ws_ok, "control_main": control_main}), flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cycle")
    c.add_argument("--scope", required=True, choices=("formal", "diag")); c.add_argument("--cycle", required=True)
    c.add_argument("--out", required=True); c.add_argument("--lock", default=None)
    m = sub.add_parser("merge")
    m.add_argument("--scope", required=True, choices=("formal", "diag")); m.add_argument("--out", required=True); m.add_argument("--lock", default=None)
    a = ap.parse_args()
    lock_path = Path(a.lock) if getattr(a, "lock", None) else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_path)
    out = Path(a.out)
    if a.cmd == "cycle":
        return score_cycle(a.scope, a.cycle, out, lock_path, lock)
    return merge(a.scope, out, lock_path, lock)


if __name__ == "__main__":
    sys.exit(main())
