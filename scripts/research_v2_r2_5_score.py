#!/usr/bin/env python3
"""Research V2 · R2.5 streaming evaluator (pinned GPU 2/3; target only through R25Binding("r25_eval_target")).

cycle — evaluate one cycle's saved candidate/old-replay trajectory fields at 0_archived/0_native/+6/+12/+18/+24 h;
        diagnostic adds new-action same-state rep2 and BG zero/restart controls; diag old replay is anchored.
merge — CPU merge; formal reuses old R2-ext formal score records only after diag verification; coverage / WS10 gates.
Never reads observations or model inputs.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_5 import actions as AC  # noqa: E402
from offgrid_da.research_v2.r2_ext import anchor as AN  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import compare as CMP  # noqa: E402
from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV  # noqa: E402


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


def _cond_record(ctx: dict, *, sid: str, init_utc: str, valid_utc: str, seed: int, arm: str, action: str, rep: int, lead: str, lead_h: int,
                 role: str, sse: np.ndarray, ws1: float, ws2: float, strata: dict, ws_strata: dict, src_file: str, src_sha: str,
                 target_valid: str, source: str) -> dict:
    return {
        "schema": "research_v2_r2_5.score_record/1", "cycle": sid, "sample_id": sid, "init_utc": init_utc, "valid_utc": valid_utc,
        "target_valid_utc": target_valid, "seed": int(seed), "arm": arm, "action": action, "replicate": int(rep), "lead": lead, "lead_h": int(lead_h),
        "role": role, "source": source, "den": float(MT.DEN_UNIT), "sse": np.asarray(sse, dtype=np.float64).tolist(),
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


def _load_old_field(ref: dict) -> tuple[np.ndarray, str]:
    p = Path(ref["path"])
    if not p.is_file():
        raise BX.PathError(f"old reference field missing: {p}")
    actual = RX.sha_file(p)
    if actual != ref["sha256"]:
        raise BX.ContentError(f"old reference field sha mismatch: {p}")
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


def _anchor_new_vs_old(new_field: np.ndarray, new_sse: np.ndarray, new_ws: float, old_field_ref: dict, old_record: dict,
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
    max_abs_field = float(np.max(np.abs(new_field.astype(np.float64) - old_field.astype(np.float64))))
    max_abs_sse = float(np.max(np.abs(new_sse - old_sse)))
    return {"label": label, "ok": bool(ac["ok"]), "field_e2_main_exceedances": len(ex["main"]), "field_e2_main": ex["main"][:8],
            "field_max_abs_diff": max_abs_field, "old_field_sha256": old_sha, "sse_rel_max": float(AN.sse_rel_error(new_sse, old_sse)),
            "n_channels_ok": ac["n_channels_ok"], "n_channels": ac["n_channels"],
            "max_cauchy_excess_ratio": ac["max_cauchy_excess_ratio"], "ws10_ok": ac["ws10_ok"],
            "ws10_abs_diff": ac["ws10_abs_diff"], "ws10_bound": ac["ws10_bound"], "ws10_excess_ratio": ac["ws10_excess_ratio"],
            "old_sse_max_abs_diff": max_abs_sse}


def _records_map_bytes(data: bytes) -> dict:
    out = {}
    for line in data.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[(r["sample_id"], str(r.get("lead", r.get("lead_h"))), r["arm"], int(r["replicate"]))] = r
    return out


def _candidate_delta(cands: dict, arm: str) -> np.ndarray:
    action, seed, old = RX.action_of_arm(arm)
    if old:
        kind = arm.rstrip("0123456789")
        return cands[str(seed)][kind]
    key = "NC" if action == "E1" else "REAL" if action == "E2" else action
    return cands[str(seed)][key]


def score_cycle(scope: str, sid: str, out_root: Path, lock_path: Path, lock: dict) -> int:
    t_all = time.time(); RX.require_run_id()
    out = out_root / "cycles" / sid; out.mkdir(parents=True, exist_ok=True)
    dev_info = RX.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    binding = BX.R25Binding("r25_eval_target", lock=lock, run_dir=RX.RUN_DIR)
    for kind in ("thresholds_e2", "state_stats", "loss_weights", "static_npz", "static_manifest", "static_standardization",
                 "v1_freeze", "v1_backgrounds_manifest", "r2_score_records", "r2ext_score_records", "r2ext_lead0_records"):
        binding.frozen_path_verified(kind)
    stats_d = ST.decade_stats(); static = ST.StaticFields()
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]
    std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    masks = {k: np.asarray(v, dtype=bool) for k, v in static.strata().items()}
    latw = MT.lat_weights(device); latw_np = MT.LAT_W[:, None].astype(np.float64)
    mask_t = {k: torch.as_tensor(v, device=device) for k, v in masks.items()}
    th = RX.read_json(RX.THRESHOLDS_E2["path"])
    if RX.sha_file(RX.THRESHOLDS_E2["path"]) != RX.THRESHOLDS_E2["sha256"]:
        raise BX.ContentError("E-v2 thresholds file changed")
    CV.validate_thresholds(th)
    if th["sha256"] != RX.THRESHOLDS_E2["content_sha256"]:
        raise BX.ContentError("E-v2 thresholds content sha differs from frozen plan value")
    refs_e = lock.get("r2_anchor_refs") or {}
    refs = RX.read_json(refs_e["path"])
    if RX.sha_file(refs_e["path"]) != refs_e["sha256"]:
        raise BX.ContentError("r2_anchor_refs sha mismatch")
    da_refs_e = lock.get("r2ext_da_refs") or {}
    da_refs = RX.read_json(da_refs_e["path"])
    if RX.sha_file(da_refs_e["path"]) != da_refs_e["sha256"]:
        raise BX.ContentError("r2ext_da_refs sha mismatch")
    old_r2ext = _records_map_bytes(binding.frozen_bytes("r2ext_score_records"))
    old_r2ext_lead0 = _records_map_bytes(binding.frozen_bytes("r2ext_lead0_records"))
    old_r2 = _records_map_bytes(binding.frozen_bytes("r2_score_records"))
    cfg = RX.cycle_by_id(sid)
    aifs_dir = RX.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    trec = RX.read_json(aifs_dir / f"trajectory_record_{sid}.json")
    if not trec.get("ok") or trec.get("cycle") != sid or trec.get("scope") != scope:
        raise BX.ContentError(f"trajectory record not ok for {sid}")
    rrec = RX.read_json(aifs_dir / f"restart_{sid}.json") if scope == "diag" else None
    if scope == "diag" and (rrec is None or not rrec.get("ok")):
        raise BX.ContentError(f"diagnostic restart record missing/not ok for {sid}")
    # candidate manifest / files
    cm = trec["candidate_manifest"]; cmp_ = Path(cm["path"])
    if RX.sha_file(cmp_) != cm["sha256"]:
        raise BX.ContentError("cycle candidate manifest sha mismatch")
    cman = RX.read_json(cmp_); cands = {}
    for s in ("42", "43"):
        fp = (cmp_.parent / cman["seeds"][s]["file"]).resolve()
        if RX.sha_file(fp) != cman["seeds"][s]["sha256"]:
            raise BX.ContentError(f"candidate file sha mismatch {fp}")
        with np.load(fp, allow_pickle=False) as z:
            cands[s] = {k: np.array(z[k], dtype=np.float32) for k in z.files}
    da_meta = {s: RX.read_json(RX.RUN_DIR / scope / "da" / f"s{s}" / f"meta_{sid}_s{s}.json") for s in RX.SEEDS}
    ctx = {"hour": cfg["hour"], "season": cfg["season"], "month": cfg["month"], "cluster": cfg["cluster"], "status": da_meta[42]["source_status"]}
    bg_b = binding.bind(sid, "background"); xb = load_bg_bytes(binding.read_bytes_checked(bg_b)); bg_sha = bg_b.sha256
    xb_arch_eval = (torch.from_numpy(np.ascontiguousarray(ST.normalize(xb, stats_d["mean"], stats_d["std"]))).to(device)[None].float() * std_t + mean_t)[0].detach().cpu().numpy().astype(np.float32)
    # target cache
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
    main_records = []; extra_records = []; lead0_records = []; noise_rows = []; control_rows = []; control_checks = []
    fidelity_rows = []; anchor = {"cycle": sid, "scope": scope, "archived": {}, "native_lead0": {}, "lead6": {}}
    target_rt_max = 0.0
    targ_np0, targ_t0, rtd0, target0 = get_target(0); target_rt_max = max(target_rt_max, rtd0)
    # resident BG native lead0 (new trajectory for diag; old R2-ext lead0 field for formal fidelity)
    if scope == "diag":
        bg_fp = aifs_dir / trec["arms"]["BG"]["lead0_native"]["file"]
        if RX.sha_file(bg_fp) != trec["arms"]["BG"]["lead0_native"]["sha256"]:
            raise BX.ContentError("BG lead0 native sha mismatch")
        bg_native, _ = load_grid_f32(bg_fp)
    else:
        bg_ref = refs["cycle_records"][sid]["fields"]["BG"]["lead0_native"]
        bg_native, _ = _load_old_field(bg_ref)
    # arms to evaluate lead0/main
    if scope == "diag":
        r1_arms = list(RX.OLD_ARMS) + [RX.action_arm(a_, s) for a_ in RX.NEW_ACTIONS for s in RX.SEEDS]
    else:
        r1_arms = [RX.action_arm(a_, s) for a_ in RX.NEW_ACTIONS for s in RX.SEEDS]
    # lead 0 archived/native
    for arm in r1_arms:
        action, seed, old = RX.action_of_arm(arm)
        if old:
            if arm == "BG":
                if scope != "diag":
                    raise BX.ContentError("BG archived lead0 is reused, not rerun in formal score_cycle")
                arch_field = xb_arch_eval
                src_name, src_sha, source = bg_b.path.name, bg_sha, "r25_old_replay"
            else:
                kind = arm.rstrip("0123456789")
                if scope == "diag":
                    ent = da_refs["formal"][f"{sid}|s{seed}"]["archived_lead0_file"]
                    pth = Path(ent["path"])
                    if RX.sha_file(pth) != ent["sha256"]:
                        raise BX.ContentError(f"old archived lead0 sha mismatch {pth}")
                    with np.load(pth, allow_pickle=False) as z:
                        arch_field = np.ascontiguousarray(z[kind])
                    src_name, src_sha, source = pth.name, ent["sha256"], "r25_old_replay"
                else:
                    raise BX.ContentError("old arms are not rerun in formal score_cycle")
        else:
            delta = _candidate_delta(cands, arm)
            arch_field = AC.archived_field_from_delta(xb, delta)
            src_name, src_sha, source = f"candidate_archived_{sid}_{arm}", RX.sha_array(delta), "r25_new"
        sse, ws1, ws2, strata, ws_strata = _eval_field(arch_field, targ_t0, latw, mask_t, device)
        rec = _cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=cfg["valid_utc"], seed=seed, arm=arm, action=action, rep=1,
                           lead="0_archived", lead_h=0, role="lead0_archived", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                           src_file=src_name, src_sha=src_sha, target_valid=cfg["valid_utc"], source=source)
        lead0_records.append(rec)
        if old and scope == "diag":
            oldr = old_r2ext_lead0.get((sid, "0_archived", arm, 1))
            if oldr is None:
                raise BX.ContentError(f"old r2ext archived lead0 record missing {sid} {arm}")
            ab = AN.anchor_archived_bitwise(sse, oldr["sse"], ws1, oldr["sse_extra"]["ws10"])
            anchor["archived"][arm] = ab
    # native lead0 fields
    native_lead0_fields = {}
    for arm in r1_arms:
        action, seed, old = RX.action_of_arm(arm)
        ent = trec["arms"][arm]["lead0_native"]
        fp = aifs_dir / ent["file"]
        if RX.sha_file(fp) != ent["sha256"]:
            raise BX.ContentError(f"native lead0 sha mismatch {fp}")
        field, _ = load_grid_f32(fp); native_lead0_fields[arm] = field
        sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t0, latw, mask_t, device)
        source = "r25_old_replay" if old else "r25_new"
        lead0_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=cfg["valid_utc"], seed=seed, arm=arm, action=action, rep=1,
                                          lead="0_native", lead_h=0, role="lead0_native", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                          src_file=fp.name, src_sha=ent["sha256"], target_valid=cfg["valid_utc"], source=source))
        if old and scope == "diag":
            oldr = old_r2.get((sid, "0_native", arm, 1))
            if oldr is None:
                raise BX.ContentError(f"old R2 native lead0 record missing {sid} {arm}")
            ref = refs["cycle_records"][sid]["fields"][arm]["lead0_native"]
            an = _anchor_new_vs_old(field, sse, ws1, ref, oldr, th, f"0_native/{arm}")
            anchor["native_lead0"][arm] = an
    # fidelity for new arms (native vs archived analysis) and old replay diag
    for arm in r1_arms:
        action, seed, old = RX.action_of_arm(arm)
        if old and scope != "diag":
            continue
        if arm == "BG":
            continue
        if old:
            kind = arm.rstrip("0123456789")
            ent = da_refs["formal"][f"{sid}|s{seed}"]["archived_lead0_file"]
            with np.load(Path(ent["path"]), allow_pickle=False) as z:
                arch = np.ascontiguousarray(z[kind])
        else:
            arch = AC.archived_field_from_delta(xb, _candidate_delta(cands, arm))
        nat = native_lead0_fields[arm]
        rows_map = CMP.channel_stats(nat.astype(np.float64), arch.astype(np.float64))
        t2_row = next(r for r in rows_map if r["channel"] == "2t")
        nat_inc = nat.astype(np.float64) - bg_native.astype(np.float64)
        arch_inc = arch.astype(np.float64) - xb.astype(np.float64)
        i2 = MT.IDX["2t"]; x = nat_inc[i2].ravel(); y = arch_inc[i2].ravel()
        sx, sy = float(x.std()), float(y.std())
        corr = float(np.corrcoef(x, y)[0, 1]) if sx > 0 and sy > 0 else None
        fidelity_rows.append({"cycle": sid, "arm": arm, "action": action, "seed": seed, "channel": "2t",
                              "t2m_map_rmse": float(t2_row["rmse"]), "t2m_inc_corr": corr,
                              "t2m_inc_std_ratio": (sx / sy if sy > 0 else None),
                              "t2m_inc_rmse": float(np.sqrt(np.mean((x - y) ** 2))), "n": int(x.size)})
    # leads 6..24
    for lead in RX.LEADS_FORECAST:
        targ_np, targ_t, rtd, target_t = get_target(lead); target_rt_max = max(target_rt_max, rtd)
        valid_utc = target_t.strftime("%Y-%m-%dT%H:%M:%SZ")
        fields_lead = {}
        for arm in r1_arms:
            action, seed, old = RX.action_of_arm(arm)
            fmeta = trec["arms"][arm]["trajectories"]["r1"]["saved_fields"][str(lead)]
            fp = aifs_dir / fmeta["file"]
            if RX.sha_file(fp) != fmeta["sha256"]:
                raise BX.ContentError(f"trajectory field sha mismatch {fp}")
            field, _ = load_grid_f32(fp); fields_lead[arm] = field
            sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
            source = "r25_old_replay" if old else "r25_new"
            main_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=seed, arm=arm, action=action, rep=1,
                                             lead=str(lead), lead_h=lead, role="main", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                             src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc, source=source))
            if old and scope == "diag":
                oldr = old_r2.get((sid, str(lead), arm, 1))
                if oldr is None:
                    raise BX.ContentError(f"old R2 record missing {sid}/{lead}/{arm}")
                ref = refs["cycle_records"][sid]["fields"][arm]["lead6_r1"]
                if lead == 6:
                    an = _anchor_new_vs_old(field, sse, ws1, ref, oldr, th, f"+6/{arm}")
                    anchor["lead6"][arm] = an
        if scope == "diag":
            extra_fields = {}
            for arm in [RX.action_arm(a_, s) for a_ in RX.NEW_ACTIONS for s in RX.SEEDS]:
                action, seed, old = RX.action_of_arm(arm)
                fmeta = trec["arms"][arm]["trajectories"]["r2"]["saved_fields"][str(lead)]
                fp = aifs_dir / fmeta["file"]
                if RX.sha_file(fp) != fmeta["sha256"]:
                    raise BX.ContentError(f"diag rep2 field sha mismatch {fp}")
                field, _ = load_grid_f32(fp); extra_fields[(arm, 2)] = field
                sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
                extra_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=seed, arm=arm, action=action, rep=2,
                                                  lead=str(lead), lead_h=lead, role="diag_rep2", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                                  src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc, source="r25_new_diag_rep2"))
                noise_rows.extend(_field_noise_rows(extra_fields[(arm, 2)], fields_lead[arm], sid, lead, f"{arm}_r2_vs_r1"))
            for ctrl in RX.CONTROL_ARMS:
                if ctrl == "BG_zero":
                    fmeta = trec["zero_writeback_control"]["saved_fields"][str(lead)]
                else:
                    fmeta = rrec["trajectory"]["saved_fields"][str(lead)]
                fp = aifs_dir / fmeta["file"]
                if RX.sha_file(fp) != fmeta["sha256"]:
                    raise BX.ContentError(f"diag control field sha mismatch {fp}")
                field, _ = load_grid_f32(fp); extra_fields[(ctrl, 1)] = field
                sse, ws1, ws2, strata, ws_strata = _eval_field(field, targ_t, latw, mask_t, device)
                extra_records.append(_cond_record(ctx, sid=sid, init_utc=cfg["valid_utc"], valid_utc=valid_utc, seed=0, arm=ctrl, action=ctrl, rep=1,
                                                  lead=str(lead), lead_h=lead, role="control", sse=sse, ws1=ws1, ws2=ws2, strata=strata, ws_strata=ws_strata,
                                                  src_file=fp.name, src_sha=fmeta["sha256"], target_valid=valid_utc, source="r25_control"))
            for pair, a_, b_ in (("BG_zero_vs_BG_r1", extra_fields[("BG_zero", 1)], fields_lead["BG"]),
                                 ("BG_restart_vs_BG_r1", extra_fields[("BG_restart", 1)], fields_lead["BG"])):
                rows = _field_noise_rows(a_, b_, sid, lead, pair)
                control_rows.extend(rows)
                ex = CV.exceedances([{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")} for r in rows], th)
                control_checks.append({"cycle": sid, "lead_h": lead, "pair": pair, "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]), "main": ex["main"], "alarm": ex["alarm"]})
            del extra_fields
        del fields_lead, targ_np, targ_t
    def _write_jsonl(path, rows):
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return {"path": str(path), "sha256": RX.sha_file(path), "n": len(rows)}
    main_meta = _write_jsonl(out / "main_records.jsonl", main_records)
    lead0_meta = _write_jsonl(out / "lead0_records.jsonl", lead0_records)
    extra_meta = _write_jsonl(out / "diag_extra_records.jsonl", extra_records) if scope == "diag" else None
    if scope == "diag":
        pd.DataFrame(noise_rows).to_csv(out / "field_noise_rep.csv", index=False)
        pd.DataFrame(control_rows).to_csv(out / "field_noise_controls.csv", index=False)
        RX.atomic_json(out / "control_checks.json", control_checks)
    RX.atomic_json(out / "fidelity.json", fidelity_rows)
    ws_cross_max = max(abs(r["sse_extra"]["ws10"] - r["sse_extra"]["ws10_path2"]) for r in (main_records + extra_records + lead0_records))
    ws_ok = bool(ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT))
    control_main = sum(c["n_main"] for c in control_checks) if scope == "diag" else 0
    control_main_lead6 = sum(c["n_main"] for c in control_checks if int(c["lead_h"]) == 6) if scope == "diag" else 0
    control_ok = bool(control_main_lead6 == 0)
    anchor_ok = True
    if scope == "diag":
        anchor_ok = bool(all(v.get("ok") for v in anchor["archived"].values())
                         and all(v.get("ok") for v in anchor["native_lead0"].values())
                         and all(v.get("ok") for v in anchor["lead6"].values()))
    anchor["ok"] = bool(anchor_ok)
    RX.atomic_json(out / "anchor_cycle.json", anchor)
    cyc_sum = {"schema": "research_v2_r2_5.score_cycle/1", "scope": scope, "cycle": sid, "ok": bool(anchor_ok and ws_ok and control_ok),
               "anchor_ok": anchor_ok, "ws10_crosscheck_max_abs_diff": ws_cross_max, "ws10_ok": ws_ok,
               "control_main_exceedances": control_main, "control_main_exceedances_lead6": control_main_lead6, "control_gate_ok": control_ok,
               "n_main_records": len(main_records), "n_extra_records": len(extra_records), "n_lead0_records": len(lead0_records),
               "main_records": main_meta, "lead0_records": lead0_meta, "diag_extra_records": extra_meta,
               "target_roundtrip_max_abs": target_rt_max, "fidelity_rows": len(fidelity_rows),
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_path),
               "device": dev_info, "wall_seconds": round(time.time() - t_all, 1), "at": RX.timestamp(), "binding_audit_count": len(binding.audit)}
    RX.atomic_json(out / "cycle_summary.json", cyc_sum)
    print("SCORE_CYCLE_DONE", json.dumps({"scope": scope, "cycle": sid, "ok": cyc_sum["ok"], "anchor_ok": anchor_ok, "ws_ok": ws_ok,
                                          "control_main": control_main, "wall_s": cyc_sum["wall_seconds"]}), flush=True)
    return 0 if cyc_sum["ok"] else 1


def _metric_rmse(metric, sse_arr, ws_arr, den, weights, std):
    from offgrid_da.research_v2.r2 import stats as RS
    return float(RS.metric_values_from_sums(metric, np.asarray(sse_arr, dtype=np.float64).sum(0), float(np.asarray(ws_arr, dtype=np.float64).sum()), den, weights, std))


def merge(scope: str, out_root: Path, lock_path: Path, lock: dict) -> int:
    t_all = time.time(); RX.require_run_id()
    ids = list(RX.DIAG_IDS) if scope == "diag" else list(RX.FIXED_IDS)
    cyc_root = out_root / "cycles"
    main_all = []; extra_all = []; lead0_all = []; noise_dfs = []; ctrl_dfs = []; ctrl_all = []; anchors = {}; cyc_summaries = {}; fidelity_all = []
    for sid in ids:
        d = cyc_root / sid; sp = d / "cycle_summary.json"
        if not sp.is_file() or not RX.read_json(sp).get("ok"):
            raise SystemExit(f"cycle {sid} scoring summary missing/not ok")
        sm = RX.read_json(sp); cyc_summaries[sid] = sm
        if (d / "fidelity.json").is_file(): fidelity_all.extend(RX.read_json(d / "fidelity.json"))
        main_all.extend(RX.read_jsonl(d / "main_records.jsonl"))
        lead0_all.extend(RX.read_jsonl(d / "lead0_records.jsonl"))
        if scope == "diag":
            extra_all.extend(RX.read_jsonl(d / "diag_extra_records.jsonl"))
            noise_dfs.append(pd.read_csv(d / "field_noise_rep.csv"))
            ctrl_dfs.append(pd.read_csv(d / "field_noise_controls.csv"))
            ctrl_all.extend(RX.read_json(d / "control_checks.json"))
        anchors[sid] = RX.read_json(d / "anchor_cycle.json")
    if scope == "diag":
        exp_main = len(ids) * RX.N_FORECAST_LEADS * 21
        exp_extra = len(ids) * RX.N_FORECAST_LEADS * (14 + 2)
        if len(main_all) != exp_main:
            raise SystemExit(f"diag main count {len(main_all)} != {exp_main}")
        if len(extra_all) != exp_extra:
            raise SystemExit(f"diag extra count {len(extra_all)} != {exp_extra}")
        records = main_all + extra_all
        cyc_ord = {s: i for i, s in enumerate(ids)}
        records.sort(key=lambda r: (cyc_ord[r["sample_id"]], r["lead_h"], r["arm"], r["replicate"], r["role"]))
        if len(lead0_all) != len(ids) * 21 * 2:
            raise SystemExit(f"diag lead0 count {len(lead0_all)} != {len(ids)*21*2}")
    else:
        # -------- old-arm reuse only after diag verification (checked by orchestrator / diag summary)
        binding = BX.R25Binding("r25_eval_target", lock=lock, run_dir=RX.RUN_DIR)
        old_sum_p, old_sum_sha = binding.frozen_path_verified("r2ext_score_summary")
        old_sum = RX.read_json(old_sum_p)
        if not (old_sum.get("ok") and old_sum.get("anchor_cycles_ok") and old_sum.get("anchor_s43_ok") and old_sum.get("ws10_crosscheck_ok")):
            raise SystemExit("old R2-ext formal score summary gates not ok — cannot reuse old arms")
        old_rec_path, old_rec_sha = binding.frozen_path_verified("r2ext_score_records")
        old_l0_path, old_l0_sha = binding.frozen_path_verified("r2ext_lead0_records")
        old_records = RX.read_jsonl(old_rec_path); old_lead0 = RX.read_jsonl(old_l0_path)
        allowed_old = set(RX.OLD_ARMS); keep_leads = {str(l) for l in RX.LEADS_FORECAST}
        old_main_sel = []
        for r in old_records:
            if r["arm"] in allowed_old and str(r["lead"]) in keep_leads:
                rr = dict(r); rr["schema"] = "research_v2_r2_5.score_record/1"; rr["action"] = RX.action_of_arm(r["arm"])[0]
                rr["source"] = "old_r2ext_formal_reused"
                rr["reused_from"] = {"path": str(old_rec_path), "sha256": old_rec_sha, "old_run_id": RX.R2EXT_RUN_ID}
                old_main_sel.append(rr)
        old_l0_sel = []
        for r in old_lead0:
            if r["arm"] in allowed_old and r["lead"] in ("0_archived", "0_native"):
                rr = dict(r); rr["schema"] = "research_v2_r2_5.score_record/1"; rr["action"] = RX.action_of_arm(r["arm"])[0]
                rr["source"] = "old_r2ext_formal_reused"
                rr["reused_from"] = {"path": str(old_l0_path), "sha256": old_l0_sha, "old_run_id": RX.R2EXT_RUN_ID}
                old_l0_sel.append(rr)
        if len(old_main_sel) != 48 * 7 * 4:
            raise SystemExit(f"old reused main count {len(old_main_sel)} != {48*7*4}")
        if len(old_l0_sel) != 48 * 7 * 2:
            raise SystemExit(f"old reused lead0 count {len(old_l0_sel)} != {48*7*2}")
        if len(main_all) != 48 * 14 * 4:
            raise SystemExit(f"new formal main count {len(main_all)} != {48*14*4}")
        if len(lead0_all) != 48 * 14 * 2:
            raise SystemExit(f"new formal lead0 count {len(lead0_all)} != {48*14*2}")
        records = main_all + old_main_sel
        cyc_ord = {s: i for i, s in enumerate(ids)}; arm_ord = {a_: i for i, a_ in enumerate(RX.ALL_ACTION_ARMS_ORDER())} if hasattr(RX, "ALL_ACTION_ARMS_ORDER") else {}
        records.sort(key=lambda r: (cyc_ord[r["sample_id"]], r["lead_h"], r["arm"], r["replicate"]))
        lead0_all = lead0_all + old_l0_sel
        lead0_all.sort(key=lambda r: (cyc_ord[r["sample_id"]], r["lead"], r["arm"], r["replicate"]))
    # semantics & duplicates
    seen = set(); sem_bad = []
    for r in records:
        cfg = RX.cycle_by_id(r["sample_id"])
        arm_ok = (r["seed"] == 0 and r["role"] == "control") if r["arm"] in RX.CONTROL_ARMS else RX.arm_binding_ok(r["arm"], int(r["seed"]))
        if not RX.record_time_semantics_ok(r, cfg) or not arm_ok or r["lead_h"] not in RX.LEADS_FORECAST:
            sem_bad.append([r["sample_id"], r.get("lead"), r.get("arm"), r.get("seed")])
        key = (r["sample_id"], r["lead_h"], r["arm"], r["seed"], r["replicate"], r["role"])
        if key in seen: sem_bad.append(["duplicate", key])
        seen.add(key)
    l0keys = set()
    for r in lead0_all:
        cfg = RX.cycle_by_id(r["sample_id"])
        if not RX.record_time_semantics_ok(r, cfg) or not RX.arm_binding_ok(r["arm"], int(r["seed"])):
            sem_bad.append(["lead0", r["sample_id"], r["lead"], r["arm"], r["seed"]])
        key = (r["sample_id"], r["lead"], r["arm"], r["replicate"])
        if key in l0keys: sem_bad.append(["lead0_dup", key])
        l0keys.add(key)
    if sem_bad:
        raise SystemExit(f"record semantics failure: {sem_bad[:5]}")
    def _write_jsonl(path, rows):
        with path.open("w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        return RX.sha_file(path)
    rec_path = out_root / ("records_diag.jsonl" if scope == "diag" else "records.jsonl")
    rec_sha = _write_jsonl(rec_path, records)
    l0_path = out_root / "lead0_records.jsonl"; l0_sha = _write_jsonl(l0_path, lead0_all)
    fid_path = out_root / "fidelity.csv"; pd.DataFrame(fidelity_all).to_csv(fid_path, index=False)
    if scope == "diag":
        noise_df = pd.concat(noise_dfs, ignore_index=True); noise_df.to_csv(out_root / "field_noise_rep.csv", index=False)
        ctrl_df = pd.concat(ctrl_dfs, ignore_index=True); ctrl_df.to_csv(out_root / "field_noise_controls.csv", index=False)
        RX.atomic_json(out_root / "control_checks.json", ctrl_all)
    # old replay reconciliation (diag) vs old R2-ext formal records on pooled 4 diag cycles, all 7 old arms, leads 6..24, 8 metrics
    recon = None; recon_ok = True
    if scope == "diag":
        from offgrid_da.research_v2.r2 import stats as RS
        stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]; den = 4 * float(MT.DEN_UNIT)
        old_by = {}
        oldp = RX.R2EXT_SCORE_RECORDS
        binding = BX.R25Binding("r25_eval_target", lock=lock, run_dir=RX.RUN_DIR)
        old_bytes = binding.frozen_bytes("r2ext_score_records")
        for line in old_bytes.decode().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            if r["sample_id"] in set(ids) and r["arm"] in set(RX.OLD_ARMS) and int(r["lead_h"]) in RX.LEADS_FORECAST and int(r["replicate"]) == 1:
                old_by[(r["sample_id"], int(r["lead_h"]), r["arm"])] = r
        new_by = {(r["sample_id"], int(r["lead_h"]), r["arm"]): r for r in records if r["role"] == "main" and r["arm"] in set(RX.OLD_ARMS) and r["replicate"] == 1}
        rows = []; max_diff = 0.0
        # include lead0_native replay vs old R2-ext formal lead0 records
        old_l0_bytes = binding.frozen_bytes("r2ext_lead0_records")
        old_l0 = {}
        for line in old_l0_bytes.decode().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            if r["sample_id"] in set(ids) and r["arm"] in set(RX.OLD_ARMS) and r["lead"] == "0_native" and int(r["replicate"]) == 1:
                old_l0[(r["sample_id"], r["arm"])] = r
        new_l0 = {(r["sample_id"], r["arm"]): r for r in lead0_all if r["lead"] == "0_native" and r["arm"] in set(RX.OLD_ARMS)}
        for arm in RX.OLD_ARMS:
            sse_new = np.zeros((len(ids), 82)); ws_new = np.zeros(len(ids)); sse_old = np.zeros((len(ids), 82)); ws_old = np.zeros(len(ids))
            for i, sid in enumerate(ids):
                rn = new_l0[(sid, arm)]; ro = old_l0[(sid, arm)]
                sse_new[i] = rn["sse"]; ws_new[i] = rn["sse_extra"]["ws10"]; sse_old[i] = ro["sse"]; ws_old[i] = ro["sse_extra"]["ws10"]
            for metric in RX.ALL_METRICS:
                vn = _metric_rmse(metric, sse_new, ws_new, den, weights, std); vo = _metric_rmse(metric, sse_old, ws_old, den, weights, std)
                rd = 100.0 * abs(vn - vo) / max(abs(vo), 1e-300); max_diff = max(max_diff, rd)
                rows.append({"lead_h": 0, "lead_kind": "0_native", "arm": arm, "metric": metric, "rmse_new_replay": vn, "rmse_old_r2ext": vo,
                             "abs_rel_diff_pct": rd, "ok": bool(rd <= RX.OLD_REPLAY_MAX_REL_RMSE_PCT)})
        for lead in RX.LEADS_FORECAST:
            for arm in RX.OLD_ARMS:
                sse_new = np.zeros((len(ids), 82)); ws_new = np.zeros(len(ids)); sse_old = np.zeros((len(ids), 82)); ws_old = np.zeros(len(ids))
                for i, sid in enumerate(ids):
                    rn = new_by[(sid, lead, arm)]; ro = old_by[(sid, lead, arm)]
                    sse_new[i] = rn["sse"]; ws_new[i] = rn["sse_extra"]["ws10"]; sse_old[i] = ro["sse"]; ws_old[i] = ro["sse_extra"]["ws10"]
                for metric in RX.ALL_METRICS:
                    vn = _metric_rmse(metric, sse_new, ws_new, den, weights, std)
                    vo = _metric_rmse(metric, sse_old, ws_old, den, weights, std)
                    rd = 100.0 * abs(vn - vo) / max(abs(vo), 1e-300)
                    max_diff = max(max_diff, rd)
                    rows.append({"lead_h": lead, "lead_kind": str(lead), "arm": arm, "metric": metric, "rmse_new_replay": vn, "rmse_old_r2ext": vo,
                                 "abs_rel_diff_pct": rd, "ok": bool(rd <= RX.OLD_REPLAY_MAX_REL_RMSE_PCT)})
        recon = {"rows": rows, "max_abs_rel_diff_pct": max_diff, "threshold_pct": RX.OLD_REPLAY_MAX_REL_RMSE_PCT,
                 "n_rows": len(rows), "ok": bool(all(r["ok"] for r in rows))}
        RX.atomic_json(out_root / "old_replay_reconciliation.json", recon)
        recon_ok = recon["ok"]
        old_reuse_ok = recon_ok
    else:
        old_reuse_ok = True
    anchor_cycles_ok = all(a.get("ok") for a in anchors.values()) if scope == "diag" else True
    ws_cross_max = max(abs(r["sse_extra"]["ws10"] - r["sse_extra"]["ws10_path2"]) for r in (records + lead0_all))
    ws_ok = bool(ws_cross_max <= 1e-9 * max(1.0, MT.DEN_UNIT))
    control_main = sum(c["n_main"] for c in ctrl_all) if scope == "diag" else 0
    control_main_lead6 = sum(c["n_main"] for c in ctrl_all if int(c["lead_h"]) == 6) if scope == "diag" else 0
    control_ok = bool(control_main_lead6 == 0) if scope == "diag" else True
    target_rt_max = max(float(cyc_summaries[s]["target_roundtrip_max_abs"]) for s in ids)
    ok = bool(anchor_cycles_ok and ws_ok and control_ok and old_reuse_ok)
    if scope == "diag":
        old_reuse_info = {"old_replay_reconciliation_ok": old_reuse_ok, "old_replay_reconciliation_max_rel_pct": recon["max_abs_rel_diff_pct"]}
    else:
        old_reuse_info = {"old_formal_summary_ok": bool(old_sum.get("ok")), "old_formal_summary_sha256": old_sum_sha,
                          "old_formal_records_sha256": old_rec_sha, "old_formal_lead0_sha256": old_l0_sha,
                          "old_main_records_reused": len(old_main_sel), "old_lead0_records_reused": len(old_l0_sel),
                          "old_arms": list(RX.OLD_ARMS), "diag_verified_in_state": True}
    n_main_total = len(records) if scope == "diag" else len(main_all) + len(old_main_sel)
    summary = {"schema": "research_v2_r2_5.score_summary/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": scope, "ids": ids,
               "n_cycles": len(ids), "n_records": len(records), "n_main_records": n_main_total, "n_extra_records": len(extra_all),
               "n_total_records_main_plus_lead0": len(records) + len(lead0_all),
               "n_new_main_records": len(main_all), "n_old_reused_main_records": len(old_main_sel) if scope == "formal" else 0,
               "n_lead0_records": len(lead0_all), "records_path": str(rec_path), "records_sha256": rec_sha,
               "lead0_records_path": str(l0_path), "lead0_records_sha256": l0_sha,
               "fidelity_csv": str(fid_path), "fidelity_sha256": RX.sha_file(fid_path),
               "field_noise_rep_csv": str(out_root / "field_noise_rep.csv") if scope == "diag" else None,
               "field_noise_rep_sha256": RX.sha_file(out_root / "field_noise_rep.csv") if scope == "diag" else None,
               "field_noise_controls_csv": str(out_root / "field_noise_controls.csv") if scope == "diag" else None,
               "field_noise_controls_sha256": RX.sha_file(out_root / "field_noise_controls.csv") if scope == "diag" else None,
               "den_unit": float(MT.DEN_UNIT), "strata_den": {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in ST.StaticFields().strata().items()},
               "ws10_crosscheck_max_abs_diff": ws_cross_max, "ws10_crosscheck_ok": ws_ok,
               "target_representation": "frozen R2/S43 normalized-decade float32 -> torch float32 denorm (same evaluation contract)",
               "target_roundtrip_max_abs": target_rt_max, "anchor_cycles_ok": anchor_cycles_ok,
               "old_reuse": old_reuse_info, "control_main_exceedances": control_main, "control_main_exceedances_lead6": control_main_lead6,
               "control_gate_ok": control_ok, "control_checks": ctrl_all if scope == "diag" else [],
               "cycle_summaries": {s: {"ok": cyc_summaries[s]["ok"], "sha256": RX.sha_file(cyc_root / s / "cycle_summary.json")} for s in ids},
               "anchor_cycles": {s: {"ok": anchors[s]["ok"], "sha256": RX.sha_file(cyc_root / s / "anchor_cycle.json")} for s in ids},
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_path),
               "budget": RX.budget_snapshot(), "wall_seconds": round(time.time() - t_all, 1), "at": RX.timestamp(), "ok": ok}
    RX.atomic_json(out_root / "score_summary.json", summary)
    print("SCORE_MERGE_DONE", json.dumps({"scope": scope, "ok": ok, "records": len(records), "lead0": len(lead0_all),
                                          "anchor_cycles_ok": anchor_cycles_ok, "ws_ok": ws_ok, "old_reuse_ok": old_reuse_ok}), flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cycle"); c.add_argument("--scope", required=True, choices=("formal", "diag")); c.add_argument("--cycle", required=True)
    c.add_argument("--out", required=True); c.add_argument("--lock", default=None)
    m = sub.add_parser("merge"); m.add_argument("--scope", required=True, choices=("formal", "diag")); m.add_argument("--out", required=True); m.add_argument("--lock", default=None)
    a = ap.parse_args()
    lock_path = Path(a.lock) if getattr(a, "lock", None) else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_path); out = Path(a.out)
    if a.cmd == "cycle":
        return score_cycle(a.scope, a.cycle, out, lock_path, lock)
    return merge(a.scope, out, lock_path, lock)


if __name__ == "__main__":
    sys.exit(main())
