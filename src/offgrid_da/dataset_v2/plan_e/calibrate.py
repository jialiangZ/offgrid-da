"""R2 — independent numerical calibration of the background chain (32 cycles, 2019), threshold lock, validation.

Protocol (plan E §2 R2): months 1/4/7/10 of 2019; day 5 → calibration, day 20 → validation; phases 00/06/12/18 → 16 + 16 cycles.
Per cycle: process A performs 2 independent forwards, a fresh process B 1 more (same environment: venv, checkpoint, regrid weights,
TF32 flags, GPU UUID).  Compared: 3 new-new pairs (A0–A1, A0–B0, A1–B0) and 3 new-old pairs (each new vs the 2026-12-11 file).
Thresholds = per channel × statistic |value| upper bound over the calibration new-new pairs × 1.5 (zero → strict equality); locked
with a sha256 before the validation set is evaluated.  New-old exceedances, bias directions and quantiles are listed separately and
never enter the calibration.  A validation exceedance triggers exactly one re-check on the same input (fresh process); the failure
record is kept; thresholds are never adjusted.  Unexplained exceedances or systematic bias stop batch publication.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import compare as CMP
from .binding import Binding

CAL_MONTHS = (1, 4, 7, 10); CAL_DAY = 5; VAL_DAY = 20; PHASES = (0, 6, 12, 18); YEAR = 2019
OLD_DIR = C.AIFS_EXP / "data/bg_aifs_train_2019"
FORWARD = C.ROOT / "scripts/dataset_v2_plan_e_forward.py"


def protocol_cycles() -> list[dict]:
    out = []
    for m in CAL_MONTHS:
        for day, split in ((CAL_DAY, "calibration"), (VAL_DAY, "validation")):
            for h in PHASES:
                v = pd.Timestamp(f"{YEAR}-{m:02d}-{day:02d} {h:02d}:00")
                out.append({"sample_id": C.sample_id(v), "valid": v, "split": split, "frames": [C.frame_stamp(v - pd.Timedelta(hours=12)), C.frame_stamp(v - pd.Timedelta(hours=6))]})
    assert len(out) == 32
    return out


def stage(cycles: list[dict], cal_dir: Path) -> Path:
    """Symlink every needed frame (and the constants file) into ``calibration/inputs/2019`` — same shards as production."""
    in_dir = cal_dir / "inputs" / str(YEAR); in_dir.mkdir(parents=True, exist_ok=True)
    link = cal_dir / "inputs" / "constants_0p25.npy.zst"; link.unlink(missing_ok=True); os.symlink(C.CONSTANTS, link)
    for c in cycles:
        for st in c["frames"]:
            dst = in_dir / f"{st}.npy.zst"
            if dst.exists() or dst.is_symlink():
                continue
            src = C.AIFS_INPUTS / str(YEAR) / f"{st}.npy.zst"
            if not src.exists():
                raise FileNotFoundError(src)
            os.symlink(src, dst)
    return in_dir


def run_forward(in_dir: Path, frames: list[str], out_dir: Path, repeats: int, label: str, gpu_uuid: str, log: Path) -> dict:
    cmd = [str(C.AIFS_VENV_PY), str(FORWARD), "--inputs", str(in_dir), "--stamps", *frames, "--out", str(out_dir), "--repeats", str(repeats), "--label", label]
    t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} CUDA_VISIBLE_DEVICES={gpu_uuid} cwd={C.ROOT} cmd={' '.join(cmd)}\n"); f.flush()
        p = subprocess.run(cmd, cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid})
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"forward failed ({label}) rc={p.returncode}; see {log}")
    rec = C.read_json(out_dir / f"{label}_record.json"); rec["wall_s"] = round(wall, 2); rec["cmd"] = cmd
    return rec


def expected_for(c: dict, rec: dict) -> dict:
    return {"sample_id": c["sample_id"], "valid_utc": c["valid"].strftime("%Y-%m-%dT%H:%M:%SZ"), "aifs_frames": c["frames"], "checkpoint_sha256": C.CKPT_SHA,
            "weight_matrices": rec["weight_matrices"], "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "shapes": [82, 121, 240]}


def calibrate(run_dir: Path, gpu_index: int = 3, force: bool = False) -> dict:
    cal_dir = run_dir / "calibration"; cal_dir.mkdir(parents=True, exist_ok=True); log = run_dir / "logs/calibration.log"; log.parent.mkdir(parents=True, exist_ok=True)
    result_path = cal_dir / "calibration.json"
    if result_path.exists() and not force:
        return C.read_json(result_path)
    cycles = protocol_cycles(); in_dir = stage(cycles, cal_dir)
    gpu = C.pick_idle_gpu(gpu_index); uuid = gpu["uuid"]
    C.check_budget(planned_gpu_seconds=32 * 3 * 8 + 32 * 10)
    binding = Binding("calibration_2019")
    records = []; t_all = time.time(); gpu_s = 0.0
    for i, c in enumerate(cycles):
        out = cal_dir / c["sample_id"]; out.mkdir(parents=True, exist_ok=True)
        recA_path = out / "A_record.json"; recB_path = out / "B_record.json"
        if not (recA_path.exists() and recB_path.exists()):
            recA = run_forward(in_dir, c["frames"], out, 2, "A", uuid, log); gpu_s += recA["wall_s"]
            recB = run_forward(in_dir, c["frames"], out, 1, "B", uuid, log); gpu_s += recB["wall_s"]
        else:
            recA = C.read_json(recA_path); recB = C.read_json(recB_path)
        if recA["env"]["cuda_visible_devices"] != uuid or recB["env"]["cuda_visible_devices"] != uuid:
            raise RuntimeError(f"{c['sample_id']}: recorded GPU uuid differs from this run's GPU — restart calibration with --force")
        exp = expected_for(c, recA)
        old = OLD_DIR / f"state_{C.stamp_of(c['valid'])}.npz"
        old_sha = C.sha256_file(old)
        pairs = {"new_new": [("A0", out / "A0.npz", out / "A1.npz", recA), ("A0B", out / "A0.npz", out / "B0.npz", recA), ("A1B", out / "A1.npz", out / "B0.npz", recA)],
                 "new_old": [("A0_old", out / "A0.npz", old, recA), ("A1_old", out / "A1.npz", old, recA), ("B0_old", out / "B0.npz", old, recB)]}
        comps = {}
        for grp, lst in pairs.items():
            for name, newp, refp, rec in lst:
                comp = CMP.compare_states(newp, refp, exp, rec); comp["pair"] = name; comp["group"] = grp; comps[f"{grp}:{name}"] = comp
        records.append({"sample_id": c["sample_id"], "split": c["split"], "valid_utc": exp["valid_utc"], "frames": c["frames"], "frame_sha256": recA["frame_sha256"], "old_sha256": old_sha,
                        "env_A": recA["env"], "env_B": recB["env"], "env_equal": {k: recA["env"][k] == recB["env"][k] for k in recA["env"] if k not in ("pid", "seed")},   # pid and the PyTorch initial seed are process-random (recorded, not compared): the forward has no stochastic op
                        "seeds": [recA["env"].get("seed"), recB["env"].get("seed")], "pids": [recA["env"]["pid"], recB["env"]["pid"]],
                        "forward_seconds": {"A": recA["forward_seconds"], "B": recB["forward_seconds"]}, "comparisons": comps})
        C.ledger_add("calibration", stage="D4.1-R2", sample_id=c["sample_id"], gpu_seconds=recA.get("wall_s", 0) + recB.get("wall_s", 0), gpu_uuid=uuid, parallelism="serial", cache="warm (2019 shards read by the C+ pilot)" if i < 4 else "warm")
        if (i + 1) % 8 == 0:
            print(f"calibration {i + 1}/32 cycles", flush=True)
    # ---- thresholds from calibration new-new only
    cal_new_new = [r["comparisons"][k] for r in records if r["split"] == "calibration" for k in r["comparisons"] if k.startswith("new_new")]
    ident_ok = all(c["identity_all"] for r in records for c in r["comparisons"].values())
    ub = CMP.upper_bounds(cal_new_new); th = CMP.lock_thresholds(ub, 1.5)
    # ---- calibration new-old (listed, never mixed)
    cal_new_old = [(r["sample_id"], k, r["comparisons"][k]) for r in records if r["split"] == "calibration" for k in r["comparisons"] if k.startswith("new_old")]
    # ---- validation
    val_new_new = [(r["sample_id"], k, r["comparisons"][k]) for r in records if r["split"] == "validation" for k in r["comparisons"] if k.startswith("new_new")]
    val_new_old = [(r["sample_id"], k, r["comparisons"][k]) for r in records if r["split"] == "validation" for k in r["comparisons"] if k.startswith("new_old")]
    exc_val = [{"sample_id": s, "pair": k, **e} for s, k, comp in val_new_new for e in CMP.exceedances(comp, th)]
    exc_cal_newold = [{"sample_id": s, "pair": k, **e} for s, k, comp in cal_new_old for e in CMP.exceedances(comp, th)]
    exc_val_newold = [{"sample_id": s, "pair": k, **e} for s, k, comp in val_new_old for e in CMP.exceedances(comp, th)]
    # one re-check per exceeding validation pair, same input, fresh process; failure record kept
    rechecks = []
    for e in exc_val:
        c = next(x for x in cycles if x["sample_id"] == e["sample_id"]); out = cal_dir / c["sample_id"]
        recR = run_forward(in_dir, c["frames"], out, 1, "R", uuid, log); gpu_s += recR["wall_s"]
        comp = CMP.compare_states(out / "R0.npz", out / "A0.npz", expected_for(c, recR), recR); comp["pair"] = "R0_A0"; comp["group"] = "recheck"
        rechecks.append({"sample_id": e["sample_id"], "trigger": e, "comparison": comp, "exceedances": CMP.exceedances(comp, th)})
    # systematic bias (new-old, validation): same sign in ≥ 15/16 cycles per channel, median |bias| listed
    bias_rows = []
    for ch in C.CHANNELS_SHORT:
        vals = [next(r["bias"] for r in comp["per_channel"] if r["channel"] == ch) for _, _, comp in val_new_old if _.endswith("B0_old")]
        signs = np.sign(vals); frac = float(np.abs(np.mean(signs > 0) - 0.5) * 2) if vals else 0.0
        bias_rows.append({"channel": ch, "unit": C.CHANNEL_UNITS[ch], "n": len(vals), "frac_positive": float(np.mean(signs > 0)), "median_bias": float(np.median(vals)), "q05": float(np.quantile(vals, .05)), "q95": float(np.quantile(vals, .95)),
                          "systematic": bool(len(vals) >= 8 and (np.mean(signs > 0) >= 0.9375 or np.mean(signs > 0) <= 0.0625))})
    systematic = [b for b in bias_rows if b["systematic"]]
    # bias direction summary (new-old) for the report
    result = {"generated": C.timestamp(), "git_head": C.git_head(), "protocol": {"year": YEAR, "months": CAL_MONTHS, "calibration_day": CAL_DAY, "validation_day": VAL_DAY, "phases": PHASES, "n_cycles": 32, "n_calibration": 16, "n_validation": 16,
               "repeats": {"process_A": 2, "process_B": 1}, "pairs_per_cycle": {"new_new": 3, "new_old": 3}, "threshold_rule": th["rule"], "factor": 1.5},
              "gpu": gpu, "env_A_first": records[0]["env_A"], "env_B_first": records[0]["env_B"], "all_env_equal_between_processes": all(all(r["env_equal"].values()) for r in records),
              "all_process_pairs_distinct": all(len(set(r["pids"])) == 2 for r in records), "identity_all": ident_ok, "identity_failures": [{"sample_id": r["sample_id"], "pair": k, "checks": {kk: vv for kk, vv in c["identity"].items() if not vv}} for r in records for k, c in r["comparisons"].items() if not c["identity_all"]],
              "thresholds": th, "calibration_new_new_upper_bounds": ub,
              "calibration_new_old_exceedances": exc_cal_newold, "validation_new_new_exceedances_before_recheck": exc_val, "validation_new_old_exceedances": exc_val_newold,
              "rechecks": rechecks, "validation_new_new_exceedances_after_recheck": sum(len(r["exceedances"]) for r in rechecks),
              "new_old_bias_by_channel": bias_rows, "systematic_bias_channels": systematic,
              "forward_seconds": {"A_first": records[0]["forward_seconds"]["A"], "B": records[0]["forward_seconds"]["B"], "median_B": float(np.median([r["forward_seconds"]["B"][0] for r in records]))},
              "gpu_seconds_this_calibration": round(gpu_s, 1), "wall_s": round(time.time() - t_all, 1), "records": records}
    unexplained = (not ident_ok) or result["validation_new_new_exceedances_after_recheck"] > 0 or bool(systematic)
    result["verdict"] = {"pass": not unexplained, "batch_publication_allowed": not unexplained,
                         "reasons": ([] if ident_ok else ["identity failure"]) + ([] if result["validation_new_new_exceedances_after_recheck"] == 0 else ["validation new-new exceedance persists after one same-input re-check"]) + ([] if not systematic else [f"systematic new-old bias in {len(systematic)} channels"]),
                         "note": "new-old exceedances are listed for information (the 2026-12-11 files were produced by the same non-deterministic bf16 chain); they are not a criterion. Small-sample empirical bounds: 16 calibration cycles of one year."}
    C.atomic_json(cal_dir / "thresholds.json", th); C.atomic_json(result_path, result)
    pd.DataFrame([{"sample_id": s, "split": next(x["split"] for x in cycles if x["sample_id"] == s), "pair": k, **{st: v for st, v in [("bias", max(abs(r["bias"]) for r in comp["per_channel"])), ("rmse_max", max(r["rmse"] for r in comp["per_channel"])), ("abs_max", max(r["abs_max"] for r in comp["per_channel"]))]}} for s, k, comp in [(r["sample_id"], k, c) for r in records for k, c in r["comparisons"].items()]]).drop_duplicates().to_csv(cal_dir / "pairs_overview.csv", index=False)
    pd.DataFrame(bias_rows).to_csv(cal_dir / "new_old_bias_by_channel.csv", index=False)
    df = pd.DataFrame([{**{"sample_id": s, "pair": k, "group": grp}, **{st: next(r[st] for r in comp["per_channel"] if r["channel"] == ch) for st in C.STATS}, "unit": C.CHANNEL_UNITS[ch]} for ch in ("2t", "10u", "10v", "msl", "t_850", "u_500", "z_500", "q_850", "w_500") for s, k, comp in [(r["sample_id"], k, c) for r in records for k, c in r["comparisons"].items()] for grp in [comp["group"]]])
    df.to_csv(cal_dir / "key_channels_by_pair.csv", index=False)
    C.storage_checkpoint(stage="D4.1-R2-calibration")
    return result


def summary_lines(res: dict) -> list[str]:
    th = res["thresholds"]["channels"]
    def fmt(ch, st): return f"{ch}:{st}={th[ch][st]:.3g}"
    keys = [fmt(ch, st) for ch in ("2t", "10u", "msl", "t_850", "u_500", "z_500", "q_850", "w_500") for st in ("abs_max", "rmse")]
    return [f"verdict {res['verdict']}", f"identity_all {res['identity_all']} env_equal {res['all_env_equal_between_processes']} distinct_pids {res['all_process_pairs_distinct']}",
            f"thresholds (×1.5 of calibration new-new): " + " ".join(keys[:16]), f"cal new-old exceedances {len(res['calibration_new_old_exceedances'])}, val new-new before/after recheck {len(res['validation_new_new_exceedances_before_recheck'])}/{res['validation_new_new_exceedances_after_recheck']}, val new-old exceedances {len(res['validation_new_old_exceedances'])}",
            f"systematic bias channels {len(res['systematic_bias_channels'])} {[b['channel'] for b in res['systematic_bias_channels']][:12]}", f"GPU s {res['gpu_seconds_this_calibration']} wall {res['wall_s']}"]
