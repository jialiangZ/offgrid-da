#!/usr/bin/env python3
"""Research V2 · export small GitHub tables for the R1a report from the HDD run dir (read-only; no code bound into training signatures).

    .venv/bin/python scripts/research_v2_r1a_export.py            # validation curves, per-channel / strata / gate tables → r1a/tables/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def main() -> int:
    R.ensure_run_root(); out = R.RUN_DIR / "r1a/tables"; out.mkdir(parents=True, exist_ok=True); st = ST.decade_stats(); w, std = st["weights"], st["std"]
    old = EV.old_a_reference()
    # ---- validation curves (EMA / RAW / BG / fit-192) per run
    curves = []
    for run in sorted((R.RUN_DIR / "r1a").glob("*_s4[23]")):
        if "attempt" in run.name:
            continue
        for h in read_jsonl(run / "validation.jsonl"):
            v = EV.read_jsonl(run / f"per_cycle_val_{h['label']}.jsonl") if (run / f"per_cycle_val_{h['label']}.jsonl").exists() else None
            row = {"run": run.name, "step": h["step"], "epoch": h["epoch"], "score_ema": h["score"], "score_raw": h["score_raw"], "score_bg": h["score_bg"], "fit192_ema": h["fit192_score"], "fit192_raw": h["fit192_score_raw"],
                   "gap_fit_minus_val_ema": h["fit192_score"] - h["score"], "t2m_rmse_K": h["t2m_rmse"], "u10_rmse_ms": h["u10_rmse"], "v10_rmse_ms": h["v10_rmse"], "mslp_rmse_Pa": h["mslp_rmse"], "lr": h["lr"],
                   "weight_l2": h.get("weight_l2"), "ema_weight_l2": h.get("ema_weight_l2"), "val_seconds": h["val_seconds"]}
            if v:
                sse, n = EV.pooled(v); den = EV.pooled_den(v); mse_n = sse / den / std ** 2
                row.update({"u10_rmse_old_a_s42": EV.rmse(EV.pooled(old[42]["per_cycle"], key="sse_physical")[0], EV.pooled_den(old[42]["per_cycle"]), std, "10u"), "v10_rmse_old_a_s42": EV.rmse(EV.pooled(old[42]["per_cycle"], key="sse_physical")[0], EV.pooled_den(old[42]["per_cycle"]), std, "10v")})
            curves.append(row)
    pd.DataFrame(curves).to_csv(out / "validation_curves.csv", index=False)
    # ---- per-channel physical RMSE: BG / old-A s42,s43 / each run's selected EMA (per_cycle_val_selected.jsonl)
    cols = {"BG": None, "old_A_s42": old[42]["per_cycle"], "old_A_s43": old[43]["per_cycle"]}
    for run in sorted((R.RUN_DIR / "r1a").glob("*_s4[23]")):
        if "attempt" in run.name:
            continue
        pc = run / "per_cycle_val_selected.jsonl"
        if pc.exists():
            cols[f"{run.name}_selected"] = read_jsonl(pc)
    rows = []
    for name, recs in cols.items():
        if recs is None:
            recs = old[42]["per_cycle"]
        bg = name == "BG"; key = "sse_physical" if name.startswith("old_A") else "sse"          # BG: the *_bg field of the same records (old-A records carry both)
        sse, n = EV.pooled(recs, key=key, bg=bg); den = EV.pooled_den(recs); mse_n = sse / den / std ** 2
        rows.append({"arm": name, "score": MT.score_from_sse(sse, den, w, std), **{f"rmse_{c}": float(np.sqrt(mse_n[i]) * std[i]) for i, c in enumerate(C.CHANNELS_SHORT)}})
    pd.DataFrame(rows).to_csv(out / "physical_rmse_by_channel.csv", index=False)
    # ---- strata (land / ocean / high / low / phase / season / ocean×06-18Z wind) for the same arms
    srows = []
    for name, recs in cols.items():
        if recs is None:
            recs = old[42]["per_cycle"]
        bg = name == "BG"; key = "sse_physical" if name.startswith("old_A") else "sse"
        for k in ("land", "ocean", "high_terrain", "low_terrain"):
            s_, n_ = EV.pooled(recs, key=key, stratum=k, bg=bg); d_ = EV.pooled_den(recs, stratum=k); m_ = s_ / d_ / std ** 2
            srows.append({"arm": name, "stratum": k, "n": n_, "score": MT.score_from_sse(s_, d_, w, std), **{f"{c}_rmse": float(np.sqrt(m_[i]) * std[i]) for i, c in enumerate(("10u", "10v", "2t", "msl"))}})
        for h in (0, 6, 12, 18):
            s_, n_ = EV.pooled(recs, key=key, hours=(h,), bg=bg); d_ = EV.pooled_den(recs, hours=(h,)); srows.append({"arm": name, "stratum": f"phase_{h:02d}Z", "n": n_, "score": MT.score_from_sse(s_, d_, w, std)})
        for season, months in {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}.items():
            sub = [r for r in recs if r["month"] in months]; s_, n_ = EV.pooled(sub, key=key, bg=bg); d_ = EV.pooled_den(sub); srows.append({"arm": name, "stratum": season, "n": n_, "score": MT.score_from_sse(s_, d_, w, std)})
        s_, n_ = EV.pooled(recs, key=key, stratum="ocean", hours=(6, 18), bg=bg); d_ = EV.pooled_den(recs, stratum="ocean", hours=(6, 18)); m_ = s_ / d_ / std ** 2
        srows.append({"arm": name, "stratum": "ocean_x_06_18Z", "n": n_, **{f"{c}_rmse": float(np.sqrt(m_[i]) * std[i]) for i, c in enumerate(("10u", "10v"))}})
    pd.DataFrame(srows).to_csv(out / "strata.csv", index=False)
    # ---- training-side diagnostics per validation block (epochs.jsonl) + result summaries
    ep = []
    for run in sorted((R.RUN_DIR / "r1a").glob("*_s4[23]")):
        if "attempt" in run.name:
            continue
        for e in read_jsonl(run / "epochs.jsonl"):
            ep.append({"run": run.name, **e})
    pd.DataFrame(ep).to_csv(out / "training_blocks.csv", index=False)
    summ = []
    for run in sorted((R.RUN_DIR / "r1a").glob("*_s4[23]")):
        if "attempt" in run.name:
            continue
        rp = run / "result.json"
        if rp.exists():
            r = json.loads(rp.read_text()); summ.append({"run": run.name, "status": r["status"], "steps": r["steps"], "best_step": r["best_step"], "best_score": r["best_score"], "early_stopped": r["early_stopped"], "equivalent_epochs": r["equivalent_epochs"],
                                                          "gpu_hours_total": r["gpu_hours_total"], "train_seconds": r["train_seconds"], "data_wait_seconds": r["data_wait_seconds"], "peak_MiB": r["peak_MiB"], "best_pt_sha256": r["best_pt_sha256"], "reload_ok": r["checks"]["ok"],
                                                          "selected_full_val_score": r["checks"]["selected_full_val_score"]})
    pd.DataFrame(summ).to_csv(out / "runs_summary.csv", index=False)
    for f in sorted(out.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
