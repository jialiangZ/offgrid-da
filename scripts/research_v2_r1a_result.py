#!/usr/bin/env python3
"""Research V2 · assemble a formal run's result.json from its artefacts when the training process finished its loop but the end-of-run
checks were re-run separately (``--final-only``): steps / best / timings come from last.pt, the ledger and the jsonl records.

    .venv/bin/python scripts/research_v2_r1a_result.py --recipe A0 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--recipe", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    R.ensure_run_root(); d = R.RUN_DIR / "r1a" / f"{a.recipe}_s{a.seed}"
    last = torch.load(d / "last.pt", map_location="cpu", weights_only=False); final = json.loads((d / "result.json").read_text()); cfg = json.loads((d / "config.json").read_text())
    hist = [json.loads(l) for l in (d / "validation.jsonl").read_text().splitlines() if l.strip()]
    tr = pd.read_json(d / "training.jsonl", lines=True) if (d / "training.jsonl").exists() else None
    seg = [e for e in R.ledger_events() if e.get("stage") == "R1a-train-segment" and e.get("recipe") == a.recipe and e.get("seed") == a.seed]
    vals = [e for e in R.ledger_events() if e.get("stage") == "R1a-validation" and e.get("recipe") == a.recipe and e.get("seed") == a.seed]
    gpu_h = sum(float(e.get("gpu_seconds", 0)) for e in seg + vals) / 3600
    best_rec = min((h for h in hist if h["step"] > 0), key=lambda h: (h["score"], h["step"]))
    result = {"recipe": a.recipe, "seed": a.seed, "experiment_id": R.EXP_ID, "finished": max(e["at"] for e in seg) if seg else None, "result_assembled_at": R.timestamp(), "assembled_from_artefacts": True,
              "git_head_training": cfg.get("git_head"), "git_head_final_checks": final.get("git_head"), "status": "MAX_STEPS" if int(last["step"]) == int(cfg["max_steps"]) else "EARLY_STOP",
              "steps": int(last["step"]), "best_step": int(last["best_step"]), "best_score": float(last["best"]), "early_stopped": bool(int(last["step"]) < int(cfg["max_steps"])),
              "equivalent_epochs": int(last["step"]) / R.R1A["updates_per_epoch"], "gpu_hours_total": gpu_h, "train_seconds": sum(float(e.get("train_seconds", 0)) for e in seg), "data_wait_seconds": sum(float(e.get("data_wait_seconds", 0)) for e in seg),
              "peak_MiB": float(tr["peak_MiB"].max()) if tr is not None else None, "parameters": cfg["parameters"], "signature": last["signature"], "device": cfg.get("device"), "cuda_visible_devices": cfg.get("device", {}).get("cuda_visible_devices"),
              "torch_version": final.get("torch_version"), "checks": final["checks"], "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_raw", "score_bg", "fit192_score", "fit192_score_raw", "t2m_rmse", "lr")} for h in hist],
              "best_validation": best_rec, "n_validations": len(hist), "ledger_segments": len(seg), "ledger_validation_events": len(vals), "best_pt_sha256": R.sha256_file(d / "best.pt"), "last_pt_sha256": R.sha256_file(d / "last.pt"),
              "io_rate_MiB_s_per_process": cfg.get("io_rate_MiB_s"), "workers": cfg.get("workers"), "deterministic": cfg.get("deterministic"), "user_authorized_parallel": (last["signature"] or {}).get("user_authorized_parallel"),
              "note": "the training process completed its loop (all validations and last.pt saved) and crashed only in the end-of-run checks; the checks were re-run with --final-only (research commit recorded) and this file was assembled from last.pt / ledger / jsonl"}
    if not (result["checks"]["ok"] and abs(result["best_score"] - result["checks"]["selected_full_val_score"]) <= 1e-12):
        raise SystemExit("final checks / best score mismatch")
    R.atomic_json(d / "result.json", result)
    print(json.dumps({k: result[k] for k in ("recipe", "seed", "status", "steps", "best_step", "best_score", "early_stopped", "gpu_hours_total", "peak_MiB", "n_validations", "ledger_segments")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
