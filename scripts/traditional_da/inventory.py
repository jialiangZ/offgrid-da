#!/usr/bin/env python3
"""Asset inventory for traditional DA v1 (3D-Var / LETKF comparison).

Read-only audit: hashes frozen forecast assets, DA/NC checkpoints, background
manifests, normalization and loss statistics; verifies grid/channel layout and
sample splits; records environment versions and running-task context.

Output: outputs/traditional_da_v1/assets/asset_inventory.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS, PRESSURE, SURFACE, LEVEL, read_state  # noqa: E402

OUT = ROOT / "outputs/traditional_da_v1/assets"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    return {"path": str(path), "exists": True, "size_bytes": path.stat().st_size,
            "sha256": sha256(path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv: dict = {"schema": "traditional_da_v1_assets", "root": str(ROOT)}

    inv["git"] = {
        "head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip(),
        "status_short": subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"]).decode().splitlines(),
    }

    freeze = ROOT / "outputs/forecast_freeze/archesweather_250k_20261031"
    fz_manifest = json.loads((freeze / "manifest.json").read_text())
    inv["forecast_freeze"] = {
        "manifest": entry(freeze / "manifest.json"),
        "checkpoint": entry(freeze / "checkpoint.ckpt"),
        "config": entry(freeze / "config.yaml"),
        "normalization_stats": entry(freeze / "normalization_stats.pt"),
        "worktree_patch": entry(freeze / "geoarches_worktree.patch"),
        "expected_sha256": {k: fz_manifest[k]["sha256"] for k in ("checkpoint", "config", "normalization")},
    }
    geo = ROOT / "experiments/archesweather-reproduction/geoarches"
    head = subprocess.check_output(["git", "-C", str(geo), "rev-parse", "HEAD"]).decode().strip()
    patch = hashlib.sha256(subprocess.check_output(["git", "-C", str(geo), "diff", "--binary", "HEAD"])).hexdigest()
    inv["forecast_freeze"]["geoarches_head"] = head
    inv["forecast_freeze"]["geoarches_worktree_patch_sha256"] = patch
    inv["forecast_freeze"]["implementation_matches_freeze"] = (
        head == fz_manifest["geoarches"]["head"] and patch == fz_manifest["geoarches"]["worktree_patch_sha256"])

    inv["checkpoints"] = {}
    for name, rel in {
        "da09_s42": "outputs/single_da_09_full82_loss_balanced/seed42/da/formal/best.pt",
        "da09_s43": "outputs/single_da_09_full82_loss_balanced/seed43/da/formal/best.pt",
        "da11_s42": "outputs/single_da_11_multiscale/seed42/da/formal/best.pt",
        "da11_s43": "outputs/single_da_11_multiscale/seed43/da/formal/best.pt",
        "nc_s42": "outputs/single_da_09_full82_loss_balanced/seed42/neural_correction/formal/best.pt",
        "nc_s43": "outputs/single_da_09_full82_loss_balanced/seed43/neural_correction/formal/best.pt",
    }.items():
        p = ROOT / rel
        inv["checkpoints"][name] = entry(p)
        cfg = p.parent / "config.json"
        if cfg.exists():
            inv["checkpoints"][name]["config"] = json.loads(cfg.read_text()).get("model")

    inv["backgrounds"] = {}
    for name, rel in {
        "train_val_2018_2021": "outputs/single_da_05_input82_ablation/backgrounds/manifest.json",
        "test_2022": "outputs/fullstate_backgrounds_test_2022/manifest.json",
    }.items():
        p = ROOT / rel
        m = json.loads(p.read_text())
        years = {}
        for s in m["samples"]:
            y = s["valid_utc"][:4]
            years[y] = years.get(y, 0) + 1
        inv["backgrounds"][name] = {
            "manifest": entry(p), "n_samples": len(m["samples"]), "complete": m.get("complete"),
            "per_year": years, "checkpoint_sha256": m.get("checkpoint_sha256"),
            "first": m["samples"][0]["valid_utc"], "last": m["samples"][-1]["valid_utc"],
        }
        # verify one sample file hash + layout
        s = m["samples"][len(m["samples"]) // 2]
        f = p.parent / s["file"]
        ok = sha256(f) == s["sha256"]
        state = read_state(f)
        inv["backgrounds"][name]["spot_check"] = {
            "file": s["file"], "sha_matches": ok, "shape": list(state.shape),
            "finite": bool(np.isfinite(state).all())}

    inv["normalization"] = {
        "da_full82": entry(ROOT / "outputs/single_da_05_input82_ablation/normalization.json"),
        "legacy_t2m_v2": entry(ROOT / "outputs/normalization/arches_train_2018_2020.json"),
        "loss_statistics": entry(ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"),
    }
    stats = json.loads((ROOT / "outputs/single_da_05_input82_ablation/normalization.json").read_text())
    inv["normalization"]["train_cycles"] = stats["train_cycles"]
    inv["normalization"]["channel_order_ok"] = stats["channel_names"] == CHANNELS

    inv["observations"] = {}
    cache = ROOT / "outputs/metar_multivar_cache"
    sigs = sorted(p.name for p in cache.iterdir() if p.is_dir())
    inv["observations"]["token_cache_signatures"] = sigs
    inv["observations"]["token_files"] = {s: len(list((cache / s).glob("*.pt"))) for s in sigs}
    inv["observations"]["raw_metar_cache_files"] = len(list((ROOT / "outputs/cache").glob("*")))

    inv["reference_era5"] = {
        "dir": str(ROOT / "experiments/archesweather-reproduction/data/era5_240/full"),
        "files_2021": sorted(p.name for p in (ROOT / "experiments/archesweather-reproduction/data/era5_240/full").glob("era5_240_2021_*h.nc")),
        "files_2022": sorted(p.name for p in (ROOT / "experiments/archesweather-reproduction/data/era5_240/full").glob("era5_240_2022_*h.nc")),
    }

    inv["channels"] = {"surface": SURFACE, "level": LEVEL, "pressure_hpa": PRESSURE,
                       "n_channels": len(CHANNELS), "order": CHANNELS}
    inv["grid"] = {"latitude": "90..-90 step -1.5 (121)", "longitude": "0..358.5 step 1.5 (240)"}

    import numpy, scipy, torch, pandas, xarray  # noqa: E402
    inv["environment"] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "pandas": pandas.__version__, "xarray": xarray.__version__,
        "cuda_available": torch.cuda.is_available(),
        "venv": str(ROOT / ".venv"),
    }
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        inv["environment"]["gpus"] = r.stdout.strip().splitlines()
    except Exception:
        inv["environment"]["gpus"] = "unavailable"

    inv["known_conventions"] = {
        "full_year_2021_anchor_T2M_RMSE_K": 0.441409069,
        "anchor_source": "outputs/single_da_09_full82_loss_balanced/seed42/da/formal/validation.jsonl (baseline, 1460 cycles)",
        "stride4_00Z_subset_background_T2M_K": 0.4203,
        "subset_note": "0.42 vs 0.44 difference = diurnal-phase sampling (00Z-only subset vs all four 6h phases) and model generation (da_11 0.4284 full-year vs da_09 0.4349); see docs/EXPERIMENT_REGISTRY.md S6 and step6 report",
        "obs_variable_ids": {"0": "T2M", "1": "U10", "2": "V10", "3": "dewpoint", "4": "MSLP"},
        "surface_channel_ids": {"U10": 0, "V10": 1, "T2M": 2, "MSLP": 3},
        "mslp_unit": "Pa (never hPa, never altimeter)",
    }

    path = OUT / "asset_inventory.json"
    path.write_text(json.dumps(inv, indent=1) + "\n")
    print(f"wrote {path}")
    print("forecast implementation matches freeze:", inv["forecast_freeze"]["implementation_matches_freeze"])
    for k, v in inv["backgrounds"].items():
        print(f"backgrounds {k}: n={v['n_samples']} complete={v['complete']} spot={v['spot_check']}")


if __name__ == "__main__":
    main()
