"""Shared pieces for H6 + additional sources (ACARS / drifting buoys) — plan obs_selection_h6 §C0 (experiment ID ``obs_selection_h6``).

Additive with respect to ``obs_time_lib``: the H6 base sample (AIFS background, ERA5 target, METAR L6/H6 tokens, history) comes
verbatim from ``obs_time_lib.ExpData``; the additional source tokens come from the per-cycle source caches
(``offgrid_da.obs_sources.cache``).  The optimisation recipe is the obs_time / Step 8.5 recipe unchanged.

Arms (one ``MultisourceAnalysisModel`` with the temporal module + two ``SourceBranch``; the arm only sets the per-source mode):
  b0     : aircraft off, drifter off                (== H6 model of the same seed, bitwise)
  a_*    : aircraft full / meta / wind, drifter off
  d_*    : drifter full / meta, aircraft off
  ad_*   : both, modes per source
Modes: ``off`` branch skipped; ``meta`` numeric dims zeroed (values + innovations); ``wind`` the wind-masked dims zeroed
(ACARS: T and its innovation); ``full`` everything (``offgrid_da.models.source_branch``).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import obs_time_lib as olib  # noqa: E402
import step8_5_scaling_lib as lib  # noqa: E402
from offgrid_da.models.multisource_analysis import MultisourceAnalysisModel  # noqa: E402
from offgrid_da.obs_sources import cache as sc  # noqa: E402
from offgrid_da.obs_sources.common import LAYOUTS, NUMERIC_DIMS, WIND_MASK_DIMS, SOURCE_MODES, SOURCES, C0_DIR  # noqa: E402

EXP_ID = "obs_selection_h6"
OUT = C0_DIR
RUNS = OUT / "runs"
CONFIGS = OUT / "configs"
ARMS = ("b0", "a_full", "a_meta", "a_wind", "d_full", "d_meta", "ad_full", "ad_meta", "ad_wind")
ARM_LABEL = {"b0": "H6 (both sources off)", "a_full": "H6 + ACARS (T, u, v)", "a_meta": "H6 + ACARS metadata only", "a_wind": "H6 + ACARS wind only (T closed)",
             "d_full": "H6 + drifting buoys (T2M, MSLP; wind masked)", "d_meta": "H6 + drifting buoy metadata only", "ad_full": "H6 + ACARS + drifting buoys",
             "ad_meta": "H6 + ACARS meta + drifter meta", "ad_wind": "H6 + ACARS wind + drifter full"}
SRC_KEYS = ("features", "mask", "locations")


def arm_modes(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    if arm == "b0":
        return {"aircraft": "off", "drifter": "off"}
    src, mode = arm.split("_", 1)
    if src == "ad":
        if mode == "full": return {"aircraft": "full", "drifter": "full"}
        if mode == "meta": return {"aircraft": "meta", "drifter": "meta"}
        if mode == "wind": return {"aircraft": "wind", "drifter": "full"}
    return {"aircraft": mode if src == "a" else "off", "drifter": mode if src == "d" else "off"}


def cache_signatures() -> dict:
    """Signature of the caches built with the CURRENT code (common.source_signature over the source module's default params); the
    manifest must exist for exactly that signature, so stale caches (e.g. C0's same-name-only read range) can never be picked up."""
    out = {}
    for s in SOURCES:
        sig = sc.source_signature(s, sc.resolved_params(s))
        man = sc.CACHE_ROOT / s / sig / "manifest.json"
        if not man.exists():
            raise FileNotFoundError(f"source cache for the current code signature {sig[:12]}… missing for {s}; run python -m offgrid_da.obs_sources.cache {s}")
        assert json.loads(man.read_text())["signature"] == sig
        out[s] = sig
    return out


def cache_dirs():
    sigs = cache_signatures()
    return {s: sc.CACHE_ROOT / s / sigs[s] for s in SOURCES}


ACARS_BAND_EDGES = (300.0, 500.0, 700.0, 850.0)      # plan @ c8f69b1 §1: p<300, 300-500, 500-700, 700-850, >=850 hPa


def branch_config(radius_km: float = 1000.0, max_tokens: int = 12, max_tokens_drifter: int | None = None, selection: str = "nearest", radius_km_drifter: float | None = None) -> dict:
    """Per-source branch config.  ``selection`` ("nearest" | "stratified") and ``radius_km``/``max_tokens`` apply to ACARS; drifters have a
    single pressure level so they are always "nearest" with their own budget (``max_tokens_drifter``, default = max_tokens)."""
    return {s: {"in_features": len(LAYOUTS[s]), "numeric_dims": NUMERIC_DIMS[s], "wind_mask_dims": WIND_MASK_DIMS[s],
                "radius_km": radius_km if s == "aircraft" else (radius_km if radius_km_drifter is None else radius_km_drifter),
                "max_tokens": max_tokens if s == "aircraft" else (max_tokens if max_tokens_drifter is None else max_tokens_drifter),
                "selection": selection if s == "aircraft" else "nearest", "band_edges": ACARS_BAND_EDGES if s == "aircraft" else None} for s in SOURCES}


class SourceExpData(olib.ExpData):
    """obs_time ExpData (H6 tokens + history) plus the source token blocks of the cycle.

    ``sources`` (module-level: pickled into spawn workers) = {name: mode}.  A source cache file with ``status == archive_missing``
    is loaded as an EMPTY block with a warning flag (``src_<name>_archive_missing``), so the training/evaluation loop can count
    archive gaps separately from real emptiness; a missing cache file raises (that is a pipeline error, not data).
    """
    sources = {"aircraft": "off", "drifter": "off"}
    strict_sources = False

    def __init__(self, root, split):
        super().__init__(root, split)
        self.sources = dict(SourceExpData.sources); self.strict_sources = SourceExpData.strict_sources
        sigs = cache_signatures()
        self.signature = hashlib.sha256(json.dumps({"base": self.signature, "sources": sigs, "modes": self.sources, "h6_sources_lib": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                                                   sort_keys=True).encode()).hexdigest()
        self._src_dirs = {s: sc.CACHE_ROOT / s / sigs[s] for s in SOURCES}

    def observation_sample(self, index):
        out = super().observation_sample(index)
        valid = self.valid_time(index)
        for s in SOURCES:
            path = self._src_dirs[s] / (valid.strftime("%Y%m%dT%H") + ".pt")
            if not path.exists():
                raise FileNotFoundError(f"source cache missing for {s} {valid}: {path}")
            c = torch.load(path, weights_only=False)
            if c["signature"] != self._src_dirs[s].name:
                raise ValueError(f"source cache provenance mismatch for {s} {valid}")
            status = c["funnel"]["status"]
            if status in ("archive_missing", "decode_failed"):
                if self.strict_sources:
                    raise RuntimeError(f"{s} {valid}: {status}")
                out[f"src_{s}_archive_missing"] = True
            block = {k: c[k] for k in SRC_KEYS}
            for k in SRC_KEYS:
                out[f"src_{s}_{k}"] = block[k]
            out[f"src_{s}_n"] = int(c["mask"].sum())
            out[f"src_{s}_status"] = status
        return out


def collate(samples):
    out = olib.collate(samples)
    for s in SOURCES:
        n_max = max(int(s_["src_" + s + "_features"].shape[0]) for s_ in samples)
        F = samples[0]["src_" + s + "_features"].shape[1]
        out[f"src_{s}_features"] = torch.zeros(len(samples), n_max, F, dtype=torch.float32)
        out[f"src_{s}_mask"] = torch.zeros(len(samples), n_max, dtype=torch.bool)
        out[f"src_{s}_locations"] = torch.zeros(len(samples), n_max, 3, dtype=torch.float32)
        for i, s_ in enumerate(samples):
            n = s_["src_" + s + "_features"].shape[0]
            if n:
                out[f"src_{s}_features"][i, :n] = s_["src_" + s + "_features"]; out[f"src_{s}_mask"][i, :n] = s_["src_" + s + "_mask"]; out[f"src_{s}_locations"][i, :n] = s_["src_" + s + "_locations"]
    out["src_counts"] = torch.tensor([[smp[f"src_{name}_n"] for name in SOURCES] for smp in samples], dtype=torch.int64)
    out["src_archive_missing"] = torch.tensor([[bool(smp.get(f"src_{name}_archive_missing", False)) for name in SOURCES] for smp in samples], dtype=torch.bool)
    return out


def pack(batch, device):
    x, obs, hist, y = olib.pack(batch, device)
    sources = {s: {k: batch[f"src_{s}_{k}"].to(device, non_blocking=True) for k in SRC_KEYS} for s in SOURCES}
    return x, obs, hist, y, sources


def forward(model, x, obs, hist, sources, modes):
    return model(x, obs, hist, sources=sources, source_modes=modes)["analysis"]


def make_model(cfg: dict, seed: int):
    torch.manual_seed(int(seed))   # paired initialisation: base + temporal identical to the H6 model of the same seed
    m = cfg["model"]
    return MultisourceAnalysisModel(channels=lib.CHANNELS, dim=m["dim"], heads=m["heads"], depth=m["depth"], injection=m["injection"], radius_km=m["radius_km"],
                                    max_neighbors=m["max_neighbors"], query_chunk=int(m["query_chunk"]), temporal=True, radiosonde=False, max_steps=olib.WINDOW_H,
                                    branches=m["branches"])


def model_config(radius_km: float = 1000.0, max_tokens: int = 12, max_tokens_drifter: int | None = None, selection: str = "nearest") -> dict:
    return {**lib.model_config("tiny"), "temporal": True, "radiosonde": False, "max_steps": olib.WINDOW_H, "branches": branch_config(radius_km, max_tokens, max_tokens_drifter, selection),
            "note": "base identical to H6 (dim/depth/heads/METAR 80 neighbours/temporal); one SourceBranch per additional source with its own radius and neighbour budget"}


def build_config(arm: str, seed: int, loader_workers: int = 4, save_every_steps: int = 1000, log_every_steps: int = 20, radius_km: float = 1000.0, max_tokens: int = 12,
                max_tokens_drifter: int | None = None, selection: str = "nearest") -> dict:
    excl, _ = olib.load_exclusion()
    modes = arm_modes(arm); sigs = cache_signatures()
    src_cfg = {}
    for s in SOURCES:
        man = json.loads((sc.CACHE_ROOT / s / sigs[s] / "manifest.json").read_text())
        src_cfg[s] = {"stream": "NNJA conv/convbufr/" + ("aircar" if s == "aircraft" else "sfcshp"), "cache_signature": sigs[s], "read_range": "files t-6h, t, t+6h by exact name (common.read_range_files); time rule (t-6h, t] and receipt <= t+30 min enforced by QC",
                      "layout": LAYOUTS[s], "numeric_dims": NUMERIC_DIMS[s],
                      "wind_mask_dims": WIND_MASK_DIMS[s], "mode": modes[s], "params": man["params"], "cycles_cached": man["cycles"], "status_counts": man["status_counts"]}
    return {"name": f"{EXP_ID}_c0_{arm}_s{seed}", "experiment_id": EXP_ID, "phase": "C0", "arm": arm, "arm_label": ARM_LABEL[arm], "scale": "tiny", "seed": int(seed),
            "model": model_config(radius_km, max_tokens, max_tokens_drifter, selection), "sources": modes, "source_configs": src_cfg,
            "neighbour_policy": {"aircraft": {"selection": selection, "radius_km": radius_km, "max_tokens": max_tokens, "band_edges_hPa": ACARS_BAND_EDGES},
                                 "drifter": {"selection": "nearest", "radius_km": radius_km, "max_tokens": max_tokens if max_tokens_drifter is None else max_tokens_drifter}},
            "batch_size": olib.BATCH_SIZE, "optimizer": {"lr": olib.LR, "weight_decay": olib.WEIGHT_DECAY}, "epochs": olib.EPOCHS, "warmup_steps": olib.WARMUP_STEPS,
            "gradient_clip": olib.GRADIENT_CLIP, "save_every_steps": int(save_every_steps), "log_every_steps": int(log_every_steps), "patience_epochs": olib.lib.PATIENCE_EPOCHS,
            "loader_workers": int(loader_workers), "trial_steps": 256, "trial_validate_every": 64, "trial_validation_cycles": 32,
            "selection_metric": "dimensionless training-error-balanced RMSE (da_09 frozen loss weights)", "loss_statistics_sha256": olib.lib.sha256_file(olib.lib.LOSS_STATS),
            "input_normalization": olib.lib.ROOT / "outputs/single_da_12_aifs_background/normalization.json (train-only 2018-2020 82ch moments; source values/innovations use the same moments)",
            "background_source": "aifs-single-1.1 6h, N320->0.25->7x7 boxavg->1.5deg; see backgrounds/manifest.json", "reference": "ERA5 1.5deg (era5_240)",
            "metar": {"cache_signature": olib.CACHE_SIG, "window_h": 6, "visibility": "timeObs in (t-W, t], timeReceived <= t+30 min; alias-excluded", "alias_excluded_from_input": sorted(excl),
                      "radius_km": lib.RADIUS_KM, "max_neighbors": lib.MAX_NEIGHBORS, "history_visible": "all 6 hourly slots (H6)"},
            "visibility_rule": "every source: obs in (t-6h, t], receipt <= t+30 min, verifiable receipt; no future observations; no METAR station shared with the new sources (no held-out leakage)",
            "budget": f"{olib.EPOCHS} epochs x 4384 updates = {olib.EPOCHS * 4384} steps, batch 1, full 2021 validation each epoch, no early stop (C0 smoke uses restricted indices)",
            "static_features": "unchanged (location xyz + elevation in ObservationEncoder); no new geographic static fields"}


def run_dir(arm: str, seed: int) -> Path:
    return RUNS / arm / f"seed{seed}"


def source_dataset_signatures(train_indices=None) -> dict:
    out = {}
    for s in ("train", "val"):
        d = SourceExpData(lib.ROOT, s); out[s] = d.signature
    return out
