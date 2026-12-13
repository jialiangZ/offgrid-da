"""Shared pieces for the obs_time M1 / L6 / H6 formal training (experiment ID obs_time_pilot, phase D-METAR).

Additive with respect to Step 8.5: the optimisation recipe (AdamW 3e-4, warmup 200, cosine to 5 %, clip 1.0,
batch 1, balanced loss with the da_09 frozen weights, 2021 full validation each epoch, randperm(seed+epoch)
sample order, paired initialisation) is taken verbatim from ``scripts/step8_5_scaling_lib.py`` /
``train_step8_5_scaling.py``; only the observation inputs and the model's temporal module differ.

Arms (identical ``MultisourceAnalysisModel`` with the temporal module, identical parameter layout):
  m1 : tokens whose latest report is within 1 h   (sequence = that single report; history slots 2..6 masked)
  l6 : tokens whose latest report is within 6 h   (sequence = that single report in its real age slot)
  h6 : same tokens as l6 (same stations, same latest report, same neighbour indices) + the full hourly sequence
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

import run_full_update_v1 as rfu  # noqa: E402
import step8_5_scaling_lib as lib  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.models.multisource_analysis import MultisourceAnalysisModel  # noqa: E402
from offgrid_da.obs_time import cache_builder as cb  # noqa: E402
from offgrid_da.obs_time.aliases import load_exclusion  # noqa: E402

EXP_ID = "obs_time_pilot"
OUT = lib.ROOT / "outputs/obs_time_pilot"
RUNS = OUT / "runs"
ARMS = ("m1", "l6", "h6")
ARM_LABEL = {"m1": "M1 (1 h latest)", "l6": "L6 (6 h latest)", "h6": "H6 (6 h hourly sequence)"}
SEEDS = (42, 43)
EPOCHS = lib.EPOCHS; WARMUP_STEPS = lib.WARMUP_STEPS; LR = lib.LR; WEIGHT_DECAY = lib.WEIGHT_DECAY; GRADIENT_CLIP = lib.GRADIENT_CLIP
QUERY_CHUNK = lib.QUERY_CHUNK; BATCH_SIZE = lib.BATCH_SIZE; WINDOW_H = cb.WINDOW_H
CACHE_SIG = cb.signature(WINDOW_H)
CACHE_DIR = cb.CACHE_ROOT / CACHE_SIG

HISTORY_KEYS = ("history_values", "history_mask", "history_age_hours", "history_variables")
OBSERVATION_KEYS = lib.OBSERVATION_KEYS


def cache_manifest():
    p = CACHE_DIR / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"cache manifest missing: {p}")
    return json.loads(p.read_text())


class ExpData(rfu.Data):
    """rfu.Data (AIFS full-state background + ERA5 target, as in Step 8.5) with the obs_time token cache.

    ``observation_sample`` returns the L6 token set of the cycle (context stations, alias-excluded) and passes the
    production held-out records through unchanged (evaluation set untouched).  ``__getitem__`` then restricts the
    tokens to the arm (m1 -> index m1_index) and attaches the arm-specific history (m1/l6 -> only the latest slot).
    ``arm`` is a module-level attribute so DataLoader workers pickle it by reference (same pattern as ExpData._EXPERIMENT).
    """
    arm = "h6"

    def __init__(self, root, split):
        MultivarMetarDataset__init__(self, root, split)
        self.arm = ExpData.arm      # instance attribute: pickled with the dataset into spawn workers (class attributes are not)
        self.signature = hashlib.sha256(json.dumps({"base": self.signature, "cache": CACHE_SIG, "arm": "m1|l6|h6 share tokens (selection at __getitem__)",
                                                    "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, sort_keys=True).encode()).hexdigest()
        self._cache_dir = CACHE_DIR

    def observation_sample(self, index):
        valid = self.valid_time(index)
        path = self._cache_dir / (valid.strftime("%Y%m%dT%H") + ".pt")
        if not path.exists():
            raise FileNotFoundError(f"obs_time cache missing for {valid}: {path}")
        sample = torch.load(path, weights_only=False)
        if sample["token_signature"] != CACHE_SIG:
            raise ValueError("obs_time cache provenance mismatch")
        prod = super().observation_sample(index)          # verifies raw_sha256 of the production partitions, returns heldout fields
        out = {k: v for k, v in sample["L6"].items() if k.startswith("obs_") or k in ("observation_mask", "context_station_ids")}
        for k, v in prod.items():
            if k.startswith("heldout_obs_") or k == "heldout_station_ids":
                out[k] = v
        out["qc_report"] = sample["funnel"]
        out["_m1_index"] = sample["m1_index"]
        for k in HISTORY_KEYS:
            out["_" + k] = sample["H6"][k]
        return out

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        arm = self.arm
        if arm == "m1":
            idx = sample["_m1_index"]
            for k in list(sample):
                if k.startswith("obs_") and k != "obs_station_role" and torch.is_tensor(sample[k]) and sample[k].shape[0] == len(sample["context_station_ids"]):
                    sample[k] = sample[k][idx]
            sample["obs_station_role"] = sample["obs_station_role"][idx]
            sample["observation_mask"] = sample["observation_mask"][idx]
            sample["context_station_ids"] = [sample["context_station_ids"][i] for i in idx.tolist()]
        n = len(sample["obs_values"])
        history = {k: sample.pop("_" + k) for k in HISTORY_KEYS}
        for k in HISTORY_KEYS:
            history[k] = history[k][idx] if arm == "m1" else history[k][:n]      # history rows follow the SAME token order as obs_*
        if arm == "m1":
            mask = torch.zeros_like(history["history_mask"]); mask[:, 0] = history["history_mask"][:, 0]; history["history_mask"] = mask
        elif arm == "l6":
            mask = torch.zeros_like(history["history_mask"])
            latest = history["history_mask"].float().argmax(-1)  # slot of the latest report (first valid slot)
            mask[torch.arange(n), latest] = history["history_mask"][torch.arange(n), latest]
            history["history_mask"] = mask
        if arm == "m1" and n and not history["history_mask"][:, 0].all():
            raise ValueError("m1 tokens must all have slot 0 valid (empty cycles excepted)")
        sample.update(history)   # keys are already history_values / history_mask / history_age_hours / history_variables
        sample.pop("_m1_index", None)
        sample["obs_time_arm"] = arm
        return sample


def MultivarMetarDataset__init__(self, root, split):
    lib.bind_experiment()
    import run_full_update_v1
    from offgrid_da.data.multivar_dataset import MultivarMetarDataset
    MultivarMetarDataset.__init__(self, root, split, experiment=lib._EXPERIMENT)
    self.signature = hashlib.sha256((self.signature + Path(run_full_update_v1.__file__).read_text()).encode()).hexdigest()


def collate(samples):
    """full_state_collate + history tensors padded exactly like the obs tokens ([B, n_max, 6])."""
    from offgrid_da.data.full_state_data import full_state_collate
    out = full_state_collate(samples)
    n_max = out["obs_values"].shape[1]
    for k in HISTORY_KEYS:
        key = k
        width = samples[0][key].shape[1] if samples[0][key].ndim == 2 else None
        t = torch.zeros(len(samples), n_max, *(() if width is None else (width,)), dtype=samples[0][key].dtype)
        for i, s in enumerate(samples):
            n = s["obs_values"].shape[0]
            if n:
                t[i, :n] = s[key]
        out[key] = t
    return out


def pack(batch, device):
    """x, obs, history, y on device (history None when the batch has no history keys)."""
    import error_balanced_trainer
    x, obs, y = error_balanced_trainer.pack(batch, device)
    if "history_values" in batch:
        hist = {k.split("history_")[1]: batch[k].to(device, non_blocking=True) for k in ("history_values", "history_mask", "history_age_hours", "history_variables")}
    else:
        hist = None
    return x, obs, hist, y


def make_model(arm: str, seed: int, query_chunk: int = QUERY_CHUNK):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(int(seed))   # paired initialisation: base layers identical to the Step 8.5 DA template of the same seed
    return MultisourceAnalysisModel(channels=lib.CHANNELS, dim=lib.SCALES["tiny"]["dim"], heads=lib.HEADS, depth=lib.SCALES["tiny"]["depth"],
                                    injection=lib.INJECTION, radius_km=lib.RADIUS_KM, max_neighbors=lib.MAX_NEIGHBORS, query_chunk=int(query_chunk),
                                    temporal=True, radiosonde=False, max_steps=WINDOW_H)


def model_config(arm: str, query_chunk: int = QUERY_CHUNK) -> dict:
    return {**lib.model_config("tiny", query_chunk=query_chunk), "temporal": True, "radiosonde": False, "max_steps": WINDOW_H,
            "note": "identical for m1/l6/h6; the arm only controls which history slots are visible"}


def run_dir(arm: str, seed: int) -> Path:
    return RUNS / arm / f"seed{seed}"


def build_config(arm: str, seed: int, loader_workers: int = 4, save_every_steps: int = 1000, log_every_steps: int = 20, query_chunk: int = QUERY_CHUNK) -> dict:
    excl, alias_doc = load_exclusion()
    return {"name": f"{EXP_ID}_{arm}_s{seed}", "experiment_id": EXP_ID, "arm": arm, "arm_label": ARM_LABEL[arm], "scale": "tiny", "seed": int(seed),
            "model": model_config(arm, query_chunk), "batch_size": BATCH_SIZE, "optimizer": {"lr": LR, "weight_decay": WEIGHT_DECAY},
            "epochs": EPOCHS, "warmup_steps": WARMUP_STEPS, "gradient_clip": GRADIENT_CLIP, "save_every_steps": int(save_every_steps), "log_every_steps": int(log_every_steps),
            "patience_epochs": lib.PATIENCE_EPOCHS, "loader_workers": int(loader_workers), "trial_steps": 256, "trial_validate_every": 64, "trial_validation_cycles": 64,
            "selection_metric": "dimensionless training-error-balanced RMSE (da_09 frozen loss weights)",
            "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS),
            "input_normalization": "outputs/single_da_12_aifs_background/normalization.json (train-only 82ch moments)",
            "background_source": "aifs-single-1.1 6h, N320->0.25->7x7 boxavg->1.5deg; see backgrounds/manifest.json", "reference": "ERA5 1.5deg (era5_240)",
            "observations": {"source": "WB2/MADIS METAR hourly parquet -> obs_time cache", "cache_signature": CACHE_SIG, "window_h": WINDOW_H if arm != "m1" else 1,
                             "history_visible": {"m1": "latest slot only (age <= 1 h)", "l6": "latest slot only (age <= 6 h, real age)", "h6": "all 6 hourly slots"}[arm],
                             "visibility": "timeObs in (t-W, t], timeReceived <= t+30 min; latest per (station, variable, hourly bin); first transmission wins",
                             "alias_excluded_from_input": sorted(excl), "use_innovation": False, "radius_km": lib.RADIUS_KM, "max_neighbors": lib.MAX_NEIGHBORS, "injection": lib.INJECTION},
            "budget": f"{EPOCHS} epochs x 4384 updates = {EPOCHS * 4384} steps, batch 1, full 2021 validation each epoch, no early stop",
            "static_features": "unchanged (location xyz + elevation in ObservationEncoder); no new geographic static fields"}


def dataset_signatures() -> dict:
    return {s: ExpData(lib.ROOT, s).signature for s in ("train", "val")}


def convolution_sha256(model):
    return lib.convolution_sha256(model)
