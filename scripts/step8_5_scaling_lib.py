"""Shared pieces for Step 8.5 (strong-baseline / model-scale experiment, experiment ID step8_5_scaling_da12).

Everything here is additive: historical scripts and frozen protocols are not modified.
Model construction mirrors ``scripts/train_error_balanced.py`` (DA = CrossAttentionAnalysisModel,
NC = ``error_balanced_trainer.BackgroundCorrection`` deep-copying the same template) so that the
paired convolution initialisation is preserved.  Only ``dim`` and ``depth`` change between scales.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.models import CrossAttentionAnalysisModel  # noqa: E402
from error_balanced_trainer import BackgroundCorrection  # noqa: E402

EXP_ID = "step8_5_scaling_da12"
OUT = ROOT / "outputs/step8_5_scaling_da12"
AIFS_EXP = ROOT / "outputs/single_da_12_aifs_background"
LOSS_STATS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"
HISTORICAL = AIFS_EXP  # da_12 formal arms (10-epoch anchor)

# --- frozen protocol constants (docs/offgrid-da_Step8.5_Scaling_Plan.md §3) ---------------------
HEADS = 8
RADIUS_KM = 1000.0
MAX_NEIGHBORS = 80
INJECTION = "layered"
CHANNELS = 82
EPOCHS = 30
PATIENCE_EPOCHS = 31  # > epochs: early stopping disabled
WARMUP_STEPS = 200
LR = 3e-4
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0
BATCH_SIZE = 1
TRAIN_CYCLES = 4384
SEEDS = (42, 43)
# query_chunk is a pure execution parameter: forward output is bitwise identical for
# 256/1024/4096/29040 (measured 2026-12-13 on GPU 2, see audit.md); 1024 is ~30% faster for
# Tiny/Small because the historical value of 256 was kernel-launch bound.
QUERY_CHUNK = 1024

SCALES = {"tiny": {"dim": 128, "depth": 4}, "small": {"dim": 192, "depth": 6}, "base": {"dim": 256, "depth": 8}}
MAIN_ARMS = ("nc", "da")           # main line: both seeds, all scales
CONTROL_ARMS = ("nc_wide", "da_metadata")  # D stage: selected scale only, both seeds
ARM_LABEL = {"nc": "NC", "da": "DA-Raw", "nc_wide": "NC-Wide", "da_metadata": "DA-Metadata"}

OBSERVATION_KEYS = ("obs_values_normalized", "obs_locations", "obs_time_offsets",
                    "obs_variables", "obs_sources", "obs_quality", "observation_mask")


def model_config(scale: str, dim: int | None = None, depth: int | None = None, query_chunk: int = QUERY_CHUNK) -> dict:
    spec = SCALES[scale]
    return {"dim": int(dim if dim is not None else spec["dim"]),
            "heads": HEADS,
            "depth": int(depth if depth is not None else spec["depth"]),
            "injection": INJECTION, "radius_km": RADIUS_KM,
            "max_neighbors": MAX_NEIGHBORS, "query_chunk": int(query_chunk)}


def make_template(scale: str, **overrides) -> CrossAttentionAnalysisModel:
    return CrossAttentionAnalysisModel(channels=CHANNELS, **model_config(scale, **overrides))


def make_nc_direct(dim: int, depth: int, seed: int):
    """NC without instantiating the attention template (allows widths not divisible by heads).
    Layer definitions are identical to CrossAttentionAnalysisModel.input/blocks/output."""
    from torch import nn
    torch.manual_seed(int(seed))
    class _NC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Conv2d(CHANNELS, dim, 3, padding=1)
            self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1)) for _ in range(depth)])
            self.output = nn.Conv2d(dim, CHANNELS, 1); nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
        def forward(self, background, observations=None):
            x = self.input(background)
            for block in self.blocks:
                x = x + block(x)
            return {"analysis": background + self.output(x)}
    return _NC()


def make_model(arm: str, scale: str, seed: int, wide_dim: int | None = None, query_chunk: int = QUERY_CHUNK):
    """Build an arm with the paired-initialisation rule.

    ``torch.manual_seed(seed)`` is called immediately before construction so that the DA and NC
    arms of the same (scale, seed) share bitwise-identical convolution initial weights
    (BackgroundCorrection deep-copies the template's input/blocks/output).  NC-Wide uses a wider
    template (``wide_dim``) at the selected depth; its shapes differ so no pairing is possible.
    """
    torch.manual_seed(int(seed))
    if arm == "da" or arm == "da_metadata":
        template = make_template(scale, query_chunk=query_chunk)
        return template
    if arm == "nc":
        return BackgroundCorrection(make_template(scale, query_chunk=query_chunk))
    if arm == "nc_wide":
        if wide_dim is None:
            raise ValueError("nc_wide requires wide_dim")
        if wide_dim % HEADS == 0:
            return BackgroundCorrection(make_template(scale, dim=int(wide_dim), query_chunk=query_chunk))
        return make_nc_direct(int(wide_dim), SCALES[scale]["depth"], seed)
    raise ValueError(f"unknown arm {arm}")


def parameter_report(model) -> dict:
    """Total / trainable / per-top-level-module counts, by instantiation (not estimation)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    modules = {}
    for name, module in model.named_children():
        modules[name] = sum(p.numel() for p in module.parameters())
    return {"total": int(total), "trainable": int(trainable), "by_module": {k: int(v) for k, v in modules.items()}}


def convolution_sha256(model) -> str:
    """Hash of the convolution branch (input/blocks/output) exactly as train_error_balanced.py does."""
    template = model if isinstance(model, CrossAttentionAnalysisModel) else None
    if template is None:
        # BackgroundCorrection: build a pseudo-template view from its own submodules
        class _View:
            pass
        template = _View()
        template.input, template.blocks, template.output = model.input, model.blocks, model.output
    h = hashlib.sha256()
    for prefix, module in [("input", template.input), ("blocks", template.blocks), ("output", template.output)]:
        for name, tensor in module.state_dict().items():
            h.update((prefix + name).encode())
            h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def nc_parameter_count(dim: int, depth: int) -> int:
    model = make_nc_direct(dim, depth, 0)
    return parameter_report(model)["total"]


def da_parameter_count(dim: int, depth: int) -> int:
    return parameter_report(make_template("tiny", dim=dim, depth=depth))["total"]


def search_nc_wide_dim(scale: str, target_fraction: float = 0.01, heads: int = HEADS) -> dict:
    """Search an integer width so that NC trainable parameters are closest to DA-Raw of the same scale.

    Rule (pre-registered before any training): among widths with |gap| <= target_fraction, prefer one
    divisible by ``heads`` (smallest |gap| among those); otherwise take the integer width with the
    smallest |gap| and report the gap.  NC has no attention module, so divisibility has no
    computational meaning; it is kept only to honour the plan's tie-break preference.
    """
    dim, depth = SCALES[scale]["dim"], SCALES[scale]["depth"]
    target = da_parameter_count(dim, depth)
    rows = []
    # widen until the NC count clearly overshoots the target (the optimum lies ~12% above the DA width)
    for cand in range(dim + 1, dim + 129):
        n = nc_parameter_count(cand, depth)
        rows.append({"dim": cand, "nc_parameters": n, "gap_fraction": (n - target) / target,
                     "divisible_by_heads": cand % heads == 0})
        if n > target * 1.05 and cand % heads == 0:
            break
    within = [r for r in rows if abs(r["gap_fraction"]) <= target_fraction]
    divisible = [r for r in within if r["divisible_by_heads"]]
    chosen = min(divisible, key=lambda r: abs(r["gap_fraction"])) if divisible else min(rows, key=lambda r: abs(r["gap_fraction"]))
    return {"scale": scale, "depth": depth, "da_parameters": target, "target_fraction": target_fraction,
            "chosen": chosen, "rule": "within target prefer heads-divisible, else closest integer",
            "closest_integer": min(rows, key=lambda r: abs(r["gap_fraction"])),
            "closest_heads_divisible": min((r for r in rows if r["divisible_by_heads"]), key=lambda r: abs(r["gap_fraction"])),
            "candidates": rows}


def zero_observation_values(obs: dict) -> dict:
    """DA-Metadata: after QC/selection/normalisation, set the normalised value of every valid
    observation to 0 before the numerical projection.  Everything else (location, elevation, time,
    variable, source, quality, mask, neighbourhood) is kept.  Returns a new dict (no in-place edit)."""
    out = dict(obs)
    values = out["obs_values_normalized"]
    out["obs_values_normalized"] = values.masked_fill(out["observation_mask"].bool(), 0.)
    return out


def arm_uses_values(arm: str) -> bool:
    return arm == "da"


def prepare_batch_obs(arm: str, obs: dict) -> dict:
    return zero_observation_values(obs) if arm == "da_metadata" else obs


# --- dataset -----------------------------------------------------------------------------------
import run_full_update_v1 as rfu  # noqa: E402
from offgrid_da.data.multivar_dataset import MultivarMetarDataset  # noqa: E402

_EXPERIMENT = None


class ExpData(rfu.Data):
    """Module-level (DataLoader workers spawn and pickle by reference).  Same as the historical
    ``train_error_balanced.ExpData``: AIFS experiment for full-state inputs, signature includes the
    source text of run_full_update_v1.py."""

    def __init__(self, root, split):
        MultivarMetarDataset.__init__(self, root, split, experiment=_EXPERIMENT)
        self.signature = hashlib.sha256((self.signature + Path(rfu.__file__).read_text()).encode()).hexdigest()


def bind_experiment(experiment: Path = AIFS_EXP):
    global _EXPERIMENT
    _EXPERIMENT = Path(experiment)


def dataset_signatures() -> dict:
    bind_experiment()
    return {s: ExpData(ROOT, s).signature for s in ("train", "val")}


def loss_statistics() -> dict:
    stats = json.loads(LOSS_STATS.read_text())
    if not stats["complete"] or stats["cycles"] != TRAIN_CYCLES:
        raise ValueError("loss_statistics.json incomplete")
    return stats


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_config(arm: str, scale: str, seed: int, wide_dim: int | None = None, loader_workers: int = 4,
                 save_every_steps: int = 1000, log_every_steps: int = 20, query_chunk: int = QUERY_CHUNK,
                 name: str | None = None) -> dict:
    cfg = {
        "name": name or f"{EXP_ID}_{scale}_{arm}_s{seed}",
        "experiment_id": EXP_ID, "arm": arm, "arm_label": ARM_LABEL[arm], "scale": scale, "seed": int(seed),
        "model": model_config(scale, dim=wide_dim, query_chunk=query_chunk),
        "nc_wide_dim": wide_dim,
        "observation_values_zeroed": arm == "da_metadata",
        "batch_size": BATCH_SIZE,
        "optimizer": {"lr": LR, "weight_decay": WEIGHT_DECAY},
        "epochs": EPOCHS, "warmup_steps": WARMUP_STEPS, "gradient_clip": GRADIENT_CLIP,
        "save_every_steps": int(save_every_steps), "log_every_steps": int(log_every_steps),
        "patience_epochs": PATIENCE_EPOCHS,
        "loader_workers": int(loader_workers),
        "trial_steps": 256, "trial_validate_every": 64, "trial_validation_cycles": 64,
        "selection_metric": "dimensionless training-error-balanced RMSE (da_09 frozen loss weights)",
        "loss_statistics_sha256": sha256_file(LOSS_STATS),
        "input_normalization": "outputs/single_da_12_aifs_background/normalization.json (train-only 82ch moments)",
        "background_source": "aifs-single-1.1 6h, N320->0.25->7x7 boxavg->1.5deg; see backgrounds/manifest.json",
        "reference": "ERA5 1.5deg (era5_240)",
        "observations": "METAR T2M/U10/V10/Td/MSLP raw-value tokens, use_innovation=False, radius 1000 km, max 80, layered",
        "budget": "30 epochs x 4384 updates = 131520 steps, batch 1, full 2021 validation each epoch, no early stop",
        "swanlab_mode": "offline",
    }
    return cfg


def sample_order(seed: int, epoch: int, n: int = TRAIN_CYCLES) -> list[int]:
    g = torch.Generator().manual_seed(int(seed) + int(epoch))
    return torch.randperm(n, generator=g).tolist()


def sample_order_hash(seed: int, epoch: int, n: int = TRAIN_CYCLES) -> str:
    return hashlib.sha256(np.asarray(sample_order(seed, epoch, n), dtype=np.int64).tobytes()).hexdigest()


def run_dir(scale: str, arm: str, seed: int, stage: str = "runs") -> Path:
    return OUT / stage / scale / arm / f"seed{seed}"


def atomic_json(path, value):
    from offgrid_da.data.arches_training import atomic_json as _aj
    _aj(path, value)
