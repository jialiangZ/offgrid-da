"""R1a — Arches-only decade NC trainer (plan §6): fixed structure (``ArchesStyleNC``, Phase 1A arm A config), FP32 / TF32 off,
AdamW, warmup 500 → cosine to 0.05·lr over the fixed 73,060 updates (5 × 14,612), full 1,460 validation every 7,306 steps with the
EMA shadow (decay 0.999, updated after every optimizer step), early stopping on the EMA score (patience 3, strict improvement,
ties → earlier), optional DropPath 0.10 (recipe A1 only) and exact resume.

Nothing here reads observations or any checkpoint as initialisation; every run starts from ``torch.manual_seed(seed)``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from . import common as R
from . import stats as ST
from . import metrics as MT
from . import loader as RL
from .binding import ResearchBinding, assert_train_batch
from ..models import nc_static as models
from ..dataset_v2.plan_e import common as C

SAVE_EVERY = 2000
FIT192_PER_STRATUM = 4
STATS_MEAN = None; STATS_STD = None                                                                    # set by Trainer.__init__ (decade statistics) for the physical-SSE conversion
DETERMINISTIC = {"torch_use_deterministic_algorithms": True, "cudnn_deterministic": True, "flash_sdp": False, "mem_efficient_sdp": False, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                 "note": "exact (bitwise) resume and run-to-run reproducibility on the GPU; numerics differ from the default kernels at the 1e-8 level (measured 2026-12-24) — same science, fixed for every run"}


def enable_deterministic() -> dict:
    """Deterministic kernels for every formal / smoke run (must precede the first CUDA / cuBLAS call)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", DETERMINISTIC["CUBLAS_WORKSPACE_CONFIG"])
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    return dict(DETERMINISTIC)


# ---------------------------------------------------------------------------------------------- model
def build_model(seed: int, droppath_max: float | None = None, checkpoint_blocks: bool = False, dp_seed: int | None = None) -> tuple[models.ArchesStyleNC, "DropPathHooks | None"]:
    cfg = dict(R.R1A["model_config"]); cfg["window_fine"] = tuple(cfg["window_fine"]); cfg["window_coarse"] = tuple(cfg["window_coarse"]); cfg["checkpoint"] = bool(checkpoint_blocks)
    torch.manual_seed(int(seed)); model = models.ArchesStyleNC(**cfg)
    n = models.parameter_count(model)
    if n != R.R1A["expected_parameters"]:
        raise ValueError(f"parameter count {n} differs from the frozen Phase 1A arm A count {R.R1A['expected_parameters']}")
    dp = None
    if droppath_max:
        dp = DropPathHooks(model, float(droppath_max), torch.Generator().manual_seed(int(dp_seed if dp_seed is not None else seed + 10_000)))
        dp.attach()
    return model, dp


def model_sha(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class DropPathHooks:
    """Stochastic depth on every residual branch of the 9 ArchesPairs (fine encoder → coarse → fine decoder), rate linear 0 → ``max``
    by pair index; one Bernoulli mask per (pair, branch) and per REAL sample, shape [B,1,1,1,1] — shared across the 14 column tokens
    (the horizontal block folds the levels into a pseudo-batch: the mask is repeated, never re-drawn per level), across H and W.
    Inverted survival scaling (x / (1 − p)) in train mode; identity in eval; independent CPU generator (never touches the sample-order RNG)."""

    def __init__(self, model, max_rate: float, generator: torch.Generator):
        self.model = model; self.max = float(max_rate); self.gen = generator
        self.pairs = [(i, f"enc.{i}", model.enc[i], 0.10 * i / 8 * (max_rate / 0.10)) for i in range(len(model.enc))] + \
                     [(3 + i, f"coarse.{i}", model.coarse[i], 0.10 * (3 + i) / 8 * (max_rate / 0.10)) for i in range(len(model.coarse))] + \
                     [(6 + i, f"dec.{i}", model.dec[i], 0.10 * (6 + i) / 8 * (max_rate / 0.10)) for i in range(len(model.dec))]
        if len(self.pairs) != R.R1A["n_arches_pairs"]:
            raise ValueError(f"expected {R.R1A['n_arches_pairs']} ArchesPairs, got {len(self.pairs)}")
        self.rates = {f"{name}.{br}": rate for _, name, _, rate in self.pairs for br in ("horizontal.attn", "horizontal.mlp", "column.attn", "column.mlp")}
        self.handles = []; self.masks: dict[str, torch.Tensor] = {}; self.B = None; self.enabled = True

    def attach(self):
        for _, name, pair, _ in self.pairs:
            for br in ("horizontal.attn", "horizontal.mlp", "column.attn", "column.mlp"):
                mod = pair.get_submodule(br); key = f"{name}.{br}"; horizontal = br.startswith("horizontal")
                def hook(module, inp, out, key=key, horizontal=horizontal):
                    if not self.enabled or not self.model.training or self.masks[key] is None:
                        return None
                    m = self.masks[key]                                                  # [B,1,1,1,1]
                    if horizontal:
                        L = models.N_TOKENS_PER_COLUMN; m = m.repeat_interleave(L, dim=0).reshape(-1, 1, 1, 1)   # [B*L,1,1,1] — same draw per sample, all 14 levels
                    else:
                        m = m.reshape(m.shape[0], 1, 1, 1)
                    return out * m
                self.handles.append(mod.register_forward_hook(hook)); self.masks[key] = None

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def sample(self, B: int, device) -> None:
        """Draw the per-branch / per-sample survival masks for this step (one Bernoulli per (branch, sample))."""
        self.B = B
        for key, p in self.rates.items():
            if p <= 0:
                self.masks[key] = None; continue
            keep = (torch.rand(B, generator=self.gen) >= p).to(device=device, dtype=torch.float32).reshape(B, 1, 1, 1, 1) / (1.0 - p)
            self.masks[key] = keep

    def state_dict(self) -> dict:
        return {"generator": self.gen.get_state(), "rates": self.rates}

    def load_state_dict(self, d: dict) -> None:
        self.gen.set_state(d["generator"])
        if d["rates"] != self.rates:
            raise ValueError("DropPath rates differ from the checkpoint")

    def describe(self) -> dict:
        return {"max_rate": self.max, "rates_by_branch": self.rates, "mask_shape": "[B,1,1,1,1] per (pair, branch, step); repeated across the 14 column tokens in the horizontal blocks", "scaling": "inverted survival x/(1−p)", "train_only": True, "rng": "independent CPU torch.Generator"}


class EMA:
    """Exponential moving average of every parameter (float32), shadow initialised to the initial parameters, updated after each successful
    optimizer step: shadow = 0.999·shadow + 0.001·live.  No floating buffers exist in the model (all buffers are non-persistent index
    maps), so nothing else is tracked.  Validation runs a separate eval copy loaded with the shadow."""

    def __init__(self, model, decay: float):
        self.decay = float(decay); self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model) -> None:
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": {k: v.clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, d: dict, device=None) -> None:
        if abs(d["decay"] - self.decay) > 1e-12:
            raise ValueError("EMA decay differs from the checkpoint")
        self.shadow = {k: (v.clone() if device is None else v.to(device)) for k, v in d["shadow"].items()}


def lr_schedule(step: int, warmup: int = R.R1A["warmup_steps"], max_steps: int = R.R1A["max_updates"], floor: float = R.R1A["lr_floor_fraction"]) -> float:
    """Linear warmup then cosine to ``floor`` at the fixed ``max_steps`` (never rescheduled by early stopping)."""
    if warmup and step < warmup:
        return max(1, step) / warmup
    phase = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * phase))


def sample_order(seed: int, epoch: int, n: int = R.R1A["updates_per_epoch"]) -> list[int]:
    return torch.randperm(n, generator=torch.Generator().manual_seed(int(seed) + int(epoch))).tolist()


def order_digest(order: list[int]) -> str:
    return hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()


def balanced_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Decade loss: Σ_c w_c (pred−target)²·cosφ / Σ cosφ — the same formula the D5 loss weights were fitted with (10 equal groups)."""
    lat = MT.lat_weights(pred.device, pred.dtype); w = torch.as_tensor(weights, dtype=pred.dtype, device=pred.device)[None, :, None, None]
    return ((pred - target).square() * lat * w).sum() / lat.expand(pred.shape[0], 1, *pred.shape[-2:]).sum()


# ---------------------------------------------------------------------------------------------- evaluation (per-cycle SSE, pooled later)
@torch.inference_mode()
def evaluate(model, loader, device, static, strata: dict[str, np.ndarray], per_cycle: list | None = None, raw_model=None) -> dict:
    """EMA copy (and optionally the RAW weights on the same batches) against the ERA5 target; BG = the background itself.  Per-cycle cos-lat SSE
    per channel and per spatial stratum are appended to ``per_cycle``; pooled metrics are computed by the caller from the pooled sums."""
    model.eval(); raw_model = raw_model.eval() if raw_model is not None else None
    global STATS_MEAN, STATS_STD
    if STATS_MEAN is None:                                                                             # (the bench calls evaluate without a Trainer)
        st_ = ST.decade_stats(); STATS_MEAN, STATS_STD = st_["mean"], st_["std"]
    g = static.tensor().to(device); latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    mean = torch.as_tensor(STATS_MEAN, dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(STATS_STD, dtype=torch.float32, device=device)[:, None, None]
    sse = np.zeros(82); sse_raw = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; t0 = time.time()
    strat_acc = {k: {"sse": np.zeros(82), "sse_raw": np.zeros(82), "sse_bg": np.zeros(82), "den": MT.den_of_mask(v, latw)} for k, v in strata.items()}
    for batch in loader:
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
        g1 = g.expand(x.shape[0], -1, -1, -1)
        pred = model(x, g1)["analysis"]
        if not torch.isfinite(pred).all():
            raise ValueError("non-finite EMA evaluation output")
        pr = raw_model(x, g1)["analysis"] if raw_model is not None else None
        phys = lambda t_: t_ * std + mean if t_ is not None else None                                    # per-cycle records are PHYSICAL SSE (cos-lat weighted); the score scales by σ² once
        xp, yp, pp, rp = phys(x), phys(y), phys(pred), phys(pr)
        s_m = MT.sse_channels(pp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy(); s_r = MT.sse_channels(rp, yp, latw).cpu().numpy() if rp is not None else None
        d_b = float(MT.DEN_UNIT) * x.shape[0]
        sse += s_m; sse_bg += s_b; den += d_b; n += x.shape[0]
        if s_r is not None:
            sse_raw += s_r
        rec = None
        if per_cycle is not None:
            rec = {"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": s_m.tolist(), "sse_bg": s_b.tolist(), "strata": {}}
            if s_r is not None:
                rec["sse_raw"] = s_r.tolist()
        for k, m in strat_t.items():
            e = MT.sse_masked(pp, yp, m, latw).cpu().numpy(); b = MT.sse_masked(xp, yp, m, latw).cpu().numpy()
            strat_acc[k]["sse"] += e; strat_acc[k]["sse_bg"] += b
            r_ = MT.sse_masked(rp, yp, m, latw).cpu().numpy() if rp is not None else None
            if r_ is not None:
                strat_acc[k]["sse_raw"] += r_
            if rec is not None:
                rec["strata"][k] = {"sse": e.tolist(), "sse_bg": b.tolist(), **({"sse_raw": r_.tolist()} if r_ is not None else {})}
        if rec is not None:
            per_cycle.append(rec)
    return {"sse": sse, "sse_raw": sse_raw, "sse_bg": sse_bg, "den": den, "cycles": n, "seconds": round(time.time() - t0, 1), "strata": strat_acc}


def score_terms(ev: dict, weights: np.ndarray, std: np.ndarray) -> dict:
    """Pooled scores from the per-cycle sums (never a mean of daily scores); group diagnostics, per-channel physical RMSE, spatial strata."""
    m = MT.metrics_from_sse(ev["sse"], ev["den"], weights, std); has_raw = bool(ev["sse_raw"].any())
    out = {"score": m["score"], "group_weighted_mse": m["group_weighted_mse"], "physical_rmse_by_channel": m["physical_rmse_by_channel"],
           "score_raw": MT.score_from_sse(ev["sse_raw"], ev["den"], weights, std) if has_raw else None, "score_bg": MT.score_from_sse(ev["sse_bg"], ev["den"], weights, std), "den": ev["den"], "cycles": ev["cycles"]}
    out["strata"] = {}
    for k, v in ev["strata"].items():
        d = v["den"] * ev["cycles"]; mse = v["sse"] / d / std ** 2
        out["strata"][k] = {"score": MT.score_from_sse(v["sse"], d, weights, std), "score_raw": MT.score_from_sse(v["sse_raw"], d, weights, std) if has_raw else None, "score_bg": MT.score_from_sse(v["sse_bg"], d, weights, std),
                            "u10_rmse": float(np.sqrt(mse[0]) * std[0]), "v10_rmse": float(np.sqrt(mse[1]) * std[1]), "t2m_rmse": float(np.sqrt(mse[2]) * std[2]), "mslp_rmse": float(np.sqrt(mse[3]) * std[3]),
                            "u10_rmse_raw": float(np.sqrt(v["sse_raw"][0] / d / std[0] ** 2) * std[0]) if has_raw else None, "v10_rmse_raw": float(np.sqrt(v["sse_raw"][1] / d / std[1] ** 2) * std[1]) if has_raw else None,
                            "u10_rmse_bg": float(np.sqrt(v["sse_bg"][0] / d / std[0] ** 2) * std[0]), "v10_rmse_bg": float(np.sqrt(v["sse_bg"][1] / d / std[1] ** 2) * std[1]),
                            "t2m_rmse_bg": float(np.sqrt(v["sse_bg"][2] / d / std[2] ** 2) * std[2]), "mslp_rmse_bg": float(np.sqrt(v["sse_bg"][3] / d / std[3] ** 2) * std[3])}
    return out


# ---------------------------------------------------------------------------------------------- pre-registered fit-side diagnostic set (192 cycles, never used for selection)
def fit192(seed: int = 20261223, ids: list[str] | None = None) -> list[str]:
    """Monthly × phase × 4 across the ten training years (192 = 12 × 4 × 4): per (month, phase) stratum four cycles from four distinct
    years chosen by hash order; deterministic; used only to compare train / val gaps under the same weights."""
    cal = C.active_calendar(); nc = [c for c in cal["cycles"] if c["role"] == "nc_train"]
    if ids is not None:
        nc = [c for c in nc if c["sample_id"] in ids]
    out = []
    for j, (m, h) in enumerate((m, h) for m in range(1, 13) for h in (0, 6, 12, 18)):
        stratum = sorted((c for c in nc if c["month"] == m and c["hour"] == h), key=lambda c: hashlib.sha256(f"fit192|{seed}|{c['sample_id']}".encode()).hexdigest())
        if not stratum:                                                                                # (trial runs on a tiny id subset: empty strata are skipped)
            continue
        years = sorted({c["year"] for c in stratum})
        start = (j * FIT192_PER_STRATUM) % len(years)                                               # rotating year window (4 of 10 per stratum) → every training year gets 19–20 of the 192 cycles
        for k in range(FIT192_PER_STRATUM):
            y = years[(start + k) % len(years)]; out.append(next(c["sample_id"] for c in stratum if c["year"] == y))
    return out


# ---------------------------------------------------------------------------------------------- the trainer
class Trainer:
    """One formal run (A0 / A1 / A*).  ``out`` holds: config.json, signature.json, training.jsonl, validation.jsonl, epochs.jsonl,
    per_cycle_val_<step>.jsonl, last.pt (every SAVE_EVERY steps + every validation), best.pt (EMA best), result.json."""

    def __init__(self, recipe: str, seed: int, out: Path, workers: int = R.BUDGET["cpu_workers"], io_rate_MiB_s: float | None = None,
                 max_steps: int | None = None, validate_every: int | None = None, trial: bool = False, train_ids: list[str] | None = None, val_ids: list[str] | None = None,
                 verify_shards: bool = True):
        if recipe not in ("A0", "A1"):
            raise ValueError("recipe must be A0 (no DropPath) or A1 (DropPath 0.10)")
        self.recipe = recipe; self.seed = int(seed); self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True); self.trial = trial
        self.device = torch.device("cuda:0"); torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        self.deterministic = enable_deterministic()
        self.device_info = R.device_guard()
        self.max_steps = int(max_steps if max_steps is not None else R.R1A["max_updates"]); self.validate_every = int(validate_every if validate_every is not None else R.R1A["validate_every"])
        self.droppath = R.R1A["droppath_max"] if recipe == "A1" else None
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        self.stats = ST.decade_stats(); self.weights = torch.as_tensor(self.stats["weights"]); self.mean, self.std = self.stats["mean"], self.stats["std"]
        global STATS_MEAN, STATS_STD; STATS_MEAN, STATS_STD = self.stats["mean"], self.stats["std"]
        self.static = ST.StaticFields(); self.strata = self.static.strata()
        self.train = RL.DecadeNC(ids=train_ids); self.val = RL.ValidationNC(ids=val_ids)
        if (train_ids or val_ids) and not trial:
            raise PermissionError("a subset of the splits is only allowed for trial / smoke runs")
        if verify_shards and not trial:
            self.train.verify_shards(); self.val.verify_shards()                   # main process, once per run: full shard hash unless the stat is unchanged
        ST.assert_no_old_statistics({"recipe": recipe, "stats": self.stats["files_sha256"]})
        self.fit192 = fit192(ids=self.train.ids)
        self.workers = int(workers); self.io_rate = io_rate_MiB_s
        if self.io_rate:
            RL.set_io_rate(self.io_rate / max(1, self.workers), per_worker=True)                 # per-process cap; spawned workers re-apply it
        self.model, self.dp = build_model(self.seed, self.droppath, dp_seed=self.seed + 10_000); self.model.to(self.device)
        self.n_params = models.parameter_count(self.model)
        self.ema = EMA(self.model, R.R1A["ema_decay"])
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=R.R1A["lr"], weight_decay=R.R1A["weight_decay"], betas=tuple(R.R1A["betas"]), eps=R.R1A["eps"], amsgrad=R.R1A["amsgrad"])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.optim, lambda s: lr_schedule(s, max_steps=self.max_steps))
        self.sig = self.signature()
        self.step = 0; self.best = float("inf"); self.best_step = None; self.bad = 0; self.stopped_early = False; self.epochs_done = 0; self.gpu_hours_before = 0.0
        kw = {"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4, "worker_init_fn": RL.worker_init_fn} if self.workers else {}
        kw_fit = {**kw, "persistent_workers": False} if self.workers else {}                                       # the fit-192 loader is used once per validation: no idle workers kept
        self.val_loader = DataLoader(self.val, batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=RL.collate, pin_memory=True, **kw)
        self.fit_loader = DataLoader(Subset(self.train, [self.train.ids.index(s) for s in self.fit192]), batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=RL.collate, pin_memory=True, **kw_fit)
        self.eval_model = None                                   # EMA copy is built lazily (same construction, weights replaced)

    # ---- signature / config -------------------------------------------------------------------------------------
    def signature(self) -> dict:
        return {"recipe": self.recipe, "seed": self.seed, "model_config": dict(self.model.config), "parameters": self.n_params, "droppath": self.dp.describe() if self.dp else None,
                "train": self.train.signature(), "val": self.val.signature(), "static_sha256": self.static.standardized_sha256, "max_steps": self.max_steps, "validate_every": self.validate_every,
                "ema_decay": R.R1A["ema_decay"], "optimizer": {"lr": R.R1A["lr"], "wd": R.R1A["weight_decay"], "betas": list(R.R1A["betas"]), "eps": R.R1A["eps"], "amsgrad": R.R1A["amsgrad"], "clip": R.R1A["grad_clip"]},
                "warmup": R.R1A["warmup_steps"], "lr_floor": R.R1A["lr_floor_fraction"], "batch_size": R.R1A["batch_size"], "precision": "float32, TF32 off", "deterministic": self.deterministic, "trial": self.trial,
                "fit192_sha256": hashlib.sha256("\n".join(self.fit192).encode()).hexdigest(), "research_code_sha256": R.research_code_sha256()}

    def write_config(self) -> dict:
        cfg = {**self.sig, "git_head": R.git_head(), "device": self.device_info, "created": R.timestamp(), "d5_run_dir": str(C.RUN_DIR), "research_run_dir": str(R.RUN_DIR),
               "budget": {"max_updates": self.max_steps, "updates_per_epoch": R.R1A["updates_per_epoch"], "validations": self.max_steps // self.validate_every + 1}, "io_rate_MiB_s": self.io_rate, "workers": self.workers}
        R.atomic_json(self.out / "config.json", cfg); return cfg

    # ---- checkpoints -------------------------------------------------------------------------------------------
    def save(self, name: str, extra: dict | None = None) -> None:
        import tempfile
        payload = {"model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.optim.state_dict(), "scheduler": self.sched.state_dict(), "step": self.step,
                   "best": self.best, "best_step": self.best_step, "bad": self.bad, "epochs_done": self.epochs_done, "signature": self.sig, "recipe": self.recipe, "seed": self.seed,
                   "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
                   "droppath": self.dp.state_dict() if self.dp else None, "position_in_epoch": self.step % len(self.train), "epoch": self.step // len(self.train),
                   "gpu_hours_before": self.gpu_hours_before, **(extra or {})}
        fd, tmp = tempfile.mkstemp(prefix=name, suffix=".tmp", dir=self.out); os.close(fd)
        torch.save(payload, tmp); os.replace(tmp, self.out / name)

    def resume(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["signature"] != self.sig:
            raise PermissionError("checkpoint signature (config / data / code / device recipe) differs — refusing resume")
        self.model.load_state_dict(ck["model"], strict=True); self.ema.load_state_dict(ck["ema"], device=self.device); self.optim.load_state_dict(ck["optimizer"]); self.sched.load_state_dict(ck["scheduler"])
        self.step, self.best, self.best_step, self.bad, self.epochs_done = ck["step"], ck["best"], ck["best_step"], ck["bad"], ck["epochs_done"]
        self.gpu_hours_before = float(ck.get("gpu_hours_before", 0.0))
        if self.dp and ck.get("droppath"):
            self.dp.load_state_dict(ck["droppath"])
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"]); torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8).cpu() for s in ck["rng_cuda"]])
        self.resumed_from = {"path": str(path), "sha256": R.sha256_file(path), "step": self.step}

    # ---- validation --------------------------------------------------------------------------------------------
    def validate(self, epoch_idx: int | None, label: str, per_cycle_path: Path | None = None, raw: bool = True) -> dict:
        if self.eval_model is None:
            self.eval_model, _ = build_model(self.seed, self.droppath); self.eval_model.to(self.device)
        self.eval_model.load_state_dict({k: v.clone() for k, v in self.ema.shadow.items()}, strict=True); self.eval_model.eval()
        pc = [] if per_cycle_path else None
        ev = evaluate(self.eval_model, self.val_loader, self.device, self.static, self.strata, per_cycle=pc, raw_model=(self.model if raw else None))
        terms = score_terms(ev, self.stats["weights"], self.std)
        fit_ev = evaluate(self.eval_model, self.fit_loader, self.device, self.static, self.strata, raw_model=(self.model if raw else None))
        fit_terms = score_terms(fit_ev, self.stats["weights"], self.std)
        rec = {"step": self.step, "epoch": epoch_idx, "label": label, **{k: terms[k] for k in ("score", "score_raw", "score_bg", "den", "cycles")}, "t2m_rmse": terms["physical_rmse_by_channel"]["2t"], "u10_rmse": terms["physical_rmse_by_channel"]["10u"], "v10_rmse": terms["physical_rmse_by_channel"]["10v"],
               "mslp_rmse": terms["physical_rmse_by_channel"]["msl"], "fit192_score": fit_terms["score"], "fit192_score_raw": fit_terms["score_raw"], "fit192_score_bg": fit_terms["score_bg"],
               "fit192_t2m": fit_terms["physical_rmse_by_channel"]["2t"], "lr": self.optim.param_groups[0]["lr"], "val_seconds": ev["seconds"], "fit_seconds": fit_ev["seconds"], "weight_l2": float(torch.sqrt(sum((p.detach() ** 2).sum() for p in self.model.parameters()))),
               "ema_weight_l2": float(torch.sqrt(sum((v ** 2).sum() for v in self.ema.shadow.values()))), "at": R.timestamp()}
        with (self.out / "validation.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        R.atomic_json(self.out / f"validation_{label}.json", {"record": rec, "strata": terms["strata"], "fit192_strata": fit_terms["strata"]})
        if per_cycle_path:
            with per_cycle_path.open("w") as f:
                for r in pc:
                    f.write(json.dumps(r) + "\n")
        print("VALIDATION", json.dumps({k: rec[k] for k in ("step", "label", "score", "score_raw", "score_bg", "fit192_score", "t2m_rmse", "val_seconds")}), flush=True)
        return rec

    def _select(self, rec: dict) -> bool:
        """Strict EMA improvement (min_delta 0; exact tie keeps the earlier checkpoint)."""
        if rec["score"] < self.best:
            self.best = rec["score"]; self.best_step = self.step; self.bad = 0; self.save("best.pt", {"validation": rec}); return True
        self.bad += 1; return False

    # ---- the loop ----------------------------------------------------------------------------------------------
    def _contract_check(self) -> None:
        """Periodic data-contract / code-signature check (every validation point): month manifests, statistics files, research code."""
        if self.train.binding.verify_manifests_unchanged():
            raise PermissionError("a published month manifest changed since the run started — data contract drift")
        st = ST.decade_stats()
        if st["files_sha256"] != self.stats["files_sha256"] or st["loader_signature"] != self.stats["loader_signature"]:
            raise PermissionError("decade statistics changed since the run started")
        if R.research_code_sha256()["sha256"] != self.sig["research_code_sha256"]["sha256"]:
            raise PermissionError("research code changed since the run started (签名漂移) — refusing to continue")

    def run(self, resume: Path | None = None, stop_after_steps: int | None = None, val_every_override: int | None = None) -> dict:
        if resume:
            self.resume(resume)
        cfg = self.write_config()
        if val_every_override:
            self.validate_every = int(val_every_override)
        torch.cuda.reset_peak_memory_stats(); t_start = time.time(); start_step = self.step; train_s = 0.0; data_s = 0.0; t_gpu0 = time.time()
        if self.step == 0:
            self.validate(-1, "step0", self.out / "per_cycle_val_step0.jsonl"); self._select_init()
        n_ep = len(self.train)                                                                         # 14,612 for formal runs (== updates_per_epoch); the actual split length for trial subsets
        epoch = self.step // n_ep; offset = self.step % n_ep
        acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0}; t_prev_end = time.perf_counter()
        while self.step < self.max_steps:
            full_order = sample_order(self.seed, epoch, n=n_ep); digest = order_digest(full_order); order = full_order[offset:]
            loader = DataLoader(Subset(self.train, order), batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=RL.collate, pin_memory=True,
                                **({"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": RL.worker_init_fn} if self.workers else {}))
            for batch in loader:
                self.model.train()
                assert_train_batch([{"sample_id": s_, "role": r, "eval_only": e} for s_, r, e in zip(batch["sample_id"], batch["role"], batch["eval_only"])], self.train.binding)
                x = batch["background_normalized"].to(self.device, non_blocking=True); y = batch["target_normalized"].to(self.device, non_blocking=True)
                torch.cuda.synchronize(); t1 = time.perf_counter(); data_wait = t1 - t_prev_end; data_s += data_wait
                if self.dp:
                    self.dp.sample(x.shape[0], self.device)
                self.optim.zero_grad(set_to_none=True)
                pred = self.model(x, self.static.tensor().to(self.device).expand(x.shape[0], -1, -1, -1))["analysis"]
                loss = balanced_loss(pred, y, self.weights)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                loss.backward(); gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), R.R1A["grad_clip"], error_if_nonfinite=True)
                self.optim.step(); self.ema.update(self.model); self.sched.step(); torch.cuda.synchronize()
                t2 = time.perf_counter(); train_s += t2 - t1; t_prev_end = time.perf_counter(); self.step += 1
                acc["loss"] += float(loss); acc["gn"] += float(gn); acc["clip"] += int(gn > R.R1A["grad_clip"]); acc["n"] += 1
                if self.step % 20 == 0 or self.step == 1:
                    with (self.out / "training.jsonl").open("a") as f:
                        f.write(json.dumps({"step": self.step, "epoch": epoch, "loss": float(loss), "grad_norm": float(gn), "lr": self.optim.param_groups[0]["lr"], "step_s": t2 - t1,
                                            "data_wait_s": data_wait, "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20}) + "\n")
                if R.stop_requested() and self.step % 500 == 0:
                    self.save("last.pt"); print("STOP requested — saved last.pt at step", self.step, flush=True); return {"status": "STOPPED", "step": self.step}
                if self.step % SAVE_EVERY == 0:
                    self.save("last.pt")
                if self.step % self.validate_every == 0 or self.step == self.max_steps:
                    self._contract_check()
                    rec = self.validate(epoch, f"step{self.step}", self.out / f"per_cycle_val_step{self.step}.jsonl"); self._select(rec)
                    gpu_h = self.gpu_hours_before + (time.time() - t_gpu0) / 3600
                    with (self.out / "epochs.jsonl").open("a") as f:
                        f.write(json.dumps({"epoch": epoch, "step": self.step, "half": "first" if (self.step % R.R1A["updates_per_epoch"]) <= self.validate_every else "second",
                                            "train_loss_mean": acc["loss"] / max(acc["n"], 1), "grad_norm_mean": acc["gn"] / max(acc["n"], 1), "clip_fraction": acc["clip"] / max(acc["n"], 1), "steps": acc["n"],
                                            "order_sha256": digest, "offset_start": offset, "validation_score": rec["score"], "validation_raw": rec["score_raw"], "fit192_score": rec["fit192_score"],
                                            "fit192_score_raw": rec["fit192_score_raw"], "is_best": rec["score"] == self.best, "lr_end": rec["lr"], "gpu_hours_so_far": gpu_h}) + "\n")
                    self.save("last.pt"); acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0}
                    R.ledger_add("inference", phase="R1a", stage="R1a-validation", recipe=self.recipe, seed=self.seed, step=self.step, score=rec["score"], score_raw=rec["score_raw"], score_bg=rec["score_bg"], gpu_seconds=rec["val_seconds"] + rec["fit_seconds"])
                    if not self.trial and self.bad >= R.R1A["early_stop_patience"]:
                        self.stopped_early = True; break
                if stop_after_steps and (self.step - start_step) >= stop_after_steps:
                    self.save("last.pt"); print("STOP_AFTER_STEPS", self.step, flush=True); return {"status": "STOP_AFTER_STEPS", "step": self.step}
                if self.step >= self.max_steps:
                    break                                                                                # never overrun the fixed update budget inside an epoch
            if self.stopped_early:
                break
            self.epochs_done += 1; epoch += 1; offset = 0
            del loader
        self.gpu_hours_before += (time.time() - t_gpu0) / 3600; self.save("last.pt")
        R.ledger_add("inference", phase="R1a", stage="R1a-train-segment", recipe=self.recipe, seed=self.seed, steps=self.step - start_step, gpu_seconds=time.time() - t_gpu0, train_seconds=train_s, data_wait_seconds=data_s)
        return {"status": "EARLY_STOP" if self.stopped_early else "MAX_STEPS", "step": self.step, "best": self.best, "best_step": self.best_step, "train_seconds": train_s, "data_seconds": data_s,
                "gpu_hours_segment": (time.time() - t_gpu0) / 3600, "gpu_hours_total": self.gpu_hours_before, "wall_s": time.time() - t_start, "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20}

    def _select_init(self) -> None:
        """Step-0 validation: the EMA (= initial weights, zero head) must reproduce the BG score exactly (identity at init)."""
        rec = [json.loads(l) for l in (self.out / "validation.jsonl").read_text().splitlines() if l.strip()][-1]
        if abs(rec["score"] - rec["score_bg"]) > 1e-9 * max(1.0, rec["score_bg"]):
            raise ValueError(f"identity at init violated: EMA score {rec['score']} != BG {rec['score_bg']}")
        self.best = rec["score"]; self.best_step = 0; self.bad = 0; self.save("best.pt", {"validation": rec})

    # ---- end-of-run checks ---------------------------------------------------------------------------------------
    def final_checks(self, per_cycle_out: Path | None = None) -> dict:
        """Reload best.pt (EMA) into a fresh clone: finite output, analysis = xb + increment exactly, re-evaluation of the full 2021
        validation with the selected weights reproduces the recorded best score (pooled, from a fresh per-cycle pass)."""
        best = torch.load(self.out / "best.pt", map_location="cpu", weights_only=False)
        clone, _ = build_model(self.seed, self.droppath); clone.to(self.device); clone.load_state_dict({k: v.clone() for k, v in best["ema"]["shadow"].items()}, strict=True); clone.eval()
        x = torch.randn(1, 82, 121, 240, device=self.device); g = self.static.tensor().to(self.device).expand(1, -1, -1, -1)
        with torch.inference_mode():
            o = clone(x, g)["analysis"]; inc = clone(x, g)["increment"]
        checks = {"best_reload_finite": bool(torch.isfinite(o).all()), "analysis_equals_xb_plus_increment_exact": bool(torch.equal(o, x + inc)), "best_step_in_checkpoint": best.get("best_step"), "best_score_in_checkpoint": best.get("best")}
        pc = [] if per_cycle_out else None
        ev = evaluate(clone, self.val_loader, self.device, self.static, self.strata, per_cycle=pc); terms = score_terms(ev, self.stats["weights"], self.std)
        checks.update({"selected_full_val_score": terms["score"], "selected_matches_recorded_best": abs(terms["score"] - best["best"]) <= 1e-12 * max(1.0, best["best"]), "selected_strata": terms["strata"], "selected_physical_rmse": terms["physical_rmse_by_channel"]})
        if per_cycle_out and pc is not None:
            with per_cycle_out.open("w") as f:
                for r in pc:
                    f.write(json.dumps(r) + "\n")
        checks["ok"] = bool(checks["best_reload_finite"] and checks["analysis_equals_xb_plus_increment_exact"] and checks["selected_matches_recorded_best"])
        return checks
