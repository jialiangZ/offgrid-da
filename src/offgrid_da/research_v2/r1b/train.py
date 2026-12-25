"""R1b · B3 — the paired trainer of the U branch (plan §4): frozen A0 (eval / no_grad, parameters and buffers never change) + the
observation-increment branch in one mode (META or REAL); FP32 / TF32 off / deterministic kernels; AdamW lr 3e-4, wd 0.01,
betas (0.9, 0.999), eps 1e-8, grad clip 1.0, 500-step warmup → cosine to 0.05·lr over the fixed 43,840 updates (10 × 4,384,
batch 1); EMA 0.999 over the U parameters only; full 1,460-cycle 2021 validation every 4,384 steps (EMA weights) with the same
decade-weighted composite score as R1a; selection = minimum EMA score, exact ties keep the earlier step; no early stop.

Same seed ⇒ REAL and META share bit-identical initial values, the same fixed shuffle order (SHA per epoch), the same files and
neighbour indices; only ``mode`` differs.  Nothing here reads observations other than through ``FitPairs`` / ``EvalPairs``.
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
import torch
from torch.utils.data import DataLoader, Subset

from . import common as X
from . import data as D
from . import model as M
from . import base as B
from .. import common as R
from .. import stats as ST
from .. import metrics as MT
from .. import train as T
from .. import loader as RL
from . import binding as XB
from .binding import assert_train_batch, assert_eval_batch

SAVE_EVERY = 1000
DETERMINISTIC = T.DETERMINISTIC
_PROFILE = os.environ.get("OFFGRID_DA_R1B_PROFILE") == "1"                                                    # optional per-part step timing (engineering diagnostics only)


def enable_deterministic() -> dict:
    return T.enable_deterministic()


def lr_schedule(step: int, warmup: int = X.R1B["warmup_steps"], max_steps: int = X.R1B["max_updates"], floor: float = X.R1B["lr_floor_fraction"]) -> float:
    if warmup and step < warmup:
        return max(1, step) / warmup
    phase = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * phase))


def sample_order(seed: int, epoch: int, n: int = X.R1B["updates_per_epoch"]) -> list[int]:
    return T.sample_order(seed, epoch, n=n)


def order_digest(order: list[int]) -> str:
    return T.order_digest(order)


def balanced_loss(pred: torch.Tensor, target: torch.Tensor, weights) -> torch.Tensor:
    return T.balanced_loss(pred, target, weights)


def param_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class System:
    """Frozen A0 (seed-specific) + the U branch; one forward produces xc / features (no grad) and the U output in the given mode."""

    def __init__(self, seed: int, mode: str, device, obs_stats: dict, static: ST.StaticFields, checkpoint_path=None):
        self.seed, self.mode, self.device = int(seed), mode, device
        self.base, self.base_info = B.load_a0_ema(seed, device, checkpoint_path=checkpoint_path)
        self.stats = ST.decade_stats(); self.mean = np.asarray(self.stats["mean"], np.float32); self.std = np.asarray(self.stats["std"], np.float32)
        self.weights = torch.as_tensor(self.stats["weights"], dtype=torch.float32, device=device)
        self.u = M.ObsIncrement(static.raw, obs_stats, seed, self.mean, self.std).to(device)
        self.static = static; self.g = static.tensor().to(device)
        self.mean_t = torch.as_tensor(self.mean, device=device)[None, :, None, None]; self.std_t = torch.as_tensor(self.std, device=device)[None, :, None, None]
        self.base_state_sha256 = B.a0_state_sha(self.base); self.u_init_sha256 = param_sha(self.u); self.n_params = self.u.param_report()["total"]

    def forward(self, xb_norm: torch.Tensor, obs: dict, want_diagnostics: bool = False) -> dict:
        with torch.no_grad():
            a0 = B.a0_forward(self.base, xb_norm, self.g.expand(xb_norm.shape[0], -1, -1, -1))
        xc = a0["xc_norm"]; xc_phys = xc * self.std_t + self.mean_t
        prep = M.prepare_batch(obs, self.device, self.u.static_raw, self.u.q_unit)
        out = self.u(a0["features"], xc, xc_phys, prep, self.mode, want_diagnostics=want_diagnostics)
        out["prep"] = prep; out["a0_increment"] = a0["inc_norm"]
        return out

    def base_unchanged(self) -> bool:
        return B.a0_state_sha(self.base) == self.base_state_sha256 and all(not p.requires_grad for p in self.base.parameters())


# ---------------------------------------------------------------------------------------------- evaluation (per-cycle physical SSE, pooled later)
@torch.inference_mode()
def evaluate(system: System, loader, strata: dict[str, np.ndarray], per_cycle: list | None = None, knn_every: int = 0) -> dict:
    """EMA / live U copy against the ERA5 target on the 2021 validation; BG = background, NC = frozen A0 analysis, arm = xc + delta.
    Per-cycle cos-lat SSE per channel (physical, float64) for BG / NC / arm; spatial strata; source status and neighbour coverage."""
    system.u.eval(); device = system.device; latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    mean = torch.as_tensor(system.stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(system.stats["std"], dtype=torch.float32, device=device)[:, None, None]
    sse = np.zeros(82); sse_nc = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; t0 = time.time()
    strat_acc = {k: {"sse": np.zeros(82), "sse_nc": np.zeros(82), "sse_bg": np.zeros(82), "den": MT.den_of_mask(v, latw)} for k, v in strata.items()}
    n_empty = 0; cov = {s: [] for s in X.SOURCES}; status_count: dict = {}; gpu_s = 0.0
    for batch in loader:
        assert_eval_batch([{k: (batch[k][0] if torch.is_tensor(batch[k]) else batch[k][0]) for k in ("sample_id", "role", "purpose", "eval_only")}], system_binding(loader))
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
        torch.cuda.synchronize(); t1 = time.time()
        out = system.forward(x, batch["observations"], want_diagnostics=True)
        torch.cuda.synchronize(); gpu_s += time.time() - t1
        if not torch.isfinite(out["analysis"]).all():
            raise ValueError("non-finite evaluation output")
        if not out["any_observation"]:
            n_empty += 1
        phys = lambda t_: t_ * std + mean  # noqa: E731
        xp, yp, ap, cp = phys(x), phys(y), phys(out["analysis"]), phys(out["nc_analysis"])
        s_a = MT.sse_channels(ap, yp, latw).cpu().numpy(); s_c = MT.sse_channels(cp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
        d_b = float(MT.DEN_UNIT) * x.shape[0]; sse += s_a; sse_nc += s_c; sse_bg += s_b; den += d_b; n += x.shape[0]
        sid = batch["sample_id"][0]
        w_ = latw[0, 0, :, 0][:, None].expand(121, 240)[None]                                              # cos-lat weights for the increment diagnostics
        inc_phys = ap - cp                                                                                   # the observation increment in physical units (0 where no neighbour)
        inc_rms_c = torch.sqrt((((inc_phys.double() ** 2) * w_).sum((1, 2)) / MT.DEN_UNIT)).cpu().numpy()
        bias_a = (((ap.double() - yp.double()) * w_).sum((1, 2)) / MT.DEN_UNIT).cpu().numpy(); bias_c = (((cp.double() - yp.double()) * w_).sum((1, 2)) / MT.DEN_UNIT).cpu().numpy()
        for s in X.SOURCES:
            st_ = batch["source_status"][s]; status_count[f"{s}:{st_}"] = status_count.get(f"{s}:{st_}", 0) + 1
            cov[s].append(out["diagnostics"]["knn"][s]["coverage_fraction"])
        rec = None
        if per_cycle is not None:
            rec = {"sample_id": sid, "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": s_a.tolist(), "sse_nc": s_c.tolist(), "sse_bg": s_b.tolist(),
                   "any_obs": bool(out["any_observation"]), "status": dict(batch["source_status"]), "n_tokens": out["diagnostics"]["n_tokens"], "coverage": {s: out["diagnostics"]["knn"][s]["coverage_fraction"] for s in X.SOURCES},
                   "inc_rms_norm": out["diagnostics"]["increment_rms_norm"], "inc_rms_phys": inc_rms_c.tolist(), "bias_arm": bias_a.tolist(), "bias_nc": bias_c.tolist(), "strata": {}}
        for k, m in strat_t.items():
            e = MT.sse_masked(ap, yp, m, latw).cpu().numpy(); c = MT.sse_masked(cp, yp, m, latw).cpu().numpy(); b = MT.sse_masked(xp, yp, m, latw).cpu().numpy()
            strat_acc[k]["sse"] += e; strat_acc[k]["sse_nc"] += c; strat_acc[k]["sse_bg"] += b
            if rec is not None:
                rec["strata"][k] = {"sse": e.tolist(), "sse_nc": c.tolist(), "sse_bg": b.tolist()}
        if rec is not None:
            per_cycle.append(rec)
    return {"sse": sse, "sse_nc": sse_nc, "sse_bg": sse_bg, "den": den, "cycles": n, "seconds": round(time.time() - t0, 1), "gpu_seconds": round(gpu_s, 1), "strata": strat_acc,
            "n_empty_cycles": n_empty, "status_counts": status_count, "coverage_mean": {s: float(np.mean(v)) if v else None for s, v in cov.items()}}


_SYSTEM_BINDING = None


def system_binding(loader):
    return _SYSTEM_BINDING


def set_eval_binding(b) -> None:
    global _SYSTEM_BINDING; _SYSTEM_BINDING = b


def score_terms(ev: dict, weights: np.ndarray, std: np.ndarray) -> dict:
    m = MT.metrics_from_sse(ev["sse"], ev["den"], weights, std)
    out = {"score": m["score"], "group_weighted_mse": m["group_weighted_mse"], "physical_rmse_by_channel": m["physical_rmse_by_channel"], "normalized_rmse_by_channel": m["normalized_rmse_by_channel"],
           "score_nc": MT.score_from_sse(ev["sse_nc"], ev["den"], weights, std), "score_bg": MT.score_from_sse(ev["sse_bg"], ev["den"], weights, std), "den": ev["den"], "cycles": ev["cycles"]}
    out["physical_rmse_by_channel_nc"] = {c: float(np.sqrt(ev["sse_nc"][i] / ev["den"])) for i, c in enumerate(MT.IDX)}
    out["physical_rmse_by_channel_bg"] = {c: float(np.sqrt(ev["sse_bg"][i] / ev["den"])) for i, c in enumerate(MT.IDX)}
    out["strata"] = {}
    for k, v in ev["strata"].items():
        d = v["den"] * ev["cycles"]
        out["strata"][k] = {"score": MT.score_from_sse(v["sse"], d, weights, std), "score_nc": MT.score_from_sse(v["sse_nc"], d, weights, std), "score_bg": MT.score_from_sse(v["sse_bg"], d, weights, std),
                            "t2m_rmse": float(np.sqrt(v["sse"][2] / d)), "t2m_rmse_nc": float(np.sqrt(v["sse_nc"][2] / d)), "u10_rmse": float(np.sqrt(v["sse"][0] / d)), "v10_rmse": float(np.sqrt(v["sse"][1] / d)),
                            "u10_rmse_nc": float(np.sqrt(v["sse_nc"][0] / d)), "v10_rmse_nc": float(np.sqrt(v["sse_nc"][1] / d)), "mslp_rmse": float(np.sqrt(v["sse"][3] / d)), "mslp_rmse_nc": float(np.sqrt(v["sse_nc"][3] / d))}
    return out


class EMA(T.EMA):
    """EMA over the U branch's state_dict (= its parameters: every buffer is non-persistent)."""


# ---------------------------------------------------------------------------------------------- the trainer
class Trainer:
    """One formal run (mode × seed).  ``out`` holds config.json, signature.json, training.jsonl, validation.jsonl, epochs.jsonl,
    per_cycle_val_<step>.jsonl, last.pt, best.pt (EMA best), result.json."""

    def __init__(self, mode: str, seed: int, out: Path, workers: int = X.BUDGET["cpu_workers"], io_rate_MiB_s: float | None = None, trial: bool = False, train_ids: list[str] | None = None,
                 val_ids: list[str] | None = None, verify_shards: bool = True, obs_stats_path: Path | None = None, guard: bool = True,
                 ledger_phase: str = "B3", watchdog=None):
        """``ledger_phase`` prefixes this run's ledger stages (R1b: B3; R1b-fix F2: F2 — default unchanged).  ``watchdog(trainer)`` (optional) is
        called every 500 steps and right before every validation; a returned string is a stop reason → last.pt is saved and the segment ends
        with status STOP_WATCHDOG (R1b-fix resume: the pre-registered budget gate checked while the GPU is actually occupied)."""
        if mode not in X.R1B["modes"] or seed not in X.R1B["seeds"]:
            raise ValueError("mode must be META / REAL and seed 42 / 43 (the frozen matrix)")
        self.mode, self.seed, self.out, self.trial = mode, int(seed), Path(out), bool(trial); self.out.mkdir(parents=True, exist_ok=True)
        self.ledger_phase = str(ledger_phase); self.watchdog = watchdog; self.t_run0 = None; self.val_ledgered_s = 0.0
        self.device = torch.device("cuda:0"); torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        self.deterministic = enable_deterministic()
        self.device_info = R.device_guard() if guard else {"note": "device guard already passed by the calling smoke process (same card, same process)", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        self.stats = ST.decade_stats(); self.weights = self.stats["weights"]; self.std = self.stats["std"]; self.mean = self.stats["mean"]
        self.static = ST.StaticFields(); self.strata = self.static.strata()
        obs_p = obs_stats_path or (X.RUN_DIR / "b1" / f"obs_stats_s{self.seed}.json"); self.obs_stats_path = Path(obs_p)       # R1b-fix: the locked statistics may live in the read-only old run root
        self.obs_stats = D.load_obs_stats(obs_p, self.seed); self.obs_stats_sha256 = self.obs_stats["sha256"]
        self.train = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=train_ids) if train_ids is not None else D.FitPairs()
        self.val = D.EvalPairs(ids=val_ids)
        if (train_ids or val_ids) and not trial:
            raise PermissionError("a subset of the splits is only allowed for trial / smoke runs")
        if verify_shards and not trial:
            self.train.verify_shards(log=lambda m: None); self.val.verify_shards(log=lambda m: None)
        set_eval_binding(self.val.binding)
        self.workers = int(workers); self.io_rate = io_rate_MiB_s
        if self.io_rate:
            D.set_io_rate(self.io_rate / max(1, self.workers), per_worker=True)
        self.system = System(self.seed, self.mode, self.device, self.obs_stats, self.static)
        self.n_params = self.system.u.param_report()["total"]
        self.ema = EMA(self.system.u, X.R1B["ema_decay"])
        self.optim = torch.optim.AdamW(self.system.u.train_parameters(), lr=X.R1B["lr"], weight_decay=X.R1B["weight_decay"], betas=tuple(X.R1B["betas"]), eps=X.R1B["eps"], amsgrad=X.R1B["amsgrad"])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.optim, lambda s: lr_schedule(s))
        self.sig = self.signature(); self.step = 0; self.best = float("inf"); self.best_step = None; self.epochs_done = 0; self.gpu_hours_before = 0.0
        kw = {"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if self.workers else {}
        self.val_loader = DataLoader(self.val, batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
        self.eval_u = None

    # ---- signature / config -----------------------------------------------------------------------------------
    def signature(self) -> dict:
        return {"mode": self.mode, "seed": self.seed, "model_config": dict(self.system.u.config), "parameters": self.n_params, "u_init_sha256": self.system.u_init_sha256,
                "base": {k: self.system.base_info[k] for k in ("seed", "path", "sha256", "base_state_sha256", "params", "step")}, "train": self.train.signature(), "val": self.val.signature(),
                "obs_stats_sha256": self.obs_stats_sha256, "obs_stats_ids_sha256": self.obs_stats["ids_sha256"], "static_sha256": self.static.standardized_sha256,
                "max_steps": X.R1B["max_updates"], "validate_every": X.R1B["validate_every"], "ema_decay": X.R1B["ema_decay"],
                "optimizer": {"lr": X.R1B["lr"], "wd": X.R1B["weight_decay"], "betas": list(X.R1B["betas"]), "eps": X.R1B["eps"], "amsgrad": X.R1B["amsgrad"], "clip": X.R1B["grad_clip"]},
                "warmup": X.R1B["warmup_steps"], "lr_floor": X.R1B["lr_floor_fraction"], "batch_size": X.R1B["batch_size"], "precision": "float32, TF32 off", "deterministic": self.deterministic, "trial": self.trial,
                "research_code_sha256": X.research_code_sha256()}

    def write_config(self) -> dict:
        cfg = {**self.sig, "git_head": R.git_head(), "device": self.device_info, "created": R.timestamp(), "run_id": X.RUN_ID, "research_run_dir": str(X.RUN_DIR),
               "budget": {"max_updates": X.R1B["max_updates"], "updates_per_epoch": X.R1B["updates_per_epoch"], "validations": X.R1B["n_validations"]}, "io_rate_MiB_s": self.io_rate, "workers": self.workers}
        R.atomic_json(self.out / "config.json", cfg); return cfg

    # ---- checkpoints -------------------------------------------------------------------------------------------
    def save(self, name: str, extra: dict | None = None) -> None:
        import tempfile
        payload = {"u": self.system.u.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.optim.state_dict(), "scheduler": self.sched.state_dict(), "step": self.step,
                   "best": self.best, "best_step": self.best_step, "epochs_done": self.epochs_done, "signature": self.sig, "mode": self.mode, "seed": self.seed,
                   "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
                   "position_in_epoch": self.step % len(self.train), "epoch": self.step // len(self.train), "gpu_hours_before": self.gpu_hours_before, **(extra or {})}
        fd, tmp = tempfile.mkstemp(prefix=name, suffix=".tmp", dir=self.out); os.close(fd)
        torch.save(payload, tmp); os.replace(tmp, self.out / name)

    def resume(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["signature"] != self.sig:
            raise PermissionError("checkpoint signature (config / data / code / base recipe) differs — refusing resume")
        self.system.u.load_state_dict(ck["u"], strict=True); self.ema.load_state_dict(ck["ema"], device=self.device); self.optim.load_state_dict(ck["optimizer"]); self.sched.load_state_dict(ck["scheduler"])
        self.step, self.best, self.best_step, self.epochs_done = ck["step"], ck["best"], ck["best_step"], ck["epochs_done"]; self.gpu_hours_before = float(ck.get("gpu_hours_before", 0.0))
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"]); torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8).cpu() for s in ck["rng_cuda"]])
        self.resumed_from = {"path": str(path), "sha256": R.sha256_file(path), "step": self.step}

    # ---- validation --------------------------------------------------------------------------------------------
    def validate(self, epoch_idx: int | None, label: str, per_cycle_path: Path | None = None) -> dict:
        if self.eval_u is None:
            self.eval_u = M.ObsIncrement(self.static.raw, self.obs_stats, self.seed, self.mean, self.std).to(self.device)
        self.eval_u.load_state_dict({k: v.clone() for k, v in self.ema.shadow.items()}, strict=True)
        live = self.system.u; self.system.u = self.eval_u
        try:
            pc = [] if per_cycle_path else None
            ev = evaluate(self.system, self.val_loader, self.strata, per_cycle=pc)
        finally:
            self.system.u = live
        terms = score_terms(ev, self.stats["weights"], self.std)
        rec = {"step": self.step, "epoch": epoch_idx, "label": label, **{k: terms[k] for k in ("score", "score_nc", "score_bg", "den", "cycles")}, "t2m_rmse": terms["physical_rmse_by_channel"]["2t"],
               "t2m_rmse_nc": terms["physical_rmse_by_channel_nc"]["2t"], "u10_rmse": terms["physical_rmse_by_channel"]["10u"], "v10_rmse": terms["physical_rmse_by_channel"]["10v"], "mslp_rmse": terms["physical_rmse_by_channel"]["msl"],
               "lr": self.optim.param_groups[0]["lr"], "val_seconds": ev["seconds"], "val_gpu_seconds": ev["gpu_seconds"], "n_empty_cycles": ev["n_empty_cycles"], "coverage_mean": ev["coverage_mean"],
               "u_weight_l2": float(torch.sqrt(sum((p.detach() ** 2).sum() for p in self.eval_u.parameters()))), "ema_weight_l2": float(torch.sqrt(sum((v ** 2).sum() for v in self.ema.shadow.values()))), "at": R.timestamp()}
        with (self.out / "validation.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        R.atomic_json(self.out / f"validation_{label}.json", {"record": rec, "strata": terms["strata"], "group_weighted_mse": terms["group_weighted_mse"], "status_counts": ev["status_counts"]})
        if per_cycle_path:
            with per_cycle_path.open("w") as f:
                for r in pc:
                    f.write(json.dumps(r) + "\n")
        print("VALIDATION", json.dumps({k: rec[k] for k in ("step", "label", "score", "score_nc", "score_bg", "t2m_rmse", "t2m_rmse_nc", "val_seconds")}), flush=True)
        return rec

    def _select(self, rec: dict) -> bool:
        if rec["score"] < self.best:
            self.best = rec["score"]; self.best_step = self.step; self.save("best.pt", {"validation": rec}); return True
        return False

    def _select_init(self) -> None:
        """Step-0 validation: the EMA (= initial weights, zero heads) must reproduce the NC score exactly (identity at init)."""
        rec = [json.loads(l) for l in (self.out / "validation.jsonl").read_text().splitlines() if l.strip()][-1]
        if rec["score"] != rec["score_nc"]:
            raise ValueError(f"identity at init violated: EMA score {rec['score']} != NC {rec['score_nc']}")
        self.best = rec["score"]; self.best_step = 0; self.save("best.pt", {"validation": rec})

    # ---- the loop ----------------------------------------------------------------------------------------------
    def _contract_check(self) -> None:
        st = ST.decade_stats()
        if st["files_sha256"] != self.stats["files_sha256"] or st["loader_signature"] != self.stats["loader_signature"]:
            raise PermissionError("decade statistics changed since the run started")
        if X.research_code_sha256()["sha256"] != self.sig["research_code_sha256"]["sha256"]:
            raise PermissionError("research code changed since the run started (签名漂移) — refusing to continue")
        if D.obs_stats_sha(D.load_obs_stats(self.obs_stats_path, self.seed)) != self.obs_stats_sha256:
            raise PermissionError("observation statistics changed since the run started")
        for b in (self.train.binding, self.val.binding):
            if b._views.manifest_sha256 != self.sig["train"]["view_manifest_sha256"] and b._views.manifest_sha256 != self.sig["val"]["view_manifest_sha256"]:
                raise PermissionError("a V1.0.1 view manifest changed since the run started — data contract drift")
        if B.a0_state_sha(self.system.base) != self.system.base_state_sha256 or not self.system.base_unchanged():
            raise PermissionError("the frozen A0 base changed")

    def run(self, resume: Path | None = None, stop_after_steps: int | None = None) -> dict:
        if resume:
            self.resume(resume)
        cfg = self.write_config()
        torch.cuda.reset_peak_memory_stats(); t_start = time.time(); start_step = self.step; train_s = 0.0; data_s = 0.0; t_gpu0 = time.time()
        self.t_run0 = t_gpu0; self.val_ledgered_s = 0.0
        def _seg(status, why=None):
            return {"status": status, "reason": why, "step": self.step, "best": self.best, "best_step": self.best_step, "train_seconds": train_s, "data_seconds": data_s,
                    "gpu_hours_segment": (time.time() - t_gpu0) / 3600, "gpu_hours_total": self.gpu_hours_before + (time.time() - t_gpu0) / 3600, "wall_s": time.time() - t_start,
                    "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20}
        if self.step == 0:
            self.validate(-1, "step0", self.out / "per_cycle_val_step0.jsonl"); self._select_init()
        n_ep = len(self.train); epoch = self.step // n_ep; offset = self.step % n_ep
        acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0, "inc": 0.0, "tokens": {s: 0 for s in X.SOURCES}, "empty": 0}; t_prev_end = time.perf_counter()
        while self.step < X.R1B["max_updates"]:
            full_order = sample_order(self.seed, epoch, n=n_ep); digest = order_digest(full_order); order = full_order[offset:]
            loader = DataLoader(Subset(self.train, order), batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=D.collate_r1b, pin_memory=True,
                                **({"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if self.workers else {}))
            for batch in loader:
                self.system.u.train()
                assert_train_batch([{k: batch[k][i] for k in ("sample_id", "role", "purpose", "eval_only")} for i in range(1)], self.train.binding)
                x = batch["background_normalized"].to(self.device, non_blocking=True); y = batch["target_normalized"].to(self.device, non_blocking=True)
                torch.cuda.synchronize(); t1 = time.perf_counter(); data_wait = t1 - t_prev_end; data_s += data_wait
                prof = {"fwd": 0.0, "bwd": 0.0, "opt": 0.0} if _PROFILE else None
                self.optim.zero_grad(set_to_none=True)
                out = self.system.forward(x, batch["observations"])
                if _PROFILE:
                    torch.cuda.synchronize(); prof["fwd"] = time.perf_counter() - t1
                loss = balanced_loss(out["analysis"], y, self.weights)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                loss.backward(); gn = torch.nn.utils.clip_grad_norm_(self.system.u.train_parameters(), X.R1B["grad_clip"], error_if_nonfinite=True)
                if _PROFILE:
                    torch.cuda.synchronize(); prof["bwd"] = time.perf_counter() - t1 - prof["fwd"]
                self.optim.step(); self.ema.update(self.system.u); self.sched.step(); torch.cuda.synchronize()
                t2 = time.perf_counter(); train_s += t2 - t1; t_prev_end = time.perf_counter(); self.step += 1
                if _PROFILE:
                    prof["opt"] = (t2 - t1) - prof["fwd"] - prof["bwd"]
                acc["loss"] += float(loss); acc["gn"] += float(gn); acc["clip"] += int(gn > X.R1B["grad_clip"]); acc["n"] += 1
                acc["inc"] += float(out["obs_increment"].detach().square().mean().sqrt()); acc["empty"] += int(not out["any_observation"])
                for s in X.SOURCES:
                    acc["tokens"][s] += int(out["prep"][s].n)
                if self.step % 20 == 0 or self.step == 1:
                    with (self.out / "training.jsonl").open("a") as f:
                        f.write(json.dumps({"step": self.step, "epoch": epoch, "loss": float(loss), "grad_norm": float(gn), "lr": self.optim.param_groups[0]["lr"], "step_s": t2 - t1,
                                            "data_wait_s": data_wait, "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20, "inc_rms": float(out["obs_increment"].detach().square().mean().sqrt()), **({"prof_s": prof} if _PROFILE else {}),
                                            "tokens": {s: int(out["prep"][s].n) for s in X.SOURCES}, "status": dict(batch["source_status"]), "any_obs": bool(out["any_observation"])}) + "\n")
                if X.stop_requested() and self.step % 500 == 0:
                    self.save("last.pt"); print("STOP requested — saved last.pt at step", self.step, flush=True)
                    return _seg("STOPPED")
                if self.watchdog is not None and self.step % 500 == 0:
                    why = self.watchdog(self)
                    if why:
                        self.save("last.pt"); print("STOP_WATCHDOG", self.step, why, flush=True); X.ledger_add("note", stage=f"{self.ledger_phase}-watchdog-stop", step=self.step, reason=str(why)[:500])
                        return _seg("STOP_WATCHDOG", why)
                if self.step % SAVE_EVERY == 0:
                    self.save("last.pt")
                if self.step % X.R1B["validate_every"] == 0 or self.step == X.R1B["max_updates"]:
                    if self.watchdog is not None:
                        why = self.watchdog(self, before_validation=True)
                        if why:
                            self.save("last.pt"); print("STOP_WATCHDOG", self.step, why, flush=True); X.ledger_add("note", stage=f"{self.ledger_phase}-watchdog-stop", step=self.step, reason=str(why)[:500])
                            return _seg("STOP_WATCHDOG", why)
                    self._contract_check()
                    rec = self.validate(epoch, f"step{self.step}", self.out / f"per_cycle_val_step{self.step}.jsonl"); self._select(rec); self.val_ledgered_s += float(rec["val_seconds"])
                    gpu_h = self.gpu_hours_before + (time.time() - t_gpu0) / 3600
                    with (self.out / "epochs.jsonl").open("a") as f:
                        f.write(json.dumps({"epoch": epoch, "step": self.step, "train_loss_mean": acc["loss"] / max(acc["n"], 1), "grad_norm_mean": acc["gn"] / max(acc["n"], 1), "clip_fraction": acc["clip"] / max(acc["n"], 1),
                                            "steps": acc["n"], "order_sha256": digest, "offset_start": offset, "validation_score": rec["score"], "validation_nc": rec["score_nc"], "validation_bg": rec["score_bg"],
                                            "inc_rms_mean": acc["inc"] / max(acc["n"], 1), "empty_cycles": acc["empty"], "tokens_mean": {s: acc["tokens"][s] / max(acc["n"], 1) for s in X.SOURCES},
                                            "is_best": rec["score"] == self.best, "lr_end": rec["lr"], "gpu_hours_so_far": gpu_h}) + "\n")
                    self.save("last.pt"); acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0, "inc": 0.0, "tokens": {s: 0 for s in X.SOURCES}, "empty": 0}
                    X.ledger_add("inference", phase=self.ledger_phase, stage=f"{self.ledger_phase}-validation-{self.mode}-s{self.seed}", mode=self.mode, seed=self.seed, step=self.step, score=rec["score"], score_nc=rec["score_nc"], gpu_seconds=rec["val_seconds"])
                if stop_after_steps and (self.step - start_step) >= stop_after_steps:
                    self.save("last.pt"); print("STOP_AFTER_STEPS", self.step, flush=True)
                    return _seg("STOP_AFTER_STEPS")
                if self.step >= X.R1B["max_updates"]:
                    break
            self.epochs_done += 1; epoch += 1; offset = 0
            del loader
        self.gpu_hours_before += (time.time() - t_gpu0) / 3600; self.save("last.pt")
        # exact accounting: the validations of this segment were ledgered one by one → the segment event carries the remaining wall time only
        X.ledger_add("inference", phase=self.ledger_phase, stage=f"{self.ledger_phase}-train-segment-{self.mode}-s{self.seed}", mode=self.mode, seed=self.seed, steps=self.step - start_step,
                     gpu_seconds=(time.time() - t_gpu0) - self.val_ledgered_s, gpu_seconds_wall_incl_validation=time.time() - t_gpu0, validation_seconds_ledgered_separately=self.val_ledgered_s, train_seconds=train_s, data_wait_seconds=data_s)
        return _seg("MAX_STEPS")

    # ---- end-of-run checks ---------------------------------------------------------------------------------------
    def final_checks(self, per_cycle_out: Path | None = None) -> dict:
        """Reload best.pt (EMA) into a fresh U: finite output, analysis = xc + delta exactly where observations exist, bitwise NC where
        none; re-evaluation of the full 2021 validation with the selected weights reproduces the recorded best score; base unchanged."""
        best = torch.load(self.out / "best.pt", map_location="cpu", weights_only=False)
        clone = M.ObsIncrement(self.static.raw, self.obs_stats, self.seed, self.mean, self.std).to(self.device); clone.load_state_dict({k: v.clone() for k, v in best["ema"]["shadow"].items()}, strict=True); clone.eval()
        live = self.system.u; self.system.u = clone
        try:
            pc = [] if per_cycle_out else None
            ev = evaluate(self.system, self.val_loader, self.strata, per_cycle=pc); terms = score_terms(ev, self.stats["weights"], self.std)
            x = torch.randn(1, 82, 121, 240, device=self.device); empty = M.prepare_batch({}, self.device, clone.static_raw, clone.q_unit)
            with torch.no_grad():
                a0 = B.a0_forward(self.system.base, x, self.system.g); o = clone(a0["features"], a0["xc_norm"], a0["xc_norm"] * self.system.std_t + self.system.mean_t, empty, self.mode)
        finally:
            self.system.u = live
        checks = {"best_reload_finite": bool(np.isfinite(ev["sse"]).all()), "empty_identity_bitwise_norm": bool(torch.equal(o["analysis"], a0["xc_norm"]) and torch.equal(o["obs_increment"], torch.zeros_like(a0["xc_norm"]))),
                  "best_step_in_checkpoint": best.get("best_step"), "best_score_in_checkpoint": best.get("best"), "base_unchanged": self.system.base_unchanged(), "base_sha256": B.a0_state_sha(self.system.base),
                  "selected_full_val_score": terms["score"], "selected_matches_recorded_best": abs(terms["score"] - best["best"]) <= 1e-12 * max(1.0, best["best"]), "selected_score_nc": terms["score_nc"],
                  "selected_strata": terms["strata"], "selected_physical_rmse": terms["physical_rmse_by_channel"], "selected_physical_rmse_nc": terms["physical_rmse_by_channel_nc"], "n_empty_cycles": ev["n_empty_cycles"]}
        if per_cycle_out and pc is not None:
            with per_cycle_out.open("w") as f:
                for r in pc:
                    f.write(json.dumps(r) + "\n")
        checks["ok"] = bool(checks["best_reload_finite"] and checks["empty_identity_bitwise_norm"] and checks["selected_matches_recorded_best"] and checks["base_unchanged"])
        return checks
