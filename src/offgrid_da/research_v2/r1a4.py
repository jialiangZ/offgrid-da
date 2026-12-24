"""Research V2 · R1a.4 — targeted repair of the A0 Arches NC (plan ``docs/RESEARCH_V2_R1A4_NC_TARGETED_REPAIR_PLAN.md`` @ ``2608820``).

Goal: keep A0's 76 non-target channels and its wind advantage, repair only T2M (2t) and z_100/150/200/250/300.
  D1  degradation localisation (read-only forwards; no training)
  D2  frozen A0 + three residual scales α ∈ [0.8, 1.2] (2t land, 2t ocean, z_100–300 shared), fitted on the fixed 960-cycle
      training subset 2008–2017 (days 5 / 20 of every month, 00/06/12/18Z); recipe A0-CAL
  D3  (only if D2 fails scientifically) frozen A0 backbone + six zero-initialised Linear(96, 4) patch heads on the detached decoder
      features (2,328 trainable parameters); recipe A0-HEAD, at most one decade pass per seed
  D4  the unchanged R1a §7 gates (single seed, two seeds + 7-day paired bootstrap), the 76-channel bitwise-identity requirement
      and the target-layer review → R1A4_CANDIDATE_PASS | MANUAL_REVIEW | FAIL | INCONCLUSIVE | BLOCKED

Access this round: research_nc_fit (train numeric), research_nc_val (2021), research_metadata.  The R0 ``research_r0_native``
purpose (2020 frames / AIFS) and ``research_da`` are NOT authorised here and are refused by ``R1a4Binding`` before any path / IO.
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
from torch import nn

from . import common as R
from . import stats as ST
from . import metrics as MT
from . import loader as RL
from . import train as T
from . import binding as RB
from . import evaluate as EV
from ..models import nc_static as models
from ..dataset_v2.plan_e import common as C

PLAN = {"path": "docs/RESEARCH_V2_R1A4_NC_TARGETED_REPAIR_PLAN.md", "commit": "2608820e06dd43bb026015a06fe9fa7d3661bf09", "index_commit": "c0cfc39320fd8626c82948be74b64f36c6f87de6",
        "content_sha256": "71140793e8113a8251c66d550ae74c6970e8be089ee4889bb9707d04d327db4f", "research_baseline": "a33665fb42233464f1d3bfd47eaf6ccba796d19f", "previous_delivery": "d5ce528726ceacf6778609267d5a55dc21808c89"}
OLD_RUN_ID = "20261223T144428Z"                                                                   # the R0 / R1a run root (read-only this round)
OLD_RUN_DIR = R.HDD_RESEARCH_ROOT / OLD_RUN_ID
A0_BEST = {42: {"path": OLD_RUN_DIR / "r1a/A0_s42/best.pt", "sha256": "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3"},
           43: {"path": OLD_RUN_DIR / "r1a/A0_s43/best.pt", "sha256": "5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990"}}
OLD_A = {42: {"path": C.ROOT / "outputs/phase1a_nc_selection/20261219/runs/A/seed42/best.pt", "sha256": "304862e8ca726289f4866408ef5faa9eff4bd86b8e3984e17adafa65a3207284", "historical_score": 0.7996231401390617},
         43: {"path": C.ROOT / "outputs/phase1a_nc_selection/20261219/runs/A/seed43/best.pt", "sha256": "dbb27231c864d5591a25348a872fbd3681c61aa218e656843683e967c186d8b5", "historical_score": 0.7999234035534707}}
OLD_A_PER_CYCLE = {s: OLD_RUN_DIR / f"r1a/smoke_oldref/old_A_s{s}_per_cycle_2021.jsonl" for s in (42, 43)}   # physical SSE per cycle (R1a.0), read-only
A0_PER_CYCLE_SELECTED = {s: OLD_RUN_DIR / f"r1a/A0_s{s}/per_cycle_val_selected.jsonl" for s in (42, 43)}         # final corrected physical SSE (R1a), read-only

TARGET_2T = "2t"
TARGET_Z = ["z_100", "z_150", "z_200", "z_250", "z_300"]
TARGETS = [TARGET_2T] + TARGET_Z
NON_TARGETS = [c for c in C.CHANNELS_SHORT if c not in TARGETS]
assert len(NON_TARGETS) == 76 and len(TARGETS) == 6
IDX = {c: i for i, c in enumerate(C.CHANNELS_SHORT)}
T2M_HARD_CAP = {42: 0.373583743, 43: 0.373716653}                                                 # old-A T2M RMSE × 1.005 (plan §5.1 item 2; the gate recomputes them unrounded)
ALPHA_BOUNDS = (0.8, 1.2)
CAL_DAYS = (5, 20); CAL_N = 960
GROUPS_CAL = ("2t_land", "2t_ocean", "z_100_300")
HEAD = {"d": 96, "patch": 2, "n_heads": 6, "n_params": 6 * (96 * 4 + 4), "lr": 3e-5, "wd": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False, "clip": 1.0,
        "warmup": 200, "floor": 0.05, "ema_decay": 0.999, "validate_every": 3653, "max_updates": 14612, "patience": 3, "batch": 1, "precision": "float32, TF32 off, deterministic kernels"}
assert HEAD["n_params"] == 2328
BUDGET = {"gpu_hours_total_new": 8.0, "D1": 1.0, "D2": 1.0, "D3": 6.0, "hdd_peak_GiB": 5.0, "nvme_new_GiB": 0, "hdd_io_MiB_s": 50}
ALLOWED_PURPOSES = ("research_nc_fit", "research_nc_val", "research_metadata")
REFUSED_PURPOSES = ("research_r0_native", "research_da")                                          # not authorised in R1a.4 (plan §1.4 / §3.2)


# ---------------------------------------------------------------------------------------------- paths / state
def out_dir() -> Path:
    d = R.RUN_DIR / "r1a4"; d.mkdir(parents=True, exist_ok=True); return d


def ledger_copy() -> Path:
    """The shard-verification ledger of the previous run, copied into the NEW root (read-only reuse of the stat-bound verification evidence;
    any new record is written to the copy, never to the old run root)."""
    d = out_dir(); dst = d / "era5_shard_shas.json"
    if not dst.exists():
        src = OLD_RUN_DIR / "r0/era5_shard_shas.json"
        if src.exists():
            dst.write_bytes(src.read_bytes())
    return dst


def gpu_guard(gpu: int | None = None) -> dict:
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    T.enable_deterministic()
    return R.device_guard()


def set_pace(mib_s: float | None, workers: int):
    RL.set_io_rate(None if not mib_s else mib_s / max(1, workers), per_worker=True)


# ---------------------------------------------------------------------------------------------- binding wrapper (R1a.4 scope)
class R1a4Binding:
    """Purpose gate of this round.  Unknown or not-authorised purposes (incl. the R0 ``research_r0_native``) are refused BEFORE anything is
    constructed, resolved or opened; authorised purposes delegate to the signed D5-backed ``ResearchBinding`` (sealed years still refused first)."""

    def __init__(self, purpose: str, **kw):
        if purpose not in RB.RESEARCH_PURPOSES:
            raise RB.PurposeError(f"unknown purpose {purpose!r}")
        if purpose in REFUSED_PURPOSES:
            raise RB.RoleError(f"[R1a.4] purpose {purpose!r} is not authorised in this round (plan §1.4 / §3.2): refused before any path / IO")
        if purpose not in ALLOWED_PURPOSES:
            raise RB.RoleError(f"[R1a.4] purpose {purpose!r} is outside this round's scope {ALLOWED_PURPOSES}")
        self.inner = RB.ResearchBinding(purpose, era5_shas=RB.Era5ShardShas(research_ledger=ledger_copy()), **kw)
        self.purpose = purpose; self.kinds = self.inner.kinds

    def __getattr__(self, name):
        if name.startswith("__") or name == "inner":                                           # (pickle / copy protocol probes: never recurse before ``inner`` exists)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __getstate__(self):
        return {"purpose": self.purpose, "kinds": self.kinds, "inner": self.inner}

    def __setstate__(self, state):
        self.purpose = state["purpose"]; self.kinds = state["kinds"]; self.inner = state["inner"]


def datasets(workers: int = 4, pace_mib_s: float | None = None, train_ids: list[str] | None = None, val_ids: list[str] | None = None, trial: bool = False):
    set_pace(pace_mib_s, workers)
    train = RL.DecadeNC(binding=R1a4Binding("research_nc_fit"), ids=train_ids); val = RL.ValidationNC(binding=R1a4Binding("research_nc_val"), ids=val_ids)
    if not trial:
        train.verify_shards(log=lambda m: None); val.verify_shards(log=lambda m: None)
    return train, val


# ---------------------------------------------------------------------------------------------- frozen bases
def _sha_state(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_a0_ema(seed: int, device) -> tuple[models.ArchesStyleNC, dict]:
    """A0 EMA best (the ``ema.shadow`` of best.pt — never RAW / last optimizer), read-only, SHA-verified; eval mode; base SHA recorded."""
    info = A0_BEST[seed]; sha = R.sha256_file(info["path"])
    if sha != info["sha256"]:
        raise PermissionError(f"A0 s{seed} best.pt sha {sha} differs from the plan's {info['sha256']}")
    ck = torch.load(info["path"], map_location="cpu", weights_only=False)
    shadow = {k: v.clone() for k, v in ck["ema"]["shadow"].items()}
    model, _ = T.build_model(seed, droppath_max=None)
    n = models.parameter_count(model); dt = {str(v.dtype) for v in shadow.values()}
    model.load_state_dict(shadow, strict=True); model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if n != R.R1A["expected_parameters"] or len(shadow) != 255 or dt != {"torch.float32"} or ck.get("step") != 73060:
        raise PermissionError(f"A0 s{seed} contract mismatch: params {n}, tensors {len(shadow)}, dtypes {dt}, step {ck.get('step')}")
    return model, {"seed": seed, "path": str(info["path"]), "sha256": sha, "base_state_sha256": _sha_state(shadow), "params": n, "tensors": len(shadow), "dtype": "float32",
                   "step": ck["step"], "best_score_recorded": ck.get("best"), "model_config": ck.get("model_config") or model.config}


def load_old_a(seed: int, device):
    """Old A (Phase 1A) best — historical anchor only (read-only forward under ITS OWN 2018–2020 normalisation)."""
    info = OLD_A[seed]; sha = R.sha256_file(info["path"])
    if sha != info["sha256"]:
        raise PermissionError(f"old A s{seed} best.pt sha {sha} differs from the registered {info['sha256']}")
    ck = torch.load(info["path"], map_location="cpu", weights_only=False)
    model, _ = T.build_model(seed, droppath_max=None); model.load_state_dict(ck["model"], strict=True); model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    oldn = ST.old_a_normalization(allow_reference=True)
    mean = torch.as_tensor(oldn["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(oldn["std"], dtype=torch.float32, device=device)[:, None, None]
    return model, mean, std, {"seed": seed, "path": str(info["path"]), "sha256": sha, "best_step": ck.get("best_step"), "historical_score": info["historical_score"]}


@torch.inference_mode()
def a0_forward(model, xb_norm: torch.Tensor, g: torch.Tensor, want_features: bool = False) -> dict:
    out = model(xb_norm, g.expand(xb_norm.shape[0], -1, -1, -1))
    d = {"inc_norm": out["increment"], "analysis_norm": out["analysis"]}
    if want_features:
        d["features"] = out["features"]
    return d


def to_phys(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """The signed contract's float32 inverse transform (xb_norm·σ + μ) — identical for A0 and every wrapper."""
    return x_norm * std + mean


# ---------------------------------------------------------------------------------------------- static masks / strata
_MASKS: dict = {}


def masks(device) -> dict[str, torch.Tensor]:
    if "t" not in _MASKS:
        st = ST.StaticFields().strata(); _MASKS["t"] = {k: torch.as_tensor(v, device=device) for k, v in st.items()}; _MASKS["npy"] = st; _MASKS["static"] = ST.StaticFields()
    return _MASKS["t"]


def static_tensor(device) -> torch.Tensor:
    if "g" not in _MASKS:
        _MASKS["g"] = ST.StaticFields().tensor().to(device)
    return _MASKS["g"]


# ---------------------------------------------------------------------------------------------- D2 · three residual scales
def calibration_ids(cal: dict | None = None) -> list[str]:
    """2008–2017, every year and month, days 5 and 20, 00/06/12/18Z → 960 IDs from the trusted calendar, ordered by year / month / day / phase."""
    cal = cal or C.active_calendar()
    ids = sorted((c["sample_id"] for c in cal["cycles"] if c["role"] == "nc_train" and c["day"] in CAL_DAYS), key=lambda s: s)
    if len(ids) != CAL_N:
        raise PermissionError(f"calibration ID set has {len(ids)} cycles, expected {CAL_N}")
    years = sorted({int(s[:4]) for s in ids})
    if years != list(range(2008, 2018)):
        raise PermissionError("calibration years are not exactly 2008–2017")
    return ids


def ids_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _token_index(ch: str) -> int:
    """Decoder token of a target channel: surface token 0 for 2t; upper-air tokens 1 + index of the pressure level in the frozen PRESSURES list."""
    if ch == TARGET_2T:
        return 0
    var, p = ch.split("_"); p = int(p)
    if var != "z" or p not in C.PRESSURES:
        raise ValueError(f"{ch} is not a geopotential channel at a frozen pressure level")
    return 1 + list(C.PRESSURES).index(p)


class CalSums:
    """Float64 accumulators A = Σ ω d², B = Σ ω d r, C = Σ ω r² per group (ω = cos-lat row weight; the shared z group multiplies w_c)."""

    def __init__(self, weights: np.ndarray, device):
        self.w = torch.as_tensor(weights, dtype=torch.float64, device=device)
        self.latw = MT.lat_weights(device)                                                   # [1,1,121,1] float64
        self.acc = {g: {"A": 0.0, "B": 0.0, "C": 0.0, "n": 0, "omega": 0.0} for g in GROUPS_CAL}
        self.m = masks(device); self.device = device

    def add(self, d_norm: torch.Tensor, r_norm: torch.Tensor) -> None:
        d = d_norm[0].double(); r = r_norm[0].double()                                        # [82,121,240]
        lat = self.latw[0, 0, :, 0][:, None]                                                  # [121,1]
        i2 = IDX[TARGET_2T]; iz = [IDX[c] for c in TARGET_Z]
        for g, m in (("2t_land", self.m["land"]), ("2t_ocean", self.m["ocean"])):
            w = lat * m.double(); self.acc[g]["A"] += float((w * d[i2] ** 2).sum()); self.acc[g]["B"] += float((w * d[i2] * r[i2]).sum()); self.acc[g]["C"] += float((w * r[i2] ** 2).sum())
            self.acc[g]["n"] += 1; self.acc[g]["omega"] += float(w.sum())
        wz = lat * self.w[iz].double()[:, None, None]                                          # broadcast over the five levels: [5,121,1]
        self.acc["z_100_300"]["A"] += float((wz * d[iz] ** 2).sum()); self.acc["z_100_300"]["B"] += float((wz * d[iz] * r[iz]).sum()); self.acc["z_100_300"]["C"] += float((wz * r[iz] ** 2).sum())
        self.acc["z_100_300"]["n"] += 1; self.acc["z_100_300"]["omega"] += float(wz.sum())

    def alphas(self) -> dict:
        out = {}
        for g, a in self.acc.items():
            if not (math.isfinite(a["A"]) and math.isfinite(a["B"]) and math.isfinite(a["C"])) or a["A"] < 0:
                raise RuntimeError(f"group {g}: non-finite / negative sums — engineering stop")
            if a["A"] == 0.0:
                if a["B"] != 0.0:
                    raise RuntimeError(f"group {g}: A = 0 but B ≠ 0 — engineering stop")
                alpha, unclipped, identified = 1.0, None, False
            else:
                unclipped = a["B"] / a["A"]; alpha = float(min(max(unclipped, ALPHA_BOUNDS[0]), ALPHA_BOUNDS[1])); identified = True
            sse_before = a["C"]; sse_after = a["C"] - 2 * alpha * a["B"] + alpha ** 2 * a["A"]
            out[g] = {**a, "alpha": alpha, "alpha_unclipped": unclipped, "identified": identified, "clipped": bool(identified and abs(alpha - unclipped) > 0), "sse_before": sse_before, "sse_after_pred": sse_after, "rel_sse_change": (sse_after / sse_before - 1) if sse_before > 0 else None}
        return out


class A0Cal(nn.Module):
    """Frozen A0 + three residual scales on the normalised increment: x_new = xb + α_g(c,i)·d_c.  Non-target channels are COPIED (bitwise)."""

    def __init__(self, base: models.ArchesStyleNC, alphas: dict, device):
        super().__init__(); self.base = base; self.device = device
        self.alpha_land = float(alphas["2t_land"]["alpha"]); self.alpha_ocean = float(alphas["2t_ocean"]["alpha"]); self.alpha_z = float(alphas["z_100_300"]["alpha"])
        m = masks(device); self.register_buffer("land", m["land"][None].to(torch.float32), persistent=False); self.register_buffer("ocean", m["ocean"][None].to(torch.float32), persistent=False)
        self.iz = [IDX[c] for c in TARGET_Z]; self.i2 = IDX[TARGET_2T]

    @torch.inference_mode()
    def forward(self, xb_norm: torch.Tensor, g: torch.Tensor) -> dict:
        out = a0_forward(self.base, xb_norm, g); inc = out["inc_norm"]
        new = inc.clone()
        new[:, self.i2] = inc[:, self.i2] * (self.land * self.alpha_land + self.ocean * self.alpha_ocean)        # land/ocean partition → one scale per cell
        new[:, self.iz] = inc[:, self.iz] * self.alpha_z
        return {"inc_norm": new, "analysis_norm": xb_norm + new, "inc_norm_a0": inc, "analysis_norm_a0": out["analysis_norm"]}


def scale_record(seed: int, alphas: dict, fit_info: dict) -> dict:
    return {"recipe": "A0-CAL", "seed": seed, "alphas": {g: alphas[g]["alpha"] for g in GROUPS_CAL}, "bounds": list(ALPHA_BOUNDS), "targets": TARGETS, "non_target_channels": NON_TARGETS,
            "fit": fit_info, "base": A0_BEST[seed]["sha256"], "plan": PLAN["commit"], "created": R.timestamp(), "git_head": R.git_head()}


def load_scale(path: Path, seed: int) -> dict:
    rec = json.loads(Path(path).read_text())
    if rec.get("recipe") != "A0-CAL" or rec.get("seed") != seed or set(rec["alphas"]) != set(GROUPS_CAL):
        raise PermissionError("scale file recipe / seed / groups mismatch")
    for g, a in rec["alphas"].items():
        if not (ALPHA_BOUNDS[0] <= a <= ALPHA_BOUNDS[1]):
            raise PermissionError(f"alpha {g}={a} outside the authorised bounds")
    return rec


# ---------------------------------------------------------------------------------------------- D3 · minimal targeted head on frozen features
class A0Head(nn.Module):
    """Frozen A0 EMA (eval, no_grad) + six zero-initialised Linear(96, 4) patch heads on the DETACHED decoder features, writing a normalised
    δ only on the six target channels.  Non-target channels are copied bitwise from the base output; at zero init the target channels are
    inc + 0.0 (bitwise identity for every finite float32 value — verified on real samples; a signed-zero occurrence would be caught by the test)."""

    def __init__(self, base: models.ArchesStyleNC, device):
        super().__init__(); self.base = base; self.device = device
        self.heads = nn.ModuleList([nn.Linear(HEAD["d"], HEAD["patch"] ** 2) for _ in range(HEAD["n_heads"])])
        for h in self.heads:
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        self.heads.to(device)                                                                      # same device as the frozen base (CPU in the unit tests, cuda:0 in runs)
        self.token = [_token_index(c) for c in TARGETS]; self.chan = [IDX[c] for c in TARGETS]
        for p in self.base.parameters():
            p.requires_grad_(False)

    def head_parameters(self):
        return list(self.heads.parameters())

    def forward(self, xb_norm: torch.Tensor, g: torch.Tensor) -> dict:
        with torch.no_grad():                                                                                 # frozen backbone: eval + no_grad (not inference_mode: the head needs autograd-capable inputs)
            out = self.base(xb_norm, g.expand(xb_norm.shape[0], -1, -1, -1))
        inc0 = out["increment"]; ana0 = out["analysis"]; feat = out["features"].detach()                    # [B,14,61,120,96]; no gradient reaches the backbone
        B, _, H, W, _ = feat.shape; Gh = xb_norm.shape[-2]; P = HEAD["patch"]
        new = inc0.clone(); deltas = []
        for k, (tok, ch) in enumerate(zip(self.token, self.chan)):
            f = feat[:, tok]                                                                    # [B,61,120,96] (surface token 0 / upper token 1+level)
            # identical patch → cell layout as OutputHeads: reshape (ph, pw, 4, 2, 2) → permute → [B, 1, 122, 240], crop the padded south row
            delta = self.heads[k](f).reshape(B, H, W, 1, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, 1, H * P, W * P)[:, 0, :Gh]
            deltas.append(delta); new[:, ch] = inc0[:, ch] + delta
        return {"inc_norm": new, "analysis_norm": xb_norm + new, "inc_norm_a0": inc0, "analysis_norm_a0": ana0, "delta": torch.stack(deltas, 1)}


def head_lr(step: int) -> float:
    if step < HEAD["warmup"]:
        return max(1, step) / HEAD["warmup"]
    phase = min(1.0, max(0.0, (step - HEAD["warmup"]) / max(1, HEAD["max_updates"] - HEAD["warmup"])))
    return HEAD["floor"] + (1 - HEAD["floor"]) * 0.5 * (1 + math.cos(math.pi * phase))


def head_loss(pred_norm: torch.Tensor, y_norm: torch.Tensor, weights: np.ndarray) -> torch.Tensor:
    """Frozen-w_c-weighted normalised MSE over the six target channels (÷ Σ w_c), cos-lat area-normalised."""
    ch = [IDX[c] for c in TARGETS]; w = torch.as_tensor(np.asarray(weights)[ch], dtype=pred_norm.dtype, device=pred_norm.device)
    lat = MT.lat_weights(pred_norm.device, pred_norm.dtype)                                          # [1,1,121,1] per row; the grid has 240 columns per row
    area = lat.expand(pred_norm.shape[0], 1, *pred_norm.shape[-2:]).sum()
    return ((((pred_norm[:, ch] - y_norm[:, ch]) ** 2) * lat).sum(dim=(0, 2, 3)) * w).sum() / (area * w.sum())


# ---------------------------------------------------------------------------------------------- shared evaluation (physical SSE per cycle, strata)
@torch.inference_mode()
def eval_candidate(model, loader, device, stats: dict, strata: dict, base_model=None, want_raw=None, identity_check: bool = True) -> dict:
    """Per-cycle PHYSICAL cos-lat SSE of the candidate (EMA) — and of the frozen base on the same batches (bitwise identity of the 76
    non-target channels asserted on every batch when ``base_model`` is given).  Returns pooled sums, strata sums and per-cycle records."""
    mean = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[:, None, None]
    g = static_tensor(device); latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    nt = [IDX[c] for c in NON_TARGETS]
    sse = np.zeros(82); sse_bg = np.zeros(82); sse_a0 = np.zeros(82); den = 0.0; n = 0; t0 = time.time(); per = []
    strat_acc = {k: {"sse": np.zeros(82), "sse_bg": np.zeros(82), "den": MT.den_of_mask(v, latw)} for k, v in strata.items()}
    identity_ok = True; identity_checks = 0
    for batch in loader:
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
        out = model(x, g.expand(x.shape[0], -1, -1, -1))
        if base_model is not None and identity_check:
            o_ = a0_forward(base_model, x, g); ref = {"inc_norm": o_["inc_norm"], "analysis_norm": o_["analysis_norm"]}
            ok = torch.equal(out["inc_norm_a0"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(out["analysis_norm_a0"][:, nt], ref["analysis_norm"][:, nt]) \
                and torch.equal(out["inc_norm"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(out["analysis_norm"][:, nt], ref["analysis_norm"][:, nt])
            identity_ok &= bool(ok); identity_checks += 1
        xp = to_phys(x, mean, std); yp = to_phys(y, mean, std); pp = to_phys(out["analysis_norm"], mean, std); pp0 = to_phys(out["analysis_norm_a0"], mean, std)
        s_m = MT.sse_channels(pp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy(); s_a0 = MT.sse_channels(pp0, yp, latw).cpu().numpy()
        d_b = float(MT.DEN_UNIT) * x.shape[0]; sse += s_m; sse_bg += s_b; sse_a0 += s_a0; den += d_b; n += x.shape[0]
        rec = {"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": s_m.tolist(), "sse_bg": s_b.tolist(), "sse_a0": s_a0.tolist(), "strata": {}}
        for k, m in strat_t.items():
            e = MT.sse_masked(pp, yp, m, latw).cpu().numpy(); b = MT.sse_masked(xp, yp, m, latw).cpu().numpy(); e0 = MT.sse_masked(pp0, yp, m, latw).cpu().numpy()
            strat_acc[k]["sse"] += e; strat_acc[k]["sse_bg"] += b; rec["strata"][k] = {"sse": e.tolist(), "sse_bg": b.tolist(), "sse_a0": e0.tolist()}
        per.append(rec)
    return {"sse": sse, "sse_bg": sse_bg, "sse_a0": sse_a0, "den": den, "cycles": n, "seconds": round(time.time() - t0, 1), "strata": strat_acc, "per_cycle": per,
            "identity_76_ok": bool(identity_ok) if identity_checks else None, "identity_checks": identity_checks}


def score_terms(ev: dict, weights: np.ndarray, std: np.ndarray) -> dict:
    m = MT.metrics_from_sse(ev["sse"], ev["den"], weights, std)
    out = {"score": m["score"], "score_bg": MT.score_from_sse(ev["sse_bg"], ev["den"], weights, std), "physical_rmse_by_channel": m["physical_rmse_by_channel"], "group_rmse_normalized": MT.group_table(ev["sse"] / ev["den"] / std ** 2, weights), "den": ev["den"], "cycles": ev["cycles"]}
    out["strata"] = {k: {"score": MT.score_from_sse(v["sse"], v["den"] * ev["cycles"], weights, std), "score_bg": MT.score_from_sse(v["sse_bg"], v["den"] * ev["cycles"], weights, std)} for k, v in ev["strata"].items()}
    return out


# ---------------------------------------------------------------------------------------------- decisions (D4): the unchanged R1a §7 gates + R1a.4 requirements
def target_layer_review(new_rows: list[dict], old_rows: list[dict], stats: dict) -> dict:
    """z group (> 1 % vs old-A) and ≥ 3 adjacent z levels each > 1 % → flags; also reports every level and the non-target w_1000 alarm."""
    w, std = stats["weights"], stats["std"]
    s_n, _ = EV.pooled(new_rows); s_o, _ = EV.pooled(old_rows, key="sse_physical"); den = EV.pooled_den(new_rows)
    mse_n, mse_o = s_n / den / std ** 2, s_o / den / std ** 2
    g_new, g_old = MT.group_table(mse_n, w), MT.group_table(mse_o, w)
    z_rows = {c: 100 * (math.sqrt(mse_n[IDX[c]]) - math.sqrt(mse_o[IDX[c]])) / math.sqrt(mse_o[IDX[c]]) for c in [f"z_{p}" for p in C.PRESSURES]}
    run, adj = 0, []
    for c in [f"z_{p}" for p in C.PRESSURES]:
        run = run + 1 if z_rows[c] > R.THRESHOLDS["adjacent_level_review"]["pct"] else 0
        if run >= R.THRESHOLDS["adjacent_level_review"]["n_levels"]:
            adj.append(c)
    z_group = 100 * (g_new["z"] - g_old["z"]) / g_old["z"]
    w1000 = 100 * (math.sqrt(mse_n[IDX["w_1000"]]) - math.sqrt(mse_o[IDX["w_1000"]])) / math.sqrt(mse_o[IDX["w_1000"]])
    all_groups = {k: 100 * (g_new[k] - g_old[k]) / g_old[k] for k in g_new}
    return {"z_group_degradation_pct": z_group, "z_group_flag": z_group > R.THRESHOLDS["group_vs_old_a_review_pct"], "z_levels_degradation_pct": z_rows, "z_adjacent_flag": bool(adj),
            "z_adjacent_run_ends_at": adj, "target_resolved": bool(z_group <= R.THRESHOLDS["group_vs_old_a_review_pct"] and not adj), "w_1000_degradation_pct": w1000, "w_1000_note": "non-target single-level alarm (unchanged by construction; identity verified separately)",
            "groups_degradation_pct": all_groups, "other_group_flags": [k for k, v in all_groups.items() if v > R.THRESHOLDS["group_vs_old_a_review_pct"] and k != "z"]}


def single_seed_decision(per_cycle: list[dict], validation_history: list[dict], seed: int, recipe: str, stats: dict, identity_ok: bool | None, stability_note: str | None = None) -> dict:
    """The R1a §7 single-seed gate (evaluate.single_seed_gate) on the candidate's physical per-cycle records, plus the R1a.4 requirements."""
    old_rows = EV.read_jsonl(OLD_A_PER_CYCLE[seed])
    validation_history = list(validation_history)
    if not validation_history:                                                                               # (defensive) one entry from the pooled candidate score
        s0, _ = EV.pooled(per_cycle); validation_history = [{"step": 73060, "score": MT.score_from_sse(s0, EV.pooled_den(per_cycle), stats["weights"], stats["std"])}]
    new = {"per_cycle": per_cycle, "validation": validation_history,
           "result": {"checks": {"ok": True, "selected_full_val_score": 0.0}, "best_score": 0.0, "best_step": 0, "early_stopped": False, "steps": 0}}
    if validation_history:
        best = min((h for h in validation_history if h["step"] > 0), key=lambda h: (h["score"], h["step"])) if recipe == "A0-HEAD" else validation_history[-1]
        new["result"].update({"best_score": best["score"], "best_step": best["step"], "checks": {"ok": True, "selected_full_val_score": best["score"]}, "early_stopped": False, "steps": best["step"]})
    g = EV.single_seed_gate(new, old_rows, stats, recipe, seed)
    tlr = target_layer_review(per_cycle, old_rows, stats)
    s_n, _ = EV.pooled(per_cycle); s_a0, _ = EV.pooled(per_cycle, key="sse_a0"); den = EV.pooled_den(per_cycle); w, std = stats["weights"], stats["std"]
    a0_score = MT.score_from_sse(s_a0, den, w, std)
    # stability for D2 is N/A (no iteration): the coefficient lock / determinism is verified elsewhere; for D3 the gate's own stability applies
    if recipe == "A0-CAL":
        g["checks"]["stability"]["na_note"] = "D2 is not iteratively trained: the end-of-training stability criterion is N/A (A0's own stability evidence stands); determinism / reload of the locked coefficients is verified separately"
        g["checks"]["stability"]["inconclusive"] = False
    hard = list(g["hard_failures"])
    if identity_ok is False:
        hard.append("76-channel identity")
    if not tlr["target_resolved"]:
        hard.append("target z group / adjacent layers not resolved")
    verdict = "FAIL" if hard else ("MANUAL_REVIEW" if (g["manual_review_flags"] or tlr["other_group_flags"]) else "PASS")
    if g["checks"]["stability"]["inconclusive"] and not hard:
        verdict = "INCONCLUSIVE"
    t2m = g["checks"]["wind_and_surface"]["2t"]; t2m_a0 = EV.rmse(s_a0, den, std, "2t")
    return {"recipe": recipe, "seed": seed, "verdict": verdict, "score": g["score"], "score_a0": a0_score, "score_old_a": g["score_old_a"], "score_bg": g["score_bg"],
            "r1a_gate": g["checks"], "hard_failures": hard, "manual_review_flags": g["manual_review_flags"], "target_layer_review": tlr, "identity_76_ok": identity_ok,
            "t2m": {"rmse": t2m["new"], "a0": t2m_a0, "old_a": t2m["old_a"], "bg": t2m["bg"], "degradation_vs_old_a_pct": t2m["degradation_vs_old_a_pct"], "hard_cap": T2M_HARD_CAP[seed], "cap_ok": t2m["new"] <= T2M_HARD_CAP[seed]},
            "t2m_recovery_fraction_of_a0_gap": ((t2m_a0 - t2m["new"]) / (t2m_a0 - t2m["old_a"])) if t2m_a0 != t2m["old_a"] else None,   # 1.0 = fully back to old-A
            "stability_note": stability_note}
