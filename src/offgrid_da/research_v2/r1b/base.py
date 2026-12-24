"""R1b — the one fixed NC base: A0 EMA shadow (plan §1.1), loaded read-only and SHA-verified; forward in eval / no_grad.

The increment ``C_{θ0}(xb, g)`` and the decoder features ``F`` [B, 14, 61, 120, 96] of the same forward are what the U branch consumes
(features detached; ``xc = xb + C`` in the normalised domain).  Nothing here trains, and the base parameters / buffers never change.
"""
from __future__ import annotations

import hashlib

import torch

from . import common as X
from .. import common as R
from .. import train as T
from ...models import nc_static as models


def _sha_state(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_a0_ema(seed: int, device, checkpoint_path=None) -> tuple[models.ArchesStyleNC, dict]:
    """A0 EMA best (the ``ema.shadow`` of best.pt — never RAW / last optimizer), file sha == plan, contract verified; eval, no grad."""
    info = X.A0_BEST[seed]; path = checkpoint_path or info["path"]; sha = R.sha256_file(path)
    if sha != info["sha256"]:
        raise PermissionError(f"A0 s{seed} best.pt sha {sha} differs from the plan's {info['sha256']}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    shadow = {k: v.clone() for k, v in ck["ema"]["shadow"].items()}
    model, _ = T.build_model(seed, droppath_max=None)
    n = models.parameter_count(model); dt = {str(v.dtype) for v in shadow.values()}
    model.load_state_dict(shadow, strict=True); model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if n != X.A0_PARAMS or len(shadow) != X.A0_TENSORS or dt != {"torch.float32"} or ck.get("step") != X.A0_STEP or ck.get("seed") != seed or ck.get("recipe") != "A0":
        raise PermissionError(f"A0 s{seed} contract mismatch: params {n}, tensors {len(shadow)}, dtypes {dt}, step {ck.get('step')}")
    return model, {"seed": seed, "path": str(path), "sha256": sha, "base_state_sha256": _sha_state(shadow), "params": n, "tensors": len(shadow), "dtype": "float32",
                   "step": ck["step"], "best_score_recorded": float(ck["best"]), "plan_score_2021": info["score_2021"]}


@torch.no_grad()
def a0_forward(base: models.ArchesStyleNC, xb_norm: torch.Tensor, g: torch.Tensor, features: bool = True) -> dict:
    """Frozen forward: normalised increment, normalised analysis ``xc`` and (detached) decoder features [B, 14, 61, 120, 96]."""
    out = base(xb_norm, g.expand(xb_norm.shape[0], -1, -1, -1))
    d = {"inc_norm": out["increment"], "xc_norm": out["analysis"]}
    if features:
        d["features"] = out["features"].detach()
    return d


def a0_state_sha(base: models.ArchesStyleNC) -> str:
    return _sha_state(base.state_dict())
