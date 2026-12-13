"""Phase C acceptance: forward/backward smoke of M1, L6, H6, M1+R, H6+R on real pilot samples (+ timing / memory),
with a synthetic radiosonde fallback when a cycle has no strict segment.  Nothing is trained or saved.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..models.multisource_analysis import MultisourceAnalysisModel
from .common import OUT, atomic_json, timestamp, git_head, device_info, loss_statistics
from .sample_builder import SAMPLES

OBS_KEYS = ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask")


def make_model(arm: str, scale: str = "tiny", seed: int = 42, query_chunk: int = 1024):
    dims = {"tiny": (128, 4), "small": (192, 6), "base": (256, 8)}
    dim, depth = dims[scale]
    torch.manual_seed(seed)
    return MultisourceAnalysisModel(channels=82, dim=dim, heads=8, depth=depth, injection="layered", radius_km=1000., max_neighbors=80, query_chunk=query_chunk,
                                    temporal="H" in arm, radiosonde=arm.endswith("R"))


def batch_from_sample(s: dict, arm: str, sonde_group: str = "strict") -> dict:
    obs_src = s["M1"] if arm.startswith("M1") else s["L6"]
    obs = {k: obs_src[k].unsqueeze(0) for k in OBS_KEYS if k in obs_src}
    if "observation_mask" not in obs:
        obs["observation_mask"] = torch.ones(1, obs["obs_values_normalized"].shape[1], dtype=torch.bool)
    batch = {"obs": obs, "history": None, "sonde": None}
    if "H" in arm:
        batch["history"] = {"values": s["H6"]["history_values"].unsqueeze(0), "mask": s["H6"]["history_mask"].unsqueeze(0),
                            "age_hours": s["H6"]["history_age_hours"].unsqueeze(0), "variables": s["H6"]["history_variables"].unsqueeze(0)}
    if arm.endswith("R"):
        r = s.get(f"R_{sonde_group}")
        if r is not None and len(r["sonde_mask"]) > 0:
            batch["sonde"] = {"features": r["sonde_features"].unsqueeze(0), "mask": r["sonde_mask"].unsqueeze(0), "locations": r["sonde_locations"].unsqueeze(0)}
    return batch


def synthetic_sonde(n: int = 12, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    lat = torch.rand(n, generator=g) * 140 - 70; lon = torch.rand(n, generator=g) * 360
    la, lo = torch.deg2rad(lat), torch.deg2rad(lon)
    f = torch.zeros(n, 15); f[:, 0] = torch.randn(n, generator=g); f[:, 1:4] = torch.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)
    f[:, 4] = torch.randn(n, generator=g) * 0.5; f[:, 5] = torch.rand(n, generator=g); f[:, 6:9] = torch.randn(n, 3, generator=g); f[:, 9] = torch.randint(1, 60, (n,), generator=g).float() / 20
    f[:, 10] = 1.; f[:, 11] = 1.; f[:, 12 + torch.randint(0, 3, (n,), generator=g)] = 1.
    return {"features": f.unsqueeze(0), "mask": torch.ones(1, n, dtype=torch.bool), "locations": torch.stack((lat, lon, torch.zeros(n)), -1).unsqueeze(0)}


def run(scale: str = "tiny", arms=("M1", "L6", "H6", "M1R", "H6R"), steps: int = 3, gpu: int = 2, n_samples: int = 4) -> dict:
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for the smoke/profiling step")
    device = torch.device("cuda:0")
    stats = loss_statistics(); weights = torch.tensor(stats["loss_weights"], device=device)
    latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)[None, None, :, None]
    index = json.loads((SAMPLES / "index.json").read_text())["samples"]
    index = [r for r in index if r.get("path")][:n_samples]
    out = {"generated": timestamp(), "git_head": git_head(), "device": device_info(), "scale": scale, "steps": steps, "samples": [r["valid"] for r in index], "arms": {}}
    for arm in arms:
        n_new = 0
        res = {"parameters": None, "parameters_new_modules": None, "per_sample": []}
        for r in index:
            model = make_model(arm, scale).to(device)  # fresh paired initialisation for every sample (checks refer to init)
            res["parameters"] = sum(p.numel() for p in model.parameters())
            res["parameters_new_modules"] = sum(p.numel() for n, p in model.named_parameters() if n.split(".")[0] in ("temporal", "sonde_encoder", "sonde_attention", "sonde_norm"))
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            s = torch.load(r["path"], weights_only=False)
            b = batch_from_sample(s, arm)
            x = s["grid_state"].unsqueeze(0).to(device); y = s["reference_normalized"].unsqueeze(0).to(device)
            obs = {k: v.to(device) for k, v in b["obs"].items()}
            hist = {k: v.to(device) for k, v in b["history"].items()} if b["history"] is not None else None
            sonde = b["sonde"]; sonde_kind = "none"
            if arm.endswith("R"):
                if sonde is not None and int(sonde["mask"].sum()) > 0:
                    sonde = {k: v.to(device) for k, v in sonde.items()}; sonde_kind = f"real strict ({int(sonde['mask'].sum())} segments)"
                else:
                    sonde = {k: v.to(device) for k, v in synthetic_sonde().items()}; sonde_kind = "synthetic (no strict segment in this cycle)"
            model.train()
            times = []; checks = {}
            model.eval()
            with torch.no_grad():  # identity at initialisation (zero output head): every source masked -> analysis == background
                empty_obs = {k: v.clone() for k, v in obs.items()}; empty_obs["observation_mask"].zero_()
                empty_hist = {**hist, "mask": torch.zeros_like(hist["mask"])} if hist is not None else None
                empty_sonde = {**sonde, "mask": torch.zeros_like(sonde["mask"])} if sonde is not None else None
                init_pred = model(x, obs, hist, sonde)["analysis"]
                checks["all_sources_empty_equals_background"] = bool(torch.equal(model(x, empty_obs, empty_hist, empty_sonde)["analysis"], x))
                checks["zero_init_equals_background_with_sources"] = bool(torch.equal(init_pred, x))
                checks["output_shape_82ch"] = tuple(init_pred.shape) == (1, 82, 121, 240)
                checks["finite_output"] = bool(torch.isfinite(init_pred).all().item())
            model.train()
            for step in range(steps + 1):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                model.train()
                pred = model(x, obs, hist, sonde)["analysis"]
                loss = ((pred - y).square() * latw * weights[None, :, None, None]).sum() / latw.expand(1, 1, 121, 240).sum()
                if not torch.isfinite(loss):
                    raise ValueError(f"{arm}: non-finite loss")
                loss.backward()
                grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
                if not grads_ok:
                    raise ValueError(f"{arm}: non-finite gradients")
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # the frozen recipe clips at 1.0
                if step == 0:
                    checks["first_step_grad_norm"] = float(grad_norm)
                opt.step()
                torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
                if step == 0:
                    torch.cuda.reset_peak_memory_stats()
                if step == 1:
                    new_grad = sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.split(".")[0] in ("temporal", "sonde_encoder", "sonde_attention", "sonde_norm") and p.grad is not None)
                    checks["new_modules_receive_gradient_after_first_update"] = (new_grad > 0) if (res["parameters_new_modules"] > 0) else None
                    checks["new_modules_grad_abs_sum_after_first_update"] = new_grad
                if step == steps:
                    with torch.no_grad():
                        full = model(x, obs, hist, sonde)["analysis"]
                        if sonde is not None:
                            masked = {**sonde, "mask": torch.zeros_like(sonde["mask"])}
                            a_masked = model(x, obs, hist, masked)["analysis"]
                            a_none = model(x, obs, hist, None)["analysis"]
                            checks["sonde_masked_equals_no_sonde"] = bool(torch.equal(a_masked, a_none))       # empty source -> exactly zero contribution
                            checks["sonde_changes_output"] = not torch.equal(full, a_masked)
                            checks["sonde_max_abs_effect_normalized"] = float((full - a_masked).abs().max())
                        if hist is not None:
                            hm = {**hist, "mask": torch.zeros_like(hist["mask"])}
                            checks["history_empty_equals_no_history"] = bool(torch.equal(model(x, obs, hm, sonde)["analysis"], model(x, obs, None, sonde)["analysis"]))
            res["per_sample"].append({"valid": s["valid_time"].isoformat() if not isinstance(s["valid_time"], str) else s["valid_time"], "n_tokens": int(obs["observation_mask"].sum()),
                                      "history_slots_filled": float(hist["mask"].float().mean()) if hist is not None else None,
                                      "history_tokens_with_ge2_slots": float((hist["mask"].sum(-1) >= 2).float().mean()) if hist is not None else None,
                                      "sonde": sonde_kind, "n_sonde_tokens": int(sonde["mask"].sum()) if sonde is not None else 0,
                                      "step_ms_median": float(np.median(times[1:]) * 1e3), "step_ms_p95": float(np.percentile(times[1:], 95) * 1e3),
                                      "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20, "checks": checks})
        res["step_ms_median"] = float(np.median([p["step_ms_median"] for p in res["per_sample"]])); res["peak_memory_MiB_max"] = max(p["peak_memory_MiB"] for p in res["per_sample"])
        out["arms"][arm] = res
        print(arm, json.dumps({k: res[k] for k in ("parameters", "parameters_new_modules", "step_ms_median", "peak_memory_MiB_max")}), flush=True)
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "smoke" / f"smoke_{scale}.json", out)
    return out
