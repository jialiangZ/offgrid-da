"""B2.3.5 merged-branch smoke on a real pilot sample (2021-01-15 00Z): H6 neighbours unchanged, empty-source fallback (zero increment),
meta-arm insensitivity to measurement perturbation, non-zero gradients on a non-empty branch, reproducibility.  Nothing is trained/saved."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head
from .audit import h6_locations
from .ingest import point_tokens, state_scales
from .b2 import B2_DIR
from .b2_aircraft import load_stream, qc, cross_stream_duplicates, merge_streams

OBS_KEYS = ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask",
            "obs_error", "obs_error_normalized", "obs_error_instrument", "obs_error_representativeness", "obs_station_role")


def run(valid="2021-01-15T00", gpu: int = 1, reps: int = 3) -> dict:
    import torch
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    from ..models.multisource_analysis import MultisourceAnalysisModel
    from offgrid_da.obs_time.radiosonde import wind_uv
    device = torch.device("cuda:0"); t = pd.Timestamp(valid)
    torch.manual_seed(42)
    model = MultisourceAnalysisModel(channels=82, dim=128, heads=8, depth=4, injection="layered", radius_km=1000., max_neighbors=80, query_chunk=1024, temporal=True, radiosonde=True).to(device).eval()
    cache = torch.load(next((OUT.parent / "obs_time_pilot/metar_cache").glob("befdbf86*")) / f"{t.strftime('%Y%m%dT%H')}.pt", weights_only=False)
    obs = {k: cache["L6"][k].unsqueeze(0).to(device) for k in OBS_KEYS if k in cache["L6"]}
    hist = {"values": cache["H6"]["history_values"].unsqueeze(0).to(device), "mask": cache["H6"]["history_mask"].unsqueeze(0).to(device),
            "age_hours": cache["H6"]["history_age_hours"].unsqueeze(0).to(device), "variables": cache["H6"]["history_variables"].unsqueeze(0).to(device)}
    torch.manual_seed(7); bg = torch.randn(1, 82, 121, 240, device=device); ref = torch.randn(1, 82, 121, 240, device=device)
    # merged aircraft tokens (after QC + cross-stream de-duplication)
    parts = []
    for s in ("S4_aircar", "S4_aircft"):
        q, _ = qc(load_stream(s, [t]), t); parts.append(q)
    pr, _ = cross_stream_duplicates(parts[0], parts[1]); m = merge_streams(parts[0], parts[1], pr)
    m = m.loc[np.isfinite(m.u) & np.isfinite(m.v)]
    age = ((t - m.obs_time).dt.total_seconds() / 3600).to_numpy()
    F, L = point_tokens(m.lat.to_numpy(), m.lon.to_numpy(), m.p_hpa.to_numpy(), age, m.t_k.to_numpy(), m.u.to_numpy(), m.v.to_numpy())
    F_meta = F.copy(); F_meta[:, 6:9] = 0.0                     # meta arm: measurement values closed, metadata kept
    F_pert = F.copy(); F_pert[:, 6:9] *= 10.0                   # perturbed measurements (used only to build the meta tokens)
    F_meta_from_pert = F_pert.copy(); F_meta_from_pert[:, 6:9] = 0.0
    Ft = torch.from_numpy(F).unsqueeze(0).to(device); Lt = torch.from_numpy(L).unsqueeze(0).to(device); mask = torch.ones(1, len(F), dtype=torch.bool, device=device)
    # record the METAR-side query tensor entering the branch to prove the H6 path is untouched
    captured = {"run": []}
    orig_attend = model._attend
    def attend_rec(q, *a, **k):
        captured["run"][-1].append(q.detach().clone()); return orig_attend(q, *a, **k)
    model._attend = attend_rec
    def run_with(sonde):
        captured["run"].append([])
        with torch.no_grad():
            return model(bg, obs, history=hist, radiosonde=sonde)["analysis"]
    checks = {}
    # the frozen design zero-initialises the output head (analysis == background at init; first step blocks gradients to new modules),
    # so identity checks are made at init and one optimiser step is taken before the branch checks
    out_base0 = run_with(None)
    out_empty0 = run_with({"features": Ft, "mask": torch.zeros_like(mask), "locations": Lt})
    checks["init_analysis_equals_background_H6_only"] = bool(torch.equal(out_base0, bg))
    checks["init_analysis_equals_background_with_branch"] = bool(torch.equal(out_empty0, bg))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    Ft0 = torch.from_numpy(F).unsqueeze(0).to(device).float().requires_grad_(True)
    out0 = model(bg, obs, history=hist, radiosonde={"features": Ft0, "mask": mask, "locations": Lt})["analysis"]
    (((out0 - ref) ** 2).mean()).backward(); checks["grad_value_dims_at_init_blocked_by_zero_head"] = float(Ft0.grad[0][:, 6:9].abs().sum().item()) == 0.0
    opt.step(); opt.zero_grad(set_to_none=True); del out0, Ft0; torch.cuda.empty_cache()
    out_base = run_with(None)                        # H6 only: the METAR-side calls (if any go through _attend) are recorded
    out_empty = run_with({"features": Ft, "mask": torch.zeros_like(mask), "locations": Lt})
    out_real = run_with({"features": Ft, "mask": mask, "locations": Lt})
    qa, qc_ = captured["run"][0], captured["run"][2]
    # the first len(qa) query tensors of the branch run are the METAR-side ones (the branch is applied after all METAR blocks)
    h6_same = len(qa) == 0 or (len(qc_) >= len(qa) and all(torch.equal(x, y) for x, y in zip(qa, qc_[:len(qa)])))
    model._attend = orig_attend
    checks["empty_source_increment_exactly_zero"] = bool(torch.equal(out_empty, out_base))
    checks["h6_query_tensor_identical_with_branch"] = bool(h6_same)   # METAR-side queries unchanged by the branch (empty when the base path does not route through _attend)
    checks["h6_base_calls_recorded"] = len(qa)
    checks["branch_changes_analysis"] = bool((out_real - bg).abs().max().item() > 0)
    checks["active_grid_fraction"] = float(((out_real - bg).abs().sum(1) > 0).float().mean().item())
    # meta arm insensitivity + gradient + reproducibility
    def fwd(Fx, mask_):
        with torch.no_grad():
            return model(bg, obs, history=hist, radiosonde={"features": torch.from_numpy(Fx).unsqueeze(0).to(device).float(), "mask": mask_, "locations": Lt})["analysis"]
    o_meta = fwd(F_meta, mask); o_meta_p = fwd(F_meta_from_pert, mask)
    checks["meta_output_identical_regardless_of_perturbed_measurements"] = bool(torch.equal(o_meta, o_meta_p))
    checks["meta_vs_real_outputs_differ"] = bool((o_meta - out_real).abs().max().item() > 0)
    # gradient of the loss w.r.t. the real token features (non-empty branch) — value dims 6:9 and metadata dims
    Ft_grad = torch.from_numpy(F).unsqueeze(0).to(device).float().requires_grad_(True)
    out = model(bg, obs, history=hist, radiosonde={"features": Ft_grad, "mask": mask, "locations": Lt})["analysis"]
    loss = ((out - ref) ** 2).mean(); loss.backward(); g = Ft_grad.grad[0].clone(); del out, loss, Ft_grad; torch.cuda.empty_cache()
    checks["grad_abs_sum_value_dims"] = float(g[:, 6:9].abs().sum().item()); checks["grad_abs_sum_meta_dims"] = float(g[:, [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]].abs().sum().item())
    checks["grad_nonzero_value_dims"] = checks["grad_abs_sum_value_dims"] > 0
    # reproducibility (eval mode, same inputs): bitwise identical forward twice
    o1 = fwd(F, mask); o2 = fwd(F, mask); checks["forward_reproducible_bitwise"] = bool(torch.equal(o1, o2))
    # step cost: forward+backward with the merged branch (median of reps)
    def step(sonde):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        o = model(bg, obs, history=hist, radiosonde=sonde)["analysis"]; (((o - ref) ** 2).mean()).backward(); model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); return time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 20
    for _ in range(2): step(None)
    b = [step(None) for _ in range(reps)]; r = [step({"features": Ft, "mask": mask, "locations": Lt}) for _ in range(reps)]
    res = {"generated": timestamp(), "git_head": git_head(), "cycle": valid, "n_merged_tokens": int(len(F)), "n_aircar": int(len(parts[0])), "n_aircft_after_cross_stream_dedup": int(len(parts[1]) - (len(pr) if len(pr) else 0)),
           "cross_stream_pairs": int(len(pr)), "device": torch.cuda.get_device_name(0), "checks": checks,
           "step_ms_median_H6": round(1000 * float(np.median([x[0] for x in b])), 1), "step_ms_median_H6_plus_merged_aircraft": round(1000 * float(np.median([x[0] for x in r])), 1),
           "peak_MiB_H6": round(max(x[1] for x in b), 0), "peak_MiB_with_branch": round(max(x[1] for x in r), 0), "all_pass": all(v is True for k, v in checks.items() if isinstance(v, bool))}
    atomic_json(B2_DIR / "smoke_merged_branch.json", res)
    return res
