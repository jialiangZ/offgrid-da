#!/usr/bin/env python
"""Formal per-cycle evaluator for H6 + sources (plan @ c8f69b1 §C1/§D): everything the 8-test family needs, per cycle, with frozen masks.

For every cycle and every group (checkpoint or background) it writes one JSONL row with cos-lat weighted SSE sums and denominators:
  * ``sse82`` / ``den`` — all 82 channels (normalised units) → pooled ``metrics()`` score (da_09 frozen weights);
  * strata for the needed channels (physical units): ``global``; ACARS coverage ``acov300`` (>=1 compliant A token within 300 km, computed
    from the pre-selection tokens of the cycle) and its complement ``outside``; ``wind200_300`` (>=1 A token 200-300 hPa with wind within
    300 km); ocean ``ocean_lsm<0.5`` (main) and ``ocean_lsm<0.1`` (sensitivity) from the frozen ERA5 land-sea mask;
  * channels: u/v@250 (A main), u/v@500, u/v@850, T@250, T@500, T2M, MSLP, u10/v10 — vector RMSE = sqrt((sse_u+sse_v)/(2*den));
  * flags: archive-missing per source, token counts, active-cell fractions.
``summary`` pools per seed (RMSE = sqrt(ΣSSE/Σden) over the pooled cycles, per stratum and per phase) and ``contrasts`` computes
B0−Full / Meta−Full on the same dates with a 7-day paired block bootstrap (5,000 resamples; 3/14-day sensitivity) and Holm correction
across the family.  Nothing here is a result until it is run on formally trained checkpoints.

  CUDA_VISIBLE_DEVICES=2 python scripts/eval_h6_sources.py --groups b0=ckpt:outputs/obs_time_pilot/runs/h6/seed42/best.pt a_full=ckpt:... --split train \
      --indices-json outputs/obs_selection_h6/c0/configs/smoke_val_indices.json --out outputs/obs_selection_h6/c0plus/evaluation/smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
import obs_time_lib as olib  # noqa: E402
from error_balanced import latitude_weights, metrics  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_sources.common import SOURCES  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

MASK_PATH = CP.MASK / "era5_lsm_1p5.npz"
IU = {lv: (CHANNELS.index(f"u_component_of_wind@{lv}hPa"), CHANNELS.index(f"v_component_of_wind@{lv}hPa")) for lv in (250, 500, 850)}
IT = {lv: CHANNELS.index(f"temperature@{lv}hPa") for lv in (250, 500)}
IT2M, IMSLP, IU10, IV10 = CHANNELS.index("2m_temperature"), CHANNELS.index("mean_sea_level_pressure"), CHANNELS.index("10m_u_component_of_wind"), CHANNELS.index("10m_v_component_of_wind")


def load_mask():
    z = np.load(MASK_PATH); land = torch.from_numpy(z["land_fraction"]).float()
    assert land.shape == (121, 240)
    return {"land": land, "ocean_main": land < 0.5, "ocean_sens": land < 0.1, "sha256": hashlib.sha256(MASK_PATH.read_bytes()).hexdigest()}


def _dist_km(gla, glo, lat, lon):
    la = torch.deg2rad(gla.double()); lo = torch.deg2rad(glo.double()); g = torch.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1).reshape(-1, 3)
    if len(lat) == 0:
        return torch.full((g.shape[0],), 1e9, dtype=torch.float64, device=g.device)
    ola = torch.deg2rad(lat.double()); olon = torch.deg2rad(lon.double() % 360.0); o = torch.stack((ola.cos() * olon.cos(), ola.cos() * olon.sin(), ola.sin()), -1)
    chord = torch.sqrt((2 - 2 * (g @ o.T)).clamp_min(0))
    return (2 * 6371.0 * torch.arcsin((chord / 2).clamp(max=1.0))).amin(-1).reshape(gla.shape)


def cycle_masks(sources, mask, device):
    """Per-cycle strata from the PRE-selection compliant tokens (common to every group of the cycle)."""
    gla, glo = torch.meshgrid(torch.linspace(90, -90, 121, device=device), torch.arange(240, device=device) * 1.5, indexing="ij")
    out = {"global": torch.ones_like(gla, dtype=torch.bool), "ocean_main": mask["ocean_main"].to(device), "ocean_sens": mask["ocean_sens"].to(device)}
    a = sources.get("aircraft"); feat = a["features"][0].float(); m = a["mask"][0] & torch.isfinite(feat).all(-1); loc = a["locations"][0].float()
    d = _dist_km(gla, glo, loc[m, 0], loc[m, 1])
    p = torch.exp2(feat[:, 0]) * 500.0; w2_3 = m & (p >= 200) & (p <= 300) & (feat[:, 11] > 0.5)
    out["acov300"] = d <= 300; out["outside"] = ~out["acov300"]
    out["wind200_300"] = _dist_km(gla, glo, loc[w2_3, 0], loc[w2_3, 1]) <= 300 if int(w2_3.sum()) else torch.zeros_like(gla, dtype=torch.bool)
    return out


def sse_rows(pred, y, x, std, strata, w):
    """Weighted SSE sums per stratum: 82-channel vector (global only) + channel/vector sums for the listed channels."""
    dp = (pred.double() - y.double()); db = (x.double() - y.double())
    def sse_ch(diff, ic, m):
        ww = w * m; return float((diff[0, ic] ** 2 * ww).sum()), float(ww.sum())
    def sse_vec(diff, iu, iv, m):
        ww = w * m; return float(((diff[0, iu] ** 2 + diff[0, iv] ** 2) * ww).sum()), float(2 * ww.sum())
    out = {}
    for name, m in strata.items():
        r = {}
        for key, fn in (("uv250", IU[250]), ("uv500", IU[500]), ("uv850", IU[850]), ("uv10", (IU10, IV10))):
            s, d = sse_vec(dp, *fn, m); sb, _ = sse_vec(db, *fn, m); r[key] = {"sse": s, "den": d, "sse_bg": sb}
        for key, ic in (("t250", IT[250]), ("t500", IT[500]), ("t2m", IT2M), ("mslp", IMSLP)):
            s, d = sse_ch(dp, ic, m); sb, _ = sse_ch(db, ic, m); r[key] = {"sse": s, "den": d, "sse_bg": sb}
        if name == "global":
            s82 = ((dp ** 2) * w).sum((0, 2, 3)).cpu().numpy(); b82 = ((db ** 2) * w).sum((0, 2, 3)).cpu().numpy()
            r["sse82"] = s82.tolist(); r["sse82_bg"] = b82.tolist(); r["den"] = float(w.sum())
        out[name] = r
    return out


def evaluate_group(name, spec, modes, split_ds, indices, mask, stats, device, out_dir, loader_workers=2):
    """spec: ('background',) | ('h6', ckpt) | ('sources', ckpt, cfg_json).  Writes per_cycle_<name>.jsonl."""
    from torch.utils.data import DataLoader, Subset
    if spec[0] == "background":
        model = None; cfg = None
    elif spec[0] == "h6":
        ck = torch.load(spec[1], map_location="cpu", weights_only=False); model = olib.make_model("h6", int(spec[2])).to(device); model.load_state_dict(ck["model"], strict=True); cfg = None
    else:
        cfg = json.loads(Path(spec[2]).read_text()); model = hlib.make_model(cfg, int(spec[2 + 1]) if len(spec) > 3 else cfg["seed"]).to(device)
        model.load_state_dict(torch.load(spec[1], map_location="cpu", weights_only=False)["model"], strict=True)
    if model is not None:
        model.eval()
    hlib.SourceExpData.sources = modes
    ds = split_ds; loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, collate_fn=hlib.collate, num_workers=loader_workers, pin_memory=True)
    path = out_dir / f"per_cycle_{name}.jsonl"; rows = []; t_inf = []
    with torch.inference_mode():
        for batch in loader:
            x, obs, hist, y, sources = hlib.pack(batch, device)
            torch.cuda.synchronize(); t0 = time.time()
            pred = x if model is None else hlib.forward(model, x, obs, hist, sources, modes)
            torch.cuda.synchronize(); t_inf.append(time.time() - t0)
            if not torch.isfinite(pred).all():
                raise ValueError("non-finite analysis")
            strata = cycle_masks(sources, mask, device)
            w = latitude_weights(x)[0, 0].expand(x.shape[-2], x.shape[-1])              # [121, 240] cos-lat weights on the scoring grid
            s = sse_rows(pred, y, x, None, strata, w)
            g = s["global"]
            m = metrics(np.array(g["sse82"]), g["den"], stats["loss_weights"], np.array(stats["physical_std"]), CHANNELS)
            mb = metrics(np.array(g["sse82_bg"]), g["den"], stats["loss_weights"], np.array(stats["physical_std"]), CHANNELS)
            r = {"group": name, "sample_id": batch["sample_ids"][0], "valid": str(batch["valid_times"][0]), "date": str(pd.Timestamp(batch["valid_times"][0]).date()),
                 "hour": pd.Timestamp(batch["valid_times"][0]).hour, "score": m["score"], "score_bg": mb["score"], "den": g["den"],
                 "t2m_K": m["physical_rmse_by_channel"]["2m_temperature"], "mslp_Pa": m["physical_rmse_by_channel"]["mean_sea_level_pressure"], "inference_seconds": t_inf[-1],
                 "src_tokens": {s_: int(sources[s_]["mask"].sum()) for s_ in SOURCES}, "src_archive_missing": {s_: bool(batch["src_archive_missing"][0][i]) for i, s_ in enumerate(SOURCES)},
                 "strata_area": {k: float((w * v).sum() / w.sum()) for k, v in strata.items()}, "strata": {k: {kk: vv for kk, vv in v.items() if kk not in ("sse82", "sse82_bg")} for k, v in s.items()},
                 "sse82": g["sse82"], "sse82_bg": g["sse82_bg"]}
            rows.append(r)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def std_for(key, stats):
    if key.startswith("uv") and key != "uv10":
        lv = int(key[2:]); return float(stats["physical_std"][IU[lv][0]]), float(stats["physical_std"][IU[lv][1]])
    if key == "uv10":
        return float(stats["physical_std"][IU10]), float(stats["physical_std"][IV10])
    ic = {"t250": IT[250], "t500": IT[500], "t2m": IT2M, "mslp": IMSLP}[key]; return float(stats["physical_std"][ic]),


def pooled_rmse(rows, stratum, key, stats, bg=False):
    su, sv = std_for(key, stats) if len(std_for(key, stats)) == 2 else (std_for(key, stats)[0], None)
    sse = 0.; den = 0.
    for r in rows:
        v = r["strata"][stratum][key]; f = "sse_bg" if bg else "sse"
        if sv is None:
            sse += v[f] * su ** 2; den += v["den"]
        else:
            sse += v[f] * ((su ** 2 + sv ** 2) / 2); den += v["den"]       # vector: mean of the two component variances (equal within 1% for u/v)
    return float(np.sqrt(sse / den)) if den > 0 else float("nan"), den


def score_pooled(rows, bg=False):
    sse = np.sum([r["sse82_bg" if bg else "sse82"] for r in rows], axis=0); den = sum(r["den"] for r in rows)
    return float(metrics(sse, den, STATS["loss_weights"], np.array(STATS["physical_std"]), CHANNELS)["score"])


STATS = None


def contrast(rows_a, rows_b, stratum, key, block_days=7, n_boot=5000, seed=0):
    """Paired per-date RMSE difference A − B (positive = A worse) on the common dates, pooled SSE/den per date, with a block bootstrap
    over dates (blocks of ``block_days`` consecutive dates, circular).  Rows must carry the same strata (same masks, same cycles)."""
    da = {r["date"]: r for r in rows_a}; db_ = {r["date"]: r for r in rows_b}; dates = sorted(set(da) & set(db_))
    su, sv = std_for(key, STATS) if len(std_for(key, STATS)) == 2 else (std_for(key, STATS)[0], None)
    scale = su ** 2 if sv is None else (su ** 2 + sv ** 2) / 2
    sse_a = np.array([da[d]["strata"][stratum][key]["sse"] for d in dates]) * scale; den_a = np.array([da[d]["strata"][stratum][key]["den"] for d in dates])
    sse_b = np.array([db_[d]["strata"][stratum][key]["sse"] for d in dates]) * scale; den_b = np.array([db_[d]["strata"][stratum][key]["den"] for d in dates])
    assert np.allclose(den_a, den_b), "different denominators (masks or cycles differ)"
    point = float(np.sqrt(sse_a.sum() / den_a.sum()) - np.sqrt(sse_b.sum() / den_b.sum()))
    rng = np.random.default_rng(seed); n = len(dates); nb = int(np.ceil(n / block_days))
    per_date_a = np.sqrt(sse_a / den_a); per_date_b = np.sqrt(sse_b / den_b)       # per-date RMSE (equal denominators)
    boot = np.empty(n_boot)
    starts_all = np.arange(n)
    for i in range(n_boot):
        starts = rng.integers(0, n, nb); idx = (starts[:, None] + np.arange(block_days)[None, :]).ravel() % n
        boot[i] = np.sqrt((sse_a[idx].sum() / den_a[idx].sum())) - np.sqrt((sse_b[idx].sum() / den_b[idx].sum()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_two = float(min(1., 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
    return {"stratum": stratum, "key": key, "n_dates": n, "rmse_a": float(np.sqrt(sse_a.sum() / den_a.sum())), "rmse_b": float(np.sqrt(sse_b.sum() / den_b.sum())),
            "diff_a_minus_b": point, "ci95": [float(lo), float(hi)], "p_two_sided_boot": p_two, "dates_a_better": int((per_date_a < per_date_b).sum()), "dates_a_worse": int((per_date_a > per_date_b).sum()),
            "block_days": block_days, "n_boot": n_boot, "per_date_rmse_a": per_date_a.tolist(), "per_date_rmse_b": per_date_b.tolist(), "dates": dates}


def holm(pvals):
    """Holm step-down adjusted p-values (family-wise), missing comparisons enter as p = 1 and keep their position."""
    p = np.asarray([1.0 if v is None or not np.isfinite(v) else v for v in pvals], dtype=float); m = len(p); order = np.argsort(p); adj = np.empty(m); running = 0.
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1., running)
    return adj.tolist()


def main():
    global STATS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", required=True, help="name=background | name=h6:<ckpt>:<seed> | name=src:<ckpt>:<config.json>")
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--indices-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--loader-workers", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mask = load_mask(); STATS = stats = olib.lib.loss_statistics(); device = torch.device("cuda:0")
    hlib.SourceExpData.sources = {s_: "off" for s_ in SOURCES}
    ds = hlib.SourceExpData(ROOT, a.split); indices = [int(i) for i in json.loads(a.indices_json.read_text())]
    specs = {}
    for g in a.groups:
        name, spec = g.split("=", 1); parts = spec.split(":")
        specs[name] = (parts[0], *parts[1:])
    paths = {}
    for name, spec in specs.items():
        modes = {s_: "off" for s_ in SOURCES}
        if spec[0] == "src":
            modes = hlib.arm_modes(json.loads(Path(spec[2]).read_text())["arm"])
        p = evaluate_group(name, spec, modes, ds, indices, mask, stats, device, a.out, a.loader_workers); paths[name] = p
        print(timestamp(), "evaluated", name, "->", p, flush=True)
    # summary: pooled per group (score + strata RMSE, full set and per phase)
    rows_by = {n: [json.loads(l) for l in p.read_text().splitlines()] for n, p in paths.items()}
    summary = {"generated": timestamp(), "git_head": git_head(), "mask_sha256": mask["sha256"], "mask_path": str(MASK_PATH.relative_to(ROOT)), "split": a.split, "indices": str(a.indices_json), "n_cycles": len(indices),
               "groups": {}, "strata_definitions": {"ocean_main": "ERA5 lsm (ARCO 1959-2022-6h-1440x721) 7x7 box mean < 0.5", "ocean_sens": "< 0.1", "acov300": ">=1 compliant ACARS token within 300 km (pre-selection tokens)",
                                                    "wind200_300": ">=1 ACARS token 200-300 hPa with wind within 300 km", "outside": "complement of acov300"},
               "note": "RMSE pooled over cycles: sqrt(sum SSE / sum den); vector RMSE uses the mean of the u/v variances; not a result until run on formal checkpoints"}
    strata = ["global", "ocean_main", "ocean_sens", "acov300", "outside", "wind200_300"]
    for n, rows in rows_by.items():
        g = {"score": score_pooled(rows), "score_bg": score_pooled(rows, bg=True), "cycles": len(rows), "archive_missing_cycles": {s_: sum(r["src_archive_missing"][s_] for r in rows) for s_ in SOURCES},
             "strata_area_mean": {k: float(np.mean([r["strata_area"][k] for r in rows])) for k in strata}, "rmse": {}, "by_phase": {}}
        for st in strata:
            g["rmse"][st] = {}
            for key in ("uv250", "uv500", "uv850", "t250", "t500", "t2m", "mslp", "uv10"):
                r, _ = pooled_rmse(rows, st, key, stats); rb, _ = pooled_rmse(rows, st, key, stats, bg=True)
                if np.isfinite(r):
                    g["rmse"][st][key] = {"group": r, "background": rb}
        for h in (0, 6, 12, 18):
            rr = [r for r in rows if r["hour"] == h]
            if rr:
                g["by_phase"][f"{h:02d}Z"] = {"n": len(rr), "score": score_pooled(rr), "uv250_global": pooled_rmse(rr, "global", "uv250", stats)[0], "ocean_t2m": pooled_rmse(rr, "ocean_main", "t2m", stats)[0], "ocean_mslp": pooled_rmse(rr, "ocean_main", "mslp", stats)[0]}
        summary["groups"][n] = g
    # contrasts for the main family (whatever pairs of groups exist): B0 = group named b0* if present, else background
    b0 = next((n for n in rows_by if n.startswith("b0")), None)
    if b0:
        fam = []
        for n in rows_by:
            if n == b0:
                continue
            for st, key in (("global", "uv250"), ("ocean_main", "t2m"), ("ocean_main", "mslp")):
                c = contrast(rows_by[n], rows_by[b0], st, key); c["group"] = n; c["comparison"] = f"{n} minus {b0} (negative = better than B0)"; fam.append(c)
        adj = holm([c["p_two_sided_boot"] for c in fam])
        for c, pv in zip(fam, adj):
            c["p_holm_family"] = float(pv)
        summary["contrasts_vs_b0"] = fam
        summary["holm_note"] = "C1 family = 8 comparisons (A/D/AD x B0-Full, Meta-Full on their main metrics); here applied to whatever pairs were evaluated (pipeline check only)"
    atomic_json(a.out / "summary.json", summary)
    print(json.dumps({n: {"score": round(g["score"], 5), "uv250": round(g["rmse"]["global"]["uv250"]["group"], 4), "ocean_t2m": round(g["rmse"]["ocean_main"]["t2m"]["group"], 4), "ocean_mslp": round(g["rmse"]["ocean_main"]["mslp"]["group"], 3)} for n, g in summary["groups"].items()}, indent=1))


if __name__ == "__main__":
    main()
