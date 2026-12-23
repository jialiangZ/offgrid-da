"""D5.2 — NC statistics on 2008–2017 only (float64, chunked), error-balanced loss weights with the da_09 formula, freeze, reload.

Statistics (``nc_fit`` purpose only; 2018+ is refused by the binding): per channel over all grid points and all 14,612 published
backgrounds — unweighted mean / std (the da_12 ``raw_train_*`` convention, "全部格点"); cos-lat weighted background-minus-target MSE
in physical and in NC-normalised units (the ``prepare_error_balanced.py`` convention: sse += ((x−y)²·cosφ).sum(grid), den += Σcosφ·n_lon),
then ``scripts/error_balanced.fit_weights`` (10 groups × 0.1, floored per-channel scaling) — reconciled by calling the same function and
by the training-background baseline ``metrics`` (group contributions must equal 0.1).  Chunked vs vectorised implementation agreement is
checked on a random subset.  The freeze writes a read-only version manifest, the statistics with fit-year signatures, a signature
loader, and reloads everything in a fresh process (year gate: 2018+ sample IDs are refused).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import compare as CMP
from . import era5 as E5
from .binding import Binding, RoleError
from ..access import assert_fit_scope, round_trip_check
from . import verify as V2
from . import release as REL

N_LON = 240


def _error_balanced():
    spec = importlib.util.spec_from_file_location("error_balanced", C.ROOT / "scripts/error_balanced.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def nc_binding() -> Binding:
    b = Binding("nc_fit"); b.load_published_manifests(); return b


def iter_nc(binding: Binding, sample_ids: list[str]):
    for sid in sample_ids:
        with binding.open_numeric(sid, "background") as z:
            bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float64)
        tg = E5.target(pd.Timestamp(sid.replace("T", " ").replace("Z", ""))).astype(np.float64)
        yield sid, bg, tg


def compute(sample_ids: list[str] | None = None, binding: Binding | None = None, log_every: int = 500) -> dict:
    """Chunked float64 pass over the published NC pairs.  ``sample_ids`` None → all nc_train cycles in published months."""
    b = binding or nc_binding(); cal = C.active_calendar()
    ids = sample_ids if sample_ids is not None else [c["sample_id"] for c in cal["cycles"] if c["role"] == "nc_train"]
    pub = set()
    for entries in b.manifests.values():
        pub |= set(entries)
    missing = [s for s in ids if not any(s.replace("Z", "") in p for p in pub)]
    latw = np.cos(np.deg2rad(np.linspace(90, -90, 121))).clip(min=0.0)[:, None]          # da_09 convention: un-normalised cos-lat
    den_unit = float(latw.sum() * N_LON)
    n = 0; s1 = np.zeros(82); s2 = np.zeros(82); sse_p = np.zeros(82); years = set(); t0 = time.time()
    mean = std = None
    # pass 1: unweighted moments of the background (for the normalisation) and physical SSE
    for sid, bg, tg in iter_nc(b, ids):
        s1 += bg.sum(axis=(1, 2)); s2 += (bg ** 2).sum(axis=(1, 2)); sse_p += ((bg - tg) ** 2 * latw).sum(axis=(1, 2)); n += 1; years.add(int(sid[:4]))
        if n % log_every == 0:
            print(f"stats pass {n}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    mean = s1 / (n * 121 * N_LON); var = s2 / (n * 121 * N_LON) - mean ** 2; std = np.sqrt(np.maximum(var, 0))
    # pass 2: normalised SSE with the NC scale (needs mean/std first) — same chunks, cos-lat weights
    sse_n = np.zeros(82); n2 = 0
    for sid, bg, tg in iter_nc(b, ids):
        xn = (bg - mean[:, None, None]) / std[:, None, None]; yn = (tg - mean[:, None, None]) / std[:, None, None]
        sse_n += ((xn - yn) ** 2 * latw).sum(axis=(1, 2)); n2 += 1
    assert n2 == n
    den = den_unit * n
    mse_p = sse_p / den; mse_n = sse_n / den
    EB = _error_balanced(); weights, scale = EB.fit_weights(mse_n)
    names_long = C.ERA5_SURFACE + [f"{v}@{p}hPa" for v in C.ERA5_LEVEL for p in C.PRESSURES]
    baseline = EB.metrics(sse_n, den, weights, std, names_long)
    # reconciliation: the same formula re-applied must reproduce weights / scale bit-for-bit; group contributions 0.1
    w2, s2_ = EB.fit_weights(mse_n.tolist()); recon = {"weights_bitwise": bool(np.array_equal(w2, weights)), "scale_bitwise": bool(np.array_equal(s2_, scale)),
                         "group_contributions": baseline["group_weighted_mse"], "groups_equal_0p1": all(abs(v - 0.1) < 1e-8 for v in baseline["group_weighted_mse"].values()), "baseline_score": baseline["score"]}
    sig = assert_fit_scope("nc", years, "NC statistics")
    state = {"train_cycles": int(n), "train_interval": [f"{min(years)}-01-01", f"{max(years) + 1}-01-01"], "fit_years": sorted(years), "fit_years_signature": sig, "split_version": C.PLAN_VERSION, "purpose": "nc_fit",
             "channel_names": C.CHANNELS_SHORT, "channel_units": C.CHANNEL_UNITS, "raw_train_mean": mean.tolist(), "raw_train_std": std.tolist(), "input_mean": mean.tolist(), "input_std": std.tolist(),
             "grid_points_per_channel": int(n * 121 * N_LON), "weighting": "unweighted over all grid points and cycles (da_12 convention)", "role_access": "nc_fit only (2008–2017)", "validation_or_test_used": False}
    state["sha256"] = hashlib.sha256(json.dumps({k: state[k] for k in ("raw_train_mean", "raw_train_std", "fit_years", "train_cycles")}, sort_keys=True).encode()).hexdigest()
    loss = {"cycles": int(n), "fit_years": sorted(years), "fit_years_signature": sig, "split_version": C.PLAN_VERSION, "channel_names": C.CHANNELS_SHORT, "physical_background_mse": mse_p.tolist(), "physical_background_rmse": np.sqrt(mse_p).tolist(),
            "normalized_background_mse": mse_n.tolist(), "loss_weights": weights.tolist(), "effective_normalized_error_scale": scale.tolist(), "physical_std": std.tolist(),
            "denominator_cos_lat_sum": den, "floor_policy": {"within_group_relative_rms": 0.1, "absolute_normalized_rms": 1e-6}, "group_policy": "equal 0.1 training-background loss contribution after floored per-channel scaling (scripts/error_balanced.fit_weights, da_09 formula)",
            "training_baseline": baseline, "reconciliation": recon, "legacy_da09_weights_not_used": True, "validation_or_test_used": False}
    loss["sha256"] = hashlib.sha256(json.dumps({k: loss[k] for k in ("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles")}, sort_keys=True).encode()).hexdigest()
    # unit round trip at the model boundary
    x = np.stack([mean, mean + std]); rt = round_trip_check(x, mean, std, rtol=1e-12, atol=1e-12)
    return {"state_stats": state, "loss_weights": loss, "unit_round_trip_max_abs_error": rt, "denominator": {"cycles": n, "grid_points": n * 121 * N_LON, "cos_lat_weighted_den": den}, "wall_s": round(time.time() - t0, 1)}


def implementation_check(binding: Binding | None, n_sample: int = 48, seed: int = 0) -> dict:
    """Chunked (loop) vs vectorised (np.mean / np.std over a stacked subset) on the same random subset — must agree to float64 noise."""
    b = binding or nc_binding(); cal = C.active_calendar()
    ids = [c["sample_id"] for c in cal["cycles"] if c["role"] == "nc_train"]
    pub = set().union(*b.manifests.values()) if b.manifests else set()
    ids = [s for s in ids if any(s.replace("Z", "") in p for p in pub)]
    if len(ids) < n_sample:
        return {"status": "not enough published cycles", "n": len(ids)}
    sub = sorted(random.Random(seed).sample(ids, n_sample))
    bgs = []; tgs = []
    for sid, bg, tg in iter_nc(b, sub):
        bgs.append(bg); tgs.append(tg)
    B = np.stack(bgs); Tg = np.stack(tgs)                                       # [n,82,121,240] float64
    latw = np.cos(np.deg2rad(np.linspace(90, -90, 121))).clip(min=0.0)[None, :, None]
    mean_v = B.mean(axis=(0, 2, 3)); std_v = B.std(axis=(0, 2, 3))
    mse_v = ((((B - Tg) ** 2) * latw).sum(axis=(0, 2, 3))) / (latw.sum() * N_LON * len(sub))
    chunk = compute(sub, b, log_every=10 ** 9)
    rel = lambda a, b_: float(np.max(np.abs(np.asarray(a) - np.asarray(b_)) / (np.abs(np.asarray(b_)) + 1e-300)))
    out = {"n": len(sub), "sample_ids_sha": hashlib.sha256("\n".join(sub).encode()).hexdigest()[:16], "max_rel_mean": rel(chunk["state_stats"]["raw_train_mean"], mean_v), "max_rel_std": rel(chunk["state_stats"]["raw_train_std"], std_v),
           "max_rel_physical_mse": rel(chunk["loss_weights"]["physical_background_mse"], mse_v)}
    out["ok"] = out["max_rel_mean"] < 1e-9 and out["max_rel_std"] < 1e-9 and out["max_rel_physical_mse"] < 1e-9
    return out


def all_published() -> dict:
    """Set-exact verification of every month manifest against the calendar (PUBLISHED markers alone never count)."""
    from . import months as M
    st = {}; bad = {}
    for (y, m) in C.NC_MONTHS:
        k = C.month_key(y, m); md = M.month_dir(y, m); mp = md / "manifest.json"
        if not (mp.exists() and C.read_json(mp).get("status") == "published" and (md / "PUBLISHED").exists()):
            st[k] = "failed" if (md / "FAILED").exists() else "missing"; continue
        v = V2.verify_published(md, M.plan(y, m)["sample_ids"])
        st[k] = "published" if v["ok"] else "published_but_invalid"
        if not v["ok"]:
            bad[k] = {"sets": v["sets"], "n_bad": len(v["bad"])}
    if bad:
        C.atomic_json(C.RUN_DIR / "freeze/invalid_months.json", bad)
    return st


def nc_ready() -> bool:
    """Terminal NC_READY (the public loader's own predicate): used by every stage that requires the frozen decade."""
    from . import loader as L
    p = C.RUN_DIR / "freeze/NC_status.json"
    return p.exists() and L.nc_terminal(C.read_json(p), C.RUN_DIR)


def freeze(dry_run: bool = False) -> dict:
    """Version manifest for the NC decade: every month published, 14,612 pairs (3,653 per phase), cross-month continuity of frames,
    statistics + weights written, loader + reload test in a fresh process; marks NC_READY or NC_INCOMPLETE."""
    from . import months as M
    REL.require_ready("NC statistics / freeze"); C.require_not_blocked()
    st = all_published(); ready = all(v == "published" for v in st.values())
    out = {"version": C.PLAN_VERSION, "generated": C.timestamp(), "git_head": C.git_head(), "months": st, "n_months_published": sum(1 for v in st.values() if v == "published")}
    samples = []; per_phase = {0: 0, 6: 0, 12: 0, 18: 0}; manifest_shas = {}; continuity_ok = True; prev_last = None
    for (y, m) in C.NC_MONTHS:
        if st[C.month_key(y, m)] != "published":
            continue
        md = C.RUN_DIR / "months" / C.month_key(y, m); man = C.read_json(md / "manifest.json"); manifest_shas[C.month_key(y, m)] = C.sha256_file(md / "manifest.json")
        for s in man["samples"]:
            v = pd.Timestamp(s["valid_utc"].replace("Z", "")); samples.append(s["sample_id"]); per_phase[v.hour] += 1
        fr = man["frames"]
        if prev_last is not None and fr[0] != prev_last:
            continuity_ok = False
        prev_last = fr[-1]
    out.update({"n_samples": len(samples), "per_phase": per_phase, "expected_cycles": 14612, "expected_per_phase": 3653, "counts_ok": len(samples) == 14612 and all(v == 3653 for v in per_phase.values()),
                "ids_unique": len(set(samples)) == len(samples), "cross_month_frame_continuity": continuity_ok, "month_manifest_sha256": manifest_shas,
                "active_calendar_signature": C.active_calendar()["signature"], "thresholds_e2_sha256": C.read_json(C.RUN_DIR / "calibration/thresholds_e2.json")["sha256"] if (C.RUN_DIR / "calibration/thresholds_e2.json").exists() else None, "release_signature": REL.require_ready()["signature"]})
    complete = ready and out["counts_ok"] and out["ids_unique"] and continuity_ok
    if not complete:
        out["status"] = "NC_INCOMPLETE"; out["reason"] = "months not all published / counts / continuity"; out["release_signature"] = REL.require_ready()["signature"]; C.atomic_json(C.RUN_DIR / "freeze/NC_status.json", out); return out
    if dry_run:
        out["status"] = "NC_COMPLETE_stats_pending"; return out
    stats_dir = C.RUN_DIR / "stats"; stats_dir.mkdir(exist_ok=True)
    t0 = time.time()
    # resume: a completed float64 pass (both files present, 14,612 cycles, deterministic accumulation) is reused, never recomputed
    ss_p, lw_p = stats_dir / "state_stats.json", stats_dir / "loss_weights.json"
    if ss_p.exists() and lw_p.exists() and C.read_json(ss_p).get("train_cycles") == 14612 and C.read_json(lw_p).get("cycles") == 14612 and C.read_json(ss_p).get("fit_years") == list(range(2008, 2018)):
        comp = {"state_stats": C.read_json(ss_p), "loss_weights": C.read_json(lw_p), "wall_s": None, "reused": True}
        if (stats_dir / "computation.json").exists():
            comp.update({k: v for k, v in C.read_json(stats_dir / "computation.json").items() if k not in ("state_stats", "loss_weights")})
        C.ledger_add("note", stage="D5.2-stats-reused", train_cycles=14612, files_sha={"state": C.sha256_file(ss_p), "loss": C.sha256_file(lw_p)})
    else:
        comp = compute(); C.ledger_add("note", stage="D5.2-stats", wall_s=comp["wall_s"], cycles=comp["state_stats"]["train_cycles"])
        C.atomic_json(ss_p, comp["state_stats"]); C.atomic_json(lw_p, comp["loss_weights"]); C.atomic_json(stats_dir / "computation.json", {k: v for k, v in comp.items() if k not in ("state_stats", "loss_weights")})
    impl = implementation_check(nc_binding(), n_sample=48); C.atomic_json(stats_dir / "implementation_check.json", impl)
    eb = comp["loss_weights"]["reconciliation"]
    mean = np.asarray(comp["state_stats"]["raw_train_mean"]); std = np.asarray(comp["state_stats"]["raw_train_std"])
    rt = round_trip_check(np.stack([mean, mean + std, np.zeros_like(mean)]), mean, std, rtol=1e-12, atol=1e-12)     # recomputed from the frozen statistics themselves (cheap, exact)
    comp["unit_round_trip_max_abs_error"] = rt
    ok = bool(impl.get("ok") and eb["weights_bitwise"] and eb["scale_bitwise"] and eb["groups_equal_0p1"] and rt < 1e-9)
    out["release_signature"] = REL.require_ready()["signature"]
    out.update({"status": "NC_READY" if ok else "NC_INCOMPLETE", "stats": {"state_stats_sha256": comp["state_stats"]["sha256"], "loss_weights_sha256": comp["loss_weights"]["sha256"], "train_cycles": comp["state_stats"]["train_cycles"], "fit_years": comp["state_stats"]["fit_years"],
               "baseline_score": eb["baseline_score"], "reconciliation": eb, "implementation_check": impl, "unit_round_trip_max_abs_error": rt, "stats_reused": bool(comp.get("reused"))},
               "loader": {"module": "offgrid_da.dataset_v2.plan_e.loader", "entry": "load_nc_stats()", "signature": comp["state_stats"]["sha256"] + comp["loss_weights"]["sha256"]}})
    out["stats"]["files"] = {"state_stats": {"path": str(stats_dir / "state_stats.json"), "sha256": C.sha256_file(stats_dir / "state_stats.json")}, "loss_weights": {"path": str(stats_dir / "loss_weights.json"), "sha256": C.sha256_file(stats_dir / "loss_weights.json")}}
    # the loader in the fresh process reads freeze/NC_status.json, so the READY status is written BEFORE the reload test and downgraded
    # to NC_INCOMPLETE (NC_READY.json removed) if the reload fails — the reload is the last gate, never skipped
    C.atomic_json(C.RUN_DIR / "freeze/NC_status.json", {**out, "status": "NC_READY", "reload_ok": None, "reload_pending": True})
    # reload in a fresh process (year gate + signature)
    code = ("import sys, json; sys.path.insert(0, %r); from offgrid_da.dataset_v2.plan_e import loader as L; "
            "s = L.verify_stats_for_reload(); r = L.reload_test(); pub = L.refused_while_pending(); print(json.dumps({'loaded': True, 'train_cycles': s['state']['train_cycles'], 'reload_test': r, 'public_loader_refused_pending': pub}))") % (str(C.ROOT / "src"),)
    p = subprocess.run([str(C.REPO_PY), "-c", code], capture_output=True, text=True, cwd=str(C.ROOT))
    try:
        out["reload_in_new_process"] = json.loads(p.stdout.strip().splitlines()[-1]); out["reload_ok"] = bool(out["reload_in_new_process"].get("reload_test", {}).get("ok")) and out["reload_in_new_process"].get("public_loader_refused_pending") is True
    except Exception:  # noqa: BLE001
        out["reload_in_new_process"] = {"error": p.stderr[-800:]}; out["reload_ok"] = False
    if not out["reload_ok"]:
        out["status"] = "NC_INCOMPLETE"; (C.RUN_DIR / "freeze/NC_READY.json").unlink(missing_ok=True)
    out.pop("reload_pending", None)
    C.atomic_json(C.RUN_DIR / "freeze/NC_status.json", out); C.atomic_json(C.RUN_DIR / "freeze" / ("NC_READY.json" if out["status"] == "NC_READY" else "NC_INCOMPLETE.json"), out)
    C.storage_checkpoint(stage="D5.2-freeze", status=out["status"])
    return out


def add_parser(sub):
    p = sub.add_parser("stats"); p.add_argument("--n-sample", type=int, default=None); p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("freeze"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_freeze)


def cmd_stats(args):
    C.ensure_run_root(create=False)
    if args.n_sample:
        r = implementation_check(n_sample=args.n_sample); print(json.dumps(r, indent=1)); return r
    comp = compute(); C.atomic_json(C.RUN_DIR / "stats/state_stats.json", comp["state_stats"]); C.atomic_json(C.RUN_DIR / "stats/loss_weights.json", comp["loss_weights"])
    print(json.dumps({"cycles": comp["state_stats"]["train_cycles"], "reconciliation": comp["loss_weights"]["reconciliation"], "wall_s": comp["wall_s"]}, indent=1)); return comp


def cmd_freeze(args):
    C.ensure_run_root(create=False); r = freeze(dry_run=args.dry_run); print(json.dumps({k: v for k, v in r.items() if k not in ("month_manifest_sha256",)}, indent=1, default=C._json_default)[:4000]); return r
