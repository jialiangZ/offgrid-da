"""R1b · B1 — the signed datasets of this round (plan §2.1 / §2.3): every item is resolved through ``R1bBinding`` (sample id → trusted
calendar → canonical path → published sha → guarded open → post-check) and normalised with the frozen decade statistics.

``FitPairs``        r1b_fit          4,384 da_train cycles 2018–2020: background, ERA5 target, three-source CONTEXT views (training)
``EvalPairs``       r1b_eval_context 1,460 validation cycles 2021: the same, eval-only (selection / evaluation; never fitted)
``HeldoutMetar``    r1b_eval_heldout 2021 held-out METAR station records (20 % list, seed 42; aliases excluded at view level) — scoring only
``StatsPairs``      r1b_fit          background + three views of the 288 observation-statistics cycles (no ERA5 target needed)

Held-out records never enter ``FitPairs`` / ``EvalPairs`` (the METAR view is filtered to the context role at construction); an item
carrying a ``heldout`` block is refused by every training / evaluation batch guard.  The observation statistics are fitted on the 288
fixed 2018–2020 cycles with the seed's own frozen A0 for ``d = y − H(xc)`` (float64, per source × variable, y and d separately, V1
``state_equiv`` operator with the 1050 hPa surface clamp); nothing is fitted on 2021 and the held-out stations never participate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as X
from . import binding as XB
from . import obs as OB
from .. import common as R
from .. import stats as ST
from .. import loader as RL
from ..binding import EvalOnlyError
from ...dataset_v2.plan_e import common as C
from ...dataset_v1.operator import state_equiv

SURFACE_CLAMP_HPA = X.R1B["model"]["surface_clamp_hpa"]
_IO = {"bytes_per_s": None, "t0": None, "b0": None}


# ---------------------------------------------------------------------------------------------- HDD pacing from actual storage-layer reads
def set_io_rate(mib_s: float | None, per_worker: bool = False) -> None:
    """Cap this process at ``mib_s`` MiB/s of storage-layer reads (``/proc/self/io`` read_bytes — page-cache hits are free).  With
    ``per_worker`` the cap is exported so spawned DataLoader workers apply it after re-import."""
    _IO["bytes_per_s"] = None if not mib_s else float(mib_s) * 2 ** 20; _IO["t0"] = None; _IO["b0"] = None
    if per_worker and mib_s:
        os.environ["OFFGRID_DA_R1B_IO_RATE_MIB_S"] = str(mib_s)
    else:
        os.environ.pop("OFFGRID_DA_R1B_IO_RATE_MIB_S", None)


def worker_init_fn(_: int) -> None:
    cap = os.environ.get("OFFGRID_DA_R1B_IO_RATE_MIB_S")
    if cap:
        set_io_rate(float(cap))


def _pace() -> None:
    if not _IO["bytes_per_s"]:
        return
    now = time.time(); rd = X.disk_read_bytes()
    if _IO["t0"] is None:
        _IO["t0"] = now; _IO["b0"] = rd; return
    read = rd - _IO["b0"]; need = read / _IO["bytes_per_s"]; have = now - _IO["t0"]
    if need > have:
        time.sleep(need - have)


# ---------------------------------------------------------------------------------------------- openers
class _Era5Handles(RL._Era5Handles):
    pass


def _view_opener(path, **kw):
    """Views carry object arrays (station ids, code tables); ``allow_pickle`` is needed for those members.  The binding's post-check
    verifies the content sha against the published sha BEFORE any member is accessed, so only verified files are ever unpickled."""
    return np.load(path, allow_pickle=True, **kw)


# ---------------------------------------------------------------------------------------------- the paired dataset (background + target + three views)
class R1bPairs:
    def __init__(self, binding: XB.R1bBinding, ids: list[str], role: str, eval_only: bool, sources: tuple = OB.SOURCES, with_target: bool = True):
        if binding.purpose not in ("r1b_fit", "r1b_eval_context"):
            raise PermissionError(f"R1bPairs requires a numeric context binding, not {binding.purpose!r}")
        if (binding.purpose == "r1b_fit") != (role == "da_train") or eval_only != binding.eval_only:
            raise PermissionError("binding purpose / role / eval_only mismatch")
        self.binding = binding; self.ids = list(ids); self.role = role; self.eval_only = bool(eval_only); self.purpose = binding.purpose
        self.sources = tuple(sources); self.with_target = bool(with_target)
        self.stats = ST.decade_stats(); self.mean = self.stats["mean"]; self.std = self.stats["std"]
        self.by_id = {c["sample_id"]: c for c in binding.calendar["cycles"]}
        self._era5 = _Era5Handles()
        self.numeric_reads = 0; self.bytes_read = 0

    def __len__(self):
        return len(self.ids)

    def signature(self) -> dict:
        return {"purpose": self.purpose, "role": self.role, "eval_only": self.eval_only, "n": len(self.ids), "ids_sha256": X.ids_sha(self.ids), "calendar_signature": self.binding.calendar["signature"],
                "state_stats_sha256": self.stats["state_stats_sha256"], "loss_weights_sha256": self.stats["loss_weights_sha256"], "v1_manifest_sha256": getattr(self.binding._v1, "sha256", None),
                "view_signatures": self.binding._views.signatures if self.binding._views else None, "view_manifest_sha256": self.binding._views.manifest_sha256 if self.binding._views else None,
                "era5_ledger_sha256": R.sha256_file(self.binding._era5_shas.ledger_path) if self.binding._era5_shas.ledger_path.exists() else None,
                "normalization": "decade 2008–2017 mean/std for background AND target (R1a contract)", "surface_clamp_hpa": SURFACE_CLAMP_HPA, "acars_thinning": X.ACARS_THIN["name"],
                "metar": "context role, alias-excluded removed, 6 hourly slots", "drifter": "T2M / MSLP, wind masked", "channels": C.CHANNELS_SHORT}

    def verify_shards(self, log=print) -> dict:
        """Main process, once per run: full content hash of every ERA5 shard the split touches (2021 stat-bound to the R0 verification;
        2018–2020 recorded once here — permitted non-sealed shards; cross-checked against the published availability table in the audit)."""
        out = {}
        for sid in self.ids:
            p, _, _, _ = self.binding.canonical(sid, "era5")
            if str(p) in out:
                continue
            out[str(p)] = self.binding._era5_shas.ensure_verified(p, allow_compute=True)
            if log:
                log(f"shard {p.name}: {out[str(p)]['status']}")
        return out

    def _views(self, sid: str, v: pd.Timestamp) -> tuple[dict, dict]:
        obs = {}; status = {}
        for src in self.sources:
            kind = XB.VIEW_OF_SOURCE[src]
            b = self.binding.bind(sid, kind)
            z = self.binding.open_numeric(sid, kind, opener=_view_opener)
            try:
                obs[src] = OB.build_tokens(src, z, v)
            finally:
                z.close()
            status[src] = obs[src]["status"]
            self.numeric_reads += 1
        return obs, status

    def __getitem__(self, index: int) -> dict:
        sid = self.ids[index]; c = self.by_id[sid]; v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
        self.binding.authorize(sid, "background")                                              # role / year / sealed gate before any IO
        b = self.binding.bind(sid, "background")
        with self.binding.open_numeric(sid, "background") as z:
            bg = RL._background_from_npz(z, sid)
        self.numeric_reads += 1
        obs, status = self._views(sid, v)
        n_bytes = b.path.stat().st_size
        if self.with_target:
            ds = self.binding.open_numeric(sid, "era5", opener=self._era5.opener)               # cached per-process handle; time coordinate post-checked each call
            tg = RL._target_from_ds(ds, v); self.numeric_reads += 1
            n_bytes += 82 * 121 * 240 * 4
        _pace(); self.bytes_read += n_bytes
        bgn = ST.normalize(bg, self.mean, self.std)
        out = {"sample_id": sid, "role": self.role, "purpose": self.purpose, "eval_only": self.eval_only, "hour": int(v.hour), "month": int(v.month), "year": int(v.year), "index": int(index),
               "background": bg, "background_normalized": bgn, "observations": obs, "source_status": status}
        if self.with_target:
            tgn = ST.normalize(tg, self.mean, self.std)
            if not (np.isfinite(bgn).all() and np.isfinite(tgn).all()):
                raise ValueError(f"non-finite normalised state at {sid}")
            out["target"] = tg; out["target_normalized"] = tgn
        elif not np.isfinite(bgn).all():
            raise ValueError(f"non-finite normalised background at {sid}")
        return out


class FitPairs(R1bPairs):
    def __init__(self, binding: XB.R1bBinding | None = None, ids: list[str] | None = None, **kw):
        b = binding or XB.R1bBinding("r1b_fit")
        if b.purpose != "r1b_fit":
            raise PermissionError("FitPairs requires the r1b_fit binding")
        ids_ = list(ids) if ids is not None else sorted(c["sample_id"] for c in b.calendar["cycles"] if c["role"] == "da_train")
        if ids is None and len(ids_) != X.V1_SPLIT_COUNTS["train"]:
            raise PermissionError(f"expected {X.V1_SPLIT_COUNTS['train']} da_train cycles, got {len(ids_)}")
        super().__init__(b, ids_, "da_train", False, **kw)


class EvalPairs(R1bPairs):
    def __init__(self, binding: XB.R1bBinding | None = None, ids: list[str] | None = None, **kw):
        b = binding or XB.R1bBinding("r1b_eval_context")
        if b.purpose != "r1b_eval_context":
            raise PermissionError("EvalPairs requires the r1b_eval_context binding")
        ids_ = list(ids) if ids is not None else sorted(c["sample_id"] for c in b.calendar["cycles"] if c["role"] == "validation")
        if ids is None and len(ids_) != X.V1_SPLIT_COUNTS["val"]:
            raise PermissionError(f"expected {X.V1_SPLIT_COUNTS['val']} validation cycles, got {len(ids_)}")
        super().__init__(b, ids_, "validation", True, **kw)


class StatsPairs(R1bPairs):
    """Background + three views only (no ERA5 target) of authorised da_train cycles — the observation-statistics pass."""

    def __init__(self, binding: XB.R1bBinding | None = None, ids: list[str] | None = None):
        b = binding or XB.R1bBinding("r1b_fit")
        ids_ = list(ids) if ids is not None else []
        if not ids_:
            raise PermissionError("StatsPairs needs the explicit 288 statistics ids")
        for sid in ids_:
            c = b.authorize(sid, "background")
            if c["role"] != "da_train":
                raise PermissionError(f"{sid} is not a da_train cycle")
        super().__init__(b, ids_, "da_train", False, with_target=False)


# ---------------------------------------------------------------------------------------------- held-out METAR (scoring processes only)
class HeldoutMetar:
    def __init__(self, binding: XB.R1bBinding, ids: list[str] | None = None, window_h: int = X.R1B["heldout_window"]["hours"]):
        if binding.purpose != "r1b_eval_heldout" or not binding.heldout_only:
            raise PermissionError("HeldoutMetar requires the r1b_eval_heldout binding (metar_view only, held-out records only)")
        self.binding = binding; self.purpose = binding.purpose; self.window_h = int(window_h)
        self.ids = list(ids) if ids is not None else sorted(c["sample_id"] for c in binding.calendar["cycles"] if c["role"] == "validation")
        self.by_id = {c["sample_id"]: c for c in binding.calendar["cycles"]}; self.numeric_reads = 0

    def __len__(self):
        return len(self.ids)

    def signature(self) -> dict:
        return {"purpose": self.purpose, "role": "validation", "eval_only": True, "heldout_only": True, "n": len(self.ids), "ids_sha256": X.ids_sha(self.ids), "window_h": self.window_h,
                "metar_view_signature": self.binding._views.signatures["metar"] if self.binding._views else None, "rule": "role == 1 (held-out stations), latest report per station × variable with t−1h < obs ≤ t, receipt ≤ t+30 min"}

    def __getitem__(self, index: int) -> dict:
        sid = self.ids[index]; c = self.by_id[sid]; v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
        self.binding.authorize(sid, "metar_view")
        z = self.binding.open_numeric(sid, "metar_view", opener=_view_opener)
        try:
            toks = OB.metar_tokens(z, v, heldout=True, window_h=self.window_h)
        finally:
            z.close()
        self.numeric_reads += 1
        keep = np.zeros(toks["n"], bool)
        if toks["n"]:
            keep = toks["slot_mask"][:, 0]                                                   # bin 1 = (t−1h, t]
        held = {k: (v_[keep] if isinstance(v_, np.ndarray) and v_.shape[:1] == (toks["n"],) else v_) for k, v_ in toks.items()}
        held["n"] = int(keep.sum()); held["source"] = "metar"; held["heldout"] = True
        return {"sample_id": sid, "role": "validation", "purpose": self.purpose, "eval_only": True, "hour": int(v.hour), "month": int(v.month), "year": int(v.year), "index": int(index),
                "heldout": held, "source_status": {"metar_heldout": toks["status"]}}


# ---------------------------------------------------------------------------------------------- collate (batch 1 — the plan's batch size)
def _t(x):
    import torch
    return torch.from_numpy(np.ascontiguousarray(x))


def collate_r1b(items: list[dict]) -> dict:
    import torch
    if len(items) != 1:
        raise ValueError("R1b training / evaluation uses batch size 1 (plan §4); the observation tables are per cycle")
    it = items[0]
    if "heldout" in it or it.get("purpose") == "r1b_eval_heldout":
        raise EvalOnlyError("an item carrying held-out records (or issued by the held-out purpose) cannot be collated into a model batch")
    out = {"sample_id": [it["sample_id"]], "role": [it["role"]], "purpose": [it["purpose"]], "eval_only": [bool(it["eval_only"])], "observations": it["observations"], "source_status": it["source_status"],
           "hour": torch.tensor([int(it["hour"])]), "month": torch.tensor([int(it["month"])]), "year": torch.tensor([int(it["year"])]), "index": torch.tensor([int(it["index"])])}
    for k in ("background", "background_normalized", "target", "target_normalized"):
        if k in it:
            out[k] = _t(it[k])[None]
    return out


# ---------------------------------------------------------------------------------------------- observation statistics (288 fixed cycles, per seed)
class _Acc:
    def __init__(self): self.n = 0; self.s = 0.0; self.s2 = 0.0
    def add(self, x):
        x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
        if not len(x):
            return
        self.n += len(x); self.s += float(x.sum()); self.s2 += float((x * x).sum())
    def out(self):
        if not self.n:
            return {"n": 0, "mean": 0.0, "std": 1.0}
        m = self.s / self.n; v = max(self.s2 / self.n - m * m, 0.0)
        return {"n": int(self.n), "mean": m, "std": float(math.sqrt(v))}


def _new_key():
    return {"y": _Acc(), "d": _Acc(), "age": _Acc(), "latency": _Acc(), "n_negative_latency": 0, "n_valid": 0}


def _accumulate_source(acc: dict, src: str, toks: dict, xc: np.ndarray, include_history: bool = True):
    """Float64 n / mean / std of y and d = y − H(xc) per source × variable, under the frozen validity masks and the V1 operator."""
    if not toks.get("n"):
        return
    if src == "metar":
        lat = toks["lat"].astype(np.float64); lon = toks["lon"].astype(np.float64)
        eq = state_equiv(xc, "metar", lat, lon, mode="logp")
        for vid, var in OB.METAR_VARS.items():
            sel = toks["variable"] == vid
            if not sel.any():
                continue
            a = acc.setdefault(f"metar/{var}", _new_key()); e = eq[var]; supported = bool(e["supported"])
            slots = toks["slot_mask"][sel]                                            # [n_sel, 6]
            vals = toks["slot_values"][sel]; ages = toks["slot_age_h"][sel]; lat_min = toks["slot_latency_min"][sel]
            if not include_history:
                slots = slots & (np.arange(slots.shape[1])[None, :] == toks["latest_slot"][sel][:, None])
            m = slots.copy()
            if supported:
                hv = np.broadcast_to(e["value"][sel][:, None], vals.shape); ok = np.broadcast_to(e["valid"][sel][:, None], vals.shape)
                a["d"].add((vals - hv)[m & ok]); m = m & ok                           # d only where the background equivalent is valid
            # Td has no operator: y only, d stays empty → innovation_valid False (plan §2.3)
            a["y"].add(vals[m]); a["age"].add(ages[m]); a["latency"].add(lat_min[m]); a["n_negative_latency"] += int((lat_min[m] < 0).sum()); a["n_valid"] += int(m.sum())
    else:
        varmap = OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS
        lat = toks["lat"].astype(np.float64); lon = toks["lon"].astype(np.float64); p = toks["p_hpa"].astype(np.float64) if src == "aircraft" else None
        eq = state_equiv(xc, src, lat, lon, p, mode="logp", surface_clamp_hpa=SURFACE_CLAMP_HPA)
        for var in varmap:
            m = toks["masks"][var]
            if not m.any():
                continue
            a = acc.setdefault(f"{src}/{var}", _new_key()); e = eq[var]
            vals = toks["values"][var][m]
            ok = e["valid"][m]
            a["y"].add(vals); a["d"].add(vals[ok] - e["value"][m][ok])
            a["age"].add(toks["age_h"][m]); a["latency"].add(toks["latency_min"][m]); a["n_negative_latency"] += int((toks["latency_min"][m] < 0).sum()); a["n_valid"] += int(m.sum())


def fit_obs_stats(seed: int, ds: StatsPairs, device, base, static_g, workers: int = 0) -> dict:
    """The observation statistics of one seed: for each of the 288 fixed cycles the frozen A0 analysis ``xc`` (physical, numpy) is the
    operator's input; ``d = y − H(xc)`` is accumulated in float64 per source × variable (y separately).  Nothing from 2021 / held-out."""
    import torch
    from torch.utils.data import DataLoader, Subset
    base.eval(); mean = torch.as_tensor(ds.stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(ds.stats["std"], dtype=torch.float32, device=device)[:, None, None]
    acc: dict = {}; t0 = time.time(); order_sha = X.ids_sha(ds.ids)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=lambda its: its[0], **({"multiprocessing_context": "spawn", "worker_init_fn": worker_init_fn} if workers else {}))
    n_cycles = 0; n_neg_lat_total = 0
    for it in loader:
        xb = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None]
        with torch.no_grad():
            xc_n = base(xb, static_g.expand(1, -1, -1, -1))["analysis"]
        xc = (xc_n[0] * std + mean).cpu().numpy().astype(np.float64)
        for src in ds.sources:
            _accumulate_source(acc, src, it["observations"][src], xc, include_history=True)
            n_neg_lat_total += int(it["observations"][src].get("n_negative_latency_records", 0))
        n_cycles += 1
    if n_cycles != len(ds.ids):
        raise RuntimeError("statistics pass did not cover every id")
    keys = {}
    for k in sorted(acc):
        a = acc[k]; src, var = k.split("/")
        keys[k] = {"y": a["y"].out(), "d": a["d"].out(), "supported": OB.SUPPORTED[(src, var)], "innovation_valid": bool(OB.SUPPORTED[(src, var)] and a["d"].n > 0),
                   "n_valid_records": a["n_valid"], "age_h_mean": a["age"].s / a["age"].n if a["age"].n else None, "latency_min_mean": a["latency"].s / a["latency"].n if a["latency"].n else None,
                   "n_negative_latency": a["n_negative_latency"]}
    out = {"schema": "research_v2_r1b.obs_stats/1", "seed": seed, "n_cycles": n_cycles, "ids_sha256": order_sha, "first": ds.ids[0], "last": ds.ids[-1], "keys": keys,
           "base_best_pt_sha256": X.A0_BEST[seed]["sha256"], "state_stats_sha256": ds.stats["state_stats_sha256"], "operator": "dataset_v1.operator.state_equiv, mode logp, surface_clamp_hpa 1050, V1.0.1",
           "metar_history": "all valid hourly slots of a context token contribute to y and d (asynchronous innovation for age > 0, flagged by age)",
           "acars_thinning": X.ACARS_THIN["name"], "drifter": "T2M / MSLP only (wind masked)", "heldout_included": False, "fit_years": [2018, 2019, 2020],
           "n_negative_latency_records_total": n_neg_lat_total, "elapsed_s": round(time.time() - t0, 1)}
    out["zero_variance"] = [f"{k}/{w}" for k, v in keys.items() for w in ("y", "d") if v[w]["n"] and v[w]["std"] <= 0.0]
    out["empty"] = [f"{k}/{w}" for k, v in keys.items() for w in ("y", "d") if v[w]["n"] == 0]
    out["required_support_missing"] = [k for k, v in keys.items() if OB.SUPPORTED[tuple(k.split("/"))] and (v["y"]["n"] == 0 or v["d"]["n"] == 0)]
    out["sha256"] = obs_stats_sha(out)
    return out


def obs_stats_sha(stats: dict) -> str:
    body = {k: stats[k] for k in stats if k not in ("sha256", "elapsed_s")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=R._json_default).encode()).hexdigest()


def save_obs_stats(path: Path, stats: dict) -> str:
    if stats["required_support_missing"]:
        raise PermissionError(f"required support variables without valid values: {stats['required_support_missing']} — BLOCKED")
    R.atomic_json(path, stats); return stats["sha256"]


def load_obs_stats(path: Path, seed: int) -> dict:
    st = json.loads(Path(path).read_text())
    if st.get("schema") != "research_v2_r1b.obs_stats/1" or st.get("seed") != seed or st.get("heldout_included") is not False or st.get("n_cycles") != 288:
        raise PermissionError(f"observation statistics {path} are not the seed-{seed} 288-cycle train-only record")
    if obs_stats_sha(st) != st["sha256"]:
        raise PermissionError(f"observation statistics {path} content sha mismatch")
    return st
