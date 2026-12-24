"""R0.1 — research datasets: the batch interface takes an INDEX (never a path).  Every item is resolved through ``ResearchBinding``
(sample id → trusted calendar → canonical path → published sha → guarded open → post-check) and normalised with the decade statistics.

``DecadeNC``      research_nc_fit  — 14,612 cycles 2008–2017, role ``nc_train``            (training pairs)
``ValidationNC``  research_nc_val  — 1,460 cycles 2021, role ``validation``, eval-only     (selection / diagnostics; never fitted)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as R
from . import stats as ST
from .binding import ResearchBinding, Era5ShardShas, V1Manifest, D42bRecords
from ..dataset_v2.plan_e import common as C


_IO_RATE: dict = {"bytes_per_s": None, "read": 0, "t0": None}     # per-process HDD read pacing (shared-HDD constraint, plan §1)


def set_io_rate(mib_s: float | None, per_worker: bool = False) -> None:
    """Cap this process's background + target reads at ``mib_s`` MiB/s (sleep so that the running average stays ≤ cap).  With ``per_worker``
    the value is also exported so that spawned DataLoader workers apply the same per-process cap."""
    _IO_RATE["bytes_per_s"] = None if not mib_s else float(mib_s) * 2 ** 20; _IO_RATE["read"] = 0; _IO_RATE["t0"] = None
    if per_worker and mib_s:
        os.environ["OFFGRID_DA_RESEARCH_IO_RATE_MIB_S"] = str(mib_s)
    else:
        os.environ.pop("OFFGRID_DA_RESEARCH_IO_RATE_MIB_S", None)                                                  # no cap → workers must not parse a stale / 'None' value


def worker_init_fn(_: int) -> None:                                                                   # DataLoader workers (spawn) re-import the module: re-apply the pace
    cap = os.environ.get("OFFGRID_DA_RESEARCH_IO_RATE_MIB_S")
    if cap:
        set_io_rate(float(cap))


def _pace(n_bytes: int) -> None:
    import time as _t
    if not _IO_RATE["bytes_per_s"]:
        return
    if _IO_RATE["t0"] is None:
        _IO_RATE["t0"] = _t.time()
    _IO_RATE["read"] += n_bytes
    need = _IO_RATE["read"] / _IO_RATE["bytes_per_s"]; have = _t.time() - _IO_RATE["t0"]
    if need > have:
        _t.sleep(need - have)


class _Era5Handles:
    """Per-process cache of open ERA5 shard handles (the binding still post-checks the time coordinate on every open)."""

    def __init__(self):
        self.h: dict[str, object] = {}

    def opener(self, path, **kw):
        import xarray as xr
        k = str(path)
        if k not in self.h:
            self.h[k] = xr.open_dataset(k, **kw)
        return self.h[k]


def _target_from_ds(ds, valid: pd.Timestamp) -> np.ndarray:
    """[82,121,240] float32 ERA5 state — construction identical to ``plan_e.era5.target`` / ``run_full_update_v1.Data``."""
    ds = ds.sortby("latitude", ascending=False).sortby("longitude")
    np.testing.assert_allclose(ds.latitude, np.linspace(90, -90, 121)); np.testing.assert_allclose(ds.longitude, np.arange(240) * 1.5)
    np.testing.assert_array_equal(ds.level.values, C.PRESSURES)
    sel = ds.sel(time=np.datetime64(valid))
    a = [sel[v].transpose("latitude", "longitude").values for v in C.ERA5_SURFACE]
    for v in C.ERA5_LEVEL:
        for p in C.PRESSURES:
            a.append(sel[v].sel(level=p).transpose("latitude", "longitude").values)
    arr = np.stack(a).astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite ERA5 target at {valid}")
    return arr


def _background_from_npz(z, path) -> np.ndarray:
    if "latitude" not in z.files or "pressure_hpa" not in z.files:
        raise ValueError(f"{path}: not a background state file")
    np.testing.assert_array_equal(z["latitude"], np.linspace(90, -90, 121)); np.testing.assert_array_equal(z["longitude"], np.arange(240) * 1.5); np.testing.assert_array_equal(z["pressure_hpa"], C.PRESSURES)
    bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float32)
    if bg.shape != (82, 121, 240) or not np.isfinite(bg).all():
        raise ValueError(f"{path}: background shape {bg.shape} or non-finite")
    return bg


class _Pairs:
    def __init__(self, binding: ResearchBinding, ids: list[str], role: str, eval_only: bool):
        self.binding = binding; self.ids = list(ids); self.role = role; self.eval_only = eval_only
        self.stats = ST.decade_stats(); self.mean = self.stats["mean"]; self.std = self.stats["std"]
        self._era5 = _Era5Handles(); self.by_id = {c["sample_id"]: c for c in binding.calendar["cycles"]}
        self.audit_path = R.RUN_DIR / "ledger" / f"reads_{binding.purpose}.jsonl"

    def __len__(self):
        return len(self.ids)

    def signature(self) -> dict:
        return {"purpose": self.binding.purpose, "role": self.role, "n": len(self.ids), "ids_sha256": hashlib.sha256("\n".join(self.ids).encode()).hexdigest(),
                "calendar_signature": self.binding.calendar["signature"], "state_stats_sha256": self.stats["state_stats_sha256"], "loss_weights_sha256": self.stats["loss_weights_sha256"],
                "decade_files_sha256": self.stats["files_sha256"], "v1_manifest_sha256": getattr(self.binding._v1, "sha256", None) if self.binding._v1 is not None else None,
                "normalization": "decade 2008–2017 mean/std for background AND target (plan §3)", "channels": C.CHANNELS_SHORT}

    def verify_shards(self, log=print) -> dict:
        """Main process, once per run: full verification of every ERA5 shard the split touches (re-hashed only when the stat changed)."""
        out = {}
        for sid in self.ids:
            p, _, _, _ = self.binding.canonical(sid, "era5")                  # 2008–2016: <d5 run>/era5/full; 2017–2023: read-only shards
            if str(p) in out:
                continue
            out[str(p)] = self.binding._era5_shas.ensure_verified(p, allow_compute=(self.binding.purpose == "research_nc_val"))
            if log:
                log(f"shard {p.name}: {out[str(p)]['status']}")
        R.atomic_json(R.RUN_DIR / "r0" / f"shards_{self.binding.purpose}.json", {"verified_at": R.timestamp(), "shards": out, "signature": self.signature()})
        return out

    def __getitem__(self, index: int) -> dict:
        sid = self.ids[index]; c = self.by_id[sid]; v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
        self.binding.authorize(sid, "background")                          # role / year / sealed gate before any IO
        b = self.binding.bind(sid, "background")
        with self.binding.open_numeric(sid, "background") as z:            # D5 terminal binding or V1 manifest path; content sha verified
            bg = _background_from_npz(z, sid)
        ds = self.binding.open_numeric(sid, "era5", opener=self._era5.opener)   # cached per-process handle; time coordinate post-checked each call
        tg = _target_from_ds(ds, v)
        _pace(b.path.stat().st_size + 82 * 121 * 240 * 4)                  # background bytes + target payload (the shard read is ~one time step)
        bgn = ST.normalize(bg, self.mean, self.std); tgn = ST.normalize(tg, self.mean, self.std)
        if not (np.isfinite(bgn).all() and np.isfinite(tgn).all()):
            raise ValueError(f"non-finite normalised state at {sid}")
        return {"sample_id": sid, "role": self.role, "eval_only": self.eval_only, "hour": int(v.hour), "month": int(v.month), "year": int(v.year), "index": int(index),
                "background": bg, "target": tg, "background_normalized": bgn, "target_normalized": tgn}


def collate(items: list[dict]) -> dict:
    import torch
    return {"sample_id": [i["sample_id"] for i in items], "role": [i["role"] for i in items], "eval_only": [i["eval_only"] for i in items],
            "hour": torch.tensor([i["hour"] for i in items]), "month": torch.tensor([i["month"] for i in items]), "year": torch.tensor([i["year"] for i in items]), "index": torch.tensor([i["index"] for i in items]),
            "background": torch.stack([torch.from_numpy(i["background"]) for i in items]), "target": torch.stack([torch.from_numpy(i["target"]) for i in items]),
            "background_normalized": torch.stack([torch.from_numpy(i["background_normalized"]) for i in items]), "target_normalized": torch.stack([torch.from_numpy(i["target_normalized"]) for i in items])}


def _ids(binding: ResearchBinding, role: str) -> list[str]:
    return sorted(c["sample_id"] for c in binding.calendar["cycles"] if c["role"] == role)


class DecadeNC(_Pairs):
    """2008–2017 training pairs through the terminal D5 NC binding."""

    def __init__(self, binding: ResearchBinding | None = None, ids: list[str] | None = None):
        b = binding or ResearchBinding("research_nc_fit", v1_manifest=None)
        if b.purpose != "research_nc_fit":
            raise PermissionError("DecadeNC requires the research_nc_fit binding")
        super().__init__(b, ids if ids is not None else _ids(b, "nc_train"), "nc_train", False)
        if len(self.ids) != 14612 and ids is None:
            raise PermissionError(f"expected 14,612 nc_train cycles, got {len(self.ids)}")


class ValidationNC(_Pairs):
    """2021 validation pairs: V1.0.1 frozen manifest ↔ trusted calendar 1:1 (sha per background), read-only ERA5 shards.  Eval-only."""

    def __init__(self, binding: ResearchBinding | None = None, ids: list[str] | None = None):
        b = binding or ResearchBinding("research_nc_val", v1_manifest="auto")
        if b.purpose != "research_nc_val":
            raise PermissionError("ValidationNC requires the research_nc_val binding")
        super().__init__(b, ids if ids is not None else _ids(b, "validation"), "validation", True)
        if ids is None:
            if len(self.ids) != 1460:
                raise PermissionError(f"expected 1,460 validation cycles, got {len(self.ids)}")
            missing = [s for s in self.ids if s not in b._v1.by_id]
            if missing:
                raise PermissionError(f"{len(missing)} validation cycles are not in the V1.0.1 assembled manifest (e.g. {missing[:3]})")
            bad = [s for s in self.ids if b._v1.by_id[s]["file"] != f"background_{s.replace('Z', '')}.npz"]
            if bad:
                raise PermissionError(f"V1 manifest file names disagree with the calendar ids (e.g. {bad[:3]})")


def to_torch(item: dict) -> dict:
    import torch
    out = dict(item)
    for k in ("background", "target", "background_normalized", "target_normalized"):
        out[k] = torch.from_numpy(np.ascontiguousarray(item[k]))
    return out
