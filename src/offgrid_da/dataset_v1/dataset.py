"""D6 — the Dataset V1 loading interface.

``OffgridDataset(version, split, sources, window_hours=6, include_static=True, state_layout="flat", …)`` returns per sample

  background [82, 121, 240] (physical)  ·  background_normalized  ·  target [82, 121, 240] (ERA5, physical; never a model input)
  static [8, 121, 240] (optional)  ·  observations {source: record table}  ·  evaluation {metar_heldout: …} (val / test only)
  metadata {sample_id, valid_time, split, availability per source, funnel summary, derived signature}

``state_layout``: ``"flat"`` → [82, 121, 240]; ``"split"`` → surface [4, 121, 240] + upper air [13, 6, 121, 240] (pressure-major);
both convert back to the same flat state bit-for-bit (``io.split_state`` / ``io.flatten_state``).  Observations are dynamic-length
record tables with explicit masks; ``collate_offgrid`` pads them per source to the batch maximum with a validity mask,
``collate_packed`` concatenates them with segment ids.  Model inputs never contain the target or held-out station records.

Splits (by UTC valid time, availability.csv): train 2018–2020 (4,384), val 2021 (1,460), test 2022 (1,460; the 365 00Z cycles of the
development re-evaluation are flagged with ``dev_reeval_00z`` and selectable with ``split="test_00z"``).  2023 is sealed: no
dataset can be constructed for it in this phase.

A derived cache key (``derived_signature``) covers the cycle-view signatures, the statistics signature, the static manifest sha,
the operator / feature code, the window, the normalisation, the interpolation mode and the thinning — so a change of any input
produces a different key and a stale cache is rejected (``load_derived`` / ``save_derived``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import ROOT, OUT, AUDIT, STATS, CYCLES, read_json, stamp_of, atomic_json, timestamp, git_head, storage_guard
from .io import read_background, read_target, split_state, flatten_state
from .operator import StaticFields
from .features import derive_source_records, metar_records, derive_metar_tokens, derived_signature as _feat_sig, ACARS_LEGACY_THIN
from .stats import legacy_moments

VERSION = "v1"
SPLITS = ("train", "val", "test", "test_00z")
SOURCES = ("metar", "aircraft", "drifter")
CACHE_FORMAT_VERSION = 3            # v1.0 (format 1/2): signature without sources / strict / heldout → can never match a v1.0.1 cache dir
GAP_STATUSES = ("archive_missing", "partial_archive", "decode_failed", "view_missing", "missing")


def normalize_sources(sources) -> tuple:
    """Validated, de-duplicated source tuple (order preserved for iteration; the signature uses the sorted set)."""
    if isinstance(sources, str):
        raise ValueError("sources must be an iterable of source names, not a string")
    out = []
    for s in sources:
        if s not in SOURCES:
            raise ValueError(f"unknown source {s!r}; choose from {SOURCES}")
        if s not in out:
            out.append(s)
    return tuple(out)


def _to_torch(x):
    import torch
    if isinstance(x, dict):
        return {k: _to_torch(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)) and any(isinstance(v, np.ndarray) for v in x):
        return type(x)(_to_torch(v) for v in x)                       # state_layout="split": (surface, upper air)
    if isinstance(x, np.ndarray):
        if x.dtype == object or not (np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.bool_)):
            return str(x) if x.ndim == 0 else [str(v) for v in x.tolist()]     # strings / datetimes never become tensors
        return torch.from_numpy(np.ascontiguousarray(x))
    if isinstance(x, np.generic):
        return x.item()
    return x


class OffgridDataset:
    def __init__(self, version: str = VERSION, split: str = "train", sources=SOURCES, window_hours: int = 6, include_static: bool = True, state_layout: str = "flat",
                 normalization: str = "legacy_state", interp_mode: str = "logp", surface_clamp_hpa: float | None = 1050.0, thinning: dict | None = None,
                 stats_signature: str | None = None, include_heldout: bool | None = None, require_pair: bool = True, strict_sources: bool = False,
                 availability: Path | None = None, derived_cache: Path | None = None, limit: int | None = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS} (2023 is sealed)")
        if state_layout not in ("flat", "split"):
            raise ValueError("state_layout must be 'flat' or 'split'")
        self.version, self.split, self.sources, self.window_h = version, split, normalize_sources(sources), int(window_hours)
        self.source_set = frozenset(self.sources)
        self.include_static, self.state_layout, self.normalization, self.interp_mode, self.surface_clamp_hpa, self.thinning = include_static, state_layout, normalization, interp_mode, surface_clamp_hpa, thinning
        self.include_heldout = (split != "train") if include_heldout is None else include_heldout
        self.strict_sources = strict_sources
        storage_guard()
        av = pd.read_csv(availability or AUDIT / "availability.csv")
        sel = av.split == ("test" if split == "test_00z" else split)
        if split == "test_00z":
            sel &= av.dev_reeval_00z.astype(bool)
        if require_pair:
            sel &= av.pair_ok.astype(bool)
        self.rows = av.loc[sel].sort_values("valid").reset_index(drop=True)
        if limit:
            self.rows = self.rows.iloc[:limit]
        if not len(self.rows):
            raise ValueError(f"no cycles for split {split}")
        self.valid_times = [pd.Timestamp(v) for v in self.rows.valid]
        cur = read_json(STATS / "current.json")
        self.stats_signature = stats_signature or cur["signature"]
        self.stats_dir = ROOT / cur["dir"] if stats_signature is None else STATS / stats_signature
        if not self.stats_dir.exists():
            raise FileNotFoundError(f"stats version {self.stats_signature} not found under {STATS}")
        self.state_stats = read_json(self.stats_dir / "state_stats.json"); self.obs_stats = read_json(self.stats_dir / "obs_stats.json")
        self.mean = np.asarray(self.state_stats["input_mean"], np.float32)[:, None, None]; self.std = np.asarray(self.state_stats["input_std"], np.float32)[:, None, None]
        self.legacy = legacy_moments()
        self.static = StaticFields(ROOT / "outputs/dataset_v1/static/static_1p5.npz") if include_static else None
        self.static_manifest_sha = read_json(ROOT / "outputs/dataset_v1/static/manifest.json")["output_sha256"]
        self.view_signatures = {s: read_json(CYCLES / s / "manifest.json")["signature"] for s in ("aircraft", "drifter")}
        self.metar_view_signature = read_json(CYCLES / "metar/manifest.json")["signature"]
        self.signature = self._signature()
        self.derived_cache = Path(derived_cache) if derived_cache else None
        if self.derived_cache:
            self.derived_cache = self.derived_cache / self.signature
            self.derived_cache.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ signatures
    def _signature(self) -> str:
        return _feat_sig({"version": self.version, "cache_format": CACHE_FORMAT_VERSION, "sources": sorted(self.source_set), "strict_sources": bool(self.strict_sources), "include_heldout": bool(self.include_heldout),
                          "split_rule": {"train": [2018, 2019, 2020], "val": [2021], "test": [2022], "test_00z": "2022 00Z"}, "window_h": self.window_h, "normalization": self.normalization,
                          "interp_mode": self.interp_mode, "surface_clamp_hpa": self.surface_clamp_hpa, "thinning": self.thinning, "include_static": self.include_static, "metar_view_signature": self.metar_view_signature,
                          "view_signatures": self.view_signatures, "stats_signature": self.stats_signature, "static_sha256": self.static_manifest_sha,
                          "state_stats": {"mean_sha": hashlib.sha256(json.dumps(self.state_stats["input_mean"]).encode()).hexdigest(), "std_sha": hashlib.sha256(json.dumps(self.state_stats["input_std"]).encode()).hexdigest()},
                          "legacy_normalization": {k: list(v) for k, v in sorted(self.legacy.items())}})

    def __len__(self):
        return len(self.rows)

    def sample_id(self, index: int) -> str:
        return f"{self.version}:{self.valid_times[index]:%Y%m%dT%H}"

    def availability(self, index: int) -> dict:
        r = self.rows.iloc[index]
        return {"background_present": bool(r.background_present), "era5_present": bool(r.era5_present), "metar_status": r.get("metar_status"),
                "aircraft_archive_status": r.get("aircraft_archive_status"), "aircraft_view_status": r.get("aircraft_view_status"), "drifter_archive_status": r.get("drifter_archive_status"), "drifter_view_status": r.get("drifter_view_status"),
                "background_sha256": r.get("background_sha256"), "background_init": r.get("background_init")}

    # ------------------------------------------------------------------ derived features
    def _check_strict(self, obs: dict, valid):
        """strict_sources: every requested source must be a real (non-gap) view — applied identically on cache hits and misses."""
        if self.strict_sources:
            for s in ("aircraft", "drifter"):
                if s in self.source_set and obs.get(s, {}).get("status") in GAP_STATUSES:
                    raise RuntimeError(f"{s} {valid}: {obs[s].get('status')} (strict_sources)")

    def _cache_consistent(self, d: dict) -> bool:
        """A cached derived dict may be served only if it was built for exactly this configuration (sources, held-out, format)."""
        derived = d.get("derived", {})
        if CACHE_FORMAT_VERSION not in (d.get("cache_format"), derived.get("cache_format")):
            return False
        obs = derived.get("observations", {})
        keys = {k for k in obs if not k.endswith("_heldout")}
        want_heldout = self.include_heldout and "metar" in self.source_set
        return keys == self.source_set and (("metar_heldout" in obs) == want_heldout) and derived.get("sample_id") is not None

    def derived(self, index: int) -> dict:
        """Source record tables of the cycle (numpy); cached on disk when ``derived_cache`` is set (key = dataset signature).
        Cache hits are validated against the configuration (sources / held-out / format) and pass the same strict-mode check as
        fresh builds; a stale signature is refused, an inconsistent file is rebuilt."""
        import torch
        valid = self.valid_times[index]; sid = self.sample_id(index)
        if self.derived_cache:
            p = self.derived_cache / (stamp_of(valid) + ".pt")
            if p.exists():
                d = torch.load(p, weights_only=False)
                if d.get("signature") != self.signature:
                    raise ValueError(f"stale derived cache {p}: signature {d.get('signature', '')[:12]} != {self.signature[:12]}")
                if self._cache_consistent(d):
                    self._check_strict(d["derived"]["observations"], valid)
                    return d["derived"]
        bg = read_background(valid)
        obs = {}
        if "metar" in self.sources:
            toks, held = metar_records(valid, self.static, self.legacy, self.obs_stats, self.normalization, self.window_h)
            toks = derive_metar_tokens(toks, bg, self.static, self.legacy, self.obs_stats, self.normalization)
            held = derive_metar_tokens(held, bg, self.static, self.legacy, self.obs_stats, self.normalization)
            obs["metar"] = toks; obs["metar_heldout"] = held
        for s in ("aircraft", "drifter"):
            if s in self.sources:
                rec = derive_source_records(s, valid, bg, self.static, self.legacy, self.obs_stats, self.normalization, self.interp_mode, self.surface_clamp_hpa, self.thinning, self.window_h)
                obs[s] = rec
        self._check_strict(obs, valid)
        out = {"observations": obs, "derived_signature": self.signature, "sample_id": sid, "valid_time": valid.isoformat(), "availability": self.availability(index), "cache_format": CACHE_FORMAT_VERSION}
        if self.derived_cache:
            import tempfile, os
            p = self.derived_cache / (stamp_of(valid) + ".pt")
            fd, name = tempfile.mkstemp(prefix=p.name, dir=p.parent); os.close(fd)
            torch.save({"signature": self.signature, "cache_format": CACHE_FORMAT_VERSION, "derived": out}, name); os.replace(name, p)
        return out

    def __getitem__(self, index: int) -> dict:
        valid = self.valid_times[index]
        bg = read_background(valid); tg = read_target(valid)
        bgn = ((bg - self.mean) / self.std).astype(np.float32)
        if self.state_layout == "split":
            bg_out = split_state(bg); tg_out = split_state(tg); bgn_out = split_state(bgn)
        else:
            bg_out, tg_out, bgn_out = bg, tg, bgn
        d = self.derived(index)
        obs = {k: v for k, v in d["observations"].items() if not k.endswith("_heldout")}
        sample = {"sample_id": self.sample_id(index), "valid_time": valid.isoformat(), "split": self.split, "background": _to_torch(bg_out), "background_normalized": _to_torch(bgn_out), "target": _to_torch(tg_out),
                  "observations": _to_torch(obs), "metadata": {"sample_id": self.sample_id(index), "valid_time": valid.isoformat(), "split": self.split, "availability": d["availability"], "state_layout": self.state_layout,
                                                              "normalization": self.normalization, "interp_mode": self.interp_mode, "thinning": self.thinning, "window_hours": self.window_h, "derived_signature": self.signature,
                                                              "n_records": {k: int(v.get("n", 0)) for k, v in obs.items()}, "source_status": {k: v.get("status", "ok") for k, v in obs.items()}}}
        if self.include_static:
            sample["static"] = _to_torch(self.static.stack())
        if self.include_heldout and "metar_heldout" in d["observations"]:
            sample["evaluation"] = {"metar_heldout": _to_torch(d["observations"]["metar_heldout"])}
        return sample


# ------------------------------------------------------------------ collate
def _np(x):
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def _pad(key, recs, dtype):
    import torch
    n_max = max(r[key].shape[0] for r in recs)
    first = recs[0][key]
    t = torch.zeros(len(recs), n_max, *first.shape[1:], dtype=torch.as_tensor(first).dtype if not hasattr(first, "dtype") or not isinstance(first, np.ndarray) else torch.as_tensor(first).dtype)
    for i, r in enumerate(recs):
        n = r[key].shape[0]
        if n:
            t[i, :n] = torch.as_tensor(np.ascontiguousarray(r[key]))
    return t


def collate_offgrid(samples: list[dict], sources=SOURCES) -> dict:
    """Stack states / static; pad each source's record table to the batch maximum with ``mask`` [B, n_max] (bool)."""
    import torch
    out = {"sample_id": [s["sample_id"] for s in samples], "valid_time": [s["valid_time"] for s in samples]}
    for key in ("background", "background_normalized", "target", "static"):
        if key in samples[0]:
            out[key] = torch.stack([s[key] for s in samples])
    out["observations"] = {}
    for src in sources:
        recs = [s["observations"].get(src) for s in samples]
        if any(r is None for r in recs):
            continue
        if all(r.get("n", 0) == 0 for r in recs):
            out["observations"][src] = {"n": torch.zeros(len(samples), dtype=torch.long), "mask": torch.zeros(len(samples), 0, dtype=torch.bool)}
            continue
        first = next(r for r in recs if int(r.get("n", 0)) > 0)
        block = {"n": torch.tensor([int(r.get("n", 0)) for r in recs], dtype=torch.long)}
        n_max = max(int(r.get("n", 0)) for r in recs)
        mask = torch.zeros(len(samples), n_max, dtype=torch.bool)
        for i, r in enumerate(recs):
            if int(r.get("n", 0)):
                mask[i, :int(r["n"])] = True
        block["mask"] = mask
        block["meta"] = {}
        for key, val in first.items():
            if key == "n" or key in ("station_id", "platform_id", "p_source", "s1_class", "valid_time") or isinstance(first[key], dict):
                continue
            a0 = _np(first[key])
            if a0.ndim == 0 or a0.dtype == object or not (np.issubdtype(a0.dtype, np.number) or np.issubdtype(a0.dtype, np.bool_)):
                block["meta"][key] = [str(r[key]) for r in recs]          # scalars / strings travel as metadata
                continue
            arrs = [_np(r[key]) if int(r.get("n", 0)) else np.zeros((0,) + a0.shape[1:], dtype=a0.dtype) for r in recs]
            block[key] = _pad(key, [{key: a} for a in arrs], a0.dtype)
        for grp in ("masks", "values", "bg_equiv", "bg_valid", "innov", "value_normalized", "innov_normalized"):
            if grp in first and isinstance(first[grp], dict):
                block[grp] = {}
                for var in first[grp]:
                    arrs = [_np(r[grp][var]) if (int(r.get("n", 0)) and var in r.get(grp, {})) else np.zeros(n_max, dtype=_np(first[grp][var]).dtype) for r in recs]
                    block[grp][var] = _pad(var, [{var: a} for a in arrs], arrs[0].dtype)
        out["observations"][src] = block
    if any("evaluation" in s for s in samples):
        held = [{k: v for k, v in s.items() if k != "evaluation"} | {"observations": {"metar": s["evaluation"]["metar_heldout"]}} for s in samples if "evaluation" in s]
        out["evaluation"] = {"metar_heldout": collate_offgrid(held, sources=("metar",))["observations"].get("metar"), "n_samples": len(held)}
    out["metadata"] = [s["metadata"] for s in samples]
    return out


def collate_packed(samples: list[dict], sources=SOURCES) -> dict:
    """Same as ``collate_offgrid`` but each source's records are concatenated along axis 0 with ``segment`` [N_total] (sample index)."""
    import torch
    out = collate_offgrid(samples, sources)
    packed = {}
    for src, block in out["observations"].items():
        recs = [s["observations"].get(src) for s in samples]
        if any(r is None for r in recs) or all(int(r.get("n", 0)) == 0 for r in recs):
            packed[src] = {"n": block["n"], "segment": torch.zeros(0, dtype=torch.long)}; continue
        first = next(r for r in recs if int(r.get("n", 0)) > 0)
        seg = torch.cat([torch.full((int(r.get("n", 0)),), i, dtype=torch.long) for i, r in enumerate(recs)])
        pb = {"n": block["n"], "segment": seg}
        for key in first:
            if key == "n" or key in ("station_id", "platform_id", "p_source", "s1_class", "valid_time") or isinstance(first[key], dict):
                continue
            arrs = [_np(r[key]) for r in recs if int(r.get("n", 0))]
            if arrs and arrs[0].dtype != object and arrs[0].ndim >= 1 and (np.issubdtype(arrs[0].dtype, np.number) or np.issubdtype(arrs[0].dtype, np.bool_)):
                pb[key] = torch.from_numpy(np.ascontiguousarray(np.concatenate(arrs, 0)))
        for grp in ("masks", "values", "bg_equiv", "bg_valid", "innov", "value_normalized", "innov_normalized"):
            if grp in first and isinstance(first[grp], dict):
                pb[grp] = {var: torch.from_numpy(np.ascontiguousarray(np.concatenate([_np(r[grp][var]) for r in recs if int(r.get("n", 0))], 0))) for var in first[grp]}
        packed[src] = pb
    out["observations_packed"] = packed
    return out


def _same(a, b) -> bool:
    import torch
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.is_floating_point():
        return bool(torch.equal(a.isnan(), b.isnan()) and torch.equal(a[~a.isnan()], b[~b.isnan()]))     # NaN == NaN for the probe (missing slots are NaN by design)
    return bool(torch.equal(a, b))


def regression_check(dataset: OffgridDataset, index: int) -> dict:
    """Determinism probe: a sample fetched twice (any order, any worker) must be identical tensor by tensor."""
    a = dataset[index]; b = dataset[index]
    out = {"background_equal": _same(a["background"], b["background"]) if hasattr(a["background"], "dtype") else all(_same(x, y) for x, y in zip(a["background"], b["background"])),
           "target_equal": _same(a["target"], b["target"]) if hasattr(a["target"], "dtype") else all(_same(x, y) for x, y in zip(a["target"], b["target"]))}
    for src, ra in a["observations"].items():
        rb = b["observations"][src]
        if ra.get("n", 0) != rb.get("n", 0):
            out[src] = "n differs"; continue
        eq = True
        for k in ra:
            if isinstance(ra[k], torch.Tensor):
                eq &= _same(ra[k], rb[k])
            elif isinstance(ra[k], dict):
                eq &= all(_same(ra[k][kk], rb[k][kk]) for kk in ra[k] if isinstance(ra[k][kk], torch.Tensor))
        out[src] = bool(eq)
    return out
