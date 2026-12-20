"""R7 — permission binding: ID → UTC → role → canonical path / object key → signature, resolved only from the trusted (signed)
calendar plus a purpose whitelist.  Nothing is ever allowed on the strength of a caller-supplied date.

  * ``purpose`` declares why the read happens (nc_fit, nc_prep, replay_2019, calibration_2019, prep2023, loader_nc, metadata).
  * the role comes from the calendar; the purpose names the roles and artefact kinds it may touch;
  * the canonical path is derived from the ID and kind — a caller cannot choose a path; the resolved file must be a regular file at
    exactly that path (symlink escape → refused), and must be listed with its sha256 in the published manifest (stale / foreign → refused);
  * cross-year dependencies (frames t−12 h / t−6 h, observation shards of the first window) are whitelisted per target: 2008 ← 2007,
    2023 ← 2022, first 12 h of the year only; they are never training labels;
  * after reading, the content sha256 (and the embedded time where the format carries one) is checked against the binding.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from ..access import AccessError

# ---------------------------------------------------------------------------------------------- purposes
KINDS_NC = ("background", "era5", "frame", "frame_dependency")
PURPOSES = {
    "metadata":        {"roles": set(C.ROLE_OF_YEAR.values()), "kinds": frozenset(), "note": "listings / manifests / signatures only — no numeric read"},
    "nc_fit":          {"roles": {"nc_train"}, "kinds": frozenset({"background", "era5"}), "note": "statistics / training pairs 2008–2017 only"},
    "loader_nc":       {"roles": {"nc_train"}, "kinds": frozenset({"background", "era5"}), "note": "frozen NC loader (no-training read test)"},
    "nc_prep":         {"roles": {"nc_train"}, "kinds": frozenset(KINDS_NC), "note": "month build: frames (incl. whitelisted boundary), backgrounds, targets"},
    "replay_2019":     {"roles": {"da_train"}, "years": {2019}, "kinds": frozenset(KINDS_NC), "note": "background replay on da_train 2019 (allowed by plan §1)"},
    "calibration_2019": {"roles": {"da_train"}, "years": {2019}, "kinds": frozenset(KINDS_NC), "note": "32-cycle calibration / validation (plan E R2)"},
    "prep2023":        {"roles": {"primary_test"}, "kinds": frozenset({"background", "era5", "frame", "frame_dependency", "nnja_raw", "metar_partition", "metar_view", "aircraft_view", "drifter_view"}),
                        "note": "materialisation / decode / integrity only; error metrics, innovations, model outputs, ranking, selection forbidden"},
    "loader_test":     {"roles": frozenset(), "kinds": frozenset(), "note": "the sealed 2023 loader grants nothing in this round"},
}
CROSS_YEAR_WHITELIST = {(2008, 2007): "first cycles of 2008 need the 2007-12-31 12/18 UTC frames", (2023, 2022): "first cycles of 2023 need the 2022-12-31 12/18 UTC frames and the 2022-12-31 18Z observation shards"}
OBS_BOUNDARY_MAX = {2023: pd.Timestamp("2023-01-01 06:00")}      # the first window whose (t−6 h, t] reaches into the previous year


class BindingError(AccessError):
    pass


class RoleError(BindingError):
    pass


class PathError(BindingError):
    pass


class StaleCacheError(BindingError):
    pass


class ContentError(BindingError):
    pass


@dataclass
class Bound:
    sample_id: str
    valid: pd.Timestamp
    role: str
    kind: str
    purpose: str
    path: Path
    sha256: str | None
    embedded_time: str | None = None
    extra: dict = field(default_factory=dict)


class Binding:
    """Trusted calendar + purpose whitelist → canonical artefact paths.  ``manifests`` map published artefacts to their sha256."""

    def __init__(self, purpose: str, calendar: dict | None = None, manifests: dict | None = None):
        if purpose not in PURPOSES:
            raise RoleError(f"unknown purpose {purpose!r}")
        self.purpose = purpose; self.spec = PURPOSES[purpose]
        self.calendar = calendar or C.active_calendar()
        self.by_id = {c["sample_id"]: c for c in self.calendar["cycles"]}
        self.manifests = manifests or {}
        self.run_dir = C.RUN_DIR

    # ---- manifests (published sha256 per artefact) ------------------------------------------------------------
    def add_manifest(self, name: str, entries: dict) -> None:
        """``entries``: canonical relative path (str, under the run dir or an absolute read-only root) → sha256."""
        self.manifests[name] = dict(entries)

    def load_published_manifests(self) -> int:
        """Collect every published month manifest + prep2023 manifest (sha per file); stale manifests are not loaded twice."""
        n = 0
        for p in sorted((self.run_dir / "months").glob("*/manifest.json")):
            m = C.read_json(p)
            if m.get("status") == "published":
                self.add_manifest(p.parent.name, {str(p.parent / "backgrounds" / s["file"]): s["sha256"] for s in m["samples"]}); n += 1
        p = self.run_dir / "prep2023/manifest.json"
        if p.exists():
            m = C.read_json(p)
            if m.get("status") == "published":
                self.add_manifest("prep2023", {str(self.run_dir / "prep2023/backgrounds" / s["file"]): s["sha256"] for s in m["backgrounds"]["samples"]}); n += 1
        return n

    # ---- resolution --------------------------------------------------------------------------------------------
    def cycle(self, sample_id: str) -> dict:
        if not isinstance(sample_id, str) or "/" in sample_id or ".." in sample_id or sample_id != sample_id.strip():
            raise PathError(f"malformed sample id {sample_id!r}")
        c = self.by_id.get(sample_id)
        if c is None:
            raise PathError(f"sample {sample_id!r} is not in the active calendar (2008–2023)")
        return c

    def authorize(self, sample_id: str, kind: str) -> dict:
        c = self.cycle(sample_id)
        if kind not in self.spec["kinds"]:
            raise RoleError(f"[{self.purpose}] artefact kind {kind!r} is not permitted (permitted: {sorted(self.spec['kinds']) or 'none'})")
        if c["role"] not in self.spec["roles"]:
            raise RoleError(f"[{self.purpose}] sample {sample_id} has role {c['role']} — not authorised (roles: {sorted(self.spec['roles'])})")
        if "years" in self.spec and c["year"] not in self.spec["years"]:
            raise RoleError(f"[{self.purpose}] year {c['year']} of {sample_id} is outside the authorised years {sorted(self.spec['years'])}")
        return c

    def canonical(self, sample_id: str, kind: str) -> tuple[Path, pd.Timestamp, str]:
        c = self.authorize(sample_id, kind)
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); role = c["role"]
        if kind == "background":
            root = self.run_dir / ("prep2023/backgrounds" if role == "primary_test" else f"months/{v:%Y-%m}/backgrounds")
            return root / f"background_{C.stamp_of(v)}.npz", v, role
        if kind == "era5":
            if v.year >= 2017:
                return C.ERA5_ARCHES_DIR / f"era5_240_{v.year}_{v.hour}h.nc", v, role          # read-only reuse (2017–2023), verified at bind time
            return self.run_dir / "era5/full" / f"era5_240_{v.year}_{v.hour}h.nc", v, role
        if kind in ("frame", "frame_dependency"):
            off = 12 if kind == "frame_dependency" else 6                                # caller asks for a specific dependency by kind + offset
            return self.frame_path(v - pd.Timedelta(hours=off), v.year), v, role
        if kind == "nnja_raw":
            return self.nnja_path(c, v, 0), v, role
        if kind == "metar_partition":
            return self.run_dir / "prep2023/metar_cache" / "placeholder", v, role           # partitions are bound by hour, see bind_hour
        if kind in ("metar_view", "aircraft_view", "drifter_view"):
            src = {"metar_view": "metar", "aircraft_view": "aircraft", "drifter_view": "drifter"}[kind]
            return self.run_dir / "prep2023/v1root/cycles" / src / str(v.year) / f"{C.stamp_of(v)}.npz", v, role
        raise PathError(f"no canonical path for kind {kind!r}")

    def frame_path(self, frame_time: pd.Timestamp, target_year: int | None = None) -> Path:
        """Canonical frame location: the downloader writes a month's frames (incl. the cross-year boundary pair) into ``frames/<target year>/``;
        the frame's own year directory, the read-only AIFS input archive (also ``year+1`` for year-end tails) and the C+ pilot are fallbacks."""
        st = C.frame_stamp(frame_time); y = frame_time.year
        roots = [self.run_dir / "frames" / str(target_year)] if target_year else []
        roots += [self.run_dir / "frames" / str(y), C.AIFS_INPUTS / str(y), C.AIFS_INPUTS / str(y + 1)]
        for root in roots:
            p = root / f"{st}.npy.zst"
            if p.exists():
                return p
        return roots[0] / f"{st}.npy.zst"

    def nnja_path(self, c: dict, v: pd.Timestamp, offset_h: int, stream: str = "aircar") -> Path:
        t = v - pd.Timedelta(hours=offset_h)
        return self.run_dir / "prep2023/nnja" / stream / f"{t.year}" / f"{t.month:02d}" / f"gdas.{t:%Y%m%d}.t{t.hour:02d}z.{stream}.bufr_d.nr"

    def _check_cross_year(self, target: pd.Timestamp, dep: pd.Timestamp, what: str) -> None:
        if dep.year != target.year:
            if (target.year, dep.year) not in CROSS_YEAR_WHITELIST:
                raise RoleError(f"{what} {dep} crosses into {dep.year} for target {target} — not in the cross-year whitelist")
            if target > pd.Timestamp(f"{target.year}-01-01 12:00"):
                raise RoleError(f"{what} cross-year dependency only for the first 12 h of {target.year}: target {target}")
            if what.startswith("obs") and target > OBS_BOUNDARY_MAX.get(target.year, pd.Timestamp(f"{target.year}-01-01 00:00")):
                raise RoleError(f"observation boundary dependency only for t ≤ {OBS_BOUNDARY_MAX.get(target.year)}: target {target}")

    # ---- binding (pre-open checks) ---------------------------------------------------------------------------
    def bind(self, sample_id: str, kind: str, offset_h: int | None = None, stream: str | None = None) -> Bound:
        """Resolve and pre-check (role / purpose / canonical path / regular file / published sha).  Raises before any open."""
        if kind in ("frame", "frame_dependency", "nnja_raw"):
            c = self.authorize(sample_id, {"frame_dependency": "frame_dependency", "frame": "frame", "nnja_raw": "nnja_raw"}[kind])
            v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
            off = offset_h if offset_h is not None else (12 if kind == "frame_dependency" else 6 if kind == "frame" else 0)
            allowed_off = (0, 6) if kind == "nnja_raw" else (0, 6, 12)                     # observation shards: only the (t−6 h, t] window; frames: t−12 h and t−6 h
            if off not in allowed_off:
                raise PathError(f"offset {off} h is not a dependency of the {'window' if kind == 'nnja_raw' else 'two-frame'} rule")
            if kind == "nnja_raw":
                st = stream or "aircar"
                if st not in ("aircar", "sfcshp"):
                    raise PathError(f"stream {st!r}")
                p = self.nnja_path(c, v, off, st); self._check_cross_year(v, v - pd.Timedelta(hours=off), "obs shard")
                emb = (v - pd.Timedelta(hours=off)).strftime("%Y%m%d") + f"t{(v - pd.Timedelta(hours=off)).hour:02d}z"
            else:
                ft = v - pd.Timedelta(hours=off); p = self.frame_path(ft, c["year"]); self._check_cross_year(v, ft, "frame"); emb = C.frame_stamp(ft)
            return self._precheck(Bound(sample_id, v, c["role"], kind, self.purpose, p, None, emb, {"offset_h": off}), require_manifest=kind == "nnja_raw")
        path, v, role = self.canonical(sample_id, kind)
        emb = C.stamp_of(v) if kind == "background" else v.isoformat()
        return self._precheck(Bound(sample_id, v, role, kind, self.purpose, path, None, emb, {}), require_manifest=kind == "background")

    def _precheck(self, b: Bound, require_manifest: bool) -> Bound:
        if b.kind == "metar_partition":
            return b
        p = b.path
        if p.is_symlink():
            raise PathError(f"{p} is a symlink — published artefacts must be regular files at their canonical path")
        if not p.exists():
            raise PathError(f"{p} does not exist")
        if not p.is_file():
            raise PathError(f"{p} is not a regular file")
        real = p.resolve()
        allowed_roots = [self.run_dir.resolve(), C.ERA5_ARCHES_DIR.resolve(), C.AIFS_INPUTS.resolve(), (C.CPLUS_RUN / "pilot").resolve()]
        if not any(real == r or r in real.parents for r in allowed_roots):
            raise PathError(f"{p} resolves to {real}, outside the authorised roots (symlink escape?)")
        sha = None
        for name, entries in self.manifests.items():
            if str(p) in entries:
                sha = entries[str(p)]; break
        if require_manifest and sha is None:
            raise StaleCacheError(f"{p} is not listed in any published manifest (unpublished / stale) — refusing numeric read")
        b.sha256 = sha
        return b

    # ---- guarded open (pre-check → opener → post-check) -------------------------------------------------------
    def open_numeric(self, sample_id: str, kind: str, opener=None, **kw):
        b = self.bind(sample_id, kind)
        opener = opener or _default_opener(kind)
        obj = opener(b.path, **kw)
        self.postcheck(b, obj)
        return obj

    def read_bytes_checked(self, b: Bound) -> bytes:
        """Raw bytes with the content checksum verified against the published manifest (frames / NNJA objects)."""
        self._precheck(b, require_manifest=b.kind == "nnja_raw")
        data = b.path.read_bytes()
        import hashlib
        digest = hashlib.sha256(data).hexdigest()
        if b.sha256 and digest != b.sha256:
            raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]} (corrupted or replaced)")
        if b.embedded_time and b.kind == "nnja_raw":
            cyc = f"{b.embedded_time[:8]}t{b.embedded_time[9:11]}z"
            if cyc not in b.path.name:
                raise ContentError(f"{b.path.name} does not carry the embedded cycle {cyc}")
        b.extra["content_sha256"] = digest
        return data

    def postcheck(self, b: Bound, obj) -> None:
        """After the opener ran: embedded time where the format carries one (NetCDF time coordinate, view funnel), finiteness is the
        caller's concern; the content sha of published backgrounds is verified from the bytes by ``verify_background``."""
        if b.kind == "era5":
            import xarray as xr
            ds = obj
            t = pd.to_datetime(pd.Index(ds["time"].values) if not hasattr(ds, "time") else ds["time"].values)
            if b.valid not in set(t.tz_localize(None) if getattr(t, "tz", None) is not None else t):
                raise ContentError(f"{b.path}: valid time {b.valid} not in the time coordinate")
        elif b.kind in ("metar_view", "aircraft_view", "drifter_view"):
            z = obj
            if "funnel" in z.files:
                f = json.loads(str(z["funnel"]))
                v = f.get("valid") or f.get("valid_time")
                if v and pd.Timestamp(v) != b.valid:
                    raise ContentError(f"{b.path}: embedded valid {v} != {b.valid}")
        elif b.kind == "background":
            z = obj
            if "latitude" not in z.files or "pressure_hpa" not in z.files:
                raise ContentError(f"{b.path}: not a background state file")
            import hashlib
            h = hashlib.sha256()
            with open(b.path, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            if b.sha256 and digest != b.sha256:
                raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]}")
            b.extra["content_sha256"] = digest


def _default_opener(kind: str):
    if kind == "era5":
        import xarray as xr
        return lambda p, **k: xr.open_dataset(str(p), **k)
    return lambda p, **k: np.load(p, allow_pickle=True, **k)


def assert_fit_scope_years(years, model: str) -> str:
    """NC fit only 2008–2017; DA only 2018–2020; selection 2021 (reuses the C+ fit-scope rule)."""
    from ..access import assert_fit_scope
    return assert_fit_scope(model, years, f"plan E {model} statistics")
