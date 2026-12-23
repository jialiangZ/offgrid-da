"""R0.1 — ``ResearchBinding``: the only new numeric read entry of Research V2 (plan §3), built on top of the untouched D5 pipeline.

A caller gives a *sample id* and an *artefact kind* — never a date, never a path.  Resolution: sealed-year gate from the id string
(2022 / 2023 / 2024+ are refused **before** any calendar lookup, path resolution or IO) → purpose / kind whitelist → trusted (signed)
calendar role and year → the exact cycle whitelist where the plan fixes one → canonical path → published sha → pre-open checks →
guarded open → post-check (content sha, embedded time).

Purposes (the D5 ``PURPOSES`` whitelist is not modified, nothing is re-signed):

  research_nc_fit     2008–2017 ``background`` + ``era5`` only, through the terminal D5 NC loader binding (``nc_fit``) + the decade statistics
  research_nc_val     2021 ``background`` + ``era5`` only; backgrounds through the V1.0.1 frozen assembled manifest joined 1:1 with the
                      trusted calendar (sha verified per file), ERA5 through the read-only 2017–2023 shards (time coordinate verified);
                      items are eval-only and may never enter an optimiser
  research_r0_native  the eight fixed 2020 cycles of plan §4: input frames t−12 h / t−6 h (sha against the D4.2b forward record),
                      the AIFS checkpoint, the constant forcing, and the published 2020 background for diagnostics; no ERA5, no observation
  research_metadata   signed calendar rows and published JSON / CSV / logs only — no numeric kind exists
  research_da         no numeric permission this round; manifest audit of 2018–2020 only (R1b defines its own loader permit)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as R
from ..dataset_v2.access import AccessError
from ..dataset_v2.plan_e import common as C
from ..dataset_v2.plan_e import binding as D5B

Bound = D5B.Bound
BindingError, RoleError, PathError, StaleCacheError, ContentError = D5B.BindingError, D5B.RoleError, D5B.PathError, D5B.StaleCacheError, D5B.ContentError


class SealedYearError(RoleError):
    """2022 (historical), 2023 (primary_test, SEALED) and 2024+ are refused from the id alone, before any calendar / path / IO."""


class PurposeError(RoleError):
    pass


class EvalOnlyError(PermissionError):
    """A validation (eval-only) sample reached a training path."""


SEALED_YEARS = frozenset({2022, 2023})
FIRST_UNAUTHORISED_YEAR = 2024
NC_YEARS = frozenset(range(2008, 2018)); DA_YEARS = frozenset({2018, 2019, 2020}); VAL_YEAR = 2021
ALL_ROLES = set(C.ROLE_OF_YEAR.values())
R0_CYCLES = tuple(R.R0_TABLE_B)


def calendar_signature(calendar: dict) -> str:
    """Same formula as ``plan_e.common.active_calendar`` (version line + parent signature + sorted rows)."""
    rows = sorted((f"{c['sample_id']}|{c['role']}|{c['aifs_frames'][0]}|{c['aifs_frames'][1]}|{c['receipt_deadline_utc']}" for c in calendar["cycles"]))
    return hashlib.sha256("\n".join([f"{C.PLAN_VERSION}:active", calendar.get("parent_calendar_signature", ""), *rows]).encode()).hexdigest()


def make_active_calendar(cycles: list[dict], parent_signature: str) -> dict:
    """Build a signed active-calendar view (used by ``C.active_calendar`` and by the synthetic tests)."""
    counts: dict[str, int] = {}
    for c in cycles:
        counts[c["role"]] = counts.get(c["role"], 0) + 1
    cal = {"version": f"{C.PLAN_VERSION}.active", "parent_calendar_signature": parent_signature, "n_cycles": len(cycles), "role_counts": counts,
           "per_phase": {str(h): sum(1 for c in cycles if c["hour"] == h) for h in (0, 6, 12, 18)}, "cycles": cycles}
    cal["signature"] = calendar_signature(cal)
    return cal
RESEARCH_PURPOSES = {
    "research_nc_fit":    {"roles": {"nc_train"}, "years": NC_YEARS, "kinds": ("background", "era5"), "d5_purpose": "nc_fit", "note": "decade NC training pairs 2008–2017 only"},
    "research_nc_val":    {"roles": {"validation"}, "years": {VAL_YEAR}, "kinds": ("background", "era5"), "note": "eval-only 2021 pairs; never fitted, never in an optimiser"},
    "research_r0_native": {"roles": {"da_train"}, "years": {2020}, "cycles": frozenset(R0_CYCLES), "kinds": ("frame", "frame_dependency", "aifs_checkpoint", "constants", "background"),
                          "note": "R0.2 native write-back smoke on the eight fixed 2020 cycles; no ERA5 / observation / t+6 reference"},
    "research_metadata":  {"roles": ALL_ROLES, "kinds": (), "note": "signed calendar + published JSON / CSV / logs; no numeric"},
    "research_da":        {"roles": {"da_train"}, "years": DA_YEARS, "kinds": (), "note": "no numeric permission this round; manifest audit only"},
}
NUMERIC_SUFFIXES = (".npz", ".nc", ".npy", ".zst", ".parquet", ".bufr_d.nr")
METADATA_SUFFIXES = (".json", ".jsonl", ".csv", ".txt", ".sha256", ".md", ".log", ".xml")
_ID_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})Z$")


def year_of(sample_id) -> int | None:
    """Year encoded in a well-formed id (no calendar / IO); ``None`` when malformed."""
    m = _ID_RE.match(sample_id) if isinstance(sample_id, str) else None
    return int(m.group(1)) if m else None


def sealed_gate(sample_id) -> None:
    """The one check that precedes everything: 2022 / 2023 / 2024+ are refused from the id string alone."""
    if isinstance(sample_id, Bound):                                     # a held / forged Bound is gated on its own id
        sample_id = sample_id.sample_id
    y = year_of(sample_id)
    if y is not None and (y in SEALED_YEARS or y >= FIRST_UNAUTHORISED_YEAR):
        raise SealedYearError(f"{sample_id}: year {y} is sealed / not authorised in this round (2022 historical, 2023 SEALED, 2024+ absent) — refused before any calendar / path / IO")


# ---------------------------------------------------------------------------------------------- read-only side records (published metadata)
class V1Manifest:
    """V1.0.1 frozen assembled-background manifest (2018–2021, 5,844 cycles): id → file, sha256, init_utc.  Metadata only."""

    def __init__(self, path: Path | None = None):
        p = Path(path or (C.ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json"))
        self.path = p; doc = json.loads(p.read_text())
        self.sha256 = R.sha256_file(p); self.root = p.parent
        self.checkpoint_sha256 = doc.get("checkpoint_sha256"); self.downscale = doc.get("downscale"); self.n = len(doc["samples"])
        self.by_id = {}
        for s in doc["samples"]:
            sid = pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ")
            if sid in self.by_id:
                raise ContentError(f"duplicate cycle {sid} in {p}")
            self.by_id[sid] = s
        self.valid_interval = doc.get("valid_interval"); self.complete = doc.get("complete"); self.channel_names = doc.get("channel_names")
        self.ids_sha256 = hashlib.sha256("\n".join(sorted(self.by_id)).encode()).hexdigest()

    def entry(self, sid: str) -> dict:
        e = self.by_id.get(sid)
        if e is None:
            raise PathError(f"{sid} is not in the V1.0.1 assembled manifest")
        return e


class Era5ShardShas:
    """Recorded sha256 of the WB2 1.5° yearly shards: from the D5 ``era5/sha.json`` where present; for a permitted non-sealed year without a record
    (2021) the hash is computed **once** and recorded in the research ledger (plan §3 "必要时对准许的 2021 非封存文件计算校验哈希").
    A full content hash of a 3.5 GB shard is expensive, so it is verified once per research run and bound to the file's (bytes, mtime_ns):
    later processes re-hash only when the stat changes (stale / replaced shard → ContentError)."""

    def __init__(self, research_ledger: Path | None = None, d5_sha_path: Path | None = None):
        sp = Path(d5_sha_path) if d5_sha_path else (C.RUN_DIR / "era5/sha.json")
        self.d5 = json.loads(sp.read_text()) if sp.exists() else {}
        self.ledger_path = Path(research_ledger or (R.RUN_DIR / "r0/era5_shard_shas.json")); self.local = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}
        self.verified_this_process: dict[str, bool] = {}

    def recorded(self, path: Path) -> str | None:
        k = str(path)
        if k in self.d5 and self.d5[k].get("sha256"):
            return self.d5[k]["sha256"]
        return self.local.get(k, {}).get("sha256")

    def _stat(self, path: Path) -> tuple[int, int]:
        st = Path(path).stat(); return st.st_size, st.st_mtime_ns

    def record(self, path: Path, sha: str, how: str) -> None:
        size, mt = self._stat(path)
        cur = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}        # merge with the file (several instances share the ledger)
        cur[str(path)] = {"sha256": sha, "bytes": size, "mtime_ns": mt, "how": how, "at": R.timestamp()}
        self.local = cur; R.atomic_json(self.ledger_path, self.local); self.verified_this_process[str(path)] = True

    def stat_ok(self, path: Path) -> bool:
        """Cheap check used by worker processes: the shard's (bytes, mtime_ns) equal those bound to the verified hash."""
        rec = self.local.get(str(path))
        if not rec:
            return False
        size, mt = self._stat(path)
        return size == rec.get("bytes") and mt == rec.get("mtime_ns")

    def ensure_verified(self, path: Path, allow_compute: bool = False) -> dict:
        """Full verification (main process, once per run): content sha == recorded sha; the stat is bound so that other processes may skip the hash."""
        path = Path(path); k = str(path)
        if self.verified_this_process.get(k) and self.stat_ok(path):
            return {"path": k, "status": "verified_this_process"}
        rec_sha = self.recorded(path)
        if self.stat_ok(path) and rec_sha and self.local[k].get("sha256") == rec_sha:
            self.verified_this_process[k] = True; return {"path": k, "status": "stat_unchanged_since_verified", "sha256": rec_sha}
        if rec_sha is None and not allow_compute:
            raise StaleCacheError(f"{path}: no recorded sha for this shard and computing one is not authorised here")
        size, mt = self._stat(path); t0 = time.time(); digest = _file_sha(path, chunk=32 << 20, rate_MiB_s=R.BUDGET["hdd_io_MiB_s"] * 0.9); dt = time.time() - t0
        if rec_sha is None:
            self.record(path, digest, "computed once for the permitted non-sealed shard (plan §3)")
            return {"path": k, "status": "computed_and_recorded", "sha256": digest, "bytes": size, "hash_s": round(dt, 1)}
        if digest != rec_sha:
            raise ContentError(f"{path}: content sha {digest[:16]} != recorded {rec_sha[:16]} — shard replaced / corrupted")
        self.record(path, digest, "full content hash verified against the recorded sha (D5 era5/sha.json)")
        return {"path": k, "status": "full_hash_verified", "sha256": digest, "bytes": size, "hash_s": round(dt, 1)}


class D42bRecords:
    """D4.2b forward records of the 32 validation cycles (metadata): frame sha256, weight matrices, environment for exactly the R0 frames."""

    def __init__(self, run_dir: Path | None = None):
        self.run_dir = Path(run_dir or C.RUN_DIR); self._rec: dict[str, dict] = {}

    def record(self, sid: str) -> dict:
        if sid not in self._rec:
            p = self.run_dir / "calibration_2020" / sid / "A" / "A_record.json"
            if not p.exists():
                raise StaleCacheError(f"no D4.2b forward record for {sid}: {p}")
            self._rec[sid] = json.loads(p.read_text())
        return self._rec[sid]

    def frame_sha(self, sid: str, frame_stamp: str) -> str:
        rec = self.record(sid)
        if frame_stamp not in rec["stamps"]:
            raise ContentError(f"{sid}: frame {frame_stamp} not among the recorded stamps {rec['stamps']}")
        return rec["frame_sha256"][rec["stamps"].index(frame_stamp)]


# ---------------------------------------------------------------------------------------------- the binding
class ResearchBinding:
    """Purpose-gated research read entry.  ``run_dir`` (D5 root, read-only) and side records are injectable for the synthetic tests; the
    default is the frozen D5 run root."""

    def __init__(self, purpose: str, calendar: dict | None = None, run_dir: Path | None = None, v1_manifest: V1Manifest | None | object = "auto",
                 era5_shas: Era5ShardShas | None = None, d42b: D42bRecords | None = None, aifs_inputs: Path | None = None, era5_dir: Path | None = None):
        if purpose not in RESEARCH_PURPOSES:
            raise PurposeError(f"unknown research purpose {purpose!r} (known: {sorted(RESEARCH_PURPOSES)})")
        self.purpose = purpose; self.spec = RESEARCH_PURPOSES[purpose]; self.kinds = frozenset(self.spec["kinds"])
        self.calendar = calendar or C.active_calendar()
        if calendar_signature(self.calendar) != self.calendar.get("signature"):
            raise AccessError("active calendar signature mismatch (stored != recomputed) — tampered / edited calendar; refusing")
        self.by_id = {c["sample_id"]: c for c in self.calendar["cycles"]}
        self.run_dir = Path(run_dir) if run_dir else C.RUN_DIR
        self.era5_dir = Path(era5_dir) if era5_dir else C.ERA5_ARCHES_DIR
        self.aifs_inputs = Path(aifs_inputs) if aifs_inputs else C.AIFS_INPUTS
        self._v1 = None if v1_manifest is None else (V1Manifest() if v1_manifest == "auto" else v1_manifest)
        self._era5_shas = era5_shas or Era5ShardShas()
        self._d42b = d42b or D42bRecords(self.run_dir)
        self._nc: D5B.Binding | None = None
        self.manifests_loaded = False; self._manifest_shas: dict[str, str] = {}
        self.audit: list[dict] = []                                      # every authorize decision (for the access-scope evidence)

    # ---- helpers --------------------------------------------------------------------------------------------
    def _note(self, sid, kind, decision):
        self.audit.append({"purpose": self.purpose, "sample_id": sid, "kind": kind, "decision": decision, "at": R.timestamp()})

    def _nc_binding(self) -> D5B.Binding:
        """The untouched D5 ``nc_fit`` binding over the same calendar (its ``run_dir`` is set to this binding's D5 root); its published
        manifests are loaded once (sha per background)."""
        if self._nc is None:
            self._nc = D5B.Binding("nc_fit", self.calendar); self._nc.run_dir = self.run_dir
            self._nc.load_published_manifests(); self.manifests_loaded = True
            self._manifest_shas = {str(self.run_dir / "months" / k / "manifest.json"): R.sha256_file(self.run_dir / "months" / k / "manifest.json")
                                   for k in self._nc.manifests if re.fullmatch(r"\d{4}-\d{2}", k)}   # NC month manifests only (the prep2023 entry is 2023 metadata, never read here)
        return self._nc

    def verify_manifests_unchanged(self) -> list[str]:
        """Periodic contract check (validation points, resume): every published month manifest still has the sha it had when loaded."""
        if self._nc is None:
            return []
        return [p for p, s in self._manifest_shas.items() if not Path(p).exists() or R.sha256_file(p) != s]

    def _month_manifest_still_lists(self, b: Bound) -> None:
        """A held Bound is dead once its month manifest no longer lists the artefact with the same sha (stale cache)."""
        mp = b.path.parent.parent / "manifest.json"
        if mp.exists():
            m = json.loads(mp.read_text()); e = next((s for s in m.get("samples", []) if s.get("file") == b.path.name), None)
            if m.get("status") != "published" or e is None or e.get("sha256") != b.sha256:
                raise StaleCacheError(f"{b.path} is no longer published with sha {str(b.sha256)[:16]} — held Bound is stale")

    # ---- resolution -------------------------------------------------------------------------------------------
    def cycle(self, sample_id: str) -> dict:
        sealed_gate(sample_id)
        if not isinstance(sample_id, str) or "/" in sample_id or ".." in sample_id or sample_id != sample_id.strip() or year_of(sample_id) is None:
            raise PathError(f"malformed sample id {sample_id!r}")
        c = self.by_id.get(sample_id)
        if c is None:
            raise PathError(f"sample {sample_id!r} is not in the active calendar (2008–2023)")
        v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
        if C.sample_id(v) != sample_id or int(c["year"]) != year_of(sample_id) or int(c["hour"]) != v.hour:
            raise PathError(f"forged / inconsistent id {sample_id!r}: calendar row says {c['valid_utc']} year {c['year']}")
        return c

    def authorize(self, sample_id: str, kind: str) -> dict:
        sealed_gate(sample_id)
        if kind not in self.kinds:
            self._note(sample_id, kind, f"RoleError: kind {kind!r} not permitted for {self.purpose}"); raise RoleError(f"[{self.purpose}] artefact kind {kind!r} is not permitted (permitted: {sorted(self.kinds) or 'none'})")
        c = self.cycle(sample_id)
        if c["role"] not in self.spec["roles"]:
            self._note(sample_id, kind, f"RoleError: role {c['role']}"); raise RoleError(f"[{self.purpose}] sample {sample_id} has role {c['role']} — not authorised (roles: {sorted(self.spec['roles'])})")
        if c["year"] not in self.spec["years"]:
            self._note(sample_id, kind, f"RoleError: year {c['year']}"); raise RoleError(f"[{self.purpose}] year {c['year']} of {sample_id} is outside the authorised years {sorted(self.spec['years'])}")
        if "cycles" in self.spec and sample_id not in self.spec["cycles"]:
            self._note(sample_id, kind, "RoleError: cycle not in the fixed whitelist"); raise RoleError(f"[{self.purpose}] {sample_id} is not one of the fixed cycles {sorted(self.spec['cycles'])}")
        self._note(sample_id, kind, f"authorised role={c['role']}")
        return c

    def canonical(self, sample_id: str, kind: str, offset_h: int | None = None) -> tuple[Path, pd.Timestamp, str, dict]:
        c = self.authorize(sample_id, kind); v = pd.Timestamp(c["valid_utc"].replace("Z", "")); role = c["role"]; info: dict = {}
        if kind in ("background", "era5") and self.purpose == "research_nc_fit":
            p, v2, r2 = self._nc_binding().canonical(sample_id, kind); return p, v2, r2, info
        if kind == "background" and self.purpose in ("research_nc_val", "research_r0_native"):
            if self._v1 is None:
                raise BindingError("no V1.0.1 assembled manifest bound")
            e = self._v1.entry(sample_id); p = self._v1.root / e["file"]
            if e["file"] != f"background_{C.stamp_of(v)}.npz":
                raise ContentError(f"V1 manifest file {e['file']} does not match the valid time of {sample_id}")
            info.update({"manifest_sha256": e["sha256"], "init_utc": e.get("init_utc")}); return p, v, role, info
        if kind == "era5" and self.purpose == "research_nc_val":
            return self.era5_dir / f"era5_240_{v.year}_{v.hour}h.nc", v, role, info
        if kind in ("frame", "frame_dependency") and self.purpose == "research_r0_native":
            off = offset_h if offset_h is not None else (12 if kind == "frame_dependency" else 6)
            if off not in (6, 12):
                raise PathError(f"offset {off} h is not a dependency of the two-frame rule")
            ft = v - pd.Timedelta(hours=off); st = C.frame_stamp(ft)
            return self.aifs_inputs / str(ft.year) / f"{st}.npy.zst", v, role, {**info, "offset_h": off, "frame_stamp": st}
        if kind == "constants" and self.purpose == "research_r0_native":
            return self.aifs_inputs / "constants_0p25.npy.zst", v, role, info
        if kind == "aifs_checkpoint" and self.purpose == "research_r0_native":
            return C.AIFS_CKPT, v, role, info
        raise PathError(f"no canonical path for kind {kind!r} under {self.purpose}")

    def _precheck(self, b: Bound, require_sha: bool) -> Bound:
        if b.purpose != self.purpose or b.kind not in self.kinds:
            raise RoleError(f"Bound {b.sample_id}/{b.kind} was issued for purpose {b.purpose!r} — dead under {self.purpose!r}")
        c = self.authorize(b.sample_id, b.kind)                           # re-gate (the Bound may be old / forged)
        if b.role != c["role"]:
            raise RoleError(f"Bound {b.sample_id} carries role {b.role!r} but the calendar says {c['role']!r} — forged")
        canon, _, _, _ = self.canonical(b.sample_id, b.kind, b.extra.get("offset_h"))
        if b.path != canon:
            raise PathError(f"Bound {b.sample_id}/{b.kind} names {b.path} but the canonical path is {canon} — forged / stale")
        p = b.path
        if p.is_symlink() and b.kind != "aifs_checkpoint":                # the model checkpoint is a frozen code-like asset reached through a symlink; data artefacts never are
            raise PathError(f"{p} is a symlink — published artefacts must be regular files at their canonical path")
        if not p.exists():
            raise PathError(f"{p} does not exist")
        if not p.is_file():
            raise PathError(f"{p} is not a regular file")
        real = p.resolve()
        roots = [self.run_dir.resolve(), self.era5_dir.resolve(), self.aifs_inputs.resolve(), C.AIFS_EXP.resolve(), Path(C.AIFS_CKPT).resolve().parent, Path(C.CONSTANTS).resolve().parent]
        if self._v1 is not None:
            roots.append(self._v1.root.resolve())
        if not any(real == r or r in real.parents for r in roots):
            raise PathError(f"{p} resolves to {real}, outside the authorised roots (symlink escape?)")
        if require_sha and not b.sha256:
            raise StaleCacheError(f"{p} has no published sha (unpublished / stale) — refusing numeric read")
        return b

    def bind(self, sample_id: str, kind: str, offset_h: int | None = None) -> Bound:
        """Resolve + pre-check; raises before any open.  ``Bound.sha256`` is the *published* sha the content must match."""
        if self.purpose == "research_nc_fit" and kind in ("background", "era5"):
            sealed_gate(sample_id)
            b = self._nc_binding().bind(sample_id, kind); b.purpose = self.purpose   # the D5 Bound is relabelled as the research purpose (same path / sha checks)
            if kind == "era5":                                            # same-ID year / canonical shard / time / signature checks for the target (plan §3)
                rec = self._era5_shas.recorded(b.path)
                if rec is None:
                    raise StaleCacheError(f"{b.path}: no recorded sha for the NC target shard — refusing (plan: targets are signature-checked)")
                b.sha256 = rec
            self._note(sample_id, kind, "bound via D5 nc_fit"); return b
        p, v, role, info = self.canonical(sample_id, kind, offset_h)
        emb = C.stamp_of(v) if kind == "background" else (info.get("frame_stamp") if kind in ("frame", "frame_dependency") else v.isoformat())
        sha = info.get("manifest_sha256")
        if kind == "era5":
            sha = self._era5_shas.recorded(p)                            # 2021: None until the first guarded open computes+records it (plan §3)
        if kind in ("frame", "frame_dependency"):
            sha = self._d42b.frame_sha(sample_id, info["frame_stamp"])
        if kind == "constants":
            sha = self._constants_sha()
        if kind == "aifs_checkpoint":
            sha = R.FROZEN["aifs_checkpoint_sha256"]
        b = Bound(sample_id, v, role, kind, self.purpose, p, sha, emb, info)
        return self._precheck(b, require_sha=kind in ("background", "frame", "frame_dependency", "constants", "aifs_checkpoint"))   # era5 sha is enforced at postcheck (verified once per run)

    def _constants_sha(self) -> str:
        if not hasattr(self, "_csha"):
            self._csha = R.sha256_file(self.aifs_inputs / "constants_0p25.npy.zst")
        return self._csha

    # ---- guarded open -----------------------------------------------------------------------------------------
    def open_numeric(self, sample_id: str, kind: str, opener=None, offset_h: int | None = None, **kw):
        b = self.bind(sample_id, kind, offset_h)
        sealed_gate(b); self.authorize(sample_id, kind)                   # re-check right before the opener
        opener = opener or _default_opener(kind)
        obj = opener(b.path, **kw)
        self.postcheck(b, obj)
        return obj

    def read_bytes_checked(self, b: Bound) -> bytes:
        sealed_gate(b); self._precheck(b, require_sha=True)
        if b.kind == "background":
            self._month_manifest_still_lists(b)
        data = b.path.read_bytes(); digest = hashlib.sha256(data).hexdigest()
        if b.sha256 and digest != b.sha256:
            raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]} (corrupted or replaced)")
        b.extra["content_sha256"] = digest
        return data

    def postcheck(self, b: Bound, obj) -> None:
        if b.kind == "era5":
            ds = obj; t = pd.to_datetime(pd.Index(ds["time"].values) if not hasattr(ds, "time") else ds["time"].values)
            if b.valid not in set(t.tz_localize(None) if getattr(t, "tz", None) is not None else t):
                raise ContentError(f"{b.path}: valid time {b.valid} not in the time coordinate")
            rec = self._era5_shas.recorded(b.path)
            if rec and not self._era5_shas.verified_this_process.get(str(b.path)):
                if not self._era5_shas.stat_ok(b.path):                 # stat changed since the verified hash (or never verified) → full re-hash
                    self._era5_shas.ensure_verified(b.path, allow_compute=(self.purpose == "research_nc_val"))
                else:
                    self._era5_shas.verified_this_process[str(b.path)] = True
        elif b.kind == "background":
            z = obj
            if "latitude" not in z.files or "pressure_hpa" not in z.files:
                raise ContentError(f"{b.path}: not a background state file")
            digest = _file_sha(b.path)
            if b.sha256 and digest != b.sha256:
                raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]}")
            b.extra["content_sha256"] = digest
            if C.stamp_of(b.valid) not in b.path.name:
                raise ContentError(f"{b.path.name} does not carry the valid time {C.stamp_of(b.valid)}")
        elif b.kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint"):
            digest = b.extra.get("content_sha256") or _file_sha(b.path)
            if b.sha256 and digest != b.sha256:
                raise ContentError(f"{b.path}: content sha {digest[:16]} != recorded {b.sha256[:16]}")
            b.extra["content_sha256"] = digest

    # ---- metadata purpose ------------------------------------------------------------------------------------
    def calendar_rows(self, role: str | None = None, year: int | None = None) -> list[dict]:
        if self.purpose != "research_metadata":
            raise RoleError(f"calendar_rows is a metadata-purpose method, not {self.purpose}")
        return [c for c in self.calendar["cycles"] if (role is None or c["role"] == role) and (year is None or c["year"] == year)]

    def published_metadata(self, path) -> Path:
        """A published JSON / CSV / log under the D5 root, the research run dir or the repo docs — never a numeric suffix."""
        if self.purpose != "research_metadata":
            raise RoleError(f"published_metadata is a metadata-purpose method, not {self.purpose}")
        p = Path(path)
        if p.suffix in NUMERIC_SUFFIXES or p.name.endswith(NUMERIC_SUFFIXES):
            raise RoleError(f"{p} is a numeric artefact — the metadata purpose grants no numeric read")
        real = p.resolve()
        roots = [self.run_dir.resolve(), R.RUN_DIR.resolve(), C.ROOT.resolve()]
        if not p.exists() or not any(real == r or r in real.parents for r in roots):
            raise PathError(f"{p} missing or outside the authorised roots")
        return p

    # ---- DA purpose (no numeric) ---------------------------------------------------------------------------
    def manifest_audit(self, v1: V1Manifest | None = None) -> dict:
        if self.purpose != "research_da":
            raise RoleError(f"manifest_audit is a research_da method, not {self.purpose}")
        v1 = v1 or self._v1 or V1Manifest()
        rows = [c for c in self.calendar["cycles"] if c["role"] == "da_train"]
        missing = [c["sample_id"] for c in rows if c["sample_id"] not in v1.by_id]
        return {"n_da_cycles": len(rows), "v1_manifest": str(v1.path), "v1_manifest_sha256": v1.sha256, "v1_checkpoint_sha256": v1.checkpoint_sha256, "v1_downscale": v1.downscale,
                "missing_in_v1": missing, "covers_all": not missing, "fields_for_future_use": ["sample_id", "valid_utc", "init_utc", "file", "sha256"], "numeric_permission": "none this round"}


# ---------------------------------------------------------------------------------------------- batch-level guard (validation must never reach an optimiser)
def assert_train_batch(items: list[dict], binding: ResearchBinding | None = None) -> None:
    """Every item of a training batch must be an authorised ``research_nc_fit`` cycle; eval-only items are refused before any optimizer step."""
    b = binding or ResearchBinding("research_nc_fit")
    for it in items:
        sid = it.get("sample_id")
        if it.get("eval_only") or it.get("role") not in (None, "nc_train"):
            raise EvalOnlyError(f"item {sid} is eval-only / role {it.get('role')} — refused in a training batch")
        try:
            c = b.authorize(sid, "background")
        except SealedYearError:
            raise
        except RoleError as e:                                          # a non-training cycle relabelled as training → one exception type for the trainer
            raise EvalOnlyError(f"item {sid} is not an authorised training cycle: {e}") from e
        if c["role"] != "nc_train":
            raise EvalOnlyError(f"item {sid} has role {c['role']} — refused in a training batch")


def _file_sha(path, chunk: int = 8 << 20, rate_MiB_s: float | None = None) -> str:
    """sha256 of a file; with ``rate_MiB_s`` the read is paced (shared-HDD constraint, plan §1 ≈ 50 MiB/s)."""
    h = hashlib.sha256(); t0 = time.time(); n = 0
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b); n += len(b)
            if rate_MiB_s:
                ahead = n / 2 ** 20 / rate_MiB_s - (time.time() - t0)
                if ahead > 0.05:
                    time.sleep(ahead)
    return h.hexdigest()


def _default_opener(kind: str):
    if kind == "era5":
        import xarray as xr
        return lambda p, **k: xr.open_dataset(str(p), **k)
    if kind in ("frame", "frame_dependency", "constants"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("zstd_io", C.AIFS_EXP / "zstd_io.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        return lambda p, **k: mod.load_array(p)
    if kind == "aifs_checkpoint":
        return lambda p, **k: p.read_bytes()
    return lambda p, **k: np.load(p, allow_pickle=False, **k)
