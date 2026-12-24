"""R1b · B1 — the signed read gate of this round (plan §2.1).  Independent of the old ``ResearchBinding`` (whose ``research_da`` has no
numeric permission and whose whitelist / signature code is untouched): new purposes, new kinds, the V1.0.1 authoritative published
pieces for the 2018–2021 backgrounds / targets / three-source views.

A caller gives a *sample id* and an *artefact kind* — never a date, never a path.  Resolution order (every refusal precedes the next
step; the opener is never reached on a refusal):

  sealed-year gate from the id string alone (2022 / 2023 / 2024+ → ``SealedYearError``)
  → purpose (unknown / old / out-of-scope → ``PurposeError`` / ``RoleError``) → kind whitelist (``RoleError``)
  → trusted calendar role and year (2008–2017 / wrong role → ``RoleError``) → canonical path → published sha (missing → ``StaleCacheError``)
  → pre-open checks (purpose / role / canonical path / regular file / realpath under the authorised roots / symlink escape)
  → guarded open → post-check (content sha, embedded time / signature / window / latency of the view).

Purposes (plan §1.2 / §2.1):

  r1b_fit            da_train 2018–2020: ``background`` + ``era5`` + ``metar_view`` + ``aircraft_view`` + ``drifter_view`` (training; held-out
                     METAR records are never returned — the view is filtered to context role at construction)
  r1b_eval_context   validation 2021: the same five kinds, eval-only (never in an optimiser, never fitted)
  r1b_eval_heldout   validation 2021: ``metar_view`` only, restricted to the held-out station records; scoring processes only
  r1b_metadata       signed calendar rows and published JSON / CSV / logs only — no numeric kind exists

Side records (metadata only): the V1.0.1 assembled-background manifest (sha per file), the ERA5 shard sha ledger (2021 entries reused
read-only from the R0 / R1a.4 verification; 2018–2020 recorded once here from the permitted non-sealed shards and cross-checked against
the published availability table), the three per-source view manifests (sha + archive status per cycle; 2022 entries are never opened).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common as R
from . import common as X
from ..binding import SealedYearError, PurposeError, EvalOnlyError, sealed_gate, year_of, calendar_signature, V1Manifest, Era5ShardShas, Bound, BindingError, RoleError, PathError, StaleCacheError, ContentError
from ...dataset_v2.plan_e import common as C
from ...dataset_v2 import access as A
from ...dataset_v1 import common as V1C

NUMERIC_SUFFIXES = (".npz", ".nc", ".npy", ".zst", ".parquet", ".bufr_d.nr")
METADATA_SUFFIXES = (".json", ".jsonl", ".csv", ".txt", ".sha256", ".md", ".log", ".xml")
VIEW_OF_SOURCE = {"metar": "metar_view", "aircraft": "aircraft_view", "drifter": "drifter_view"}
SOURCE_OF_VIEW = {v: k for k, v in VIEW_OF_SOURCE.items()}

R1B_PURPOSES = {
    "r1b_fit":          {"roles": {"da_train"}, "years": {2018, 2019, 2020}, "kinds": ("background", "era5", "metar_view", "aircraft_view", "drifter_view"), "eval_only": False,
                         "note": "U-branch training: same-cycle background, ERA5 target, three-source context views (held-out METAR never returned)"},
    "r1b_eval_context": {"roles": {"validation"}, "years": {2021}, "kinds": ("background", "era5", "metar_view", "aircraft_view", "drifter_view"), "eval_only": True,
                         "note": "2021 development validation: selection / evaluation only; never fitted, never in an optimiser"},
    "r1b_eval_heldout": {"roles": {"validation"}, "years": {2021}, "kinds": ("metar_view",), "eval_only": True, "heldout_only": True,
                         "note": "2021 held-out METAR station records: independent scoring process only (B4); never in a model forward, standardisation, checkpoint selection or cache"},
    "r1b_metadata":     {"roles": {"nc_train", "da_train", "validation", "historical", "primary_test"}, "years": set(range(2008, 2024)), "kinds": (), "eval_only": True,
                         "note": "signed calendar + published JSON / CSV / logs; no numeric kind"},
}
REFUSED_OLD_PURPOSES = ("research_nc_fit", "research_nc_val", "research_r0_native", "research_metadata", "research_da", "nc_fit", "loader_nc", "nc_prep", "replay_2019",
                        "calibration_2019", "prep2023", "loader_test", "metadata")
NC_YEARS = frozenset(range(2008, 2018)); DA_YEARS = frozenset({2018, 2019, 2020}); VAL_YEAR = 2021


# ---------------------------------------------------------------------------------------------- side record: the three per-source view manifests
def view_path(v1_root: Path, source: str, valid) -> Path:
    """Canonical V1.0.1 view path relative to the V1 root (``cycles/<source>/<YYYY>/<YYYYMMDDTHH>.npz``)."""
    v = pd.Timestamp(valid); return Path(v1_root) / "cycles" / source / f"{v.year}" / (v.strftime("%Y%m%dT%H") + ".npz")


class ViewManifest:
    """V1.0.1 per-cycle view manifests (metadata only): sha256 + archive status of every 2018–2021 view file per source, the view
    rule signatures cross-checked against the frozen V1.0.1 signatures.  2022 entries are read as metadata and never opened."""

    def __init__(self, v1_root: Path | None = None, freeze: Path | None = None, freeze_doc: dict | None = None, expected_n: int = 5844):
        root = Path(v1_root) if v1_root else V1C.OUT; self.expected_n = int(expected_n)
        self.root = root; self.freeze_path = Path(freeze) if freeze else (R.ROOT / "outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json")
        self.freeze = freeze_doc if freeze_doc is not None else json.loads(self.freeze_path.read_text())
        if self.freeze.get("status") != "FROZEN" or self.freeze.get("version") != "v1.0.1":
            raise ContentError("V1.0.1 freeze manifest is not FROZEN v1.0.1")
        self.freeze_sha256 = R.sha256_file(self.freeze_path) if freeze is None and self.freeze_path.exists() else None
        sig = self.freeze["signatures"]
        self.signatures = {"metar": sig["metar_view"], "aircraft": sig["aircraft_view"], "drifter": sig["drifter_view"]}
        self.files: dict[str, dict] = {}            # source → {sample_id: {"path", "sha256", "status", ...}}
        self.manifest_sha256: dict[str, str] = {}
        self._load_metar(root / "cycles/metar/manifest.json"); self._load_funnel("aircraft", root / "cycles/aircraft/funnel.csv", root / "cycles/aircraft/manifest.json")
        self._load_funnel("drifter", root / "cycles/drifter/funnel.csv", root / "cycles/drifter/manifest.json")
        for s in ("metar", "aircraft", "drifter"):
            n_18_21 = sum(1 for sid in self.files[s] if 2018 <= year_of(sid) <= 2021)
            if n_18_21 != self.expected_n:
                raise ContentError(f"{s}: {n_18_21} published 2018–2021 views, expected {self.expected_n:,}")

    def _load_metar(self, path: Path):
        man = json.loads(path.read_text()); self.manifest_sha256["metar"] = R.sha256_file(path)
        if man.get("signature") != self.signatures["metar"] or man.get("schema") != "dataset_v1.metar_cycle/1" or int(man.get("window_h", 0)) != 6 or int(man.get("latency_min", 0)) != 30:
            raise ContentError("METAR view manifest signature / schema / window / latency differ from the V1.0.1 freeze")
        self.metar_stations = man.get("stations"); self.alias_excluded = sorted(man.get("alias_excluded_from_input", []))
        d = {}
        for r in man["cycles_detail"]:
            sid = pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"); y = year_of(sid)
            if y is None or y < 2018 or y > 2022 or sid in d:
                raise ContentError(f"METAR manifest entry {r['valid']} outside 2018–2022 or duplicated")
            d[sid] = {"path": view_path(self.root, "metar", pd.Timestamp(r["valid"])), "sha256": r.get("sha256"), "status": r.get("status", "ok"), "n_records": r.get("n_records"), "n_context_input": r.get("n_context_input"),
                      "n_heldout": r.get("n_heldout"), "n_tokens_context_latest": r.get("n_tokens_context_latest"), "bytes": r.get("bytes")}
        self.files["metar"] = d

    def _load_funnel(self, source: str, csv: Path, man_path: Path):
        man = json.loads(man_path.read_text()); self.manifest_sha256[source] = R.sha256_file(man_path)
        if man.get("signature") != self.signatures[source] or man.get("schema") != "dataset_v1.cycle_view/2":
            raise ContentError(f"{source} view manifest signature / schema differ from the V1.0.1 freeze")
        p = man.get("params", {})
        if int(p.get("window_h", 0)) != 6 or p.get("lower_bound") != "open" or p.get("upper_bound") != "closed" or int(p.get("latency_min", 0)) != 30:
            raise ContentError(f"{source} view rule params differ from the V1.0.1 freeze (window / bounds / latency)")
        self.rule_params = self.rule_params if hasattr(self, "rule_params") else {}
        self.rule_params[source] = p
        df = pd.read_csv(csv); self.funnel_sha256 = {**getattr(self, "funnel_sha256", {}), source: R.sha256_file(csv)}
        d = {}
        for _, r in df.iterrows():
            sid = pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"); y = year_of(sid)
            if y is None or y < 2018 or y > 2022 or sid in d:
                raise ContentError(f"{source} funnel entry {r['valid']} outside 2018–2022 or duplicated")
            if r["status"] not in ("ok", "partial_archive", "archive_missing", "decode_failed", "empty"):
                raise ContentError(f"{source} {sid}: unknown archive status {r['status']!r}")
            d[sid] = {"path": view_path(self.root, source, pd.Timestamp(r["valid"])), "sha256": r.get("sha256"), "status": r["status"], "n_tokens": r.get("n_tokens"), "bytes": r.get("bytes"),
                      "n_raw_rows": r.get("n_raw_rows"), "n_platforms": r.get("n_platforms")}
        self.files[source] = d

    def entry(self, source: str, sid: str) -> dict:
        e = self.files[source].get(sid)
        if e is None:
            raise PathError(f"{sid} has no published {source} view")
        return e

    def describe(self) -> dict:
        out = {"freeze": str(self.freeze_path), "freeze_sha256": self.freeze_sha256, "signatures": self.signatures, "manifest_sha256": self.manifest_sha256, "funnel_csv_sha256": self.funnel_sha256,
               "alias_excluded": self.alias_excluded, "metar_stations": self.metar_stations, "rule_params": self.rule_params}
        for s in ("metar", "aircraft", "drifter"):
            rows = {sid: e for sid, e in self.files[s].items() if 2018 <= year_of(sid) <= 2021}
            out[s] = {"n_2018_2021": len(rows), "status_counts_2018_2021": {k: int(v) for k, v in pd.Series([e["status"] for e in rows.values()]).value_counts().items()},
                      "status_2021": {k: int(v) for k, v in pd.Series([e["status"] for sid, e in rows.items() if year_of(sid) == 2021]).value_counts().items()},
                      "missing_sha_2018_2021": [sid for sid, e in rows.items() if not e.get("sha256")]}
        return out


# ---------------------------------------------------------------------------------------------- the binding
class R1bBinding:
    """Purpose-gated read entry of R1b.  ``calendar``, ``era5_dir``, ``v1_manifest``, ``era5_shas``, ``views`` are injectable for the
    synthetic tests; the defaults are the frozen D5 calendar, the WB2 1.5° shards, the V1.0.1 assembled manifest and the V1.0.1 views."""

    def __init__(self, purpose: str, calendar: dict | None = None, era5_dir: Path | None = None, v1_manifest="auto", era5_shas: Era5ShardShas | None = None,
                 views: ViewManifest | None | object = "auto", authorised_roots: list[Path] | None = None):
        if purpose not in R1B_PURPOSES:
            if purpose in REFUSED_OLD_PURPOSES:
                raise PurposeError(f"purpose {purpose!r} is an old / non-R1b purpose — not authorised in this round (refused before any calendar / path / IO)")
            raise PurposeError(f"unknown purpose {purpose!r} (known: {sorted(R1B_PURPOSES)})")
        self.purpose = purpose; self.spec = R1B_PURPOSES[purpose]; self.kinds = frozenset(self.spec["kinds"]); self.eval_only = bool(self.spec["eval_only"]); self.heldout_only = bool(self.spec.get("heldout_only", False))
        self.calendar = calendar or C.active_calendar()
        if calendar_signature(self.calendar) != self.calendar.get("signature"):
            raise A.AccessError("active calendar signature mismatch (stored != recomputed) — tampered / edited calendar; refusing")
        self.by_id = {c["sample_id"]: c for c in self.calendar["cycles"]}
        self.era5_dir = Path(era5_dir) if era5_dir else C.ERA5_ARCHES_DIR
        self._v1 = None if v1_manifest is None else (V1Manifest() if v1_manifest == "auto" else v1_manifest)
        if era5_shas is not None:
            self._era5_shas = era5_shas
        else:
            lp = era5_ledger_path()
            if lp is None:
                raise RuntimeError("a numeric R1b purpose needs the R1b run id (OFFGRID_DA_R1B_RUN_ID): the ERA5 shard ledger is written to the R1b run dir, never to a read-only root")
            self._era5_shas = Era5ShardShas(research_ledger=lp, d5_sha_path=C.RUN_DIR / "era5/sha.json")
        self._views = None if views is None else (ViewManifest() if views == "auto" else views)
        self.authorised_roots = [Path(p).resolve() for p in authorised_roots] if authorised_roots else None
        self.audit: list[dict] = []
        self.opener_calls: list[str] = []

    # ---- helpers --------------------------------------------------------------------------------------------
    def _note(self, sid, kind, decision):
        self.audit.append({"purpose": self.purpose, "sample_id": sid, "kind": kind, "decision": decision, "at": R.timestamp()})

    def roots(self) -> list[Path]:
        if self.authorised_roots is not None:
            return self.authorised_roots
        out = [self.era5_dir.resolve(), V1C.OUT.resolve(), C.RUN_DIR.resolve()]
        if self._v1 is not None:
            out.append(self._v1.root.resolve())
        return out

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
            self._note(sample_id, kind, f"RoleError: kind {kind!r} not permitted"); raise RoleError(f"[{self.purpose}] artefact kind {kind!r} is not permitted (permitted: {sorted(self.kinds) or 'none'})")
        c = self.cycle(sample_id)
        if c["role"] not in self.spec["roles"]:
            self._note(sample_id, kind, f"RoleError: role {c['role']}"); raise RoleError(f"[{self.purpose}] sample {sample_id} has role {c['role']} — not authorised (roles: {sorted(self.spec['roles'])})")
        if int(c["year"]) not in self.spec["years"]:
            self._note(sample_id, kind, f"RoleError: year {c['year']}"); raise RoleError(f"[{self.purpose}] year {c['year']} of {sample_id} is outside the authorised years {sorted(self.spec['years'])}")
        self._note(sample_id, kind, f"authorised role={c['role']}")
        return c

    def canonical(self, sample_id: str, kind: str) -> tuple[Path, pd.Timestamp, str, dict]:
        c = self.authorize(sample_id, kind); v = pd.Timestamp(c["valid_utc"].replace("Z", "")); role = c["role"]; info: dict = {"embedded": C.stamp_of(v)}
        if kind == "background":
            if self._v1 is None:
                raise BindingError("no V1.0.1 assembled manifest bound")
            e = self._v1.entry(sample_id); p = self._v1.root / e["file"]
            if e["file"] != f"background_{C.stamp_of(v)}.npz":
                raise ContentError(f"V1 manifest file {e['file']} does not match the valid time of {sample_id}")
            if e.get("device") != "aifs":
                raise ContentError(f"V1 manifest entry {sample_id} is not the AIFS-single-1.1 background (device {e.get('device')!r})")
            info.update({"manifest_sha256": e["sha256"], "init_utc": e.get("init_utc")}); return p, v, role, info
        if kind == "era5":
            return self.era5_dir / f"era5_240_{v.year}_{v.hour}h.nc", v, role, info
        if kind in SOURCE_OF_VIEW:
            src = SOURCE_OF_VIEW[kind]
            if self._views is None:
                raise BindingError("no V1.0.1 view manifest bound")
            e = self._views.entry(src, sample_id)
            if e["path"] != view_path(self._views.root, src, v):
                raise ContentError(f"{src} manifest path {e['path']} is not the canonical path of {sample_id}")
            info.update({"view_status": e["status"], "manifest_sha256": self._views.manifest_sha256[src]}); return e["path"], v, role, info
        raise PathError(f"no canonical path for kind {kind!r} under {self.purpose}")

    def _precheck(self, b: Bound, require_sha: bool = True) -> Bound:
        if b.purpose != self.purpose or b.kind not in self.kinds:
            raise RoleError(f"Bound {b.sample_id}/{b.kind} was issued for purpose {b.purpose!r} — dead under {self.purpose!r}")
        c = self.authorize(b.sample_id, b.kind)
        if b.role != c["role"]:
            raise RoleError(f"Bound {b.sample_id} carries role {b.role!r} but the calendar says {c['role']!r} — forged")
        canon, _, _, _ = self.canonical(b.sample_id, b.kind)
        if b.path != canon:
            raise PathError(f"Bound {b.sample_id}/{b.kind} names {b.path} but the canonical path is {canon} — forged / stale")
        p = b.path
        if p.is_symlink():
            raise PathError(f"{p} is a symlink — published artefacts must be regular files at their canonical path")
        if not p.exists():
            raise PathError(f"{p} does not exist")
        if not p.is_file():
            raise PathError(f"{p} is not a regular file")
        real = p.resolve()
        if not any(real == r or r in real.parents for r in self.roots()):
            raise PathError(f"{p} resolves to {real}, outside the authorised roots (symlink escape?)")
        if require_sha and not b.sha256:
            raise StaleCacheError(f"{p} has no published sha (unpublished / stale) — refusing numeric read")
        return b

    def bind(self, sample_id: str, kind: str) -> Bound:
        """Resolve + pre-check; raises before any open.  ``Bound.sha256`` is the *published* sha the content must match."""
        p, v, role, info = self.canonical(sample_id, kind)
        sha = info.get("manifest_sha256") if kind == "background" else None
        if kind == "era5":
            sha = self._era5_shas.recorded(p) or self._era5_shas.local.get(str(p), {}).get("sha256")       # 2018–2021: None until the first guarded open records it (plan §2.1)
        if kind in SOURCE_OF_VIEW:
            sha = self._views.entry(SOURCE_OF_VIEW[kind], sample_id).get("sha256")
        b = Bound(sample_id, v, role, kind, self.purpose, p, sha, info.get("embedded"), info)
        return self._precheck(b, require_sha=kind in ("background", "metar_view", "aircraft_view", "drifter_view"))

    def _view_still_published(self, b: Bound) -> None:
        """A held Bound is dead once the view manifest no longer lists the artefact with the same sha (stale cache)."""
        e = self._views.entry(SOURCE_OF_VIEW[b.kind], b.sample_id)
        if e["path"] != b.path or e.get("sha256") != b.sha256:
            raise StaleCacheError(f"{b.path} is no longer published with sha {str(b.sha256)[:16]} — held Bound is stale")

    # ---- guarded open -----------------------------------------------------------------------------------------
    def open_numeric(self, sample_id: str, kind: str, opener=None, **kw):
        b = self.bind(sample_id, kind)
        sealed_gate(b); self.authorize(sample_id, kind)                                     # re-check right before the opener
        opener = opener or _default_opener(kind)
        self.opener_calls.append(str(b.path)); t0 = time.time()
        obj = opener(b.path, **kw)
        self.postcheck(b, obj)
        b.extra["open_seconds"] = round(time.time() - t0, 4)
        return obj

    def read_bytes_checked(self, b: Bound) -> bytes:
        sealed_gate(b); self._precheck(b, require_sha=True)
        if b.kind in SOURCE_OF_VIEW:
            self._view_still_published(b)
        data = b.path.read_bytes(); digest = hashlib.sha256(data).hexdigest()
        if b.sha256 and digest != b.sha256:
            raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]} (corrupted or replaced)")
        b.extra["content_sha256"] = digest
        return data

    def postcheck(self, b: Bound, obj) -> None:
        """Content sha against the published sha (every background / view, every open); embedded valid time; view rule signature,
        window and latency; ERA5 time coordinate + shard hash verified once per run (stat-bound)."""
        if b.kind == "era5":
            ds = obj; t = pd.to_datetime(pd.Index(ds["time"].values) if not hasattr(ds, "time") else ds["time"].values)
            if b.valid not in set(t.tz_localize(None) if getattr(t, "tz", None) is not None else t):
                raise ContentError(f"{b.path}: valid time {b.valid} not in the time coordinate")
            rec = self._era5_shas.recorded(b.path)
            if not self._era5_shas.verified_this_process.get(str(b.path)):
                if not self._era5_shas.stat_ok(b.path):
                    self._era5_shas.ensure_verified(b.path, allow_compute=True)                       # permitted non-sealed year: recorded once (plan §2.1)
                else:
                    self._era5_shas.verified_this_process[str(b.path)] = True
            b.sha256 = self._era5_shas.recorded(b.path)
            return
        if b.kind == "background":
            z = obj
            if "latitude" not in z.files or "pressure_hpa" not in z.files:
                raise ContentError(f"{b.path}: not a background state file")
            digest = _file_sha(b.path)
            if b.sha256 and digest != b.sha256:
                raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]}")
            b.extra["content_sha256"] = digest
            if C.stamp_of(b.valid) not in b.path.name:
                raise ContentError(f"{b.path.name} does not carry the valid time {C.stamp_of(b.valid)}")
            return
        if b.kind in SOURCE_OF_VIEW:
            z = obj; src = SOURCE_OF_VIEW[b.kind]
            digest = _file_sha(b.path)
            if b.sha256 and digest != b.sha256:
                raise ContentError(f"{b.path}: content sha {digest[:16]} != published {b.sha256[:16]}")
            b.extra["content_sha256"] = digest
            vt = str(z["valid_time"])
            if pd.Timestamp(vt).strftime("%Y%m%dT%H") != C.stamp_of(b.valid):
                raise ContentError(f"{b.path}: embedded valid time {vt} != calendar {b.valid}")
            if src == "metar":
                if int(z["window_h"]) != 6 or int(z["latency_cutoff_min"]) != 30:
                    raise ContentError(f"{b.path}: METAR view window / latency differ from the frozen rule")
            else:
                if str(z["signature"]) != self._views.signatures[src]:
                    raise ContentError(f"{b.path}: embedded view signature {str(z['signature'])[:16]} != V1.0.1 {self._views.signatures[src][:16]}")
                if int(z["window_h"]) != 6:
                    raise ContentError(f"{b.path}: view window differs from the frozen rule")
                if "lat" in z.files:                                                     # a real view carries the full rule; a gap file carries only status + funnel
                    if str(z["lower_bound"]) != "open" or int(z["latency_min"]) != 30:
                        raise ContentError(f"{b.path}: view rule (lower bound / latency) differs from the frozen rule")
                else:
                    st = str(z["status"]) if "status" in z.files else None
                    if st not in ("partial_archive", "archive_missing", "decode_failed", "empty"):
                        raise ContentError(f"{b.path}: gap view with unknown status {st!r}")
                    if st != b.extra.get("view_status"):
                        raise ContentError(f"{b.path}: gap status {st!r} differs from the published manifest {b.extra.get('view_status')!r}")
            return
        raise PathError(f"no postcheck for kind {b.kind!r}")

    # ---- metadata purpose ------------------------------------------------------------------------------------
    def calendar_rows(self, role: str | None = None, year: int | None = None) -> list[dict]:
        if self.purpose != "r1b_metadata":
            raise RoleError(f"calendar_rows is a metadata-purpose method, not {self.purpose}")
        return [c for c in self.calendar["cycles"] if (role is None or c["role"] == role) and (year is None or c["year"] == year)]

    def published_metadata(self, path) -> Path:
        """A published JSON / CSV / log under the D5 root, the V1 root, the research run dirs or the repo docs — never a numeric suffix."""
        if self.purpose != "r1b_metadata":
            raise RoleError(f"published_metadata is a metadata-purpose method, not {self.purpose}")
        p = Path(path)
        if p.suffix in NUMERIC_SUFFIXES or p.name.endswith(NUMERIC_SUFFIXES):
            raise RoleError(f"{p} is a numeric artefact — the metadata purpose grants no numeric read")
        real = p.resolve()
        roots = [C.RUN_DIR.resolve(), V1C.OUT.resolve(), R.RUN_DIR.resolve(), X.HDD_RESEARCH_ROOT.resolve(), X.PREVIOUS_RUN_DIR.resolve(), R.ROOT.resolve()]
        if not p.exists() or not any(real == r or r in real.parents for r in roots):
            raise PathError(f"{p} missing or outside the authorised roots")
        return p


# ---------------------------------------------------------------------------------------------- batch-level guards
def assert_train_batch(items: list[dict], binding: R1bBinding | None = None) -> None:
    """Every item of a training batch must be an authorised ``r1b_fit`` da_train cycle that is not eval-only; validation / held-out /
    mislabelled items are refused before any optimizer step."""
    b = binding or R1bBinding("r1b_fit")
    if b.purpose != "r1b_fit" or b.eval_only:
        raise EvalOnlyError(f"training batches require the r1b_fit binding, not {b.purpose!r}")
    for it in items:
        sid = it.get("sample_id")
        if it.get("eval_only") or it.get("role") != "da_train" or (it.get("purpose") or "r1b_fit") != "r1b_fit":
            raise EvalOnlyError(f"item {sid} is eval-only / role {it.get('role')} / purpose {it.get('purpose')} — refused in a training batch")
        if it.get("heldout") is not None:
            raise EvalOnlyError(f"item {sid} carries held-out records — refused in a training batch")
        try:
            c = b.authorize(sid, "background")
        except SealedYearError:
            raise
        except RoleError as e:
            raise EvalOnlyError(f"item {sid} is not an authorised training cycle: {e}") from e
        if c["role"] != "da_train" or int(c["year"]) not in DA_YEARS:
            raise EvalOnlyError(f"item {sid} has role {c['role']} year {c['year']} — refused in a training batch")


def assert_eval_batch(items: list[dict], binding: R1bBinding) -> None:
    """Evaluation batches: 2021 validation, eval-only, no held-out block inside a context batch."""
    if binding.purpose not in ("r1b_eval_context", "r1b_fit"):
        raise EvalOnlyError(f"evaluation requires the r1b_eval_context (or fit-side diagnostics) binding, not {binding.purpose!r}")
    for it in items:
        sid = it.get("sample_id")
        if binding.purpose == "r1b_eval_context" and not it.get("eval_only"):
            raise EvalOnlyError(f"item {sid}: validation item without the eval-only flag")
        if it.get("heldout") is not None:
            raise EvalOnlyError(f"item {sid} carries held-out records — refused in a context / model batch")
        binding.authorize(sid, "background")


def _file_sha(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _default_opener(kind: str):
    if kind == "era5":
        import xarray as xr
        return lambda p, **k: xr.open_dataset(str(p), **k)
    return lambda p, **k: np.load(p, allow_pickle=False, **k)


def era5_ledger_path() -> Path | None:
    """The ERA5 shard-sha ledger lives in the R1b run dir (never in the old R0 / R1a roots, which are read-only).  Without a run id
    (metadata-only audits / tests) nothing numeric is opened, so no ledger path is needed."""
    return (X.RUN_DIR / "b1/era5_shard_shas.json") if X.RUN_DIR is not None else None
