"""D1 — versioned split manifest: build, sign, verify, read-only lookup; per-cycle source status is attached by the D2 audit."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .common import atomic_json, read_json, timestamp, git_head, sha256_file, PLAN_SHA, EXP_ID
from .split import (SPLIT_VERSION, ROLE_ORDER, ROLE_OF_YEAR, ROLE_YEARS, YEARS, THEORETICAL_CYCLES, build_calendar, verify_calendar, calendar_signature, Cycle, sample_id, _cycle_from_json)
from .access import AccessError, assert_role_override

CALENDAR_VERSION = f"{SPLIT_VERSION}.calendar"
MANIFEST_VERSION = f"{SPLIT_VERSION}.manifest"

SOURCE_KEYS = ("aifs_input_t-12h", "aifs_input_t-6h", "aifs_background", "era5_1p5", "metar", "aircar", "sfcshp", "static", "aifs_checkpoint")


def build_calendar_document() -> dict:
    cycles = build_calendar()
    ver = verify_calendar(cycles)
    if not ver["ok"]:
        raise ValueError(f"calendar verification failed: {ver['problems']}")
    sig = calendar_signature(cycles)
    doc = {"experiment": EXP_ID, "kind": "split_calendar", "version": CALENDAR_VERSION, "plan": {"path": "docs/DATASET_V2_CPLUS_PLAN.md", "sha": PLAN_SHA},
           "generated": timestamp(), "git_head": git_head(),
           "roles": {r: {"years": list(ROLE_YEARS[r]), "cycles": THEORETICAL_CYCLES[r], "numeric_access_this_round": r in ("nc_train", "da_train", "validation")} for r in ROLE_ORDER},
           "year_of_role": {str(y): r for y, r in ROLE_OF_YEAR.items()},
           "conventions": {"valid_time": "UTC; cycles 00/06/12/18; year = UTC valid-time year; [Jan-1 00Z, next Jan-1 00Z)",
                           "aifs_background": "valid t uses 0.25deg frames t-12h and t-6h, advanced 6h from t-6h; first cycle needs 2007-12-31 12/18 UTC",
                           "observations": "window (t-6h, t] lower open (V1.0.1); receipt <= t+30min (equality allowed); hourly history is context only and may cross 1 January",
                           "forecast": "grouped by initial year; valid time and its role recorded; training/tuning labels must stay in the partition"},
           "verification": ver, "signature": sig, "n_cycles": len(cycles), "cycles": [c.to_json() for c in cycles]}
    return doc


def calendar_rows(doc: dict) -> pd.DataFrame:
    rows = []
    for c in doc["cycles"]:
        r = dict(c); r["aifs_frames"] = ",".join(c["aifs_frames"]); r["obs_window_utc"] = ",".join(c["obs_window_utc"]); r["obs_history_context_utc"] = ",".join(c["obs_history_context_utc"]); r["phase_utc"] = c["hour"]
        rows.append(r)
    return pd.DataFrame(rows)


def write_calendar(path) -> dict:
    doc = build_calendar_document(); atomic_json(path, doc)
    Path(str(path) + ".sha256").write_text(f"{doc['signature']}  {Path(path).name}\n")
    return {k: v for k, v in doc.items() if k != "cycles"}


def _recompute_signature(doc: dict) -> str:
    return calendar_signature([_cycle_from_json(c) for c in doc["cycles"]])


def load_document(path, kind: str | None = None) -> dict:
    """Load and verify a signed calendar / manifest document: recompute the calendar signature and compare with the stored one;
    a manifest additionally must carry the calendar signature it was built from."""
    doc = read_json(path)
    if kind and doc.get("kind") != kind:
        raise AccessError(f"{path}: kind {doc.get('kind')!r} != {kind!r}")
    sig = _recompute_signature(doc)
    if sig != doc.get("signature"):
        raise AccessError(f"{path}: calendar signature mismatch (stored {doc.get('signature')!r}, recomputed {sig!r}) — document edited or truncated")
    if doc.get("kind") == "split_manifest" and doc.get("calendar_signature") != sig:
        raise AccessError(f"{path}: manifest does not reference its own calendar signature")
    ver = verify_calendar(doc["cycles"])
    if not ver["ok"]:
        raise AccessError(f"{path}: calendar invariants violated: {ver['problems']}")
    return doc


class SplitManifest:
    """Read-only lookup over a verified calendar / manifest document.  No numeric access here at all."""

    def __init__(self, doc: dict, path: Path | None = None):
        self.doc = doc; self.path = path
        self.signature: str = doc["signature"]; self.version: str = doc["version"]
        self._by_id = {c["sample_id"]: c for c in doc["cycles"]}
        self._by_role = {r: [c["sample_id"] for c in doc["cycles"] if c["role"] == r] for r in ROLE_ORDER}

    @classmethod
    def load(cls, path) -> "SplitManifest":
        return cls(load_document(path), Path(path))

    def __len__(self):
        return len(self._by_id)

    def role_of(self, sid: str) -> str:
        try:
            return self._by_id[sid]["role"]
        except KeyError as e:
            raise AccessError(f"sample {sid} is not in the split manifest") from e

    def role_of_time(self, valid) -> str:
        return self.role_of(sample_id(valid))

    def sample(self, sid: str, role: str | None = None) -> dict:
        row = self._by_id.get(sid)
        if row is None:
            raise AccessError(f"sample {sid} is not in the split manifest")
        if role is not None:
            assert_role_override(role, pd.Timestamp(row["valid_utc"].replace("Z", "")))
        return row

    def cycles(self, *roles) -> list[dict]:
        roles = roles or ROLE_ORDER
        bad = set(roles) - set(ROLE_ORDER)
        if bad:
            raise AccessError(f"unknown roles {sorted(bad)}")
        return [self._by_id[s] for r in roles for s in self._by_role[r]]

    def sample_ids(self, *roles) -> list[str]:
        return [c["sample_id"] for c in self.cycles(*roles)]

    def counts(self) -> dict:
        return {r: len(v) for r, v in self._by_role.items()}


# ---------------------------------------------------------------------------------------------- manifest = calendar + per-cycle source status
def attach_status(calendar: dict, status_rows: list[dict]) -> dict:
    """``status_rows``: one per cycle with ``sample_id`` and for each source a status string (+ optional reason).  Produces the signed
    ``split_manifest`` document; the calendar itself is untouched and its signature is kept as ``calendar_signature``."""
    by_id = {r["sample_id"]: r for r in status_rows}
    if len(by_id) != len(status_rows):
        raise ValueError("duplicate sample ids in status rows")
    missing = [c["sample_id"] for c in calendar["cycles"] if c["sample_id"] not in by_id]
    if missing:
        raise ValueError(f"status rows missing for {len(missing)} cycles, e.g. {missing[:3]}")
    cycles = []
    for c in calendar["cycles"]:
        s = by_id[c["sample_id"]]
        sources = {k: {"status": str(s.get(k, "unknown")), **({"reason": s[f"{k}_reason"]} if s.get(f"{k}_reason") else {})} for k in SOURCE_KEYS}
        n_ok = sum(1 for v in sources.values() if v["status"] in ("ok", "reused", "local", "listed", "invariant"))
        gap_keys = [k for k, v in sources.items() if v["status"] in ("remote_missing", "partial_listed", "partial_local", "absent", "listed_regrid_required") or (k == "aifs_background" and v["status"] == "absent")]
        cycles.append({**c, "phase_utc": c["hour"], "sources": sources, "pair_ok": bool(s.get("pair_ok", False)),
                       "missing_reasons": [f"{k}: {v.get('reason') or v['status']}" for k, v in sources.items() if v["status"] not in ("ok", "reused", "local", "listed", "invariant", "not_required")],
                       "missing_keys": ",".join(gap_keys), "n_sources_ok": n_ok, "evidence": s.get("evidence", {})})
    doc = {k: v for k, v in calendar.items() if k != "cycles"}
    doc.update({"kind": "split_manifest", "version": MANIFEST_VERSION, "generated": timestamp(), "git_head": git_head(), "calendar_signature": calendar["signature"], "cycles": cycles,
                "status_legend": {"ok": "file present and registered with a verified sha", "local": "file present (listing)", "listed": "remote object listed (metadata only)", "reused": "existing local artefact reused",
                                  "invariant": "time-invariant asset", "not_downloaded": "source has it, nothing local", "absent": "no local artefact", "remote_missing": "not listed on the source",
                                  "unknown": "cannot be decided from metadata", "not_required": "not needed for this role"}})
    doc["summary"] = manifest_summary(doc)
    return doc


def manifest_summary(doc: dict) -> dict:
    out = {}
    for r in ROLE_ORDER:
        rows = [c for c in doc["cycles"] if c["role"] == r]
        out[r] = {"cycles": len(rows)}
        for k in SOURCE_KEYS:
            req = k not in ("metar", "aircar", "sfcshp") or r in ("da_train", "validation", "historical", "primary_test", "secondary_test", "extended_test")
            if not req:
                continue
            out[r][k] = {s: sum(1 for c in rows if c["sources"][k]["status"] == s) for s in sorted({c["sources"][k]["status"] for c in rows})}
        out[r]["pair_ok"] = sum(1 for c in rows if c["pair_ok"])
    return out


def manifest_table(doc: dict) -> pd.DataFrame:
    rows = []
    for c in doc["cycles"]:
        r = {"sample_id": c["sample_id"], "valid_utc": c["valid_utc"], "year": c["year"], "month": c["month"], "phase_utc": c["hour"], "role": c["role"], "pair_ok": c["pair_ok"]}
        r.update({k: v["status"] for k, v in c["sources"].items()}); r["missing"] = "; ".join(c["missing_reasons"]); r["missing_keys"] = c.get("missing_keys", "")
        rows.append(r)
    return pd.DataFrame(rows)


def write_manifest(doc: dict, path) -> dict:
    atomic_json(path, doc)
    Path(str(path) + ".sha256").write_text(f"{sha256_file(path)}  {Path(path).name}\n")
    return doc["summary"]
