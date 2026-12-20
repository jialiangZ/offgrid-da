"""E-v2 release record — the only thing that can open D5.  States: CALIBRATING → LOCKED → VALIDATED → READY_FOR_D5 (or FAILED).
The record's signature binds: this plan's SHA (method authorisation), the E-v1 plan SHA, the pipeline code (every module file), the
calibration input manifest, the purpose, the locked thresholds, the device / environment of the validation, the state, and the SHAs of
the independent validation, the D4.1 recomputation, the fault-injection test and the offline regression.  ``require_ready`` is the single
check shared by the CLI, the library (download / process / freeze / prep2023), recovery and the automatic queue: it re-verifies the
signature and every bound file, and refuses on state ≠ READY_FOR_D5, on a changed plan / code (签名漂移), or on a tampered record.
Threshold-file existence, an ``authority`` string or an old ``acceptance.json`` never open anything.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from . import common as C

STATES = ("CALIBRATING", "LOCKED", "VALIDATED", "READY_FOR_D5", "FAILED")
NEXT = {"CALIBRATING": ("LOCKED", "FAILED"), "LOCKED": ("VALIDATED", "FAILED"), "VALIDATED": ("READY_FOR_D5", "FAILED"), "READY_FOR_D5": ("FAILED",), "FAILED": ()}
REL_DIR = C.RUN_DIR / "release"
BOUND_FILES = {"thresholds": "calibration/thresholds_e2.json", "validation": "d42b/validation_2020.json", "recompute": "d42a/recompute_d41.json", "fault_injection": "d42b/fault_injection.json", "regression": "d42b/offline_regression.json", "inputs_manifest": "calibration/inputs_manifest.json"}


class ReleaseError(PermissionError):
    pass


def components(record: dict) -> dict:
    keys = ("plan_sha", "e1_plan_sha", "purpose", "run_code_sha256", "inputs_manifest_sha256", "thresholds_sha256", "device_env", "state", "validation_sha256", "recompute_sha256", "fault_injection_sha256", "regression_sha256", "run_id", "git_head_at_issue")
    return {k: record.get(k) for k in keys}


def sign(record: dict) -> str:
    return hashlib.sha256(json.dumps(components(record), sort_keys=True).encode()).hexdigest()


def file_sha(rel: str) -> str | None:
    p = C.RUN_DIR / rel
    return C.sha256_file(p) if p.exists() else None


def current_plan_sha_matches() -> bool:
    p = C.ROOT / C.E2_PLAN_PATH
    return p.exists() and subprocess.run(["git", "merge-base", "--is-ancestor", C.E2_PLAN_SHA, "HEAD"], cwd=C.ROOT).returncode == 0 and subprocess.run(["git", "log", "-1", "--format=%H", "--", C.E2_PLAN_PATH], cwd=C.ROOT, capture_output=True, text=True).stdout.strip() == C.E2_PLAN_SHA


def write(record: dict) -> dict:
    """Write the next state.  Transition must follow the state machine; FAILED is terminal for this run; the signature is recomputed."""
    REL_DIR.mkdir(parents=True, exist_ok=True)
    cur = load(verify_bound=False) if (REL_DIR / "release.json").exists() else None
    new_state = record["state"]
    if cur is not None:
        if cur["state"] == "READY_FOR_D5" and new_state == "READY_FOR_D5":
            # re-issue is allowed only for a record that was never usable (its own gate rejects it) and before any D5 artefact exists
            try:
                load(verify_bound=True)
                raise ReleaseError("READY_FOR_D5 is valid — re-issue refused (use it; a code change needs a new D4.2 verdict)")
            except ReleaseError as e:
                if "is valid" in str(e):
                    raise
            # Inputs already fetched (frames) are reversible and threshold-independent.  Published months may exist only if every one of them
            # re-verifies (set-exact IDs + per-file sha + load) under the current code: the re-issue then records them as re-verified; an
            # invalid month (corrupt / missing piece) blocks the re-issue until it is repaired or its marker removed.
            published = sorted((C.RUN_DIR / "months").glob("*/PUBLISHED"))
            if published:
                from . import months as M, verify as V
                bad = {}
                for mk in published:
                    md = mk.parent; y, m = int(md.name[:4]), int(md.name[5:7])
                    v = V.verify_published(md, M.plan(y, m)["sample_ids"])
                    if not v["ok"]:
                        bad[md.name] = {"sets": v.get("sets"), "reason": v.get("reason"), "n_bad": len(v.get("bad", []))}
                if bad:
                    raise ReleaseError(f"published months fail verification — re-issue refused until repaired: {bad}")
                record["reverified_published_months"] = [mk.parent.name for mk in published]
            record["superseded_signature"] = cur["signature"]; record["reissue_reason"] = record.get("reissue_reason", "binding corrected before first use")
        elif new_state not in NEXT.get(cur["state"], ()):
            raise ReleaseError(f"illegal transition {cur['state']} → {new_state}")
    elif new_state != "CALIBRATING":
        raise ReleaseError("the first record must be CALIBRATING")
    rec = {**{k: v for k, v in (cur or {}).items() if k not in ("state", "history")}, **record, "run_id": C.RUN_ID, "purpose": "E-v2 calibration (2019) + independent validation (2020) → D5 NC ten-year build + sealed 2023 preparation (no training, no scoring)",
           "plan_sha": C.E2_PLAN_SHA, "e1_plan_sha": C.PLAN_SHA, "git_head_at_issue": C.git_head()}
    rec["run_code_sha256"] = C.pipeline_code_sha256()["sha256"]
    rec["history"] = (cur or {}).get("history", []) + [{"state": new_state, "at": C.timestamp(), "git_head": C.git_head()}]
    rec["signature"] = sign(rec)
    C.atomic_json(REL_DIR / "release.json", rec)
    if new_state == "READY_FOR_D5":
        C.atomic_json(REL_DIR / "READY_FOR_D5.json", rec)
    C.ledger_add("note", stage="release", state=new_state, signature=rec["signature"])
    return rec


def load(verify_bound: bool = True) -> dict:
    p = REL_DIR / "release.json"
    if not p.exists():
        raise ReleaseError("no release record — D5 is not authorised")
    rec = C.read_json(p)
    if rec.get("signature") != sign(rec):
        raise ReleaseError("release record signature mismatch (tampered / edited)")
    if rec.get("run_id") != C.RUN_ID:
        raise ReleaseError(f"release record belongs to run {rec.get('run_id')}, not {C.RUN_ID}")
    if verify_bound:
        for key, rel in BOUND_FILES.items():
            bound = rec.get(f"{key}_sha256")
            if bound is not None and file_sha(rel) != bound:
                raise ReleaseError(f"bound file changed since the record was issued: {rel} ({key}) — 证据漂移")
    return rec


def state() -> str:
    try:
        return load(verify_bound=False)["state"]
    except ReleaseError:
        return "NONE"


def require_ready(what: str = "D5 pipeline") -> dict:
    """Shared gate for CLI, library, recovery and the queue."""
    if not current_plan_sha_matches():
        raise ReleaseError("the E-v2 plan commit is not the one on record (plan changed) — re-run D4.2")
    rec = load(verify_bound=True)
    if rec["state"] != "READY_FOR_D5":
        raise ReleaseError(f"release state is {rec['state']} — {what} is not authorised")
    code = C.pipeline_code_sha256()["sha256"]
    if code != rec["run_code_sha256"]:
        raise ReleaseError("pipeline code changed since READY_FOR_D5 was issued (签名漂移) — a new D4.2 verdict is required")
    for key in ("validation", "recompute", "fault_injection", "regression", "thresholds", "inputs_manifest"):
        if not rec.get(f"{key}_sha256") or rec[f"{key}_sha256"] != file_sha(BOUND_FILES[key]):
            raise ReleaseError(f"evidence {key} missing or drifted")
    return rec
