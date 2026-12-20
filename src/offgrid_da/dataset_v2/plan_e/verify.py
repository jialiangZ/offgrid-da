"""R3 — missing-piece rejection.  Before any tolerance: expected / generated / published ID sets and counts must match exactly
(missing, extra, duplicate, empty set → fail).  Every piece is then verified individually — sha256 against the piece ledger, loadable,
production layout, float32, exact grid and pressure order, finite, embedded nothing but the grid; a file whose sha is not in the ledger
(e.g. an interrupted write) is re-hashed and load-verified, never trusted on existence alone.  Corrupted pieces are quarantined and rebuilt.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from . import common as C

LAT = np.linspace(90, -90, 121); LON = np.arange(240) * 1.5


def sha256(path: Path) -> str:
    return C.sha256_file(path)


def piece_check(path: Path, expected_sha: str | None = None) -> dict:
    """Load + layout + finiteness + optional sha.  Never raises for a bad piece — returns ``ok`` False with reasons."""
    r = {"file": str(path), "ok": False, "reasons": []}
    try:
        digest = sha256(path)
    except OSError as e:
        r["reasons"].append(f"unreadable: {e}"); return r
    r["sha256"] = digest
    if expected_sha is not None and digest != expected_sha:
        r["reasons"].append(f"sha mismatch: {digest[:16]} != ledger {expected_sha[:16]}")
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if not {"surface", "level", "latitude", "longitude", "pressure_hpa"} <= keys:
                r["reasons"].append(f"keys {sorted(keys)}"); return r
            s, l = z["surface"], z["level"]
            if s.shape != (4, 1, 121, 240) or l.shape != (6, 13, 121, 240):
                r["reasons"].append(f"shapes {s.shape} {l.shape}")
            if s.dtype != np.float32 or l.dtype != np.float32:
                r["reasons"].append(f"dtype {s.dtype} {l.dtype}")
            if not np.array_equal(z["latitude"], LAT):
                r["reasons"].append("latitude")
            if not np.array_equal(z["longitude"], LON):
                r["reasons"].append("longitude")
            if z["pressure_hpa"].tolist() != C.PRESSURES:
                r["reasons"].append("pressure order")
            if not (np.isfinite(s).all() and np.isfinite(l).all()):
                r["reasons"].append("non-finite")
            r["bytes"] = int(path.stat().st_size)
    except Exception as e:  # noqa: BLE001
        r["reasons"].append(f"load failed: {type(e).__name__}: {e}")
    r["ok"] = not r["reasons"]
    return r


def set_check(expected: list[str], generated: list[str], published: list[str] | None = None) -> dict:
    exp, gen = list(expected), list(generated)
    dup_gen = sorted({x for x in gen if gen.count(x) > 1})
    pub = list(published) if published is not None else None
    dup_pub = sorted({x for x in pub if pub.count(x) > 1}) if pub is not None else []
    out = {"n_expected": len(exp), "n_generated": len(gen), "missing": sorted(set(exp) - set(gen)), "extra": sorted(set(gen) - set(exp)), "duplicates_generated": dup_gen,
           "empty_expected": len(exp) == 0, "empty_generated": len(gen) == 0, "order_ok": gen == sorted(gen)}
    if pub is not None:
        out.update({"n_published": len(pub), "published_missing": sorted(set(exp) - set(pub)), "published_extra": sorted(set(pub) - set(exp)), "duplicates_published": dup_pub})
    out["ok"] = (not out["missing"] and not out["extra"] and not dup_gen and not out["empty_expected"] and not out["empty_generated"] and out["order_ok"]
                 and (pub is None or (not out["published_missing"] and not out["published_extra"] and not dup_pub)))
    return out


def stamp_of_file(name: str) -> str:
    return name.split(".")[0].replace("state_", "").replace("background_", "")


def verify_month_pieces(month_dir: Path, expected_ids: list[str], quarantine: Path | None = None) -> dict:
    """Verify every raw piece of a month: exact ID set (expected vs raw/state_*.npz), per-piece sha against ``raw/sha.json`` (files
    without a ledger entry are verified by load and added), optional quarantine of bad pieces (moved away, listed for rebuild)."""
    raw = month_dir / "raw"; raw.mkdir(parents=True, exist_ok=True)
    ledger_p = month_dir / "raw/sha.json"; ledger = C.read_json(ledger_p) if ledger_p.exists() else {}
    files = sorted(raw.glob("state_*.npz")); stamps = [stamp_of_file(f.name) for f in files]
    expected_stamps = sorted(s.replace("Z", "") for s in expected_ids)
    sets = set_check(expected_stamps, stamps)
    pieces = {}; bad = []
    for f, st in zip(files, stamps):
        pc = piece_check(f, ledger.get(f.name, {}).get("sha256"))
        pieces[f.name] = pc
        if not pc["ok"]:
            bad.append({"file": f.name, "stamp": st, "reasons": pc["reasons"]})
        else:
            ledger[f.name] = {"sha256": pc["sha256"], "bytes": pc.get("bytes"), "verified_at": C.timestamp()}
    if bad and quarantine is not None:
        q = quarantine / month_dir.name; q.mkdir(parents=True, exist_ok=True)
        for b in bad:
            src = raw / b["file"]
            if src.exists():
                shutil.move(str(src), str(q / b["file"]))
            ledger.pop(b["file"], None)
        bad = [{**b, "quarantined_to": str(q / b["file"])} for b in bad]
    C.atomic_json(ledger_p, ledger)
    return {"month": month_dir.name, "sets": sets, "n_pieces_ok": sum(1 for p in pieces.values() if p["ok"]), "bad_pieces": bad, "ledger": str(ledger_p),
            "ok": sets["ok"] and not bad and len(pieces) == len(expected_ids)}


def verify_published(month_dir: Path, expected_ids: list[str]) -> dict:
    """Re-verify a published month: manifest status, ID set, every published file's sha against the manifest, load check."""
    mp = month_dir / "manifest.json"
    if not mp.exists():
        return {"ok": False, "reason": "no manifest"}
    m = C.read_json(mp)
    if m.get("status") != "published":
        return {"ok": False, "reason": f"status {m.get('status')}"}
    samples = m["samples"]; pub_ids = [s["sample_id"] for s in samples]
    sets = set_check(expected_ids, pub_ids)
    bad = []
    for s in samples:
        p = month_dir / "backgrounds" / s["file"]
        pc = piece_check(p, s["sha256"]) if p.exists() else {"ok": False, "reasons": ["missing file"]}
        if not pc["ok"]:
            bad.append({"sample_id": s["sample_id"], "reasons": pc["reasons"]})
    return {"month": month_dir.name, "sets": sets, "bad": bad, "manifest_sha256": sha256(mp), "n": len(samples), "ok": sets["ok"] and not bad}
