"""R3.0 read gate: purpose × kind × identity whitelist with locked SHA256, refused before any opener.

Roles (plan §2–3): the *feature* process reads only the R2.5 candidate delta npz (SHA-locked by the original per-cycle candidate
manifest) and frozen static metadata — never scores, targets, observations or run logs; the *label* process reads only the old
``formal/score/records.jsonl`` (full SHA) and the published fold/threshold tables; the *fit* process reads the stage features and
the +6h global T2M labels of its training cycles only; *predict* reads fitted models + held-out features; the *score* process joins
frozen out-of-fold predictions with all labels after their hash is frozen.  Nothing here may read raw weather fields, observations,
other years or any GPU artefact; 2022/2023 stay sealed.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import common as RX
from ..r2_5 import common as R25

_ID_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})Z$")
SEALED_YEARS = frozenset({2022, 2023})
FIRST_UNAUTHORISED_YEAR = 2024


class R30AccessError(PermissionError):
    pass


class SealedYearError(R30AccessError):
    pass


class RoleError(R30AccessError):
    pass


class PathError(R30AccessError):
    pass


class ContentError(R30AccessError):
    pass


class StaleCacheError(R30AccessError):
    pass


# kinds grouped by role.  ``r25_*`` are read-only files of the predecessor run; ``published:<name>`` are repository tables
# (configuration or comparison references — never a substitute for per-cycle candidate scores); ``stage:<name>`` are this run's
# own stage artefacts whose SHA is taken from the stage manifest written by the producing stage.
PURPOSES = {
    "r30_lock": {
        "kinds": ("candidate_manifest", "da_meta", "da_seed_manifest", "r25_records", "r25_lead0_records", "r25_fidelity", "r25_r2ext_fidelity", "r25_score_summary",
                  "r25_run_manifest", "r25_decision", "r25_state", "r25_protocol", "r25_input_lock", "r25_thresholds", "published", "frozen_stats", "frozen_static"),
        "published": ("folds", "channel_groups", "thresholds"),
        "decode_values": False,
    },
    "r30_features": {"kinds": ("candidate_manifest", "candidate_npz", "frozen_stats", "frozen_static"), "published": (), "decode_values": True},
    "r30_labels": {"kinds": ("r25_records", "r25_thresholds", "published"), "published": ("folds", "thresholds", "per_cycle_labels_folds"), "decode_values": True},
    "r30_reconcile": {"kinds": ("stage", "published"), "stage": ("labels", ), "published": ("per_cycle_labels_folds", "lomo_cv_by_lead", "oracle_gap_by_lead", "comparisons_by_lead"), "decode_values": True},
    "r30_fit": {"kinds": ("stage", ), "stage": ("features", "labels"), "decode_values": True},
    "r30_predict": {"kinds": ("stage", ), "stage": ("features", "models"), "decode_values": True},
    "r30_score": {"kinds": ("stage", "r25_fidelity", "r25_r2ext_fidelity", "published", "frozen_stats", "frozen_static"),
                  "stage": ("predictions", "labels", "features", "models"), "published": ("protections_by_lead",), "decode_values": True},
}


def year_of(sample_id) -> int | None:
    m = _ID_RE.match(sample_id) if isinstance(sample_id, str) else None
    return int(m.group(1)) if m else None


def sealed_gate(sample_id) -> None:
    y = year_of(sample_id)
    if y is None:
        raise PathError(f"malformed sample id {sample_id!r}")
    if y in SEALED_YEARS or y >= FIRST_UNAUTHORISED_YEAR:
        raise SealedYearError(f"{sample_id}: year {y} is sealed / not authorised in R3.0 — refused before path / IO")


def _file_sha(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Bound:
    kind: str
    purpose: str
    path: Path
    sha256: str
    ident: dict = field(default_factory=dict)


class R30Binding:
    def __init__(self, purpose: str, lock: dict | None = None, *, run_dir: Path | None = None, r25_da_dir: Path | None = None, opener=None):
        if purpose not in PURPOSES:
            raise RoleError(f"unknown R3.0 purpose {purpose!r}")
        self.purpose = purpose; self.spec = PURPOSES[purpose]
        self.kinds = frozenset(self.spec["kinds"]); self.published = frozenset(self.spec.get("published", ())); self.stage = frozenset(self.spec.get("stage", ()))
        self.run_dir = Path(run_dir) if run_dir else RX.RUN_DIR
        if lock is None:
            if self.run_dir is None:
                raise StaleCacheError("R30Binding needs a run dir / input lock")
            lp = self.run_dir / "prereg/input_lock.json"
            if not lp.exists():
                raise StaleCacheError(f"no R3.0 input lock {lp} (run prereg first)")
            lock = json.loads(lp.read_text())
        self.lock = lock
        self.r25_da_dir = Path(r25_da_dir) if r25_da_dir else RX.R25_PATHS["da_dir"]
        self.opener = opener
        self.audit: list[dict] = []

    # ------------------------------------------------------------------ bookkeeping
    def _note(self, **kw):
        self.audit.append({"at": RX.timestamp(), "purpose": self.purpose, **kw})

    def _open(self, path: Path, mode: str = "rb"):
        """Single funnel for every file open so tests can spy that refusals happen before IO."""
        self._note(decision="open", path=str(path))
        if self.opener is not None:
            return self.opener(path, mode)
        return open(path, mode)  # noqa: SIM115

    # ------------------------------------------------------------------ authorisation (no IO)
    def _check_cycle(self, sample_id: str) -> None:
        sealed_gate(sample_id)
        if sample_id not in RX.FIXED_IDS:
            raise RoleError(f"{sample_id} is not one of the fixed 48 R2.5 cycles — refused before path / IO")
        c = RX.cycle_by_id(sample_id)
        if int(c["year"]) != 2021 or c["role"] != "validation":
            raise RoleError(f"{sample_id}: not a 2021 validation cycle")

    def authorize(self, kind: str, **ident) -> dict:
        if kind not in self.kinds:
            self._note(decision="RoleError", kind=kind, reason="kind not permitted for purpose")
            raise RoleError(f"[{self.purpose}] kind {kind!r} is not permitted (allowed: {sorted(self.kinds)})")
        if self.spec["decode_values"] is False and kind in ("candidate_npz",):
            raise RoleError(f"[{self.purpose}] decoding candidate arrays is not permitted at lock time (hash only)")
        if kind == "candidate_manifest" or kind == "da_meta" or kind == "candidate_npz":
            sid = ident.get("sample_id"); self._check_cycle(sid)
            if "lead" in ident:
                raise RoleError("lead is not applicable to candidate artefacts (analysis-time deltas)")
            if kind != "candidate_manifest":
                seed = ident.get("seed")
                if isinstance(seed, bool) or seed not in RX.SEEDS:
                    raise RoleError(f"seed {seed!r} is not one of the frozen R2.5 seeds {RX.SEEDS}")
        if kind == "published":
            if ident.get("name") not in self.published:
                raise RoleError(f"[{self.purpose}] published table {ident.get('name')!r} not permitted (allowed: {sorted(self.published)})")
        if kind == "stage":
            if ident.get("name") not in self.stage:
                raise RoleError(f"[{self.purpose}] stage artefact {ident.get('name')!r} not permitted (allowed: {sorted(self.stage)})")
        if kind == "r25_lead0_records" and self.purpose != "r30_lock":
            raise RoleError("lead0 records are hashed at lock time only")
        return {"kind": kind, **ident}

    # ------------------------------------------------------------------ canonical paths + locked SHA (no decoding)
    def _lock_entry(self, *keys):
        e = self.lock
        for k in keys:
            if not isinstance(e, dict) or k not in e:
                return None
            e = e[k]
        return e

    def _canonical(self, kind: str, ident: dict):
        sid = ident.get("sample_id"); seed = ident.get("seed")
        if kind == "candidate_manifest":
            p = self.r25_da_dir / f"cycle_{sid}_candidate_manifest.json"
            e = self._lock_entry("candidate_manifests", sid); return p, (e or {}).get("sha256"), {"sample_id": sid}
        if kind == "da_meta":
            p = self.r25_da_dir / f"s{seed}" / f"meta_{sid}_s{seed}.npz".replace(".npz", ".json")
            e = self._lock_entry("da_meta", sid, str(seed)); return p, (e or {}).get("sha256"), {"sample_id": sid, "seed": seed}
        if kind == "da_seed_manifest":
            p = self.r25_da_dir / f"s{seed}" / f"manifest_s{seed}.json"
            e = self._lock_entry("da_seed_manifests", str(seed)); return p, (e or {}).get("sha256"), {"seed": seed}
        if kind == "candidate_npz":
            p = self.r25_da_dir / f"s{seed}" / f"candidates_{sid}_s{seed}.npz"
            e = self._lock_entry("candidates", sid, str(seed)) or {}
            if e.get("file") and Path(e["file"]).name != p.name:
                raise PathError(f"locked candidate file {e['file']} differs from canonical {p.name}")
            if e.get("seed") is not None and int(e["seed"]) != int(seed):
                raise PathError(f"locked candidate seed {e['seed']} differs from requested {seed}")
            return p, e.get("sha256"), {"sample_id": sid, "seed": seed}
        if kind.startswith("r25_"):
            name = kind[4:]
            p = RX.R25_PATHS[name]
            e = self._lock_entry("r25_files", name) or {}
            return p, e.get("sha256") or {"records": RX.R25_RECORDS_SHA256, "lead0_records": RX.R25_LEAD0_SHA256, "protocol": RX.R25_PROTOCOL_SHA256,
                                          "input_lock": RX.R25_INPUT_LOCK_SHA256, "thresholds": RX.R25_THRESHOLDS_SHA256, "run_manifest": RX.R25_RUN_MANIFEST_SHA256,
                                          "score_summary": RX.R25_SCORE_SUMMARY_SHA256, "decision": RX.R25_DECISION_SHA256}.get(name), {"name": name}
        if kind == "published":
            name = ident["name"]; p = RX.R25_PUBLISHED[name]
            e = self._lock_entry("published", name) or {}
            return p, e.get("sha256"), {"name": name}
        if kind == "stage":
            name = ident["name"]; p = self.run_dir / name / "manifest.json"
            return p, None, {"name": name}
        if kind == "frozen_stats":
            return RX.C.RUN_DIR / "stats/state_stats.json", (self._lock_entry("frozen", "state_stats") or {}).get("sha256"), {}
        if kind == "frozen_static":
            return RX.C.STATIC_NPZ, (self._lock_entry("frozen", "static_npz") or {}).get("sha256"), {}
        raise PathError(f"no canonical path for kind {kind!r}")

    def locate(self, kind: str, **ident) -> Path:
        """Authorise + canonical path + existence (lock stage: no locked SHA yet — hashing only, never decoding)."""
        self.authorize(kind, **ident)
        p, _sha, _extra = self._canonical(kind, ident)
        if not p.exists() or not p.is_file():
            raise PathError(f"{p} does not exist or is not a file")
        self._note(decision="locate", kind=kind, path=str(p), **ident)
        return p

    def bind(self, kind: str, **ident) -> Bound:
        self.authorize(kind, **ident)
        p, sha, extra = self._canonical(kind, ident)
        if sha is None:
            raise StaleCacheError(f"{p} has no locked SHA256 (not in the R3.0 input lock)")
        if not p.exists() or not p.is_file():
            raise PathError(f"{p} does not exist or is not a file")
        real = p.resolve()
        roots = [self.r25_da_dir.resolve(), RX.R25_RUN_DIR.resolve(), RX.R25.R2EXT_RUN_DIR.resolve(), RX.R25_TABLES.resolve(), self.run_dir.resolve() if self.run_dir else RX.ROOT,
                 (RX.ROOT / "outputs/dataset_v2_plan_e").resolve(), RX.C.STATIC_NPZ.resolve().parent]
        if not any(real == r or r in real.parents for r in roots):
            raise PathError(f"{p} resolves outside the authorised R3.0 roots")
        b = Bound(kind, self.purpose, p, sha, {**ident, **extra})
        self._note(decision="bound", kind=kind, path=str(p), sha256=sha, **ident)
        return b

    def verify_hash(self, b: Bound) -> str:
        """Stream the SHA256 only (lock stage / large files); never returns content."""
        self.authorize(b.kind, **{k: v for k, v in b.ident.items() if k in ("sample_id", "seed", "name")})
        actual = _file_sha(b.path)
        if actual != b.sha256:
            raise ContentError(f"{b.path}: content sha {actual[:16]} != locked {b.sha256[:16]}")
        self._note(decision="verify", kind=b.kind, path=str(b.path), sha256=actual)
        return actual

    def read_bytes(self, b: Bound) -> bytes:
        if b.purpose != self.purpose:
            raise RoleError("Bound issued for another purpose")
        self.authorize(b.kind, **{k: v for k, v in b.ident.items() if k in ("sample_id", "seed", "name")})
        with self._open(b.path, "rb") as f:
            data = f.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != b.sha256:
            raise ContentError(f"{b.path}: content sha {actual[:16]} != locked {b.sha256[:16]}")
        self._note(decision="read", kind=b.kind, path=str(b.path), sha256=actual, bytes=len(data))
        return data

    def read_npz(self, b: Bound, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
        data = self.read_bytes(b)
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            files = tuple(z.files)
            if set(files) != set(keys):
                raise ContentError(f"{b.path}: npz keys {sorted(files)} != required {sorted(keys)}")
            out = {k: np.array(z[k]) for k in keys}
        for k, a in out.items():
            if a.shape != (RX.N_CH, RX.N_LAT, RX.N_LON) or a.dtype != np.float32:
                raise ContentError(f"{b.path}[{k}]: shape {a.shape} dtype {a.dtype} != (82,121,240) float32")
            if not np.isfinite(a).all():
                raise ContentError(f"{b.path}[{k}]: non-finite values")
        self._note(decision="decode", kind=b.kind, path=str(b.path), keys=list(keys), sample_id=b.ident.get("sample_id"), seed=b.ident.get("seed"))
        return out

    def stage_file(self, name: str, artefact: str) -> Bound:
        """Bind a stage artefact through its stage manifest (SHA chain between stages)."""
        self.authorize("stage", name=name)
        mp = self.run_dir / name / "manifest.json"
        with self._open(mp, "r") as f:
            man = json.load(f)
        ent = man["artefacts"][artefact]
        p = self.run_dir / name / artefact
        if not p.exists():
            raise PathError(f"stage artefact {p} missing")
        b = Bound("stage", self.purpose, p, ent["sha256"], {"name": name, "artefact": artefact})
        self._note(decision="stage_bound", stage=name, artefact=artefact, path=str(p), sha256=ent["sha256"])
        return b

    def frozen_stats(self) -> dict:
        """Decade statistics (82-channel physical std contract) through the frozen D5 loader with its own SHA gate."""
        from .. import stats as ST
        self.authorize("frozen_stats")
        d = ST.decade_stats()
        if d["state_stats_sha256"][:12] != ((self._lock_entry("frozen", "state_stats") or {}).get("sha256") or d["state_stats_sha256"])[:12]:
            raise ContentError("state stats sha differs from the R3.0 input lock")
        self._note(decision="frozen_stats", state_stats_sha256=d["state_stats_sha256"], loss_weights_sha256=d["loss_weights_sha256"])
        return d

    def frozen_static(self) -> dict:
        from .. import stats as ST
        self.authorize("frozen_static")
        sf = ST.StaticFields()
        strata = sf.strata()
        if sf.npz_sha256 != ((self._lock_entry("frozen", "static_npz") or {}).get("sha256") or sf.npz_sha256):
            raise ContentError("static npz sha differs from the R3.0 input lock")
        self._note(decision="frozen_static", npz_sha256=sf.npz_sha256, masks={k: int(v.sum()) for k, v in strata.items()})
        return {"strata": strata, "npz_sha256": sf.npz_sha256}
