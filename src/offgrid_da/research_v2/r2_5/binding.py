"""R2.5 dedicated read gate: cycle × purpose × kind × target lead whitelist, canonical paths, locked SHA256,
sealed / non-cohort / wrong-purpose / wrong-lead refusals before any opener.  Independent from R2-ext token; shares
the frozen V1 / candidate / static / ERA5 path conventions read-only and adds R2/R2-ext read-only score refs.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as RX
from ..binding import calendar_signature
from ...dataset_v2.plan_e import common as C


class R25AccessError(PermissionError):
    pass


class SealedYearError(R25AccessError):
    pass


class RoleError(R25AccessError):
    pass


class PathError(R25AccessError):
    pass


class ContentError(R25AccessError):
    pass


class StaleCacheError(R25AccessError):
    pass


_ID_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})Z$")
SEALED_YEARS = frozenset({2022, 2023})
FIRST_UNAUTHORISED_YEAR = 2024
FIXED_IDS = frozenset(RX.FIXED_IDS)
SOURCE_OF_VIEW = {"metar_view": "metar", "aircraft_view": "aircraft", "drifter_view": "drifter"}
VIEW_KIND_OF_SOURCE = {v: k for k, v in SOURCE_OF_VIEW.items()}

# Build explicitly from frozen R2 spec + R2-ext eval references.
from ..r2 import binding as _R2B  # noqa: E402

FROZEN_KINDS = {
    **_R2B.FROZEN_KINDS,
    "r2_score_records": {"path": RX.R2_RUN_DIR / "formal/score/records.jsonl", "sha256": None},
    "r2_score_summary": {"path": RX.R2_RUN_DIR / "formal/score/score_summary.json", "sha256": None},
    "r2_run_manifest": {"path": RX.R2_RUN_DIR / "formal/run_manifest.json", "sha256": None},
    "r2ext_score_records": {"path": RX.R2EXT_SCORE_RECORDS, "sha256": None},
    "r2ext_score_summary": {"path": RX.R2EXT_SCORE_SUMMARY, "sha256": None},
    "r2ext_lead0_records": {"path": RX.R2EXT_LEAD0_RECORDS, "sha256": None},
    "r2ext_run_manifest": {"path": RX.R2EXT_RUN_MANIFEST, "sha256": None},
    "r2ext_diag_records": {"path": RX.R2EXT_DIAG_RECORDS, "sha256": None},
    "r2ext_diag_summary": {"path": RX.R2EXT_DIAG_SUMMARY, "sha256": None},
    "r2ext_da_refs": {"path": RX.RUN_DIR / "prereg" / "r2ext_da_refs.json" if RX.RUN_DIR else None, "sha256": None},
}

PURPOSES = {
    "r25_da_context": {
        "roles": {"validation"}, "years": {2021}, "cycles": FIXED_IDS,
        "kinds": ("background", "metar_view", "aircraft_view", "drifter_view"),
        "frozen": ("a0_42", "a0_43", "meta_42", "meta_43", "real_42", "real_43", "obs_stats_42", "obs_stats_43", "static_npz", "static_manifest",
                   "static_standardization", "state_stats", "loss_weights", "v1_freeze", "v1_backgrounds_manifest", "thresholds_e2", "r2ext_da_refs"),
    },
    "r25_forecast_context": {
        "roles": {"validation"}, "years": {2021}, "cycles": FIXED_IDS,
        "kinds": ("background", "frame", "frame_dependency", "constants", "aifs_checkpoint"),
        "frozen": ("thresholds_e2", "aifs_contract", "v1_freeze", "v1_backgrounds_manifest"),
    },
    "r25_eval_target": {
        "roles": {"validation"}, "years": {2021}, "cycles": FIXED_IDS,
        "kinds": ("background", "era5_target"),
        "frozen": ("thresholds_e2", "static_npz", "static_manifest", "static_standardization", "state_stats", "loss_weights", "v1_freeze",
                   "v1_backgrounds_manifest", "v1_metar_manifest", "v1_metar_stations", "s43_jsonl_42", "s43_jsonl_43", "s43_json_42", "s43_json_43",
                   "r2_score_records", "r2_score_summary", "r2_run_manifest", "r2ext_score_records", "r2ext_score_summary",
                   "r2ext_lead0_records", "r2ext_run_manifest", "r2ext_diag_records", "r2ext_diag_summary", "r2ext_da_refs"),
    },
    "r25_metadata": {"roles": {"validation"}, "years": {2021}, "cycles": FIXED_IDS, "kinds": (), "frozen": ()},
}

def year_of(sample_id) -> int | None:
    m = _ID_RE.match(sample_id) if isinstance(sample_id, str) else None
    return int(m.group(1)) if m else None


def sealed_gate(sample_id) -> None:
    y = year_of(sample_id)
    if y is None:
        raise PathError(f"malformed sample id {sample_id!r}")
    if y in SEALED_YEARS or y >= FIRST_UNAUTHORISED_YEAR:
        raise SealedYearError(f"{sample_id}: year {y} is sealed / not authorised in R2-ext — refused before calendar / path / IO")


def _file_sha(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Bound:
    sample_id: str | None
    valid: pd.Timestamp
    role: str
    kind: str
    purpose: str
    path: Path
    sha256: str
    extra: dict = field(default_factory=dict)


class R25Binding:
    def __init__(self, purpose: str, calendar: dict | None = None, lock: dict | None = None, *,
                 aifs_inputs_2021: Path | None = None, v1_backgrounds_root: Path | None = None, views_root: Path | None = None,
                 era5_dir: Path | None = None, constants: Path | None = None, checkpoint: Path | None = None, run_dir: Path | None = None):
        if purpose not in PURPOSES:
            raise RoleError(f"unknown R2.5 purpose {purpose!r}")
        self.purpose = purpose; self.spec = PURPOSES[purpose]; self.kinds = frozenset(self.spec["kinds"]); self.frozen_allowed = frozenset(self.spec["frozen"])
        self.calendar = calendar or C.active_calendar()
        if "signature" in self.calendar and calendar_signature(self.calendar) != self.calendar.get("signature"):
            raise R25AccessError("active calendar signature mismatch")
        self.by_id = {c["sample_id"]: c for c in self.calendar.get("cycles", [])}
        self.run_dir = Path(run_dir) if run_dir else (RX.RUN_DIR if RX.RUN_DIR else None)
        self.aifs_inputs_2021 = Path(aifs_inputs_2021) if aifs_inputs_2021 else RX.AIFS_INPUTS_2021
        self.v1_backgrounds_root = Path(v1_backgrounds_root) if v1_backgrounds_root else (RX.ROOT / "outputs/single_da_12_aifs_background/backgrounds")
        self.views_root = Path(views_root) if views_root else (RX.ROOT / "outputs/dataset_v1/cycles")
        self.era5_dir = Path(era5_dir) if era5_dir else RX.ERA5_DIR
        self.constants = Path(constants) if constants else RX.AIFS_CONSTANTS
        self.checkpoint = Path(checkpoint) if checkpoint else RX.AIFS_CKPT
        if lock is None:
            if self.run_dir is None:
                raise StaleCacheError("R25Binding needs a run dir / input lock")
            lp = self.run_dir / "prereg/input_lock.json"
            if not lp.exists():
                raise StaleCacheError(f"no R2-ext input lock {lp} (run prereg first)")
            lock = json.loads(lp.read_text())
        self.lock = lock; self.audit: list[dict] = []
        self._v1_manifest_data = None; self._view_meta = None; self._freeze = None

    def _note(self, **kw):
        self.audit.append({"at": RX.timestamp(), "purpose": self.purpose, **kw})

    def _load_v1_freeze(self):
        if self._freeze is None:
            p = RX.FROZEN_REF["v1_freeze"]["path"]
            doc = json.loads(Path(p).read_text())
            exp = self.lock.get("frozen", {}).get("v1_freeze", {}).get("sha256")
            if exp is not None and _file_sha(Path(p)) != exp:
                raise ContentError("V1 freeze manifest changed vs input lock")
            if doc.get("status") != "FROZEN" or doc.get("version") != "v1.0.1":
                raise ContentError("V1 freeze manifest is not FROZEN v1.0.1")
            self._freeze = doc
        return self._freeze

    def _v1_manifest(self):
        if self._v1_manifest_data is None:
            p = self.v1_backgrounds_root / "manifest.json"
            if not p.is_file():
                raise StaleCacheError(f"V1 assembled background manifest missing: {p}")
            doc = json.loads(p.read_text()); by = {}
            for s in doc["samples"]:
                sid = pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ")
                by[sid] = s
            self._v1_manifest_data = {"doc": doc, "by_id": by, "path": p, "sha256": _file_sha(p)}
        return self._v1_manifest_data

    def _views_meta(self, src: str) -> dict:
        if self._view_meta is None:
            self._view_meta = {}
        if src in self._view_meta:
            return self._view_meta[src]
        freeze = self._load_v1_freeze(); sig = freeze["signatures"]
        if src == "metar":
            mp = self.views_root / "metar/manifest.json"; man = json.loads(mp.read_text())
            if man.get("schema") != "dataset_v1.metar_cycle/1" or man.get("signature") != sig["metar_view"] or int(man.get("window_h", 0)) != 6 or int(man.get("latency_min", 0)) != 30:
                raise ContentError("METAR view manifest signature/schema/window differ")
            by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for r in man["cycles_detail"]}
        else:
            mp = self.views_root / f"{src}/manifest.json"; fp = self.views_root / f"{src}/funnel.csv"; man = json.loads(mp.read_text())
            if man.get("schema") != "dataset_v1.cycle_view/2" or man.get("signature") != sig[f"{src}_view"]:
                raise ContentError(f"{src} view manifest signature/schema differ")
            pr = man.get("params", {})
            if int(pr.get("window_h", 0)) != 6 or pr.get("lower_bound") != "open" or pr.get("upper_bound") != "closed" or int(pr.get("latency_min", 0)) != 30:
                raise ContentError(f"{src} view manifest rule differs")
            df = pd.read_csv(fp)
            by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for _, r in df.iterrows()}
        self._view_meta[src] = by
        return by

    def _check_calendar(self, sample_id: str) -> pd.Timestamp:
        sealed_gate(sample_id)
        if sample_id not in FIXED_IDS:
            raise RoleError(f"{sample_id} is not one of the fixed 48 R2-ext cycles — refused before path / IO")
        c = self.by_id.get(sample_id)
        if c is None:
            raise RoleError(f"{sample_id} not in the trusted active calendar")
        v = pd.Timestamp(c["valid_utc"].replace("Z", ""))
        if c.get("role") != "validation" or int(c.get("year", v.year)) != 2021 or v.strftime("%Y%m%dT%HZ") != sample_id:
            raise RoleError(f"{sample_id}: calendar row is not a 2021 validation cycle matching the id")
        return v

    def authorize(self, sample_id: str, kind: str, lead: int | None = None) -> dict:
        v = self._check_calendar(sample_id)
        if kind not in self.kinds:
            self._note(decision="RoleError", sample_id=sample_id, kind=kind, reason="kind not permitted for purpose")
            raise RoleError(f"[{self.purpose}] kind {kind!r} is not permitted (allowed: {sorted(self.kinds) or 'none'})")
        if kind == "era5_target":
            if self.purpose != "r25_eval_target":
                raise RoleError("era5_target only under r25_eval_target")
            if isinstance(lead, bool) or not isinstance(lead, int) or lead not in RX.LEADS_TARGET:
                raise RoleError(f"era5_target requires lead in fixed 0..72h grid, got {lead!r}")
            target = v + pd.Timedelta(hours=int(lead))
            if target.year != 2021 or target > pd.Timestamp(RX.MAX_TARGET_UTC.replace("Z", "")):
                raise RoleError(f"target {target} outside authorised 2021 window")
        elif lead is not None:
            raise RoleError(f"wrong lead {lead!r} supplied for non-target kind {kind!r}")
        self._note(decision="authorised", sample_id=sample_id, kind=kind, lead=lead)
        return {"sample_id": sample_id, "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "role": "validation", "year": 2021, "valid": v, "lead": lead}

    def _canonical(self, sample_id: str, kind: str, lead: int | None = None):
        v = self._check_calendar(sample_id)
        if kind == "background":
            ent = self._v1_manifest()["by_id"].get(sample_id)
            if ent is None:
                raise PathError(f"{sample_id} missing in V1 assembled backgrounds")
            p = self.v1_backgrounds_root / ent["file"]
            if ent["file"] != f"background_{v:%Y%m%dT%H}.npz":
                raise ContentError(f"V1 manifest file {ent['file']} does not match {sample_id}")
            sha = ent["sha256"]
            lock_e = self.lock.get("backgrounds", {}).get(sample_id)
            if lock_e and lock_e.get("sha256") != sha:
                raise ContentError(f"background lock sha differs from V1 manifest for {sample_id}")
            return p, v, sha, {"manifest_sha256": ent.get("sha256")}, "background"
        if kind in SOURCE_OF_VIEW:
            src = SOURCE_OF_VIEW[kind]
            ent = self._views_meta(src).get(sample_id)
            if ent is None:
                raise PathError(f"{sample_id} missing in {src} view manifest")
            p = self.views_root / src / str(v.year) / f"{v:%Y%m%dT%H}.npz"
            sha = ent.get("sha256")
            lock_e = self.lock.get("views", {}).get(src, {}).get(sample_id)
            if lock_e and lock_e.get("sha256") != sha:
                raise ContentError(f"{src} view lock sha differs from manifest for {sample_id}")
            if not sha:
                raise StaleCacheError(f"{p}: no published {src} view sha")
            return p, v, sha, {"view_status": ent.get("status", "ok")}, "view"
        if kind in ("frame", "frame_dependency"):
            want = 12 if kind == "frame_dependency" else 6
            if lead is not None:
                raise RoleError("lead not allowed for frames")
            ft = v - pd.Timedelta(hours=want); stamp = ft.strftime("%Y%m%d%H")
            p = self.aifs_inputs_2021 / f"{stamp}.npy.zst"
            lock_e = self.lock.get("frames", {}).get(stamp)
            if lock_e is None or not lock_e.get("sha256"):
                raise StaleCacheError(f"frame {stamp} has no locked SHA256")
            return p, v, lock_e["sha256"], {"frame_stamp": stamp, "offset_h": want, "path": lock_e.get("path", str(p))}, "frame"
        if kind == "constants":
            lock_e = self.lock.get("constants")
            if not lock_e or not lock_e.get("sha256"):
                raise StaleCacheError("constants have no locked SHA256")
            return self.constants, v, lock_e["sha256"], {}, "constants"
        if kind == "aifs_checkpoint":
            lock_e = self.lock.get("aifs_checkpoint") or {"sha256": C.CKPT_SHA}
            if lock_e.get("sha256") != C.CKPT_SHA:
                raise ContentError("AIFS checkpoint lock differs from the frozen contract sha")
            return self.checkpoint, v, C.CKPT_SHA, {}, "aifs_checkpoint"
        if kind == "era5_target":
            if self.purpose != "r25_eval_target":
                raise RoleError("ERA5 target is only accessible under r25_eval_target")
            if lead not in RX.LEADS_TARGET:
                raise RoleError(f"wrong ERA5 target lead {lead!r}")
            target = v + pd.Timedelta(hours=int(lead))
            if target.year != 2021 or target > pd.Timestamp(RX.MAX_TARGET_UTC.replace("Z", "")):
                raise RoleError(f"ERA5 target {target} outside authorised 2021 window")
            p = self.era5_dir / f"era5_240_{target.year}_{target.hour}h.nc"
            key = str(p)
            lock_e = self.lock.get("era5", {}).get(key) or self.lock.get("era5", {}).get(str(p.resolve()))
            if lock_e is None or not lock_e.get("sha256"):
                raise StaleCacheError(f"ERA5 shard {p} has no inherited/locked SHA256")
            return p, v, lock_e["sha256"], {"target_valid": target.strftime("%Y-%m-%dT%H:%M:%SZ"), "target_stamp": target.strftime("%Y%m%dT%H"),
                                           "lead_h": int(lead), "lock": lock_e}, "era5"
        raise PathError(f"no canonical path for kind {kind!r}")

    def _roots(self) -> list[Path]:
        return [self.aifs_inputs_2021.resolve(), self.v1_backgrounds_root.resolve(), self.views_root.resolve(), self.era5_dir.resolve(),
                self.constants.resolve().parent, self.checkpoint.resolve().parent, RX.ROOT.resolve()]

    def bind(self, sample_id: str, kind: str, lead: int | None = None) -> Bound:
        self.authorize(sample_id, kind, lead)
        p, v, sha, extra, ptype = self._canonical(sample_id, kind, lead)
        if p.is_symlink():
            if kind != "aifs_checkpoint":
                raise PathError(f"{p} is a symlink — published data must be regular files")
        if not p.exists() or not p.is_file():
            raise PathError(f"{p} does not exist or is not a file")
        real = p.resolve()
        if not any(real == r or r in real.parents for r in self._roots()):
            raise PathError(f"{p} resolves outside the authorised R2-ext roots")
        if not sha:
            raise StaleCacheError(f"{p} has no locked SHA256")
        b = Bound(sample_id, v, "validation", kind, self.purpose, p, sha, extra)
        self._note(decision="bound", sample_id=sample_id, kind=kind, lead=lead, path=str(p), sha256=sha)
        return b

    def _verify_sha(self, path: Path, expected: str) -> str:
        actual = _file_sha(path)
        if expected and actual != expected:
            raise ContentError(f"{path}: content sha {actual[:16]} != locked {expected[:16]}")
        return actual

    def read_bytes_checked(self, b: Bound) -> bytes:
        if b.purpose != self.purpose:
            raise RoleError("Bound issued for another purpose")
        self.authorize(b.sample_id, b.kind, b.extra.get("lead_h"))
        if b.kind == "era5_target":
            raise RoleError("ERA5 targets are opened via open_era5 (never read as whole bytes)")
        if b.kind == "aifs_checkpoint":
            raise RoleError("AIFS checkpoint is verified in place via verify_path")
        self._verify_sha(b.path, b.sha256)
        data = b.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != b.sha256:
            raise ContentError(f"{b.path}: bytes changed during read")
        if b.kind == "background":
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                if not {"latitude", "longitude", "pressure_hpa", "surface", "level"} <= set(z.files):
                    raise ContentError(f"{b.path}: not a background state file")
                if z["surface"].shape != (4, 1, 121, 240) or z["level"].shape != (6, 13, 121, 240):
                    raise ContentError(f"{b.path}: background shapes differ")
                if not (np.array_equal(z["latitude"], np.linspace(90, -90, 121)) and np.array_equal(z["longitude"], np.arange(240) * 1.5)
                        and np.array_equal(z["pressure_hpa"], C.PRESSURES)):
                    raise ContentError(f"{b.path}: background coordinates differ")
        elif b.kind in SOURCE_OF_VIEW:
            with np.load(io.BytesIO(data), allow_pickle=True) as z:
                zz = {k: z[k] for k in z.files}
            if pd.Timestamp(str(zz["valid_time"])).strftime("%Y%m%dT%H") != b.valid.strftime("%Y%m%dT%H"):
                raise ContentError(f"{b.path}: embedded valid_time differs from cycle")
            if b.kind == "metar_view":
                if int(zz.get("window_h", -1)) != 6 or int(zz.get("latency_cutoff_min", -1)) != 30:
                    raise ContentError(f"{b.path}: METAR window / latency differ")
            else:
                if "lat" in zz:
                    if str(zz.get("lower_bound")) != "open" or int(zz.get("latency_min", -1)) != 30 or int(zz.get("window_h", -1)) != 6:
                        raise ContentError(f"{b.path}: view rule differs")
        self._note(decision="read", sample_id=b.sample_id, kind=b.kind, lead=b.extra.get("lead_h"), path=str(b.path), sha256=b.sha256, bytes=len(data))
        return data

    def verify_path(self, b: Bound) -> Path:
        if b.purpose != self.purpose:
            raise RoleError("Bound issued for another purpose")
        self.authorize(b.sample_id, b.kind, b.extra.get("lead_h"))
        actual = self._verify_sha(b.path, b.sha256)
        self._note(decision="verify", sample_id=b.sample_id, kind=b.kind, lead=b.extra.get("lead_h"), path=str(b.path), sha256=actual)
        return b.path

    def open_era5(self, sample_id: str, lead: int, opener=None):
        """Open the 2021 ERA5 shard for target valid t+lead; verifies stat/locked SHA and exact target time coordinate."""
        if self.purpose != "r25_eval_target":
            raise RoleError("ERA5 target is only accessible under r25_eval_target")
        b = self.bind(sample_id, "era5_target", lead=int(lead))
        lock_e = b.extra["lock"]
        p = b.path
        try:
            st = p.stat()
        except OSError as e:
            raise PathError(f"{p}: {e}")
        stat_ok = (lock_e.get("bytes") is None or int(lock_e["bytes"]) == st.st_size) and (lock_e.get("mtime_ns") is None or int(lock_e["mtime_ns"]) == st.st_mtime_ns)
        if not stat_ok:
            actual = self._verify_sha(p, b.sha256)
            self._note(decision="era5_rehash", sample_id=sample_id, kind="era5_target", lead=int(lead), path=str(p), sha256=actual)
        if opener is None:
            import xarray as xr
            opener = lambda q: xr.open_dataset(str(q))  # noqa: E731
        obj = opener(p)
        tcoord = pd.to_datetime(pd.Index(obj["time"].values) if not hasattr(obj, "time") else obj["time"].values)
        if getattr(tcoord, "tz", None) is not None:
            tcoord = tcoord.tz_localize(None)
        target = pd.Timestamp(b.extra["target_valid"])
        if getattr(target, "tzinfo", None) is not None:
            target = target.tz_localize(None)
        if target not in set(tcoord):
            raise ContentError(f"{p}: target valid time {target} absent from the time coordinate")
        self._note(decision="open_era5", sample_id=sample_id, kind="era5_target", lead=int(lead), path=str(p), target_valid=b.extra["target_valid"], sha256=b.sha256)
        b.extra["opened"] = True
        return obj, b

    def _frozen_path(self, kind: str) -> tuple[Path, str]:
        if kind not in self.frozen_allowed:
            raise RoleError(f"frozen kind {kind!r} is not permitted under purpose {self.purpose!r}")
        spec = FROZEN_KINDS.get(kind)
        if spec is None:
            raise RoleError(f"unknown frozen kind {kind!r}")
        p = Path(spec["path"])
        lock_e = self.lock.get("frozen", {}).get(kind)
        if lock_e is None or not lock_e.get("sha256"):
            raise StaleCacheError(f"frozen kind {kind} has no locked SHA256")
        if lock_e.get("path") and Path(lock_e["path"]).resolve() != p.resolve():
            raise PathError(f"frozen lock path differs from canonical {kind}")
        return p, lock_e["sha256"]

    def frozen_path_verified(self, kind: str) -> tuple[Path, str]:
        p, sha = self._frozen_path(kind)
        if not p.exists() or not p.is_file():
            raise PathError(f"frozen file missing: {p}")
        if p.is_symlink():
            raise PathError(f"frozen file {p} is a symlink")
        actual = _file_sha(p)
        if actual != sha:
            raise ContentError(f"{p}: content sha {actual[:16]} != locked {sha[:16]}")
        self._note(decision="frozen_verify", kind=kind, path=str(p), sha256=actual)
        return p, actual

    def frozen_bytes(self, kind: str) -> bytes:
        p, sha = self._frozen_path(kind)
        if not p.exists() or not p.is_file():
            raise PathError(f"frozen file missing: {p}")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ContentError(f"{p}: content sha != locked {sha[:16]}")
        self._note(decision="frozen_read", kind=kind, path=str(p), sha256=sha, bytes=len(data))
        return data

    def frozen_npz_bytes(self, kind: str):
        data = self.frozen_bytes(kind)
        return np.load(io.BytesIO(data), allow_pickle=False)
