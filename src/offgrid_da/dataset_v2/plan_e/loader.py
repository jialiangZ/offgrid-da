"""Signature loader for the frozen NC decade (no training here): verifies the freeze status, the statistics / weight signatures and the
fit-year scope on load; every sample read goes through the ``nc_fit`` binding (2008–2017 only — 2018+ IDs are refused before any open)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import common as C
from .binding import Binding, RoleError
from ..access import assert_fit_scope


def freeze_status(run_dir: Path | None = None) -> dict:
    p = (run_dir or C.RUN_DIR) / "freeze/NC_status.json"
    if not p.exists():
        raise FileNotFoundError(f"no freeze status at {p}")
    return C.read_json(p)


def nc_terminal(st: dict, run_dir: Path | None = None) -> bool:
    """Terminal NC_READY only: status NC_READY AND the fresh-process reload verified (reload_ok True) AND no pending flag AND the terminal
    marker exists AND a release signature is bound.  A provisional / pending / failed-reload status is never trainable."""
    if st.get("status") != "NC_READY" or st.get("reload_ok") is not True or st.get("reload_pending"):
        return False
    return bool(st.get("release_signature")) and ((run_dir is None) or (Path(run_dir) / "freeze/NC_READY.json").exists())


def _verified_stats(run_dir: Path) -> dict:
    ss = C.read_json(run_dir / "stats/state_stats.json"); lw = C.read_json(run_dir / "stats/loss_weights.json")
    import hashlib
    for name, doc, keys in (("state", ss, ("raw_train_mean", "raw_train_std", "fit_years", "train_cycles")), ("loss", lw, ("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles"))):
        h = hashlib.sha256(json.dumps({k: doc[k] for k in keys}, sort_keys=True).encode()).hexdigest()
        if h != doc["sha256"]:
            raise PermissionError(f"{name} statistics signature mismatch — stale / edited file")
    assert_fit_scope("nc", ss["fit_years"], "NC loader statistics"); assert_fit_scope("nc", lw["fit_years"], "NC loader loss weights")
    if ss["train_cycles"] != 14612:
        raise PermissionError(f"NC statistics fitted on {ss['train_cycles']} cycles, expected 14,612")
    return {"state": ss, "loss": lw}


def load_nc_stats(run_dir: Path | None = None) -> dict:
    """Public loader entry: TERMINAL freeze only.  Refuses a provisional / pending NC_READY (written before the fresh-process reload
    verified it), a failed reload, a missing terminal marker, statistics whose recorded signatures do not match, and any fit-year scope
    outside 2008–2017 — all before any sample is opened."""
    run_dir = Path(run_dir or C.RUN_DIR); st = freeze_status(run_dir)
    if st.get("reload_pending") or st.get("reload_ok") is not True:
        raise PermissionError(f"NC data is provisional (reload_pending={st.get('reload_pending')}, reload_ok={st.get('reload_ok')}) — loader refuses a non-terminal freeze")
    if st.get("status") != "NC_READY" or not (run_dir / "freeze/NC_READY.json").exists() or not st.get("release_signature"):
        raise PermissionError(f"NC data is {st.get('status')} — loader refuses (not frozen / incomplete / no terminal marker)")
    out = _verified_stats(run_dir); ss, lw = out["state"], out["loss"]
    if ss["sha256"] + lw["sha256"] != st["loader"]["signature"]:
        raise PermissionError("statistics do not match the frozen loader signature")
    return {"state": ss, "loss": lw, "freeze": st}


def verify_stats_for_reload(run_dir: Path | None = None) -> dict:
    """PRIVATE verification entry used only by the freeze's fresh-process reload test while the provisional status is pending: verifies the
    statistics signatures and the fit-year scope exactly like the public loader, but never exposes a loader for a pending freeze (the public
    ``load_nc_stats`` refuses the same file).  Not a training / reading permission."""
    run_dir = Path(run_dir or C.RUN_DIR); st = freeze_status(run_dir)
    if st.get("status") != "NC_READY" or not st.get("reload_pending") or not (run_dir / "stats/state_stats.json").exists():
        raise PermissionError("reload verification expects the provisional pending status")
    out = _verified_stats(run_dir)
    if out["state"]["sha256"] + out["loss"]["sha256"] != st["loader"]["signature"]:
        raise PermissionError("statistics do not match the frozen loader signature")
    return {"state": out["state"], "loss": out["loss"], "freeze": st}


def refused_while_pending(run_dir: Path | None = None) -> bool:
    """True when the PUBLIC loader refuses the current (pending) status — proves the provisional NC_READY is not published as trainable."""
    try:
        load_nc_stats(run_dir); return False
    except PermissionError:
        return True


class NCLoader:
    """Physical-unit reader of (background, ERA5 target) pairs for nc_train only, with the NC normalisation applied at the boundary."""

    def __init__(self, run_dir: Path | None = None):
        self.stats = load_nc_stats(run_dir); self.mean = np.asarray(self.stats["state"]["raw_train_mean"]); self.std = np.asarray(self.stats["state"]["raw_train_std"])
        self.binding = Binding("nc_fit"); self.binding.load_published_manifests()

    def __len__(self):
        return self.stats["state"]["train_cycles"]

    def __getitem__(self, sample_id: str) -> dict:
        with self.binding.open_numeric(sample_id, "background") as z:            # refuses anything outside 2008–2017 before opening
            bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float32)
        from . import era5 as E5
        tg = E5.target(_valid(sample_id))
        x = (bg.astype(np.float64) - self.mean[:, None, None]) / self.std[:, None, None]
        back = x * self.std[:, None, None] + self.mean[:, None, None]
        if not np.allclose(back, bg, rtol=1e-6, atol=1e-6):
            raise ValueError("normalisation round trip failed")
        return {"sample_id": sample_id, "background": bg, "target": tg, "background_normalized": x.astype(np.float32), "target_normalized": ((tg.astype(np.float64) - self.mean[:, None, None]) / self.std[:, None, None]).astype(np.float32)}


def _valid(sample_id: str):
    import pandas as pd
    return pd.Timestamp(sample_id.replace("T", " ").replace("Z", ""))


def reload_test() -> dict:
    """Year gate in a fresh process: 2018 / 2021 / 2023 IDs refused before any open; a 2008 ID resolves when published."""
    out = {"checks": {}}
    b = Binding("nc_fit"); b.load_published_manifests()
    for sid in ("20180101T00Z", "20210101T00Z", "20230101T00Z"):
        try:
            b.bind(sid, "background"); out["checks"][sid] = "ALLOWED (unexpected)"
        except RoleError as e:
            out["checks"][sid] = f"refused: {type(e).__name__}"
        except Exception as e:  # noqa: BLE001
            out["checks"][sid] = f"refused: {type(e).__name__}"    # PathError for missing files is still a refusal before any numeric read
    try:
        bb = b.bind("20080101T00Z", "background"); out["checks"]["20080101T00Z"] = "resolved" if bb.sha256 else "unpublished"
    except Exception as e:  # noqa: BLE001
        out["checks"]["20080101T00Z"] = f"{type(e).__name__}"
    out["ok"] = all(v.startswith("refused") for k, v in out["checks"].items() if not k.startswith("2008")) and out["checks"]["20080101T00Z"] == "resolved"
    return out
