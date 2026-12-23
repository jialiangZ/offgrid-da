"""D5.3b — seal closeout (metadata only).  F1–F4 of docs/DATASET_V2_PLAN_E_D53B_CLOSEOUT.md, on synthetic fixtures only (the real run root is
never touched; no real 2023 numeric artefact is opened anywhere in this file).

  F1  Binding: for 2023 (primary_test) the permission gate (SEALED / live OPEN permit) precedes every path check and IO, at bind / open_numeric /
      read_bytes_checked and at every prep2023 sub-entry; the canonical 2023 background path is the monthly published layout.
  F2  seal2023 is a verified transaction (integrity predicates, lock, closed entry, terminal NC, valid release); never overwrites a seal;
      the metadata-only corrective closeout (dry-run → apply) publishes a versioned successor certificate with an atomic CURRENT pointer.
  F3  METAR count columns are filled from the V1 manifest (n_records / n_tokens_context_latest / n_heldout) by a 1:1 join; empty = missing evidence.
  F4  the public NC loader accepts only the terminal NC_READY; the private reload verification never exposes a loader.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import binding as B  # noqa: E402
from offgrid_da.dataset_v2.plan_e import prep2023 as P  # noqa: E402
from offgrid_da.dataset_v2.plan_e import prep2023_cli as PC  # noqa: E402
from offgrid_da.dataset_v2.plan_e import release as REL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import loader as L  # noqa: E402
from offgrid_da.dataset_v2.plan_e import stats_freeze as SF  # noqa: E402

LEGAL_KINDS = ("era5", "background", "metar_view", "aircraft_view", "drifter_view", "frame", "frame_dependency", "nnja_raw", "metar_partition")
REPRESENTATIVE = {"first": "20230101T00Z", "cross-month": "20230715T12Z", "last": "20231231T18Z"}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Synthetic run root with existing (synthetic) files for every legal 2023 kind + the real (read-only) calendar."""
    run = tmp_path / "run"; p23 = run / "prep2023"; (p23 / "v1root/cycles").mkdir(parents=True)
    era = tmp_path / "era5"; era.mkdir(); frames = run / "frames/2023"; frames.mkdir(parents=True)
    monkeypatch.setattr(C, "RUN_DIR", run); monkeypatch.setattr(C, "ERA5_ARCHES_DIR", era)
    for name, val in (("P23", p23), ("V1ROOT", p23 / "v1root"), ("NNJA_RAW", p23 / "nnja"), ("METAR_CACHE", p23 / "metar_cache"), ("REMOTE_EVIDENCE", run / "ev.json")):
        monkeypatch.setattr(P, name, val)
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"signature": "s" * 64, "run_code_sha256": "c" * 64})
    monkeypatch.setattr(C, "ensure_run_root", lambda create=True: {})
    for h in (0, 12, 18):
        (era / f"era5_240_2023_{h}h.nc").write_bytes(b"synthetic-era5")
    for sid in REPRESENTATIVE.values():
        st = C.stamp_of(pd.Timestamp(sid.replace("T", " ").replace("Z", ""))); m = pd.Timestamp(sid.replace("T", " ").replace("Z", "")).strftime("%Y-%m")
        for d in (p23 / f"months/{m}/backgrounds", *(p23 / "v1root/cycles" / s / "2023" for s in ("metar", "aircraft", "drifter"))):
            d.mkdir(parents=True, exist_ok=True)
        (p23 / f"months/{m}/backgrounds" / f"background_{st}.npz").write_bytes(b"synthetic-bg")
        for s in ("metar", "aircraft", "drifter"):
            (p23 / "v1root/cycles" / s / "2023" / f"{st}.npz").write_bytes(b"synthetic-view")
    for f in ("2022123112", "2022123118", "2023010100", "2023071506", "2023123112"):
        (frames / f"{f}.npy.zst").write_bytes(b"synthetic-frame")
    for stream in ("aircar", "sfcshp"):
        for rel in ("2022/12/gdas.20221231.t18z", "2023/01/gdas.20230101.t00z", "2023/07/gdas.20230715.t06z", "2023/12/gdas.20231231.t12z"):
            d = p23 / f"nnja/{stream}/{rel[:7]}"; d.mkdir(parents=True, exist_ok=True); (d / f"{rel.split('/')[-1]}.{stream}.bufr_d.nr").write_bytes(b"synthetic-bufr")
    return run


def _open(run: Path, pid=None, root_=None, age_h=0.0, extra=""):
    p = run / "prep2023"; p.mkdir(parents=True, exist_ok=True); ts = pd.Timestamp.now() - pd.Timedelta(hours=age_h)
    (p / "OPEN").write_text(f"{ts:%Y-%m-%dT%H:%M:%S} pid={pid if pid is not None else os.getpid()} steps=test root={Path(root_ or run).resolve()}{extra}\n")


def _sealed(run: Path):
    (run / "prep2023/SEALED.json").write_text(json.dumps({"sealed_at": "synthetic", "files": {}}))


class Spy:
    """Opener spy: counts calls, never reads a file."""
    def __init__(self): self.calls = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); return Stub()


class Stub:
    files = []
    def __getitem__(self, k): return pd.Index([pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-15 12:00"), pd.Timestamp("2023-12-31 18:00")])


STATES = {"sealed": (B.SealedError, lambda run: _sealed(run)), "no_open": (B.AuthorizationError, lambda run: None),
          "open_dead_holder": (B.AuthorizationError, lambda run: _open(run, pid=999999)), "open_foreign_root": (B.AuthorizationError, lambda run: _open(run, root_=run.parent / "other")),
          "open_expired": (B.AuthorizationError, lambda run: _open(run, age_h=49)), "open_without_pid": (B.AuthorizationError, lambda run: (run / "prep2023/OPEN").write_text("no pid here\n")),
          "sealed_with_live_open": (B.SealedError, lambda run: (_open(run), _sealed(run)))}


@pytest.mark.parametrize("state", list(STATES))
def test_f1_gate_refuses_every_legal_2023_kind_before_path_or_io(root, state):
    exc, setup = STATES[state]; setup(root)
    for files_present in (True, False):                                                   # the refusal must not depend on whether the file exists
        if not files_present:
            for p in root.rglob("*"):
                if p.is_file() and p.name != "OPEN" and p.name != "SEALED.json": p.unlink()
        spy = Spy(); b = B.Binding("prep2023", C.active_calendar())
        for kind in LEGAL_KINDS:
            for sid in REPRESENTATIVE.values():
                kw = {"offset_h": 6, "stream": "sfcshp"} if kind == "nnja_raw" else ({"offset_h": 12} if kind == "frame_dependency" else {})
                with pytest.raises(exc):
                    b.bind(sid, kind, **kw)
                with pytest.raises(exc):
                    b.open_numeric(sid, kind, opener=spy, **kw) if kind not in ("frame", "frame_dependency", "nnja_raw", "metar_partition") else b.read_bytes_checked(B.Bound(sid, pd.Timestamp("2023-01-01"), "primary_test", kind, "prep2023", Path("/nonexistent"), None))
        assert spy.calls == [] and not (root / "prep2023/closeout").exists()


def test_f1_live_permit_positive_monthly_layout_and_manifests(root):
    _open(root); b = B.Binding("prep2023", C.active_calendar()); spy = Spy()
    assert b.canonical("20230715T12Z", "background")[0] == root / "prep2023/months/2023-07/backgrounds/background_20230715T12.npz"   # monthly published layout
    with pytest.raises(B.StaleCacheError):
        b.bind("20230715T12Z", "background")                                               # a background is readable only through a published manifest
    assert b.bind("20230101T00Z", "frame_dependency", offset_h=12).embedded_time == "2022123112"
    ob = root / "prep2023/nnja/sfcshp/2022/12/gdas.20221231.t18z.sfcshp.bufr_d.nr"; ob2 = root / "prep2023/nnja/sfcshp/2023/01/gdas.20230101.t00z.sfcshp.bufr_d.nr"
    b2 = B.Binding("prep2023", C.active_calendar(), {"nnja_ledger": {str(ob): hashlib.sha256(ob.read_bytes()).hexdigest(), str(ob2): hashlib.sha256(ob2.read_bytes()).hexdigest()}})
    assert b2.bind("20230101T00Z", "nnja_raw", offset_h=6, stream="sfcshp").path.name == "gdas.20221231.t18z.sfcshp.bufr_d.nr"   # published ledger sha required (StaleCacheError otherwise)
    assert b.bind("20231231T18Z", "era5").path.name == "era5_240_2023_18h.nc"
    assert b.bind("20230715T12Z", "drifter_view").path.parent == root / "prep2023/v1root/cycles/drifter/2023"
    for kind, sid in (("era5", "20230101T00Z"), ("metar_view", "20230715T12Z"), ("aircraft_view", "20231231T18Z"), ("drifter_view", "20230101T00Z")):
        b.open_numeric(sid, kind, opener=spy)                                               # authorised, unsealed, existing synthetic file → the opener runs once
    assert len(spy.calls) == 4
    with pytest.raises(B.RoleError):
        B.Binding("metadata", C.active_calendar()).bind("20230101T00Z", "era5")            # metadata grants no numeric read, permit or not
    with pytest.raises(B.RoleError):
        B.Binding("prep2023", C.active_calendar()).bind("20230101T00Z", "innovation")      # illegal kind is a separate refusal type
    with pytest.raises(B.PathError):
        B.Binding("prep2023", C.active_calendar()).bind("2023071512Z", "era5")             # malformed ID: path-type refusal, not a seal-gate proof


def test_f1_bound_obtained_before_seal_is_dead_afterwards(root, monkeypatch):
    _open(root); b = B.Binding("prep2023", C.active_calendar()); spy = Spy()
    bd = b.bind("20230715T12Z", "drifter_view"); fr = b.bind("20230101T00Z", "frame_dependency", offset_h=12)
    _sealed(root)
    def no_read(self): raise AssertionError("read_bytes reached the filesystem after the seal")
    monkeypatch.setattr(Path, "read_bytes", no_read)
    with pytest.raises(B.SealedError):
        b.read_bytes_checked(fr)
    with pytest.raises(B.SealedError):
        b.open_numeric("20230715T12Z", "drifter_view", opener=spy)
    with pytest.raises(B.SealedError):
        b._precheck(bd, require_manifest=False)
    assert spy.calls == []


def test_f1_every_prep2023_sub_entry_requires_the_permit(root, monkeypatch):
    _sealed(root)
    for fn in (P.backgrounds, P.era5_identity, P.metar_fetch, P.metar_view, P.nnja_inventory, P.nnja_download, P.nnja_decode, P.nnja_views, P.tables):
        with pytest.raises(B.SealedError):
            fn() if fn not in (P.backgrounds,) else fn(3)
    (root / "prep2023/SEALED.json").unlink()
    for fn in (P.era5_identity, P.metar_fetch, P.metar_view, P.nnja_inventory, P.nnja_download, P.nnja_decode, P.nnja_views, P.tables):
        with pytest.raises(B.AuthorizationError):
            fn()                                                                             # closed by default
    _open(root, pid=999999)                                                                 # dead holder = stale = closed
    with pytest.raises(B.AuthorizationError):
        P.tables()
    assert B.prep_permit(root)["reason"].startswith("OPEN holder pid 999999")


def test_f1_manifests_resolve_the_monthly_layout_and_refuse_mismatch(root):
    _open(root); cal = C.active_calendar(); ids = [c["sample_id"] for c in cal["cycles"] if c["year"] == 2023][:3]
    samples = []
    for sid in ids:
        v = pd.Timestamp(sid.replace("T", " ").replace("Z", "")); f = f"background_{C.stamp_of(v)}.npz"; d = root / f"prep2023/months/{v:%Y-%m}/backgrounds"; d.mkdir(parents=True, exist_ok=True); (d / f).write_bytes(b"x" * 10)
        samples.append({"sample_id": sid, "valid_utc": sid.replace("T", " ").replace("Z", "") + "Z", "file": f, "sha256": hashlib.sha256(b"x" * 10).hexdigest()})
        C.atomic_json(root / f"prep2023/months/{v:%Y-%m}/manifest.json", {"status": "published", "role": "primary_test", "samples": [samples[-1]]})
    C.atomic_json(root / "prep2023/backgrounds_manifest.json", {"status": "published", "n": 3, "per_phase": {"0": 3}, "samples": samples})
    b = B.Binding("prep2023", cal); assert b.load_published_manifests() == 2
    assert b.bind(ids[0], "background").sha256 == samples[0]["sha256"] and str(b.bind(ids[0], "background").path) in b.manifests["prep2023"]
    # a monthly manifest disagreeing with the annual one (sha) refuses to load
    m = C.read_json(root / "prep2023/months/2023-01/manifest.json"); m["samples"][0]["sha256"] = "0" * 64; C.atomic_json(root / "prep2023/months/2023-01/manifest.json", m)
    with pytest.raises(B.StaleCacheError):
        B.Binding("prep2023", cal).load_published_manifests()
    # a file name that does not match the valid time is refused even in the annual manifest
    m["samples"][0]["sha256"] = samples[0]["sha256"]; C.atomic_json(root / "prep2023/months/2023-01/manifest.json", m)
    a = C.read_json(root / "prep2023/backgrounds_manifest.json"); a["samples"][0]["file"] = "background_19990101T00.npz"; C.atomic_json(root / "prep2023/backgrounds_manifest.json", a)
    with pytest.raises(B.StaleCacheError):
        B.Binding("prep2023", cal).load_published_manifests()
    a["samples"][0]["file"] = samples[0]["file"]; C.atomic_json(root / "prep2023/backgrounds_manifest.json", a)
    mm = root / "prep2023/months/2023-02"; mm.mkdir(); C.atomic_json(mm / "manifest.json", {"status": "published", "samples": [dict(samples[0], file="background_20230101T00.npz")]})   # piece outside its month
    with pytest.raises(B.StaleCacheError):
        B.Binding("prep2023", cal).load_published_manifests()


# ---------------------------------------------------------------------------------------------- F4 (NC terminal state machine)
def _stats(run: Path):
    def doc(keys, **vals):
        d = {k: vals[k] for k in keys}; d["sha256"] = hashlib.sha256(json.dumps({k: d[k] for k in keys}, sort_keys=True).encode()).hexdigest(); return d
    ss = doc(("raw_train_mean", "raw_train_std", "fit_years", "train_cycles"), raw_train_mean=[0.0], raw_train_std=[1.0], fit_years=list(range(2008, 2018)), train_cycles=14612)
    lw = doc(("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles"), loss_weights=[1.0], effective_normalized_error_scale=[1.0], fit_years=list(range(2008, 2018)), cycles=14612)
    (run / "stats").mkdir(parents=True, exist_ok=True); (run / "freeze").mkdir(parents=True, exist_ok=True)
    (run / "stats/state_stats.json").write_text(json.dumps(ss)); (run / "stats/loss_weights.json").write_text(json.dumps(lw)); return ss, lw


def test_f4_public_loader_terminal_only(tmp_path):
    run = tmp_path / "run"; ss, lw = _stats(run); sig = ss["sha256"] + lw["sha256"]
    def status(**kw):
        C.atomic_json(run / "freeze/NC_status.json", {"loader": {"signature": sig}, **kw})
    status(status="NC_READY", reload_ok=None, reload_pending=True, release_signature="r")
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)
    assert L.refused_while_pending(run) and L.verify_stats_for_reload(run)["state"]["train_cycles"] == 14612
    status(status="NC_READY", reload_ok=False, release_signature="r")
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)
    with pytest.raises(PermissionError):
        L.verify_stats_for_reload(run)                                                      # never a loader for a non-pending status
    status(status="NC_READY", reload_ok=True, release_signature="r"); C.atomic_json(run / "freeze/NC_READY.json", {"x": 1})
    assert L.load_nc_stats(run)["loss"]["cycles"] == 14612 and SF.nc_ready.__name__ == "nc_ready"
    (run / "freeze/NC_READY.json").unlink()
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)                                                                 # marker missing
    C.atomic_json(run / "freeze/NC_READY.json", {"x": 1})
    bad = json.loads((run / "stats/state_stats.json").read_text()); bad["raw_train_mean"][0] = 5.0; (run / "stats/state_stats.json").write_text(json.dumps(bad))
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)                                                                 # statistics signature mismatch
    ss2, _ = _stats(run); ss2["fit_years"] = list(range(2008, 2019)); ss2["sha256"] = hashlib.sha256(json.dumps({k: ss2[k] for k in ("raw_train_mean", "raw_train_std", "fit_years", "train_cycles")}, sort_keys=True).encode()).hexdigest()
    (run / "stats/state_stats.json").write_text(json.dumps(ss2)); status(status="NC_READY", reload_ok=True, release_signature="r", loader={"signature": ss2["sha256"] + lw["sha256"]})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)                                                                 # fit-year scope outside 2008–2017 (2018 included)


# ---------------------------------------------------------------------------------------------- F2 / F3 synthetic consistent set
def _consistent_set(run: Path, fill_counts=True):
    """A synthetic but internally consistent 2023 preparation (1,460 cycles, anchor 1,095 / 10 / 355, 349 / 354) built from the real calendar."""
    cal = C.active_calendar(); cyc = [c for c in cal["cycles"] if c["year"] == 2023]; p23 = run / "prep2023"
    rows = []; by_month = {}
    for c in cyc:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); by_month.setdefault(v.month, []).append(c)
    gap = set(); partial = set()
    apr_jun = [c for m in (4, 5, 6) for c in by_month[m]]; others = [c for m in by_month if m not in (4, 5, 6) for c in by_month[m]]
    for c in apr_jun[:349]: gap.add(c["sample_id"])
    for c in apr_jun[349:354]: partial.add(c["sample_id"])
    for c in others[:6]: gap.add(c["sample_id"])
    for c in others[6:11]: partial.add(c["sample_id"])
    samples = []; det = []; funnels = {"aircraft": [], "drifter": []}; sha_by = {}
    for c in cyc:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); sid = c["sample_id"]; st = C.stamp_of(v); f = f"background_{st}.npz"; sha = hashlib.sha256(f"{sid}".encode()).hexdigest(); sha_by[sid] = sha
        d = p23 / f"months/{v:%Y-%m}/backgrounds"; d.mkdir(parents=True, exist_ok=True); (d / f).write_bytes(b"b")
        samples.append({"sample_id": sid, "valid_utc": c["valid_utc"], "file": f, "sha256": sha})
        astat = "archive_missing" if sid in gap else ("partial_archive" if sid in partial else "ok"); al = "fully_missing" if sid in gap else ("partial" if sid in partial else "complete")
        n_rec, n_tok, n_held = 1000 + v.hour, 700 + v.hour, 200 + v.hour
        det.append({"valid": c["valid_utc"].replace("Z", "") + "+00:00", "status": "ok", "n_records": n_rec, "n_tokens_context_latest": n_tok, "n_heldout": n_held, "n_stations": 900})
        for s, stat_ in (("aircraft", astat), ("drifter", "ok")):
            funnels[s].append({"valid": c["valid_utc"].replace("Z", "") + "+00:00", "status": stat_})
        rows.append({"sample_id": sid, "valid_utc": c["valid_utc"], "year": 2023, "month": v.month, "phase_utc": v.hour, "season": "DJF", "background_present": True, "background_sha256": sha, "era5_present": True,
                     "metar_view_present": True, "metar_status": "ok", **({"metar_records": n_rec, "metar_tokens": n_tok, "metar_heldout": n_held} if fill_counts else {"metar_records": None, "metar_tokens": None, "metar_heldout": None}),
                     "metar_missing_reason": "ok", "aircraft_d4_listing": al, "aircraft_download_status": "complete", "aircraft_download": "complete", "aircraft_view_status": astat, "aircraft_missing_reason": "ok" if astat == "ok" else "archive_gap",
                     "drifter_d4_listing": "complete", "drifter_download_status": "complete", "drifter_download": "complete", "drifter_view_status": "ok", "drifter_missing_reason": "ok",
                     "source_gap_aircar": al != "complete", "transfer_or_decode_failure_aircar": False, "transfer_or_decode_failure_drifter": False, "complete": astat == "ok", "complete_without_acars": True, "non_complete": astat != "ok", "missing_reasons": ""})
    df = pd.DataFrame(rows).sort_values("sample_id"); T = p23 / "tables"; T.mkdir(parents=True, exist_ok=True); df.to_csv(T / "cycles_2023_status.csv", index=False)
    C.atomic_json(p23 / "backgrounds_manifest.json", {"status": "published", "n": 1460, "per_phase": {"0": 365, "6": 365, "12": 365, "18": 365}, "samples": samples})
    for m in range(1, 13):
        C.atomic_json(p23 / f"months/2023-{m:02d}/manifest.json", {"status": "published", "role": "primary_test", "samples": [s for s in samples if int(s["valid_utc"][5:7]) == m]})
    d2 = df.copy()
    for col in ("complete", "complete_without_acars", "non_complete", "background_present", "era5_present", "metar_view_present", "source_gap_aircar", "transfer_or_decode_failure_aircar", "transfer_or_decode_failure_drifter"):
        d2[col] = d2[col].astype(str).str.lower().map({"true": True, "false": False}) if d2[col].dtype == object else d2[col]
    nums = P.recount(d2)
    summary = {k: nums[k] for k in ("theoretical", "complete", "non_complete", "complete_without_acars", "backgrounds", "era5", "metar_view", "aircraft_view_ok", "drifter_view_ok", "source_gap_aircar_cycles")}
    summary["transfer_or_decode_failure_cycles"] = {**nums["transfer_or_decode_failure"], "note": "n"}; summary["anchor_2023_aircar"] = {"matches_plan_anchor": True}
    C.atomic_json(T / "summary_2023.json", summary)
    C.atomic_json(T / "subsets.json", {"main": {"n": 1460, "ids": df["sample_id"].tolist()}, "complete": {"n": int(d2["complete"].sum()), "ids": df[d2["complete"]]["sample_id"].tolist()},
                                        "non_complete": {"n": int(d2["non_complete"].sum()), "ids": df[d2["non_complete"]]["sample_id"].tolist()}, "complete_without_acars": {"n": int(d2["complete_without_acars"].sum()), "ids": df[d2["complete_without_acars"]]["sample_id"].tolist()}})
    for name, g in P._group_tables(d2).items(): g.to_csv(T / f"{name}.csv", index=False)
    C.atomic_json(p23 / "v1root/cycles/metar/manifest.json", {"cycles_detail": det, "problems": []})
    for s, fr in funnels.items():
        pd.DataFrame(fr).to_csv(p23 / f"v1root/cycles/{s}/funnel.csv", index=False); C.atomic_json(p23 / f"v1root/cycles/{s}/manifest.json", {"cycles": 1460, "status_counts": nums[f"{s}_status"]})
    C.atomic_json(p23 / "v1root/raw/ledger_summary.json", {"status": "complete", "failures": [], "plan_objects": 2562}); C.atomic_json(p23 / "v1root/raw/verify.json", {"ok": True, "checked": 2562}); C.atomic_json(p23 / "v1root/canonical/summary.json", {"errors": 0, "objects": 2562, "rows": 1})
    C.atomic_json(p23 / "era5_identity.json", {"contract_ok": True, "grid_max_abs_diff_deg": {"lat": 1e-14, "lon": 1e-14}, "contract_vs_2022": {str(h): {"lat_equal_2022": True, "lon_equal_2022": True, "level_equal_2022": True, "vars_equal_2022": True, "n_times": 365} for h in (0, 6, 12, 18)}})
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": True, "release_signature": "r", "n_samples": 14612, "stats": {"files": {}}}); C.atomic_json(run / "freeze/NC_READY.json", {"x": 1})
    return df, gap, partial


@pytest.fixture
def consistent(root):
    df, gap, partial = _consistent_set(root); return df, gap, partial


def test_f2_integrity_passes_on_the_consistent_set_and_fails_hard(root, consistent):
    df, gap, partial = consistent
    rep = P.materials_integrity(); assert rep["ok"], [k for k, v in rep["checks"].items() if not v["pass"]]
    assert rep["numbers"]["complete"] == 1095 and rep["numbers"]["non_complete"] == 365 and rep["numbers"]["fully_missing_apr_jun"] == 349 and rep["numbers"]["non_complete_apr_jun"] == 354 and rep["access"]["numeric_opens"] == 0
    T = root / "prep2023/tables"
    def breaks(mutate, expect_check):
        backup = {p.name: p.read_bytes() for p in T.glob("*")}
        mutate(); rep = P.materials_integrity(); assert not rep["ok"] and any(not rep["checks"][k]["pass"] for k in expect_check), (mutate, [k for k, v in rep["checks"].items() if not v["pass"]])
        for n, b in backup.items(): (T / n).write_bytes(b)
    breaks(lambda: C.atomic_json(T / "summary_2023.json", {**C.read_json(T / "summary_2023.json"), "complete": 0}), ["summary_equals_recount"])             # F2: complete=0 summary
    breaks(lambda: (T / "by_month.csv").unlink(), ["by_month_equals_recount"])
    breaks(lambda: (T / "subsets.json").write_text(json.dumps({"main": {"n": 1, "ids": ["x"]}, "complete": {"n": 0, "ids": []}, "non_complete": {"n": 0, "ids": []}, "complete_without_acars": {"n": 0, "ids": []}})), ["subsets_equal_table"])
    d = pd.read_csv(T / "cycles_2023_status.csv"); d.loc[1, "sample_id"] = d.loc[0, "sample_id"]; d.to_csv(T / "cycles_2023_status.csv", index=False); breaks(lambda: None, ["table_1460_unique_calendar_exact"])
    d = pd.read_csv(T / "cycles_2023_status.csv"); d["metar_records"] = None; d.to_csv(T / "cycles_2023_status.csv", index=False); breaks(lambda: None, ["metar_count_columns_filled_from_manifest"])   # F3: empty counts = missing evidence
    d = pd.read_csv(T / "cycles_2023_status.csv"); d.loc[d.index[-1], "aircraft_view_status"] = "ok" if d.loc[d.index[-1], "aircraft_view_status"] != "ok" else "x"; d.to_csv(T / "cycles_2023_status.csv", index=False)
    breaks(lambda: None, ["aircraft_funnel_equals_table", "summary_equals_recount"])
    breaks(lambda: C.atomic_json(root / "prep2023/era5_identity.json", {**C.read_json(root / "prep2023/era5_identity.json"), "contract_ok": False}), ["era5_identity_contract_ok"])
    breaks(lambda: C.atomic_json(root / "prep2023/v1root/raw/ledger_summary.json", {"status": "incomplete", "failures": [1], "plan_objects": 2562}), ["nnja_download_complete_verified"])
    breaks(lambda: C.atomic_json(root / "freeze/NC_status.json", {**C.read_json(root / "freeze/NC_status.json"), "reload_pending": True}), ["nc_ready_terminal"])
    breaks(lambda: C.atomic_json(root / "prep2023/months/2023-01/manifest.json", {**C.read_json(root / "prep2023/months/2023-01/manifest.json"), "samples": C.read_json(root / "prep2023/months/2023-01/manifest.json")["samples"][:-1]}), ["monthly_manifests_12_published", "annual_equals_monthly"])
    breaks(lambda: (root / "prep2023/months/2023-01/backgrounds" / C.read_json(root / "prep2023/months/2023-01/manifest.json")["samples"][0]["file"]).unlink(), ["background_pieces_stat_regular_nonempty"])


def test_f2_seal_is_a_verified_transaction_that_never_overwrites(root, consistent):
    df, gap, partial = consistent; p23 = root / "prep2023"
    _open(root)
    with pytest.raises(B.AuthorizationError):
        P.seal()                                                                             # an OPEN marker (live) blocks sealing
    (p23 / "OPEN").unlink(); _open(root, pid=999999)
    with pytest.raises(B.AuthorizationError):
        P.seal()                                                                             # a stale OPEN blocks sealing too
    (p23 / "OPEN").unlink()
    d = pd.read_csv(p23 / "tables/cycles_2023_status.csv"); d["metar_records"] = None; d.to_csv(p23 / "tables/cycles_2023_status.csv", index=False)
    with pytest.raises(RuntimeError):
        P.seal()                                                                             # F3 empty counts → integrity failure → no certificate
    assert not (p23 / "SEALED.json").exists()
    _consistent_set(root)
    doc = P.seal(); assert (p23 / "SEALED.json").exists() and doc["kind"] == "seal2023" and doc["release_signature"] == "s" * 64 and doc["nc_ready"]["release_signature_at_freeze"] == "r" and set(doc["integrity_checks"].values()) == {True}
    before = C.sha256_file(p23 / "SEALED.json")
    with pytest.raises(B.SealedError):
        P.seal()                                                                             # never overwritten / re-issued
    args = type("A", (), {})(); args.i_accept_prep_only = True; args.step = "tables"; args.gpu = 3; args.workers = 2
    with pytest.raises(SystemExit):
        PC.cmd_seal(args)
    assert C.sha256_file(p23 / "SEALED.json") == before
    with pytest.raises(B.SealedError):
        P.require_open()
    _open(root)
    with pytest.raises(B.SealedError):
        P.require_open()                                                                    # sealed even with a live OPEN


def test_f2_closeout_dryrun_apply_idempotent_and_refuses_inconsistency(root, consistent, tmp_path):
    df, gap, partial = consistent; p23 = root / "prep2023"
    # the historical situation: an OLD (unverified) certificate over tables with the three F3 columns empty
    d = pd.read_csv(p23 / "tables/cycles_2023_status.csv"); d["metar_records"] = None; d["metar_tokens"] = None; d["metar_heldout"] = None; d.to_csv(p23 / "tables/cycles_2023_status.csv", index=False)
    old_tables = {str(p.relative_to(p23)): C.sha256_file(p) for p in sorted((p23 / "tables").glob("*")) + [p23 / "backgrounds_manifest.json", p23 / "era5_identity.json"]}
    C.atomic_json(p23 / "SEALED.json", {"sealed_at": "2026-12-23T18:09:47", "git_head": "old", "plan_sha": "old", "files": old_tables}); C.atomic_json(p23 / "SEALED_superseded_1_20261223T172049.json", {"sealed_at": "2026-12-23T17:20:49", "files": {}})
    sealed_before = C.sha256_file(p23 / "SEALED.json")
    ev = tmp_path / "ev.json"; ev.write_text(json.dumps({"passed": True})); neg = tmp_path / "neg.json"; neg.write_text(json.dumps({"checks": {"a": "refused: SealedError"}}))
    with pytest.raises(B.AuthorizationError):
        P.closeout("deadbeef", apply=True)                                                 # apply needs the evidence
    _open(root)
    with pytest.raises(B.AuthorizationError):
        P.closeout("deadbeef")                                                              # never with an OPEN marker
    (p23 / "OPEN").unlink()
    out = P.closeout("deadbeef", regression_json=ev, negative_json=neg)
    CO = P.closeout_dir(); cand = pd.read_csv(CO / "candidate/tables/cycles_2023_status.csv")
    assert out["mode"] == "dry-run" and out["integrity_ok"] and out["original_failed_checks"] == ["metar_count_columns_filled_from_manifest"] and not P.current_pointer().exists() and not (P.current_pointer().parent).exists()
    assert cand["metar_records"].notna().all() and out["correction"]["other_columns_unchanged"] and out["correction"]["changed_cells"] == {"metar_records": 1460, "metar_tokens": 1460, "metar_heldout": 1460}
    orig = C.read_json(CO / "original/tables/summary_2023.json"); assert (CO / "original/SEALED.json").exists() and C.sha256_file(CO / "original/SEALED.json") == sealed_before and (CO / "original/tables/cycles_2023_status.csv").exists()
    assert C.sha256_file(p23 / "SEALED.json") == sealed_before and not (p23 / "OPEN").exists()  # untouched
    # apply: successor certificate + atomic pointer; original seal kept and still the guard
    out = P.closeout("deadbeef", apply=True, regression_json=ev, negative_json=neg)
    assert out["published"] and P.current_pointer().exists() and C.sha256_file(p23 / "SEALED.json") == sealed_before and str(P.current_pointer()).startswith(str(root))   # pointer inside THIS run root only
    cur = C.read_json(P.current_pointer()); cert = C.read_json(CO / cur["certificate"]); assert cur["certificate_sha256"] == C.sha256_file(CO / cur["certificate"]) and cert["predecessor"]["SEALED_sha256"] == sealed_before and cert["plan"]["commit"] == "deadbeef"
    assert cert["nc_ready"]["release_signature_at_freeze"] == "r" and cert["release"]["signature"] == "s" * 64 and cert["evidence"]["regression"]["sha256"] == C.sha256_file(ev) and cert["candidate_tables"] and cert["original_tables"]
    assert all(cert["integrity_checks"].values()) and cert["original_integrity"]["metar_count_columns_filled_from_manifest"] is False
    with pytest.raises(B.SealedError):
        B.Binding("prep2023", C.active_calendar()).bind("20230101T00Z", "era5")
    _open(root)
    with pytest.raises(B.SealedError):
        P.require_open()                                                                    # CURRENT also closes the entry
    (p23 / "OPEN").unlink()
    out2 = P.closeout("deadbeef", apply=True, regression_json=ev, negative_json=neg); assert out2["published"] == "already (idempotent)"   # idempotent
    # version / signature inconsistency: the pointer names a certificate that no longer matches → refuse (original seal stays the guard)
    cur["certificate_sha256"] = "0" * 64; C.atomic_json(P.current_pointer(), cur)
    with pytest.raises(RuntimeError):
        P.closeout("deadbeef", apply=True, regression_json=ev, negative_json=neg)
    assert C.sha256_file(p23 / "SEALED.json") == sealed_before
    _open(root)
    with pytest.raises(B.AuthorizationError):
        P.closeout("deadbeef")                                                               # OPEN present → refused before anything else
    (p23 / "OPEN").unlink()
    (p23 / "SEALED.json").unlink()
    with pytest.raises(B.AuthorizationError):
        P.closeout("deadbeef")                                                               # without the original seal there is nothing to succeed


def test_f3_correction_join_1to1_missing_evidence_and_untouched_columns(tmp_path):
    T = tmp_path; csv = T / "cycles.csv"; man = T / "manifest.json"
    rows = [{"sample_id": "20230101T00Z", "valid_utc": "2023-01-01T00:00:00Z", "metar_records": None, "metar_tokens": None, "metar_heldout": None, "complete": True, "aircraft_view_status": "ok"},
            {"sample_id": "20230101T06Z", "valid_utc": "2023-01-01T06:00:00Z", "metar_records": None, "metar_tokens": None, "metar_heldout": None, "complete": False, "aircraft_view_status": "archive_missing"}]
    pd.DataFrame(rows).to_csv(csv, index=False)
    man.write_text(json.dumps({"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 1200, "n_tokens_context_latest": 800, "n_heldout": 230}, {"valid": "2023-01-01T06:00:00+00:00", "status": "cached"}]}))
    r = P.correct_metar_columns(csv, man); new = r["df"]
    assert new.loc[0, "metar_records"] == 1200 and new.loc[0, "metar_tokens"] == 800 and new.loc[0, "metar_heldout"] == 230 and pd.isna(new.loc[1, "metar_records"])     # cached row without counts = missing evidence, not 0
    assert r["rows_missing_counts"] == 1 and r["missing"][0]["sample_id"] == "20230101T06Z" and r["other_columns_unchanged"] and r["changed_cells"]["metar_records"] == 1 and r["join"]["csv_unknown_to_manifest"] == []
    assert new["complete"].tolist() == [True, False] and new["aircraft_view_status"].tolist() == ["ok", "archive_missing"]          # selection untouched
    man.write_text(json.dumps({"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 1, "n_tokens_context_latest": 1, "n_heldout": 2}]}))
    with pytest.raises(RuntimeError):
        P.correct_metar_columns(csv, man)                                                   # not 1:1 (unknown csv date) and n_heldout > n_records
    man.write_text(json.dumps({"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 5, "n_tokens_context_latest": 1, "n_heldout": 2}, {"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 5, "n_tokens_context_latest": 1, "n_heldout": 2},
                                                    {"valid": "2023-01-01T06:00:00+00:00", "status": "ok", "n_records": 5, "n_tokens_context_latest": 1, "n_heldout": 2}]}))
    with pytest.raises(RuntimeError):
        P.correct_metar_columns(csv, man)                                                   # duplicate manifest row → refuse
    man.write_text(json.dumps({"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 5, "n_tokens_context_latest": 1, "n_heldout": 7}, {"valid": "2023-01-01T06:00:00+00:00", "status": "ok", "n_records": 5, "n_tokens_context_latest": 1, "n_heldout": 1}]}))
    with pytest.raises(RuntimeError):
        P.correct_metar_columns(csv, man)                                                   # n_heldout > n_records in the manifest → no correction


def test_meta_reader_refuses_numeric_artefacts(tmp_path):
    r = P.MetaReader(); (tmp_path / "a.json").write_text("{}"); (tmp_path / "b.npz").write_bytes(b"x"); (tmp_path / "c.nc").write_bytes(b"x")
    assert r.read_json(tmp_path / "a.json") == {} and len(r.reads) == 1
    for f in ("b.npz", "c.nc"):
        with pytest.raises(PermissionError):
            r.read_bytes(tmp_path / f)
    assert r.stat(tmp_path / "b.npz")["regular"] and len(r.stats) == 1                # stat is allowed (no open)
