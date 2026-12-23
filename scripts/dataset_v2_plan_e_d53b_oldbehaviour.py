"""D5.3b-A.3 — synthetic reproduction of the old defects F1–F4 on whatever code is checked out (observations only, no verdict).

All fixtures are synthetic and live under a temporary directory; nothing from the real run root is touched.  The output
``old_behavior_synthetic.json`` records, per finding, what the code did: for F1 the number of opener calls (the spy opener never reads a
file), for F2 whether a certificate was written, for F3 the empty-column counts, for F4 whether the loader accepted a pending status.
Run on the baseline code (before the fix) it documents the defects; run after the fix it must show refusals / filled columns.

    OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_oldbehaviour.py --out <json>
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.dataset_v2.plan_e import common as C, prep2023 as P, loader as L, binding as B  # noqa: E402

SID0, SID1, SIDL = "20230101T00Z", "20230715T12Z", "20231231T18Z"


def scenario_f1(tmp: Path) -> dict:
    """SEALED present, no OPEN: does the preparation purpose still bind / open existing 2023 artefacts (era5, views, background)?"""
    run = tmp / "run"; (run / "prep2023/v1root/cycles/metar/2023").mkdir(parents=True); (run / "prep2023/months/2023-01/backgrounds").mkdir(parents=True)
    (run / "prep2023/SEALED.json").write_text(json.dumps({"sealed_at": "x", "files": {}}))
    era = tmp / "era5"; era.mkdir(); (era / "era5_240_2023_0h.nc").write_bytes(b"synthetic"); (era / "era5_240_2023_12h.nc").write_bytes(b"synthetic")
    for sid in (SID0, SID1):
        (run / "prep2023/v1root/cycles/metar/2023" / f"{C.stamp_of(pd.Timestamp(sid.replace('T', ' ').replace('Z', '')))}.npz").write_bytes(b"synthetic")
    (run / "prep2023/months/2023-01/backgrounds/background_20230101T00.npz").write_bytes(b"synthetic")
    C.RUN_DIR = run; C.ERA5_ARCHES_DIR = era; P.P23 = run / "prep2023"
    b = B.Binding("prep2023", C.active_calendar()); calls = []
    class Stub:
        files = []
        def __getitem__(self, k): return pd.Index([pd.Timestamp("2023-01-01")])
    def spy(path, **kw): calls.append(str(path)); return Stub()
    out = {"sealed_present": True, "open_present": False, "bind": {}, "open_numeric_opener_calls": {}}
    for kind, sid in (("era5", SID0), ("metar_view", SID0), ("background", SID0), ("era5", SIDL)):
        try:
            bd = b.bind(sid, kind); out["bind"][f"{kind}:{sid}"] = f"BOUND (no refusal) path={bd.path.name}"
            n0 = len(calls)
            try:
                b.open_numeric(sid, kind, opener=spy); out["open_numeric_opener_calls"][f"{kind}:{sid}"] = len(calls) - n0
            except Exception as e:  # noqa: BLE001
                out["open_numeric_opener_calls"][f"{kind}:{sid}"] = f"{type(e).__name__} after {len(calls) - n0} opener call(s)"
        except Exception as e:  # noqa: BLE001
            out["bind"][f"{kind}:{sid}"] = f"refused: {type(e).__name__}: {str(e)[:90]}"
    out["any_existing_artefact_bound_without_refusal"] = any(v.startswith("BOUND") for v in out["bind"].values())
    out["opener_total_calls"] = len(calls)
    return out


def scenario_f2(tmp: Path) -> dict:
    """cmd_seal only checks that the summary exists; seal() hashes whatever is there — a complete=0 summary is certified."""
    p23 = tmp / "prep2023"; (p23 / "tables").mkdir(parents=True); (p23 / "tables/summary_2023.json").write_text(json.dumps({"complete": 0, "theoretical": 1460}))
    C.RUN_DIR = tmp; P.P23 = p23
    out = {"summary_complete": 0, "tables_present": ["summary_2023.json"]}
    try:
        P.seal(); out["certificate_written"] = (p23 / "SEALED.json").exists()
    except Exception as e:  # noqa: BLE001
        out["certificate_written"] = False; out["refusal"] = f"{type(e).__name__}: {str(e)[:120]}"
    out["seal_exists_now"] = (p23 / "SEALED.json").exists()
    return out


def scenario_f3(tmp: Path) -> dict:
    """tables() reads metar rows with the wrong field names (records / tokens / heldout) — the V1 manifest carries n_records / n_tokens_context_latest / n_heldout."""
    run = tmp / "run"; p23 = run / "prep2023"; P.P23 = p23; P.V1ROOT = p23 / "v1root"; P.REMOTE_EVIDENCE = run / "ev.json"; C.RUN_DIR = run; C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    for name, val in (("P23", p23), ("V1ROOT", p23 / "v1root"), ("NNJA_RAW", p23 / "nnja"), ("METAR_CACHE", p23 / "metar_cache"), ("REMOTE_EVIDENCE", run / "ev.json")):
        setattr(P, name, val)
    p23.mkdir(parents=True, exist_ok=True)
    import os as _os; (p23 / "OPEN").write_text(f"{C.timestamp()} pid={_os.getpid()} steps=test root={run.resolve()}\n")      # a live permit (D5.3b format; on the baseline code any marker text worked)
    cycles = [{"sample_id": SID0, "valid_utc": "2023-01-01T00:00:00Z", "year": 2023}, {"sample_id": SID1, "valid_utc": "2023-07-15T12:00:00Z", "year": 2023}]
    C.active_calendar = lambda cal=None: {"cycles": cycles, "signature": "cal"}
    md = p23 / "months/2023-01/backgrounds"; md.mkdir(parents=True); (md / "background_20230101T00.npz").write_bytes(b"b"); md2 = p23 / "months/2023-07/backgrounds"; md2.mkdir(parents=True); (md2 / "background_20230715T12.npz").write_bytes(b"b")
    C.atomic_json(p23 / "backgrounds_manifest.json", {"samples": [{"sample_id": SID0, "file": "background_20230101T00.npz", "sha256": "s" * 64}, {"sample_id": SID1, "file": "background_20230715T12.npz", "sha256": "s" * 64}]})
    ts = {c["sample_id"]: pd.Timestamp(c["valid_utc"].replace("Z", "")) for c in cycles}
    P.E5.time_index = lambda year: {0: {ts[SID0]}, 12: {ts[SID1]}}
    K = "observations/reanalysis/conv/convbufr/{s}/2023/{mm}/gdas.{d}.t{h}z.{s}.bufr_d.nr"
    P.REMOTE_EVIDENCE.write_text(json.dumps({"nnja_objects": {"aircar": {"2023": {K.format(s="aircar", mm="01", d="20230101", h="00"): [1, "x"], K.format(s="aircar", mm="07", d="20230715", h="12"): [1, "x"]}},
                                                         "sfcshp": {"2023": {K.format(s="sfcshp", mm="01", d="20230101", h="00"): [1, "x"], K.format(s="sfcshp", mm="07", d="20230715", h="12"): [1, "x"]}}}}))
    (p23 / "v1root/raw").mkdir(parents=True); (p23 / "v1root/raw/ledger.jsonl").write_text("\n".join(json.dumps({"key": k, "status": "downloaded", "path": "p", "sha256": "x"}) for k in list(json.loads(P.REMOTE_EVIDENCE.read_text())["nnja_objects"]["aircar"]["2023"]) + list(json.loads(P.REMOTE_EVIDENCE.read_text())["nnja_objects"]["sfcshp"]["2023"])) + "\n")
    (p23 / "v1root/cycles/metar/2023").mkdir(parents=True)
    for sid in cycles:
        np.savez(p23 / "v1root/cycles/metar/2023" / f"{C.stamp_of(ts[sid['sample_id']])}.npz", funnel=np.array(json.dumps({"status": "ok"})))
        for src in ("aircraft", "drifter"):
            d = p23 / "v1root/cycles" / src / "2023"; d.mkdir(parents=True, exist_ok=True); np.savez(d / f"{C.stamp_of(ts[sid['sample_id']])}.npz", funnel=np.array(json.dumps({"status": "ok", "n_tokens": 1, "n_raw_rows": 1})))
    C.atomic_json(p23 / "v1root/cycles/metar/manifest.json", {"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 1200, "n_tokens_context_latest": 800, "n_heldout": 230, "n_stations": 900}, {"valid": "2023-07-15T12:00:00+00:00", "status": "ok", "n_records": 1100, "n_tokens_context_latest": 700, "n_heldout": 210, "n_stations": 880}]})
    C.check_budget = lambda **kw: {}
    s = P.tables(); df = pd.read_csv(p23 / "tables/cycles_2023_status.csv")
    return {"manifest_rows_with_counts": 2, "csv_rows": len(df), "empty": {"metar_records": int(df["metar_records"].isna().sum()), "metar_tokens": int(df["metar_tokens"].isna().sum()), "metar_heldout": int(df["metar_heldout"].isna().sum())}, "counts_filled": int(df["metar_records"].notna().sum())}


def scenario_f4(tmp: Path) -> dict:
    """NC_status with status NC_READY but reload_pending=true / reload_ok=null is accepted by load_nc_stats."""
    run = tmp / "run"; (run / "freeze").mkdir(parents=True); (run / "stats").mkdir()
    def doc(keys, **vals):
        d = {k: vals[k] for k in keys}; d["sha256"] = hashlib.sha256(json.dumps({k: d[k] for k in keys}, sort_keys=True).encode()).hexdigest(); return d
    ss = doc(("raw_train_mean", "raw_train_std", "fit_years", "train_cycles"), raw_train_mean=[0.0], raw_train_std=[1.0], fit_years=list(range(2008, 2018)), train_cycles=14612)
    lw = doc(("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles"), loss_weights=[1.0], effective_normalized_error_scale=[1.0], fit_years=list(range(2008, 2018)), cycles=14612)
    (run / "stats/state_stats.json").write_text(json.dumps(ss)); (run / "stats/loss_weights.json").write_text(json.dumps(lw))
    out = {}
    for label, st in (("pending", {"status": "NC_READY", "reload_ok": None, "reload_pending": True}), ("reload_failed", {"status": "NC_READY", "reload_ok": False}), ("terminal", {"status": "NC_READY", "reload_ok": True})):
        st = {**st, "loader": {"signature": ss["sha256"] + lw["sha256"]}}
        (run / "freeze/NC_status.json").write_text(json.dumps(st))
        try:
            L.load_nc_stats(run); out[label] = "ACCEPTED"
        except Exception as e:  # noqa: BLE001
            out[label] = f"refused: {type(e).__name__}"
    return out


def main() -> int:
    out_p = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    saved = {k: getattr(C, k) for k in ("RUN_DIR", "ERA5_ARCHES_DIR", "active_calendar", "check_budget")}; savedP = {k: getattr(P, k) for k in ("P23", "V1ROOT", "NNJA_RAW", "METAR_CACHE", "REMOTE_EVIDENCE")}; savedE5 = P.E5.time_index
    res = {"generated": C.timestamp(), "git_head": C.git_head(), "scope": "synthetic fixtures only (temporary dir); the real run root was not touched"}
    try:
        with tempfile.TemporaryDirectory(prefix="d53b_old_", dir="/tmp/opencode") as t:
            for name, fn in (("F1", scenario_f1), ("F2", scenario_f2), ("F3", scenario_f3), ("F4", scenario_f4)):
                try:
                    res[name] = fn(Path(t) / name.lower())
                except Exception as e:  # noqa: BLE001 — an exception IS the observation (e.g. the fixed code refuses before doing anything)
                    res[name] = {"exception": f"{type(e).__name__}: {str(e)[:200]}"}
    finally:
        for k, v in saved.items(): setattr(C, k, v)
        for k, v in savedP.items(): setattr(P, k, v)
        P.E5.time_index = savedE5
    def g(k, f, d): return f(res[k]) if k in res and "exception" not in res[k] else d
    res["defects_present"] = {"F1": g("F1", lambda r: r["any_existing_artefact_bound_without_refusal"] or r["opener_total_calls"] > 0, False), "F2": g("F2", lambda r: bool(r.get("certificate_written")), False),
                              "F3": g("F3", lambda r: r["empty"]["metar_records"] > 0, False), "F4": g("F4", lambda r: r["pending"] == "ACCEPTED", False)}
    print(json.dumps(res, indent=1, default=str))
    if out_p:
        Path(out_p).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
