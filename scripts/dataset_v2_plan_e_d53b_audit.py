"""D5.3b-A baseline audit — METADATA ONLY.

Reconciles the existing 2023 status table (1,460 rows) against the trusted calendar, the annual and monthly background manifests, the
subsets / summary / month-season-phase tables, the METAR / NNJA view manifests and the seal certificate.  Artefact paths are only ``stat``ed
(regular file, size > 0); no NPZ / NetCDF / parquet / BUFR file is opened, decoded or re-hashed.  Every read goes through ``AccessLog`` which
refuses numeric artefact extensions, so the produced log is itself the proof of the access scope.

    OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_audit.py
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.dataset_v2.plan_e import common as C, prep2023 as P, release as REL  # noqa: E402
from offgrid_da.dataset_v2.plan_e.binding import PURPOSES  # noqa: E402

NUMERIC_SUFFIXES = (".npz", ".nc", ".parquet", ".bufr_d.nr", ".npy", ".npy.zst", ".zarr")


class AccessLog:
    def __init__(self, path: Path):
        self.path = path; self.rows = []; self.n_stat = 0

    def _record(self, p: Path, op: str, n: int | None = None):
        self.rows.append({"at": C.timestamp(), "op": op, "path": str(p), "bytes": n})

    def read_bytes(self, p: Path) -> bytes:
        p = Path(p)
        if p.suffix in NUMERIC_SUFFIXES or p.name.endswith(NUMERIC_SUFFIXES):
            raise PermissionError(f"numeric artefact read refused by the audit access log: {p}")
        b = p.read_bytes(); self._record(p, "read_bytes", len(b)); return b

    def read_json(self, p: Path):
        return json.loads(self.read_bytes(p))

    def read_csv(self, p: Path) -> pd.DataFrame:
        import io
        return pd.read_csv(io.BytesIO(self.read_bytes(p)))

    def stat(self, p: Path) -> dict:
        p = Path(p)
        try:
            st = p.lstat()
        except FileNotFoundError:
            self._record(p, "stat", None); return {"exists": False}
        self.n_stat += 1; self._record(p, "stat", st.st_size)
        return {"exists": True, "regular": p.is_file() and not p.is_symlink(), "size": st.st_size}


def naive_iso(v) -> str:
    t = pd.Timestamp(v); t = t.tz_convert(None) if t.tzinfo is not None else t; return t.isoformat()


def main() -> int:
    CO = C.RUN_DIR / "closeout_d53b" / C.RUN_ID; CO.mkdir(parents=True, exist_ok=True)
    log = AccessLog(CO / "access_log_baseline.jsonl")
    rep = {"generated": C.timestamp(), "git_head": C.git_head(), "run_id": C.RUN_ID, "scope": "metadata only; artefacts stat()ed, never opened", "checks": {}, "numbers": {}}
    ok_all = True

    def check(name: str, ok: bool, **detail):
        nonlocal ok_all
        rep["checks"][name] = {"pass": bool(ok), **detail}; ok_all &= bool(ok)

    # ---- 1. release / NC_READY / seal / markers / supervisor ------------------------------------------------------------
    rel = REL.require_ready(); nc = log.read_json(C.RUN_DIR / "freeze/NC_status.json")
    sealed = log.read_json(P.P23 / "SEALED.json"); sup1 = log.read_json(P.P23 / "SEALED_superseded_1_20261223T172049.json")
    check("release_ready", rel["state"] == "READY_FOR_D5", signature=rel["signature"], code_sha=rel["run_code_sha256"])
    check("nc_ready_terminal", nc.get("status") == "NC_READY" and nc.get("reload_ok") is True and not nc.get("reload_pending"), status=nc.get("status"), release_at_freeze=nc["release_signature"])
    markers = {k: (C.RUN_DIR / k).exists() for k in ("BLOCKED_SUPERVISOR", "STOP", "prep2023/OPEN")}
    check("no_open_no_block_no_stop", not any(markers.values()), markers=markers)
    hist = [json.loads(l) for l in log.read_bytes(C.RUN_DIR / "supervisor/history.jsonl").decode().splitlines() if l.strip()]
    check("supervisor_complete", hist[-1].get("status") == "complete" and hist[-1].get("stage") is None, last=hist[-1])
    # sealed file SHAs (small metadata files only; the certificate lists only json/csv)
    mism = []
    for relpath, sha in sealed["files"].items():
        p = P.P23 / relpath
        if p.suffix not in (".json", ".csv", ".jsonl"):
            mism.append({"file": relpath, "reason": "non-metadata file listed in the seal — not hashed"}); continue
        h = hashlib.sha256(log.read_bytes(p)).hexdigest()
        if h != sha: mism.append({"file": relpath, "reason": "sha mismatch"})
    check("sealed_files_sha_match", not mism, n=len(sealed["files"]), mismatches=mism)
    rep["numbers"].update({"SEALED_sha256": hashlib.sha256(log.read_bytes(P.P23 / "SEALED.json")).hexdigest(), "SEALED_sealed_at": sealed["sealed_at"], "SEALED_files": len(sealed["files"]),
                           "SEALED_superseded_1_sha256": hashlib.sha256(log.read_bytes(P.P23 / "SEALED_superseded_1_20261223T172049.json")).hexdigest(), "superseded_1_sealed_at": sup1["sealed_at"], "superseded_1_files": len(sup1["files"])})

    # ---- 2. status table vs calendar / annual + monthly manifests / subsets ---------------------------------------
    cal = C.active_calendar(); cal23 = [c for c in cal["cycles"] if c["year"] == 2023]
    df = log.read_csv(P.P23 / "tables/cycles_2023_status.csv")
    ids_csv = df["sample_id"].tolist(); ids_cal = [c["sample_id"] for c in cal23]
    check("csv_1460_rows", len(df) == 1460, n=len(df))
    check("csv_ids_match_calendar_set_exact", sorted(ids_csv) == sorted(ids_cal) and len(set(ids_csv)) == len(ids_csv), n_csv=len(set(ids_csv)), n_cal=len(ids_cal))
    valid_map = {c["sample_id"]: c["valid_utc"] for c in cal23}
    check("csv_valid_utc_match_calendar", all(r.valid_utc == valid_map[r.sample_id] for r in df.itertuples()), n_compared=len(df))
    ph = Counter(int(v[11:13]) for v in df["valid_utc"]); check("per_phase_365", all(ph.get(h) == 365 for h in (0, 6, 12, 18)), per_phase=dict(ph))
    annual = log.read_json(P.P23 / "backgrounds_manifest.json"); ann = {s["sample_id"]: s for s in annual["samples"]}
    monthly = {}
    for m in range(1, 13):
        mp = P.P23 / "months" / f"2023-{m:02d}" / "manifest.json"; mm = log.read_json(mp); monthly[m] = mm
    mon = {s["sample_id"]: (m, s) for m, mm in monthly.items() for s in mm["samples"]}
    check("annual_manifest_published_1460", annual["status"] == "published" and annual["n"] == 1460 and len(ann) == 1460 and annual["per_phase"] == {"0": 365, "6": 365, "12": 365, "18": 365}, n=annual["n"])
    check("monthly_manifests_published_12", all(mm.get("status") == "published" and mm.get("role") == "primary_test" for mm in monthly.values()) and sum(len(mm["samples"]) for mm in monthly.values()) == 1460, n=sum(len(mm["samples"]) for mm in monthly.values()))
    row_sha = dict(zip(df["sample_id"], df["background_sha256"])); row_bg = dict(zip(df["sample_id"], df["background_present"].astype(str).str.lower()))
    check("csv_sha_equals_annual_manifest", all(row_sha[s] == ann[s]["sha256"] for s in ann if s in row_sha) and all(s in row_sha for s in ann), n=len(ann))
    check("annual_equals_monthly_sha_and_valid", all(ann[s]["sha256"] == mon[s][1]["sha256"] and ann[s]["valid_utc"] == mon[s][1]["valid_utc"] and ann[s]["file"] == mon[s][1]["file"] for s in ann), n=len(ann))
    check("annual_valid_utc_equals_calendar", all(pd.Timestamp(ann[s]["valid_utc"].replace("Z", "")) == pd.Timestamp(valid_map[s].replace("Z", "")) for s in ann), n=len(ann))
    check("monthly_sample_month_consistent", all(int(mon[s][1]["valid_utc"][5:7]) == mon[s][0] for s in mon), n=len(mon))
    # artefacts: stat only
    st_rows = {s: log.stat(P.P23 / "months" / f"2023-{mon[s][0]:02d}" / "backgrounds" / mon[s][1]["file"]) for s in mon}
    bad_stat = [s for s, st in st_rows.items() if not (st["exists"] and st["regular"] and st["size"] > 0)]
    check("background_files_stat_regular_nonempty", not bad_stat, n=len(st_rows), bad=bad_stat[:5], total_bytes=sum(st["size"] for st in st_rows.values() if st["exists"]))
    check("csv_background_present_true_1460", all(row_bg[s] == "true" for s in row_bg), n=sum(1 for v in row_bg.values() if v == "true"))
    # ---- 3. classification and summaries --------------------------------------------------------------------------
    d = df.copy()
    for col in ("complete", "complete_without_acars", "non_complete", "background_present", "era5_present", "metar_view_present", "source_gap_aircar", "transfer_or_decode_failure_aircar", "transfer_or_decode_failure_drifter"):
        d[col] = d[col].astype(str).str.lower().map({"true": True, "false": False})
    nums = {"theoretical": len(d), "complete": int(d["complete"].sum()), "non_complete": int(d["non_complete"].sum()), "complete_without_acars": int(d["complete_without_acars"].sum()),
            "backgrounds": int(d["background_present"].sum()), "era5": int(d["era5_present"].sum()), "metar_view": int(d["metar_view_present"].sum()),
            "aircraft_view_ok": int((d["aircraft_view_status"] == "ok").sum()), "drifter_view_ok": int((d["drifter_view_status"] == "ok").sum()),
            "aircraft_status": dict(Counter(d["aircraft_view_status"])), "drifter_status": dict(Counter(d["drifter_view_status"])), "aircraft_d4_listing": dict(Counter(d["aircraft_d4_listing"])), "drifter_d4_listing": dict(Counter(d["drifter_d4_listing"])),
            "source_gap_aircar_cycles": int(d["source_gap_aircar"].sum()), "transfer_or_decode_failure": {"aircar": int(d["transfer_or_decode_failure_aircar"].sum()), "drifter": int(d["transfer_or_decode_failure_drifter"].sum())},
            "non_complete_apr_jun": int((d["non_complete"] & d["month"].isin([4, 5, 6])).sum()), "fully_missing_apr_jun": int(((d["aircraft_d4_listing"] == "fully_missing") & d["month"].isin([4, 5, 6])).sum()),
            "empty_metar_records": int(d["metar_records"].isna().sum()), "empty_metar_tokens": int(d["metar_tokens"].isna().sum()), "empty_metar_heldout": int(d["metar_heldout"].isna().sum())}
    rep["numbers"].update(nums)
    summ = log.read_json(P.P23 / "tables/summary_2023.json")
    check("summary_equals_csv_recount", all(summ[k] == nums[k] for k in ("theoretical", "complete", "non_complete", "complete_without_acars", "backgrounds", "era5", "metar_view", "aircraft_view_ok", "drifter_view_ok", "source_gap_aircar_cycles"))
          and {k: v for k, v in summ["transfer_or_decode_failure_cycles"].items() if k != "note"} == nums["transfer_or_decode_failure"] and summ["anchor_2023_aircar"]["matches_plan_anchor"] is True,
          aircraft_anchor={k: summ["anchor_2023_aircar"][k] for k in ("d4_complete_cycles", "d4_partial", "d4_fully_missing", "d4_fully_missing_apr_jun", "now_complete_cycles", "now_partial", "now_fully_missing", "view_ok", "view_partial_archive", "view_archive_missing")})
    check("anchor_expected_values", nums["aircraft_d4_listing"] == {"complete": 1095, "partial": 10, "fully_missing": 355} and nums["aircraft_status"] == {"ok": 1095, "partial_archive": 10, "archive_missing": 355} and nums["drifter_status"] == {"ok": 1460}
          and nums["complete"] == 1095 and nums["complete_without_acars"] == 1460 and nums["non_complete"] == 365 and nums["fully_missing_apr_jun"] == 349 and nums["non_complete_apr_jun"] == 354, **{k: nums[k] for k in ("complete", "complete_without_acars", "non_complete", "fully_missing_apr_jun", "non_complete_apr_jun")})
    check("non_complete_equals_aircar_source_gap", all((not r.complete) == (r.aircraft_view_status != "ok") == (r.aircraft_d4_listing != "complete") for r in d.itertuples()), n=len(d))
    subsets = log.read_json(P.P23 / "tables/subsets.json")
    check("subsets_equal_csv", subsets["complete"]["ids"] == d[d["complete"]]["sample_id"].tolist() and subsets["non_complete"]["ids"] == d[d["non_complete"]]["sample_id"].tolist() and subsets["complete_without_acars"]["ids"] == d[d["complete_without_acars"]]["sample_id"].tolist()
          and subsets["main"]["ids"] == d["sample_id"].tolist(), n={k: subsets[k]["n"] for k in ("main", "complete", "non_complete", "complete_without_acars")})
    agg = {"theoretical": ("sample_id", "size"), "complete": ("complete", "sum"), "complete_without_acars": ("complete_without_acars", "sum"), "background": ("background_present", "sum"), "era5": ("era5_present", "sum"), "metar_view": ("metar_view_present", "sum")}
    for keys, name in ((["season"], "by_season"), (["month"], "by_month"), (["phase_utc"], "by_phase"), (["season", "phase_utc"], "by_season_phase")):
        g = d.groupby(keys).agg(theoretical=("sample_id", "size"), complete=("complete", "sum"), complete_without_acars=("complete_without_acars", "sum"), background=("background_present", "sum"), era5=("era5_present", "sum"), metar_view=("metar_view_present", "sum"),
                                aircraft_view_ok=("aircraft_view_status", lambda s: int((s == "ok").sum())), drifter_view_ok=("drifter_view_status", lambda s: int((s == "ok").sum())), aircraft_archive_gap=("aircraft_missing_reason", lambda s: int((s == "archive_gap").sum()))).reset_index()
        t = log.read_csv(P.P23 / f"tables/{name}.csv").sort_values(keys).reset_index(drop=True); g = g.sort_values(keys).reset_index(drop=True)
        same = len(t) == len(g) and all((t[c].astype(str) == g[c].astype(str)).all() for c in g.columns)
        check(f"{name}_equals_recount", same, rows=len(g))
    # ---- 4. view manifests vs the status table ---------------------------------------------------------------------
    mv = log.read_json(P.P23 / "v1root/cycles/metar/manifest.json"); det = {naive_iso(r["valid"]): r for r in mv["cycles_detail"]}
    check("metar_manifest_1460_ok", len(det) == 1460 and all(r["status"] == "ok" for r in det.values()) and len(mv["problems"]) == 0 and mv["cycles_expected"] == 1460, cycles_built=mv["cycles_built_this_run"], stations=mv["stations"])
    check("metar_counts_present_1460", all(all(k in r and isinstance(r[k], int) and r[k] >= 0 for k in ("n_records", "n_tokens_context_latest", "n_heldout")) and r["n_heldout"] <= r["n_records"] for r in det.values()), n=len(det),
          sum_n_records=sum(r["n_records"] for r in det.values()), sum_n_tokens_context_latest=sum(r["n_tokens_context_latest"] for r in det.values()), sum_n_heldout=sum(r["n_heldout"] for r in det.values()))
    check("metar_manifest_join_1to1_with_csv", set(det) == {naive_iso(v) for v in df["valid_utc"]} and len(det) == 1460, n=len(det))
    fv = {}
    for src in ("aircraft", "drifter"):
        f = log.read_csv(P.P23 / f"v1root/cycles/{src}/funnel.csv"); fv[src] = {naive_iso(v): st for v, st in zip(f["valid"], f["status"])}
        man = log.read_json(P.P23 / f"v1root/cycles/{src}/manifest.json")
        check(f"{src}_funnel_equals_csv_status", all(fv[src].get(naive_iso(v)) == s for v, s in zip(df["valid_utc"], df[f"{src}_view_status"])) and man["cycles"] == 1460, cycles=man["cycles"], status_counts=man["status_counts"], signature=man["signature"][:16])
    led = log.read_json(P.P23 / "v1root/raw/ledger_summary.json"); ver = log.read_json(P.P23 / "v1root/raw/verify.json"); dec = log.read_json(P.P23 / "v1root/canonical/summary.json")
    check("nnja_download_complete_verified", led["status"] == "complete" and not led["failures"] and ver["ok"] and ver["checked"] == 2562 and led["plan_objects"] == 2562, plan_objects=led["plan_objects"], checked=ver["checked"])
    check("nnja_decode_no_errors", dec["errors"] == 0 and dec["objects"] == 2562, objects=dec["objects"], rows=dec["rows"])
    era = log.read_json(P.P23 / "era5_identity.json")
    check("era5_identity_contract_ok", era["contract_ok"] is True and era["grid_max_abs_diff_deg"] == {"lat": era["grid_max_abs_diff_deg"]["lat"], "lon": era["grid_max_abs_diff_deg"]["lon"]}, grid_max_abs_diff_deg=era["grid_max_abs_diff_deg"], contract_rule=era.get("contract_rule"), n_times={h: v["n_times"] for h, v in era["contract_vs_2022"].items()})
    # ---- 5. classification of the existing negative tests -----------------------------------------------------------
    neg = log.read_json(P.P23 / "negative_tests_after_seal.json"); legal_kinds = set(PURPOSES["prep2023"]["kinds"]); cls = []
    for k, v in neg["checks"].items():
        parts = k.split(":"); purpose = parts[0]; sid = parts[1] if len(parts) > 1 else ""; kind = parts[2] if len(parts) > 2 else ""
        if "loader" in k or "require_open" in k or "prep2023_entry" in k:
            cls.append({"check": k, "result": v, "class": "entry refusal (no artefact kind bound)", "legal_kind": None, "purpose": purpose, "kind": None, "proves_seal_gate_for_existing_file": False}); continue
        is_legal = kind in legal_kinds and "malformed" not in sid
        exc = v.split(":", 1)[1].strip().split(" ")[0] if v.startswith("refused") else v
        if not is_legal: category = "illegal kind" if kind not in legal_kinds else "malformed ID"
        elif exc in ("PathError", "StaleCacheError", "ContentError"): category = f"path / content failure ({exc}) — NOT a permission refusal"
        elif purpose != "prep2023": category = f"role / year refusal for another purpose ({exc})"
        else: category = f"seal-gate permission refusal for the preparation purpose ({exc})"
        cls.append({"check": k, "result": v, "class": category, "legal_kind": is_legal, "purpose": purpose, "kind": kind, "proves_seal_gate_for_existing_file": bool(is_legal and purpose == "prep2023" and category.startswith("seal-gate"))})
    summary_cls = Counter(c["class"] for c in cls)
    check("old_negative_tests_proved_seal_gate", any(c["proves_seal_gate_for_existing_file"] for c in cls) is False, classification=dict(summary_cls),
          note="the old negative tests never bound a legal kind whose file exists (era5 / views): background hit a wrong canonical directory (PathError), 'target' is not a kind — so they did not prove the seal gate")
    # ---- outputs ------------------------------------------------------------------------------------------------------
    rep["negative_tests_classification"] = cls
    rep["access"] = {"reads": len(log.rows), "stat_calls": log.n_stat, "numeric_reads": 0, "numeric_suffixes_guarded": list(NUMERIC_SUFFIXES)}
    rep["verdict"] = "BASELINE_CONSISTENT" if ok_all else "BASELINE_MISMATCH"
    C.atomic_json(CO / "baseline_audit.json", rep)
    with (CO / "access_log_baseline.jsonl").open("a") as f:
        for r in log.rows: f.write(json.dumps(r) + "\n")
    d.to_csv(CO / "baseline_audit_cycles.csv", index=False)
    print(json.dumps({"verdict": rep["verdict"], "checks": {k: v["pass"] for k, v in rep["checks"].items()}, "numbers": nums, "access": rep["access"]}, indent=1, default=str))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
