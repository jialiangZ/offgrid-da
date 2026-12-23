#!/usr/bin/env python3
"""Research V2 · R0.1 evidence: access scope on the real root (entry pre-checks, opener spies), the R0.1 test summary, and the
96-sample physical reconciliation (direct path vs research adapter) on ID lists locked BEFORE any value is read.

    .venv/bin/python scripts/research_v2_r0_access.py            # access scope + pytest summary + 96-sample reconciliation
    .venv/bin/python scripts/research_v2_r0_access.py --scope-only

Numeric reads of this script: 48 NC train (2008–2017) + 48 validation (2021) background / target pairs through the research
binding only, plus the ERA5 shards they touch (full sha verified once, paced ≤ ~45 MiB/s).  Nothing of 2018–2020 / 2022 / 2023 / 2024+
is opened; no observation is read.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import binding as D5B  # noqa: E402

NUMERIC = RB.NUMERIC_SUFFIXES
SEALED_IDS = ["20220101T00Z", "20220715T12Z", "20221231T18Z", "20230101T00Z", "20230715T12Z", "20231231T18Z", "20240101T00Z", "20250715T12Z", "20260101T00Z"]
RECON_SEED = "research_v2_r0_r1a/reconciliation96/v1"


# ---------------------------------------------------------------------------------------------- access scope (entry pre-checks only)
class _Guard:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"OPENER REACHED (real numeric artefact would be opened): {path}")


@contextlib.contextmanager
def guards():
    import xarray as xr
    g = _Guard(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def guarded_rb(self):
        if self.suffix in NUMERIC or self.name.endswith(NUMERIC):
            return g(self)
        return real_rb(self)
    np.load = g; xr.open_dataset = g; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def access_scope() -> dict:
    cal = C.active_calendar(); rows = []
    with guards() as g:
        def rec(purpose, kind, sid, expected, fn):
            n0 = len(g.calls)
            try:
                fn(); actual = "ALLOWED"
            except (RB.SealedYearError, RB.RoleError, RB.PathError, RB.StaleCacheError, D5B.SealedError, D5B.AuthorizationError) as e:
                actual = type(e).__name__
            except AssertionError as e:
                actual = f"OPENER REACHED: {e}"
            rows.append({"purpose": purpose, "kind": kind, "cycle": sid, "expected": expected, "actual": actual, "opener_calls": len(g.calls) - n0,
                         "pass": (actual == expected if expected != "ALLOWED" else True) and len(g.calls) == n0})
        bindings = {p: RB.ResearchBinding(p, cal, run_dir=C.RUN_DIR, v1_manifest=("auto" if p in ("research_nc_val", "research_r0_native", "research_da") else None)) for p in RB.RESEARCH_PURPOSES}
        for p, b in bindings.items():
            for kind in sorted(b.kinds) or ["(no numeric kind)"]:
                for sid in SEALED_IDS:
                    rec(p, kind, sid, "SealedYearError", lambda: b.bind(sid, kind) if kind in b.kinds else b.authorize(sid, kind))
            for kind in ("metar_view", "aircraft_view", "drifter_view", "nnja_raw", "metar_partition", "observation", "innovation"):
                rec(p, kind, "20080101T00Z", "RoleError", lambda: b.authorize("20080101T00Z", kind))
        rec("research_metadata", "numeric path", "2008-01 background", "RoleError", lambda: bindings["research_metadata"].published_metadata(C.RUN_DIR / "months/2008-01/backgrounds/background_20080101T00.npz"))
        for p, b in bindings.items():
            for sid in ("20080101T00Z",):
                rec(p, "background", sid, "ALLOWED" if p == "research_nc_fit" else "RoleError", lambda: b.bind(sid, "background"))   # nc_train reachable only by the fit purpose
        rec("research_nc_fit", "background", "20210101T00Z", "RoleError", lambda: bindings["research_nc_fit"].bind("20210101T00Z", "background"))
        rec("research_nc_fit", "background", "20200105T00Z", "RoleError", lambda: bindings["research_nc_fit"].bind("20200105T00Z", "background"))
        rec("research_nc_val", "background", "20210101T00Z", "ALLOWED", lambda: bindings["research_nc_val"].bind("20210101T00Z", "background"))
        rec("research_nc_val", "background", "20080101T00Z", "RoleError", lambda: bindings["research_nc_val"].bind("20080101T00Z", "background"))
        rec("research_nc_val", "background", "20200105T00Z", "RoleError", lambda: bindings["research_nc_val"].bind("20200105T00Z", "background"))
        for sid in R.R0_TABLE_B:
            rec("research_r0_native", "frame_dependency", sid, "ALLOWED", lambda: bindings["research_r0_native"].bind(sid, "frame_dependency", offset_h=12))
        for sid in R.R0_TABLE_A:
            if sid not in R.R0_TABLE_B:
                rec("research_r0_native", "frame", sid, "RoleError", lambda: bindings["research_r0_native"].bind(sid, "frame"))          # 2020 but outside the eight
        rec("research_r0_native", "frame", "20190105T00Z", "RoleError", lambda: bindings["research_r0_native"].bind("20190105T00Z", "frame"))
        rec("research_r0_native", "era5", "20200105T00Z", "RoleError", lambda: bindings["research_r0_native"].authorize("20200105T00Z", "era5"))
        # the old D5 entries: 2022 / 2023 / 2024+ refused before any open under every purpose that still exists
        for purpose in ("nc_fit", "loader_nc", "nc_prep", "replay_2019", "calibration_2019", "loader_test", "metadata"):
            ob = D5B.Binding(purpose, cal)
            for sid in ("20220101T00Z", "20230101T00Z", "20240101T00Z"):
                rec(f"D5:{purpose}", "background" if purpose not in ("metadata", "loader_test") else "era5", sid, "RoleError" if not sid.startswith("2024") else "PathError", lambda: ob.bind(sid, "background" if purpose not in ("metadata", "loader_test") else "era5"))
        prep = D5B.Binding("prep2023", cal)
        for sid in ("20230101T00Z", "20230715T12Z"):
            rec("D5:prep2023", "background", sid, "SealedError", lambda: prep.bind(sid, "background"))
        permit = D5B.prep_permit(C.RUN_DIR)
    df = pd.DataFrame(rows)
    scope = {"generated": R.timestamp(), "git_head": R.git_head(), "calendar_signature": cal["signature"], "checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()),
             "opener_calls_total": len(g.calls), "by_purpose": {p: {"kinds": sorted(RB.RESEARCH_PURPOSES[p]["kinds"]), "roles": sorted(RB.RESEARCH_PURPOSES[p]["roles"]), "years": sorted(RB.RESEARCH_PURPOSES[p].get("years", [])),
                                                                    "cycles": sorted(RB.RESEARCH_PURPOSES[p]["cycles"]) if "cycles" in RB.RESEARCH_PURPOSES[p] else None,
                                                                    "reachable_cycles": sum(1 for c in cal["cycles"] if c["role"] in RB.RESEARCH_PURPOSES[p]["roles"] and c["year"] in RB.RESEARCH_PURPOSES[p].get("years", {c["year"]}))}
                                                               for p in RB.RESEARCH_PURPOSES},
             "by_actual": {k: int(v) for k, v in df["actual"].value_counts().items()}, "permit_2023": permit, "sealed_years_rule": RB.SEALED_YEARS, "first_unauthorised_year": RB.FIRST_UNAUTHORISED_YEAR,
             "rule": "real root, entry pre-checks only (bind / authorize): openers replaced by guards that fail the run if reached; refusal types are permission decisions (SealedYearError / RoleError / SealedError), never PathError for sealed targets"}
    df.to_csv(R.RUN_DIR / "r0/access_scope_matrix.csv", index=False); scope["ok"] = scope["failed"] == 0 and scope["opener_calls_total"] == 0
    return scope


# ---------------------------------------------------------------------------------------------- pytest summary
def pytest_summary() -> dict:
    xml = R.RUN_DIR / "logs/pytest_r01.xml"; log = R.RUN_DIR / "logs/pytest_r01.log"
    cmd = [str(C.REPO_PY), "-m", "pytest", "tests/test_research_v2.py", "-q", "-p", "no:cacheprovider", "--junitxml", str(xml), "-rA"]
    t0 = time.time()
    with log.open("w") as f:
        f.write(f"# {R.timestamp()} HEAD {R.git_head()} cmd={' '.join(cmd)}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
    import xml.etree.ElementTree as ET
    cases = list(ET.parse(xml).getroot().iter("testcase")) if xml.exists() else []
    out = {"generated": R.timestamp(), "git_head": R.git_head(), "cmd": " ".join(cmd[2:]), "tests": len(cases), "failed": sum(1 for c in cases if c.find("failure") is not None or c.find("error") is not None),
           "skipped": sum(1 for c in cases if c.find("skipped") is not None), "rc": rc, "wall_s": round(time.time() - t0, 1), "names": [f"{c.get('classname')}::{c.get('name')}" for c in cases], "log": str(log), "junit": str(xml)}
    out["passed"] = rc == 0 and out["failed"] == 0 and out["tests"] > 0
    return out


# ---------------------------------------------------------------------------------------------- 96-sample reconciliation
def select_96(cal: dict) -> list[dict]:
    """12 cycles per phase for each split (48 + 48): strata (phase × season), three per stratum chosen by a deterministic hash order
    (sha256 of seed|id), for the training split from three distinct years (years also ordered by hash) so that all ten years are covered.
    No value is looked at.  The list and its sha are written before the first read."""
    out = []
    for split, role, n_per_stratum in (("train", "nc_train", 3), ("val", "validation", 3)):
        cyc = [c for c in cal["cycles"] if c["role"] == role]
        for h in (0, 6, 12, 18):
            for season in ("DJF", "MAM", "JJA", "SON"):
                stratum = [c for c in cyc if c["hour"] == h and MT.season_of(int(c["month"])) == season]
                stratum.sort(key=lambda c: hashlib.sha256(f"{RECON_SEED}|{c['sample_id']}".encode()).hexdigest())
                years = sorted({c["year"] for c in stratum}, key=lambda y: hashlib.sha256(f"{RECON_SEED}|{y}|{h}|{season}".encode()).hexdigest())
                picked = []
                if split == "train":
                    for y in years:
                        cand = [c for c in stratum if c["year"] == y][:1]
                        if cand:
                            picked.append(cand[0])
                        if len(picked) == n_per_stratum:
                            break
                    if len(picked) < n_per_stratum:
                        picked += [c for c in stratum if c not in picked][:n_per_stratum - len(picked)]
                else:
                    picked = stratum[:n_per_stratum]
                for c in picked:
                    out.append({"split": split, "role": role, "sample_id": c["sample_id"], "hour": h, "season": season, "year": c["year"], "month": c["month"], "valid_utc": c["valid_utc"]})
    for i, r in enumerate(out):
        r["index"] = i
    return out


def reconcile(selection: list[dict], out_dir: Path) -> dict:
    """Direct path vs research adapter on the locked IDs: physical background / target bitwise, normalisation round trip, channel
    layout, static masks and the cos-lat denominator."""
    from offgrid_da.dataset_v2.plan_e import compare as CMP, era5 as E5, loader as L
    import offgrid_da.dataset_v1.io as dio
    st = ST.decade_stats(); sf = ST.StaticFields(); mean, std = st["mean"], st["std"]
    latw = MT.LAT_W
    fit = RB.ResearchBinding("research_nc_fit", run_dir=C.RUN_DIR, v1_manifest=None); val = RB.ResearchBinding("research_nc_val", run_dir=C.RUN_DIR, v1_manifest="auto")
    tr_ids = [r["sample_id"] for r in selection if r["split"] == "train"]; va_ids = [r["sample_id"] for r in selection if r["split"] == "val"]
    train = RL.DecadeNC(fit, ids=tr_ids); vds = RL.ValidationNC(val, ids=va_ids)
    t0 = time.time()
    shards = {**train.verify_shards(log=lambda m: print(m, flush=True)), **vds.verify_shards(log=lambda m: print(m, flush=True))}
    print(f"shards verified in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for r in selection:
        sid = r["sample_id"]; v = pd.Timestamp(sid.replace("T", " ").replace("Z", ""))
        t1 = time.time()
        if r["split"] == "train":
            adapter = train.__getitem__(tr_ids.index(sid))
            b = fit.bind(sid, "background"); direct_bg, _ = CMP.load_state(b.path); direct_tg = E5.target(v)
            d5 = L.NCLoader()[sid] if False else None                         # (the D5 loader's own item is exercised in R0.3 preflight)
        else:
            adapter = vds.__getitem__(va_ids.index(sid))
            direct_bg = dio.read_background(v); direct_tg = dio.read_target(v)
        bg_eq = bool(np.array_equal(adapter["background"], direct_bg)); tg_eq = bool(np.array_equal(adapter["target"], direct_tg))
        rt = ST.round_trip(adapter["background"], mean, std, rtol=1e-6, atol=1e-6); rt_t = ST.round_trip(adapter["target"], mean, std, rtol=1e-6, atol=1e-6)
        bgn = ST.normalize(direct_bg, mean, std); n_eq = bool(np.array_equal(bgn, adapter["background_normalized"]))
        # channel layout: the 4 surface rows equal the npz surface rows; upper 78 = variable-major / level-minor of the npz level array
        with (fit if r["split"] == "train" else val).open_numeric(sid, "background") as z:
            layout_ok = bool(np.array_equal(adapter["background"][:4], z["surface"][:, 0]) and np.array_equal(adapter["background"][4:], z["level"].reshape(78, 121, 240)))
        den = float(latw.sum() * 240); den_ok = abs(den - MT.DEN_UNIT) < 1e-9
        units = {"t2m_K": (float(adapter["background"][2].min()), float(adapter["background"][2].max())), "msl_Pa": (float(adapter["background"][3].min()), float(adapter["background"][3].max())),
                 "u10_ms": (float(adapter["background"][0].min()), float(adapter["background"][0].max())), "z500_m2s2": (float(adapter["background"][4 + 8].min()), float(adapter["background"][4 + 8].max()))}
        plausible = 180 < units["t2m_K"][0] and units["t2m_K"][1] < 330 and 80000 < units["msl_Pa"][0] and units["msl_Pa"][1] < 110000 and 40000 < units["z500_m2s2"][0] and units["z500_m2s2"][1] < 60000
        # score terms of this single cycle under the new contract (diagnostic; pooled scores are computed in R1a)
        sse_bg = MT.sse_channels(__import__("torch").from_numpy(adapter["background"])[None], __import__("torch").from_numpy(adapter["target"])[None]).numpy()
        row = {"index": r["index"], "split": r["split"], "sample_id": sid, "hour": r["hour"], "season": r["season"], "year": r["year"], "role": adapter["role"], "eval_only": adapter["eval_only"],
               "background_bitwise_equal": bg_eq, "target_bitwise_equal": tg_eq, "normalized_bitwise_equal": n_eq, "round_trip_max_abs_bg": rt, "round_trip_max_abs_tg": rt_t, "channel_layout_ok": layout_ok,
               "den": den, "den_ok": den_ok, "units": units, "units_plausible": bool(plausible), "finite": bool(np.isfinite(adapter["background"]).all() and np.isfinite(adapter["target"]).all()),
               "bg_sha256": (fit if r["split"] == "train" else val).bind(sid, "background").sha256, "single_cycle_score_bg": MT.score_from_sse(sse_bg, den, st["weights"], std), "read_s": round(time.time() - t1, 2)}
        row["ok"] = bool(bg_eq and tg_eq and n_eq and layout_ok and den_ok and plausible and row["finite"] and rt < 1e-5 and rt_t < 1e-5)
        rows.append(row); print(json.dumps({k: row[k] for k in ("sample_id", "ok", "background_bitwise_equal", "target_bitwise_equal", "read_s")}), flush=True)
    df = pd.DataFrame(rows); df.to_csv(out_dir / "reconciliation_96_rows.csv", index=False)
    strata = sf.strata()
    summary = {"generated": R.timestamp(), "git_head": R.git_head(), "n": len(rows), "n_train": len(tr_ids), "n_val": len(va_ids), "all_ok": bool(df["ok"].all()),
               "background_bitwise_equal": int(df["background_bitwise_equal"].sum()), "target_bitwise_equal": int(df["target_bitwise_equal"].sum()), "normalized_bitwise_equal": int(df["normalized_bitwise_equal"].sum()),
               "train_years_covered": sorted({r["year"] for r in rows if r["split"] == "train"}), "phases": {str(h): int((df.hour == h).sum()) for h in (0, 6, 12, 18)}, "seasons": {s: int((df.season == s).sum()) for s in ("DJF", "MAM", "JJA", "SON")},
               "den_unit": MT.DEN_UNIT, "static": sf.describe(), "decade_stats": {k: (v if not isinstance(v, np.ndarray) else None) for k, v in st.items() if k not in ("mean", "std", "weights", "channel_names", "channel_units")},
               "shards_verified": {k: {kk: vv for kk, vv in v_.items() if kk != "path"} for k, v_ in shards.items()}, "n_shards": len(shards),
               "mask_cells": {k: int(m.sum()) for k, m in strata.items()}, "wall_s": round(time.time() - t0, 1),
               "direct_paths": {"train": "plan_e.compare.load_state(<published npz>) + plan_e.era5.target(valid)", "val": "dataset_v1.io.read_background / read_target (the Phase 1A / V1.0.1 path)"},
               "adapter": "research_v2.loader.DecadeNC / ValidationNC via ResearchBinding (research_nc_fit / research_nc_val)"}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--scope-only", action="store_true"); a = ap.parse_args()
    R.ensure_run_root(); out = R.RUN_DIR / "r0"; out.mkdir(parents=True, exist_ok=True)
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    t0 = time.time(); R.ledger_add("note", stage="R0.1-access", what="start")
    scope = access_scope(); R.atomic_json(out / "access_scope.json", scope); print(json.dumps({k: scope[k] for k in ("checks", "passed", "failed", "opener_calls_total", "ok")}))
    if a.scope_only:
        return 0 if scope["ok"] else 1
    pt = pytest_summary(); R.atomic_json(out / "pytest_r01_summary.json", pt); print(json.dumps({k: pt[k] for k in ("tests", "failed", "passed", "wall_s")}))
    cal = C.active_calendar(); sel = select_96(cal); sel_sha = hashlib.sha256("\n".join(r["sample_id"] for r in sel).encode()).hexdigest()
    R.atomic_json(out / "reconciliation_96_selection.json", {"seed": RECON_SEED, "rule": "12 per phase per split; strata (phase × season) × 3; deterministic hash order sha256(seed|id); train: three distinct years per stratum (years hash-ordered); locked before any value was read", "selection_sha256": sel_sha, "n": len(sel), "cycles": sel, "locked_at": R.timestamp()})
    rec = reconcile(sel, out); rec["selection_sha256"] = sel_sha; R.atomic_json(out / "reconciliation_96.json", rec); print(json.dumps({k: rec[k] for k in ("n", "all_ok", "background_bitwise_equal", "target_bitwise_equal", "n_shards", "wall_s")}))
    ok = bool(scope["ok"] and pt["passed"] and rec["all_ok"])
    R.ledger_add("note", stage="R0.1-access", what="done", ok=ok, wall_s=round(time.time() - t0, 1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
