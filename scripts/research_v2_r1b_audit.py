#!/usr/bin/env python3
"""Research V2 · R1b · B1 — three-source common data contract and read gate (plan §2).  Run in tmux; GPU only for ``stats``.

    OFFGRID_DA_R1B_RUN_ID=<run id> .venv/bin/python scripts/research_v2_r1b_audit.py gates    # CPU: negatives, smoke reads, availability, held-out isolation, ERA5 shard shas
    OFFGRID_DA_R1B_RUN_ID=<run id> CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_audit.py stats   # GPU: 288-cycle observation statistics per seed
    OFFGRID_DA_R1B_RUN_ID=<run id> .venv/bin/python scripts/research_v2_r1b_audit.py close    # assemble b1/data_gate.json → B1_DATA_PASS | B1_BLOCKED

``gates`` records the ERA5 shard sha of the twelve 2018–2020 shards once (permitted non-sealed shards; cross-checked against the
published availability table — not a historical provenance proof), reuses the R0 / R1a.4 verification of the four 2021 shards
read-only (stat-bound), and refuses every cross-purpose / cross-year / held-out / stale / tampered access before any opener.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v1 import common as V1C  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402

TRAIN_SMOKE = [f"20180105T{h:02d}Z" for h in (0, 6, 12, 18)] + [f"20200720T{h:02d}Z" for h in (0, 6, 12, 18)]
EVAL_SMOKE = [f"20210105T{h:02d}Z" for h in (0, 6, 12, 18)] + [f"20210720T{h:02d}Z" for h in (0, 6, 12, 18)]


class _Spy:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC OPENER REACHED: {path}")


@contextlib.contextmanager
def guards(record_only: bool = False):
    """Opener spy.  Default: any numeric open RAISES (a refusal must precede the opener).  ``record_only``: the real opener runs and the
    call is recorded (used for the post-open content / stale checks where exactly one open is expected)."""
    import xarray as xr
    g = _Spy(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def spy_load(path, **kw):
        g.calls.append(str(path))
        if record_only:
            return real_load(path, **kw)
        raise AssertionError(f"NUMERIC OPENER REACHED: {path}")

    def spy_open(path, **kw):
        g.calls.append(str(path))
        if record_only:
            return real_open(path, **kw)
        raise AssertionError(f"NUMERIC OPENER REACHED: {path}")

    def guarded_rb(self):
        if self.suffix in XB.NUMERIC_SUFFIXES or self.name.endswith(XB.NUMERIC_SUFFIXES):
            g.calls.append(str(self))
            if record_only:
                return real_rb(self)
            raise AssertionError(f"NUMERIC OPENER REACHED: {self}")
        return real_rb(self)
    np.load = spy_load; xr.open_dataset = spy_open; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def b1_dir() -> Path:
    d = X.RUN_DIR / "b1"; d.mkdir(parents=True, exist_ok=True); return d


# ---------------------------------------------------------------------------------------------- negatives (real root, opener spy)
def loader_negatives() -> dict:
    rows = []
    fit_b = XB.R1bBinding("r1b_fit"); val_b = XB.R1bBinding("r1b_eval_context"); held_b = XB.R1bBinding("r1b_eval_heldout")
    ds = D.FitPairs(binding=fit_b, ids=TRAIN_SMOKE[:1]); it = ds[0]                                           # one authorised read (warm) BEFORE the spies
    real_sha = fit_b._views.files["metar"]["20180105T00Z"]["sha256"]

    def rec(name, expected, fn, opener_ok=0):
        n0 = len(g.calls)
        try:
            fn(); actual = "ALLOWED"
        except (XB.SealedYearError, XB.RoleError, XB.PathError, XB.StaleCacheError, XB.PurposeError, XB.ContentError, XB.EvalOnlyError, XB.BindingError, PermissionError, ValueError) as e:
            actual = type(e).__name__
        except AssertionError as e:
            actual = f"OPENER REACHED: {e}"
        ok = (actual == expected) and (len(g.calls) - n0 == opener_ok)
        rows.append({"check": name, "expected": expected, "actual": actual, "opener_calls": len(g.calls) - n0, "pass": ok})

    with guards() as g:                                                                                       # raising spy: every refusal must precede the opener
        rec("FitPairs on the eval-context binding", "PermissionError", lambda: D.FitPairs(binding=val_b))
        rec("EvalPairs on the fit binding", "PermissionError", lambda: D.EvalPairs(binding=fit_b))
        rec("HeldoutMetar on the fit binding", "PermissionError", lambda: D.HeldoutMetar(fit_b))
        rec("HeldoutMetar on the eval-context binding", "PermissionError", lambda: D.HeldoutMetar(val_b))
        rec("StatsPairs with a 2021 id", "RoleError", lambda: D.StatsPairs(fit_b, ids=["20210105T00Z"]))
        rec("StatsPairs with a 2008 id", "RoleError", lambda: D.StatsPairs(fit_b, ids=["20080105T00Z"]))
        rec("StatsPairs with a 2022 id", "SealedYearError", lambda: D.StatsPairs(fit_b, ids=["20220105T00Z"]))
        rec("R1bPairs on the held-out binding", "PermissionError", lambda: D.R1bPairs(held_b, ["20210105T00Z"], "validation", True))
        rec("FitPairs explicit 2021 id → item refused before IO", "RoleError", lambda: D.FitPairs(binding=fit_b, ids=["20210105T00Z"])[0])
        rec("FitPairs explicit 2022 id → item refused before IO", "SealedYearError", lambda: D.FitPairs(binding=fit_b, ids=["20220105T00Z"])[0])
        rec("FitPairs explicit 2008 id → item refused before IO", "RoleError", lambda: D.FitPairs(binding=fit_b, ids=["20080105T00Z"])[0])
        rec("EvalPairs explicit 2018 id → item refused before IO", "RoleError", lambda: D.EvalPairs(binding=val_b, ids=["20180105T00Z"])[0])
        rec("fit purpose opens the ERA5 shard of a 2021 cycle", "RoleError", lambda: fit_b.open_numeric("20210105T00Z", "era5"))
        rec("fit purpose opens a 2021 METAR view", "RoleError", lambda: fit_b.open_numeric("20210105T00Z", "metar_view"))
        rec("held-out purpose opens a background", "RoleError", lambda: held_b.open_numeric("20210105T00Z", "background"))
        rec("held-out purpose opens a 2018 METAR view", "RoleError", lambda: held_b.open_numeric("20180105T00Z", "metar_view"))
        rec("metadata purpose opens a numeric artefact", "RoleError", lambda: XB.R1bBinding("r1b_metadata").open_numeric("20180105T00Z", "background"))
        rec("fit purpose with the old native 'frame' kind", "RoleError", lambda: fit_b.bind("20180105T00Z", "frame"))
        rec("fit purpose with a 'derived cache' pseudo-kind", "RoleError", lambda: fit_b.bind("20180105T00Z", "derived"))
        rec("fit purpose with the 'metar_heldout' pseudo-kind", "RoleError", lambda: fit_b.bind("20180105T00Z", "metar_heldout"))
        rec("train batch: eval-context item", "EvalOnlyError", lambda: XB.assert_train_batch([{"sample_id": "20210105T00Z", "role": "validation", "eval_only": True, "purpose": "r1b_eval_context"}], fit_b))
        rec("train batch: fit item relabelled eval_only", "EvalOnlyError", lambda: XB.assert_train_batch([{**{k: it[k] for k in ("sample_id", "role", "purpose")}, "eval_only": True}], fit_b))
        rec("train batch: fit item carrying a held-out block", "EvalOnlyError", lambda: XB.assert_train_batch([{**{k: it[k] for k in ("sample_id", "role", "purpose")}, "heldout": {"n": 1}}], fit_b))
        rec("train batch: fit item under the eval-context binding", "EvalOnlyError", lambda: XB.assert_train_batch([{k: it[k] for k in ("sample_id", "role", "purpose")}], val_b))
        rec("eval batch: held-out item", "EvalOnlyError", lambda: XB.assert_eval_batch([{"sample_id": "20210105T00Z", "role": "validation", "eval_only": True, "heldout": {"n": 1}}], val_b))
        rec("collate: item carrying held-out records", "EvalOnlyError", lambda: D.collate_r1b([{"sample_id": "20210105T00Z", "role": "validation", "purpose": "r1b_eval_heldout", "eval_only": True, "heldout": {"n": 1}, "observations": {}, "source_status": {}}]))
        rec("collate: batch of two", "ValueError", lambda: D.collate_r1b([it, it]))
        b = fit_b.bind("20180105T00Z", "metar_view"); vm = fit_b._views; e = vm.files["metar"]["20180105T00Z"]
        e["sha256"] = "1" * 64
        try:
            rec("held Bound after a manifest change → stale before open", "StaleCacheError", lambda: fit_b.read_bytes_checked(b))
        finally:
            e["sha256"] = real_sha
        rec("held Bound with a path outside the authorised roots", "PathError", lambda: fit_b._precheck(XB.Bound(b.sample_id, b.valid, b.role, b.kind, b.purpose, Path("/etc/passwd"), b.sha256)))
        rec("held Bound pointing at the V1 root symlink", "PathError", lambda: fit_b._precheck(XB.Bound(b.sample_id, b.valid, b.role, b.kind, b.purpose, ROOT / "outputs/dataset_v1", b.sha256)))
        rec("held Bound of 2021 under the fit purpose", "RoleError", lambda: fit_b._precheck(XB.Bound("20210105T00Z", pd.Timestamp("2021-01-05"), "validation", "metar_view", "r1b_fit", ROOT / "outputs/dataset_v1/cycles/metar/2021/20210105T00.npz", "0" * 64)))
        rec("held Bound with no published sha", "StaleCacheError", lambda: fit_b._precheck(XB.Bound(b.sample_id, b.valid, b.role, b.kind, b.purpose, b.path, None)))
        rec("published sha changed but file intact → precheck passes (content verified post-open)", "StaleCacheError", lambda: fit_b.read_bytes_checked(XB.Bound(b.sample_id, b.valid, b.role, b.kind, b.purpose, b.path, None)))
    with guards(record_only=True) as g:                                                                       # recording spy: content checks are post-open by design
        e = fit_b._views.files["metar"]["20180105T00Z"]; e["sha256"] = "0" * 64
        try:
            rec("tampered published sha → content refused after ONE open", "ContentError", lambda: fit_b.open_numeric("20180105T00Z", "metar_view"), opener_ok=1)
        finally:
            e["sha256"] = real_sha
        b = fit_b.bind("20180105T00Z", "metar_view"); e["sha256"] = "1" * 64
        try:
            rec("held Bound whose manifest entry changed → stale, no open", "StaleCacheError", lambda: fit_b.read_bytes_checked(b))
        finally:
            e["sha256"] = real_sha
        rec("intact artefact through the guarded open (positive control)", "ALLOWED", lambda: fit_b.open_numeric("20180105T00Z", "metar_view").close(), opener_ok=1)
    df = pd.DataFrame(rows)
    return {"checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()), "rows": rows, "static_scan": static_scan()}


def static_scan() -> dict:
    """Supplementary to the gate matrix: the R1b sources must not import the ungated ``OffgridDataset`` and must not contain a non-docstring
    string literal with a 2022 / 2023 PATH-LIKE fragment (``/2022``, ``2022/``, ``_2022``, ``2022-01`` …) that could reach an opener.
    Comments, docstrings, the refused-purpose name ``prep2023`` and calendar-range error messages are not path fragments."""
    import ast
    import re
    hits_off = []; hits_22 = []
    for p in sorted(X.ROOT.glob("src/offgrid_da/research_v2/r1b/*.py")):
        src = p.read_text(); tree = ast.parse(src)
        doc_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                doc_nodes.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes and re.search(r"(/2022|/2023|2022/|2023/|_2022|_2023|2022-\d\d|2023-\d\d)", node.value):
                hits_22.append(f"{p.name}:{node.lineno}: {node.value[:60]!r}")
        if "OffgridDataset" in src:
            hits_off.append(p.name)
    return {"r1b_sources_import_OffgridDataset": hits_off, "non_docstring_path_like_literals_2022_2023": hits_22,
            "ok": not hits_off and not hits_22, "note": "the binding's own year lists use integers (2018–2021 / 2008–2023 role table for the metadata purpose); the sealed-year gate is proven by the opener-spy matrix, this scan is supplementary"}


# ---------------------------------------------------------------------------------------------- positives: the locked smoke ids through the signed loader
def smoke_reads(kind: str) -> dict:
    ids = {"train": TRAIN_SMOKE, "eval": EVAL_SMOKE}[kind]
    if kind == "train":
        ds = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=ids)
    else:
        ds = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=ids)
    rows = []; t0 = time.time()
    for i, sid in enumerate(ds.ids):
        t1 = time.time(); it = ds[i]
        rows.append({"sample_id": sid, "role": it["role"], "eval_only": it["eval_only"], "purpose": it["purpose"], "load_s": round(time.time() - t1, 3), "source_status": it["source_status"],
                     "tokens": OB.token_summary(it["observations"]), "bg_finite": bool(np.isfinite(it["background"]).all()), "bg_shape": list(it["background"].shape),
                     "target_finite": bool(np.isfinite(it["target"]).all()) if "target" in it else None, "bgn_std_abs_max": float(np.abs(it["background_normalized"]).max())})
    out = {"kind": kind, "ids": ids, "ids_sha256": X.ids_sha(ids), "n": len(rows), "seconds": round(time.time() - t0, 1), "opener_calls": len(ds.binding.opener_calls), "rows": rows,
           "signature": ds.signature(), "all_eval_only": all(r["eval_only"] for r in rows) if kind == "eval" else None, "all_da_train": all(r["role"] == "da_train" and not r["eval_only"] for r in rows) if kind == "train" else None}
    return out


def gap_reads() -> dict:
    """First archive_missing / partial_archive cycle of each split (locked from the published manifest metadata, not chosen by error)."""
    vm = XB.ViewManifest(); out = {}
    for kind, role_years, mk in (("train", (2018, 2019, 2020), "r1b_fit"), ("eval", (2021,), "r1b_eval_context")):
        sel = {}
        for st in ("archive_missing", "partial_archive"):
            ids = sorted(sid for sid, e in vm.files["aircraft"].items() if e["status"] == st and XB.year_of(sid) in role_years)
            sel[st] = ids[0]
        b = XB.R1bBinding(mk); ds = (D.FitPairs if kind == "train" else D.EvalPairs)(binding=b, ids=list(sel.values()))
        rows = []
        for i, sid in enumerate(ds.ids):
            it = ds[i]; o = it["observations"]
            rows.append({"sample_id": sid, "expected_status": vm.files["aircraft"][sid]["status"], "aircraft_status": o["aircraft"]["status"], "aircraft_n": o["aircraft"]["n"],
                         "metar_n": o["metar"]["n"], "drifter_n": o["drifter"]["n"], "funnel": o["aircraft"].get("funnel_summary", {})})
        # archive_missing → explicit empty block; partial_archive → the legally available rows of the present object (may be 0 or partial), status kept
        out[kind] = {"ids": sel, "rows": rows, "ok": all(r["aircraft_status"] == r["expected_status"] and (r["expected_status"] != "archive_missing" or r["aircraft_n"] == 0) for r in rows)
                     and all(r["metar_n"] > 0 and r["drifter_n"] > 0 for r in rows)}
    return out


def heldout_isolation() -> dict:
    """Context tokens vs held-out tokens of the 8 eval smoke ids: disjoint station sets in every cycle; held-out items are refused by every model guard."""
    b_ctx = XB.R1bBinding("r1b_eval_context"); b_held = XB.R1bBinding("r1b_eval_heldout")
    ctx = D.EvalPairs(binding=b_ctx, ids=EVAL_SMOKE); held = D.HeldoutMetar(b_held, ids=EVAL_SMOKE)
    stations = pd.read_csv(V1C.OUT / "cycles/metar/stations.csv"); role_of = dict(zip(stations.station, stations.role))
    rows = []; disjoint = True; ctx_roles_ok = True; held_roles_ok = True
    for i, sid in enumerate(EVAL_SMOKE):
        a = ctx[i]["observations"]["metar"]; h = held[i]["heldout"]
        z = np.load(str(vm_path(sid)), allow_pickle=True); sid_table = [str(s) for s in z["station_id"]]; z.close()
        ctx_st = {sid_table[k] for k in np.unique(a["station_idx"])} if a["n"] else set()
        held_st = {sid_table[k] for k in np.unique(h["station_idx"])} if h["n"] else set()
        inter = ctx_st & held_st
        disjoint &= not inter; ctx_roles_ok &= all(role_of.get(s) == "context" for s in ctx_st); held_roles_ok &= all(role_of.get(s) == "heldout" for s in held_st)
        rows.append({"sample_id": sid, "ctx_tokens": int(a["n"]), "ctx_stations": len(ctx_st), "heldout_records": int(h["n"]), "heldout_stations": len(held_st), "intersection": len(inter),
                     "heldout_age_max_h": float(h["age_h"].max()) if h["n"] else None, "heldout_purpose": held[i]["purpose"]})
    # guards: a held-out item never passes a train / eval batch guard or the collate
    guard_rows = []
    for name, fn in (("train batch refuses held-out item", lambda: XB.assert_train_batch([{"sample_id": EVAL_SMOKE[0], "role": "validation", "eval_only": True, "heldout": {"n": 1}}], XB.R1bBinding("r1b_fit"))),
                     ("eval batch refuses held-out item", lambda: XB.assert_eval_batch([{"sample_id": EVAL_SMOKE[0], "role": "validation", "eval_only": True, "heldout": {"n": 1}}], b_ctx)),
                     ("collate refuses held-out item", lambda: D.collate_r1b([{**{k: held[0][k] for k in ("sample_id", "role", "purpose", "eval_only", "hour", "month", "year", "index", "source_status")}, "observations": {}, "heldout": held[0]["heldout"]}]))):
        try:
            fn(); guard_rows.append({"check": name, "refused": False})
        except XB.EvalOnlyError:
            guard_rows.append({"check": name, "refused": True})
    stations_held = int((stations.role == "heldout").sum()); stations_ctx = int((stations.role == "context").sum())
    return {"ids": EVAL_SMOKE, "rows": rows, "disjoint_every_cycle": bool(disjoint), "ctx_stations_all_context_role": bool(ctx_roles_ok), "heldout_stations_all_heldout_role": bool(held_roles_ok),
            "stations_csv": {"n": len(stations), "context": stations_ctx, "heldout": stations_held, "frozen_split": "station_role 20 % seed 42", "alias_excluded": XB.ViewManifest().alias_excluded},
            "guards": guard_rows, "heldout_numeric_reads": held.numeric_reads, "context_numeric_reads": ctx.numeric_reads,
            "ok": bool(disjoint and ctx_roles_ok and held_roles_ok and all(g["refused"] for g in guard_rows))}


def vm_path(sid: str) -> Path:
    from offgrid_da.dataset_v1 import metar_view as V1M
    return V1M.view_path(pd.Timestamp(f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}T{sid[9:11]}:00"))


# ---------------------------------------------------------------------------------------------- source availability 2018–2021 (published metadata only)
def availability() -> dict:
    vm = XB.ViewManifest(); av = pd.read_csv(V1C.OUT / "audit/availability.csv"); av = av[(av.year >= 2018) & (av.year <= 2021)].copy()
    rows = []
    for (y, m, h), g in av.groupby(["year", "month", "hour"]):
        r = {"year": int(y), "month": int(m), "hour": int(h), "n_cycles": int(len(g)), "split": "da_train" if y < 2021 else "validation"}
        for src in ("metar", "aircraft", "drifter"):
            st = vm.files[src]; ids = [pd.Timestamp(v).strftime("%Y%m%dT%HZ") for v in g.valid]
            sts = pd.Series([st[s]["status"] for s in ids]).value_counts()
            r[f"{src}_ok"] = int(sts.get("ok", 0)); r[f"{src}_partial_archive"] = int(sts.get("partial_archive", 0)); r[f"{src}_archive_missing"] = int(sts.get("archive_missing", 0))
            r[f"{src}_empty"] = int(sts.get("empty", 0)); r[f"{src}_decode_failed"] = int(sts.get("decode_failed", 0))
            tk = [st[s].get("n_tokens_context_latest" if src == "metar" else "n_tokens") or 0 for s in ids if st[s]["status"] == "ok"]
            r[f"{src}_view_records_median_ok"] = float(np.median(tk)) if tk else None
        r["pair_ok"] = int(g.pair_ok.astype(bool).sum()); r["background_present"] = int(g.background_present.astype(bool).sum()); r["era5_present"] = int(g.era5_present.astype(bool).sum())
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["year", "month", "hour"]).reset_index(drop=True)
    df.to_csv(b1_dir() / "source_availability_2018_2021.csv", index=False)
    by_year = {}
    for y, g in df.groupby("year"):
        by_year[str(y)] = {"cycles": int(g.n_cycles.sum()), **{f"{src}_{st}": int(g[f"{src}_{st}"].sum()) for src in ("metar", "aircraft", "drifter") for st in ("ok", "partial_archive", "archive_missing", "empty", "decode_failed")},
                           **{f"{src}_view_records_median": float(np.median([v for v in g[f"{src}_view_records_median_ok"] if v is not None and not np.isnan(v)])) if g[f"{src}_view_records_median_ok"].notna().any() else None for src in ("metar", "aircraft", "drifter")}, "note": "view records = strict V1 view rows (METAR: context station×variable tokens; ACARS before thinning; drifter before nothing) from the published manifests"}
    months_gt5 = df[(df.aircraft_archive_missing + df.aircraft_partial_archive) / df.n_cycles > 0.05][["year", "month", "n_cycles", "aircraft_archive_missing", "aircraft_partial_archive"]].to_dict("records")
    v21 = df[df.year == 2021]; ac_ok_2021 = int(v21.aircraft_ok.sum())
    # 2021 stratification for sensitivity only (plan §2.2): ACARS common-complete subset vs METAR+drifter-only (ACARS missing) cycles
    strat = {"acars_common_complete": ac_ok_2021, "acars_archive_missing": int(v21.aircraft_archive_missing.sum()), "acars_partial": int(v21.aircraft_partial_archive.sum()),
             "metar_drifter_available_all": int((v21.metar_ok + v21.drifter_ok > 0).sum()) == len(v21), "primary_comparison": "all 1,460 cycles (strata are sensitivity diagnostics only)"}
    metar_2021_zero = sorted(sid for sid, e in vm.files["metar"].items() if XB.year_of(sid) == 2021 and not (e.get("n_context_input") or 0))
    return {"by_year": by_year, "months_over_5pct_acars_gap": months_gt5, "strata_2021": strat, "n_rows": len(df), "csv": str(b1_dir() / "source_availability_2018_2021.csv"),
            "metar_2021_zero_context_cycles": metar_2021_zero, "availability_table_sha256": R.sha256_file(V1C.OUT / "audit/availability.csv")}


# ---------------------------------------------------------------------------------------------- ERA5 shard shas (2018–2020 once; 2021 reused)
def era5_ledger() -> dict:
    lp = XB.era5_ledger_path(); out = {"ledger": str(lp)}
    if lp.exists():
        out["status"] = "exists"; out["entries"] = len(json.loads(lp.read_text())); return out
    src = X.R1A4_RUN_DIR / "r1a4/era5_shard_shas.json"; d = json.loads(src.read_text())
    keep = {k: v for k, v in d.items() if "era5_240_2021_" in k}
    R.atomic_json(lp, keep)
    out.update({"status": "seeded_with_2021_entries_from_r1a4_ledger", "source": str(src), "source_sha256": R.sha256_file(src), "n_2021_entries": len(keep), "note": "2021 shards: R0 verification reused read-only (stat-bound); 2018–2020 recorded once in this run (permitted non-sealed shards; cross-checked against availability.csv, not a historical provenance proof)"})
    return out


def verify_shards() -> dict:
    seed = era5_ledger(); fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit")); val = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"))
    t0 = time.time(); sh = {**fit.verify_shards(log=lambda m: None), **val.verify_shards(log=lambda m: None)}; dt = time.time() - t0
    av = pd.read_csv(V1C.OUT / "audit/availability.csv"); av = av[(av.year >= 2018) & (av.year <= 2021)]
    rows = []
    import xarray as xr
    for p, rec in sorted(sh.items()):
        f = Path(p); sub = av[av.era5_file == str(f)]
        n_times_pub = sorted(set(int(v) for v in sub.era5_n_times_in_file)); present_pub = bool(sub.era5_present.all())
        with xr.open_dataset(str(p)) as ds:
            n_times = int(ds.sizes["time"]); t0_, t1_ = pd.to_datetime(str(ds.time.values[0])), pd.to_datetime(str(ds.time.values[-1]))
            dss = ds.sortby("latitude", ascending=False).sortby("longitude")                          # the loader's convention (RL._target_from_ds)
            lat_ok = bool(np.allclose(dss.latitude.values, np.linspace(90, -90, 121)) and np.allclose(dss.longitude.values, np.arange(240) * 1.5) and list(dss.level.values) == C.PRESSURES
                          and bool((pd.to_datetime(pd.Index(ds.time.values)).hour == int(f.stem.split("_")[-1][:-1])).all()))   # the shard's hour matches its name
        rows.append({"shard": f.name, "bytes": f.stat().st_size, "sha256": rec.get("sha256"), "how": rec.get("status"), "hash_s": rec.get("hash_s"), "n_times": n_times, "n_times_published": n_times_pub,
                     "first": str(t0_), "last": str(t1_), "grid_ok": lat_ok, "published_present": present_pub, "ok": (n_times == n_times_pub[0] if n_times_pub else False) and lat_ok and present_pub and bool(rec.get("sha256"))})
    led = json.loads(XB.era5_ledger_path().read_text())
    return {"seed": seed, "shards": rows, "n": len(rows), "seconds": round(dt, 1), "ledger_entries": len(led), "ledger_sha256": R.sha256_file(XB.era5_ledger_path()),
            "historical_record": "D5 era5/sha.json covers 2008–2017 and 2021 was verified in R0; 2018–2020 have no published historical sha — recorded once here from the permitted non-sealed shards and cross-checked (size, time axis, grid, availability table); not claimed as historical provenance",
            "ok": all(r["ok"] for r in rows) and len(rows) == 16}


# ---------------------------------------------------------------------------------------------- observation statistics (GPU)
def obs_stats(gpu: int | None) -> dict:
    X.check_gpu_budget(planned_gpu_seconds=900)
    torch_gpu = R.device_guard() if os.environ.get("CUDA_VISIBLE_DEVICES") else None
    import torch
    from offgrid_da.research_v2.r1b import data as D
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; T.enable_deterministic(); torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch_gpu else "cpu")
    ids = stats_cycle_ids(); out = {"ids_sha256": X.ids_sha(ids), "n": len(ids), "first": ids[0], "last": ids[-1], "per_seed": {}, "device": torch_gpu}
    ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids); g = ST.StaticFields().tensor().to(device)
    t0 = time.time(); gpu_t0 = time.time(); results = {}
    for seed in X.R1B["seeds"]:
        base, info = B.load_a0_ema(seed, device)
        st = D.fit_obs_stats(seed, ds, device, base, g, workers=0)
        p = b1_dir() / f"obs_stats_s{seed}.json"; sha = D.save_obs_stats(p, st)
        results[seed] = st; out["per_seed"][str(seed)] = {"sha256": sha, "path": str(p), "n_cycles": st["n_cycles"], "zero_variance": st["zero_variance"], "empty": st["empty"], "required_support_missing": st["required_support_missing"],
                                                          "keys": {k: {"y": v["y"], "d": v["d"], "supported": v["supported"], "innovation_valid": v["innovation_valid"], "age_h_mean": v["age_h_mean"], "latency_min_mean": v["latency_min_mean"], "n_negative_latency": v["n_negative_latency"]} for k, v in st["keys"].items()},
                                                          "base": info, "elapsed_s": st["elapsed_s"]}
    # y statistics must be seed-independent (identical records); d differs only through the seed's own A0
    ydiff = {k: max(abs(results[42]["keys"][k]["y"]["mean"] - results[43]["keys"][k]["y"]["mean"]), abs(results[42]["keys"][k]["y"]["std"] - results[43]["keys"][k]["y"]["std"])) for k in results[42]["keys"]}
    out["y_stats_seed_max_abs_diff"] = ydiff; out["y_stats_identical_across_seeds"] = max(ydiff.values()) == 0.0
    out["d_stats_seed_diff"] = {k: {"mean": results[42]["keys"][k]["d"]["mean"] - results[43]["keys"][k]["d"]["mean"], "std": results[42]["keys"][k]["d"]["std"] - results[43]["keys"][k]["d"]["std"]} for k in results[42]["keys"] if results[42]["keys"][k]["innovation_valid"]}
    out["td_innovation_valid"] = results[42]["keys"]["metar/Td"]["innovation_valid"]; out["td_supported"] = results[42]["keys"]["metar/Td"]["supported"]
    out["required_support_ok"] = all(not results[s]["required_support_missing"] for s in results)
    out["elapsed_s"] = round(time.time() - t0, 1); out["gpu_seconds"] = round(time.time() - gpu_t0, 1)
    X.ledger_add("inference", phase="B1", stage="B1-obs-stats", gpu_seconds=out["gpu_seconds"], ids_sha256=out["ids_sha256"], n=len(ids), seeds=list(X.R1B["seeds"]))
    out["ok"] = bool(out["required_support_ok"] and out["y_stats_identical_across_seeds"] and out["td_innovation_valid"] is False and not any(results[s]["required_support_missing"] for s in results))
    R.atomic_json(b1_dir() / "obs_stats_summary.json", out)
    return out


# ---------------------------------------------------------------------------------------------- close: the B1 gate
def close() -> dict:
    d = b1_dir(); parts = {}
    for name in ("negatives.json", "smoke_train.json", "smoke_eval.json", "gaps.json", "heldout_isolation.json", "availability.json", "shards.json", "obs_stats_summary.json"):
        p = d / name
        if not p.exists():
            raise SystemExit(f"B1 part missing: {p}")
        parts[name] = json.loads(p.read_text())
    neg, s_tr, s_ev, gaps, held, avail, shards, st = (parts[n] for n in ("negatives.json", "smoke_train.json", "smoke_eval.json", "gaps.json", "heldout_isolation.json", "availability.json", "shards.json", "obs_stats_summary.json"))
    smoke_ok = all(all(r["source_status"][s] in X.SOURCE_STATUS for s in OB.SOURCES) and r["bg_finite"] and r["target_finite"] for r in s_tr["rows"] + s_ev["rows"]) and s_tr["all_da_train"] and s_ev["all_eval_only"] \
        and all(r["tokens"]["metar"]["n"] > 0 and r["tokens"]["drifter"]["n"] > 0 for r in s_tr["rows"] + s_ev["rows"])
    gate = {"experiment_id": X.EXP_ID, "stage": "B1", "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": X.PLAN["commit"],
            "negatives": {k: neg[k] for k in ("checks", "passed", "failed")}, "negatives_static_scan": neg["static_scan"], "negative_rows": neg["rows"],
            "smoke": {"train": {k: s_tr[k] for k in ("ids", "ids_sha256", "n", "seconds", "opener_calls", "all_da_train")}, "eval": {k: s_ev[k] for k in ("ids", "ids_sha256", "n", "seconds", "opener_calls", "all_eval_only")},
                      "rows": [{k: r[k] for k in ("sample_id", "load_s", "source_status", "tokens")} for r in s_tr["rows"] + s_ev["rows"]], "ok": bool(smoke_ok)},
            "gaps": gaps, "heldout_isolation": held, "availability": {k: avail[k] for k in ("by_year", "months_over_5pct_acars_gap", "strata_2021", "n_rows", "csv")},
            "era5_shards": {k: shards[k] for k in ("seed", "n", "seconds", "ledger_entries", "ledger_sha256", "historical_record", "ok")}, "era5_shard_rows": shards["shards"],
            "obs_stats": st, "obs_stats_sha256": {str(s): st["per_seed"][str(s)]["sha256"] for s in X.R1B["seeds"]},
            "contract": {"background": "AIFS-single-1.1 +6h via V1.0.1 assembled manifest (sha per file); 82 ch; decade normalisation", "target": "ERA5 1.5° WB2 shards (sha ledger)", "views": "V1.0.1 three-source cycle views (sha per file; rule signature per file)",
                         "metar": "context role, alias-excluded removed, 6 hourly slots; held-out role never returned", "acars": "c0_track_10min_50hpa_cap24 thinning; T/u/v masks; p_hpa + p_source", "drifter": "T2M/MSLP; wind masked",
                         "window": "t−6h < obs ≤ t (open / closed), receipt ≤ t+30 min, V1 de-dup; negative latencies kept and flagged", "gaps": "ok / partial_archive / archive_missing / empty / decode_failed kept distinct; explicit empty block; no deletion / interpolation",
                         "operator": "dataset_v1.operator.state_equiv logp, surface clamp 1050 hPa; Td unsupported → innovation_valid False", "normalisation": "y and d per source × variable, float64, 288 fixed 2018–2020 cycles (days 5/20 × 12 months × 4 phases), per seed A0; zero-variance scale = 1 (recorded); nothing fitted on 2021 / held-out"},
            "budget": X.budget_snapshot()}
    gate["ok"] = bool(neg["failed"] == 0 and not neg["static_scan"]["r1b_sources_import_OffgridDataset"] and smoke_ok and gaps["train"]["ok"] and gaps["eval"]["ok"] and held["ok"] and shards["ok"] and st["ok"])
    R.atomic_json(d / "data_gate.json", gate)
    X.set_state("B1_DATA_PASS" if gate["ok"] else "B1_BLOCKED", data_gate_sha256=R.sha256_file(d / "data_gate.json"))
    if not gate["ok"]:
        X.mark_blocked("BLOCKED_B1", "B1 data gate failed — see b1/data_gate.json")
    return gate


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("gates", "stats", "close")); a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    if a.phase == "gates":
        st = X.read_state()
        if st.get("state") != "B0_PREREGISTERED":
            raise SystemExit(f"B1 gates require B0_PREREGISTERED, found {st.get('state')!r}")
        t0 = time.time(); out = {}
        out["negatives"] = loader_negatives(); R.atomic_json(b1_dir() / "negatives.json", out["negatives"])
        print("NEGATIVES", json.dumps({k: out["negatives"][k] for k in ("checks", "passed", "failed", "static_scan")}), flush=True)
        out["shards"] = verify_shards(); R.atomic_json(b1_dir() / "shards.json", out["shards"]); print("SHARDS", json.dumps({k: out["shards"][k] for k in ("n", "ok", "seconds", "seed")}), flush=True)
        D.set_io_rate(X.BUDGET["hdd_io_MiB_s"])
        out["smoke_train"] = smoke_reads("train"); R.atomic_json(b1_dir() / "smoke_train.json", out["smoke_train"]); print("SMOKE train", out["smoke_train"]["n"], out["smoke_train"]["seconds"], "s", flush=True)
        out["smoke_eval"] = smoke_reads("eval"); R.atomic_json(b1_dir() / "smoke_eval.json", out["smoke_eval"]); print("SMOKE eval", out["smoke_eval"]["n"], out["smoke_eval"]["seconds"], "s", flush=True)
        out["gaps"] = gap_reads(); R.atomic_json(b1_dir() / "gaps.json", out["gaps"]); print("GAPS", json.dumps({k: out["gaps"][k]["ok"] for k in ("train", "eval")}), flush=True)
        out["heldout_isolation"] = heldout_isolation(); R.atomic_json(b1_dir() / "heldout_isolation.json", out["heldout_isolation"]); print("HELDOUT", json.dumps({k: out["heldout_isolation"][k] for k in ("disjoint_every_cycle", "ok")}), flush=True)
        out["availability"] = availability(); R.atomic_json(b1_dir() / "availability.json", out["availability"]); print("AVAIL", json.dumps(out["availability"]["by_year"]), flush=True)
        X.ledger_add("note", stage="B1-gates", wall_s=round(time.time() - t0, 1), negatives={k: out["negatives"][k] for k in ("checks", "passed", "failed")}, shards_ok=out["shards"]["ok"], heldout_ok=out["heldout_isolation"]["ok"])
        return 0 if out["negatives"]["failed"] == 0 and out["shards"]["ok"] and out["gaps"]["train"]["ok"] and out["gaps"]["eval"]["ok"] and out["heldout_isolation"]["ok"] else 1
    if a.phase == "stats":
        out = obs_stats(None); print("OBS_STATS", json.dumps({k: out[k] for k in ("ok", "n", "ids_sha256", "y_stats_identical_across_seeds", "required_support_ok", "td_innovation_valid", "gpu_seconds", "elapsed_s")}, default=str), flush=True)
        print(json.dumps({s: {k: {"y": v["keys"][k]["y"], "d": v["keys"][k]["d"]} for k in v["keys"]} for s, v in out["per_seed"].items()}, indent=1, default=str)[:6000])
        return 0 if out["ok"] else 1
    g = close(); print("B1_CLOSE", json.dumps({"ok": g["ok"], "negatives": g["negatives"], "smoke_ok": g["smoke"]["ok"], "shards_ok": g["era5_shards"]["ok"], "obs_stats_ok": g["obs_stats"]["ok"], "obs_stats_sha256": g["obs_stats_sha256"]}))
    return 0 if g["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
