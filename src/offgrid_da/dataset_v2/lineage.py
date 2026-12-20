"""D1/D2 — lineage: every data-driven component, the years it was fitted on, and whether it is admissible for the C+ NC fit (2008–2017),
the C+ DA fit (2018–2020) or model selection (2021).  Rule-based components (operators, QC, station split) are invariant.

The table is evidence for the plan's rule: "NC 的数据驱动统计仅拟合 2008–2017，DA 专属统计仅拟合 2018–2020。旧 da_09 配权和旧 2018–2020
输入统计不得直接进入严格 NC 拟合或选模".  Nothing is refitted here (plan: 本轮不拟合全量统计); the refit interfaces live in
``access.refit_loss_weights`` (same formula, declared scope, signed) and ``access.reconcile_scales`` (old/new scale reconciliation).
"""
from __future__ import annotations

from pathlib import Path

from .common import ROOT, AIFS_CKPT, STATIC_NPZ, DATASET_V1_AUDIT, read_json, sha256_file, atomic_json, timestamp, git_head, PLAN_SHA
from .split import ROLE_OF_YEAR, ROLE_YEARS

A = ROOT / "outputs/single_da_12_aifs_background"
DA09 = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"
PHASE1A = ROOT / "outputs/phase1a_nc_selection"
H6 = ROOT / "outputs/obs_time_pilot/runs/h6"


def _sha(p: Path) -> str | None:
    return sha256_file(p) if p.exists() else None


def _years_of_interval(interval) -> list[int] | None:
    if not interval:
        return None
    import pandas as pd
    a, b = pd.Timestamp(str(interval[0])[:10]), pd.Timestamp(str(interval[1])[:10])
    return list(range(a.year, b.year + (1 if (b.month, b.day) != (1, 1) else 0)))


def _admission(fit_years, nc_ok_years=range(2008, 2018), da_ok_years=range(2018, 2021), sel_ok_years=(2021,)) -> dict:
    if fit_years is None:
        return {"nc_fit": "invariant", "da_fit": "invariant", "selection": "invariant"}
    if isinstance(fit_years, str):
        return {"nc_fit": "n/a (external model, disclosed)", "da_fit": "n/a (external model, disclosed)", "selection": "n/a (external model, disclosed)"}
    fy = set(fit_years)
    return {"nc_fit": "admissible" if fy <= set(nc_ok_years) else "INADMISSIBLE (historical only)", "da_fit": "admissible" if fy <= set(da_ok_years) else "INADMISSIBLE (historical only)",
            "selection": "admissible" if fy <= set(sel_ok_years) else "INADMISSIBLE (historical only)"}


def build(remote: dict | None = None, checkpoint_sha: str | None = None) -> dict:
    rows = []
    norm = read_json(A / "normalization.json") if (A / "normalization.json").exists() else {}
    da09 = read_json(DA09) if DA09.exists() else {}
    assets = read_json(DATASET_V1_AUDIT / "assets.json") if (DATASET_V1_AUDIT / "assets.json").exists() else {}
    stat_cur = read_json(ROOT / "outputs/dataset_v1/stats/current.json") if (ROOT / "outputs/dataset_v1/stats/current.json").exists() else {}

    def add(name, kind, path, fit_years, source_version, license_, note, **extra):
        rows.append({"component": name, "kind": kind, "path": str(path) if path else None, "fit_years": fit_years, **_admission(fit_years), "source_version": source_version, "license": license_, "note": note, **extra})

    # --- model / forecast background
    add("aifs_single_1_1_checkpoint", "forecast model weights", AIFS_CKPT, "through 2022 (pretraining + fine-tuning; ECMWF AIFS 1.1 §2–3)",
        f"ecmwf/aifs-single-1.1 @ HF; sha256 {checkpoint_sha or _sha(AIFS_CKPT)}", "ECMWF AIFS weights — CC BY 4.0 per model card; ECMWF licence terms recorded in P0_NOTES",
        "Used only as the +6 h background generator (same chain for every role). AIFS itself saw 2008–2022 in training → 2023–2025 are out-of-sample for AIFS; 2008–2022 in-window (disclosed, plan §1). Not a fit input of NC/DA.")
    add("regrid_input_0p25_to_n320", "operator", "earthkit-regrid db", None, "earthkit.regrid 0.4.0, linear, (0.25,0.25)->N320", "Apache-2.0 (earthkit)", "Fixed interpolation weights; version pinned by the AIFS venv.")
    add("regrid_output_n320_to_1p5", "operator", "experiments/aifs-background/run_aifs_background.py::box7_stride6", None, "N320->0.25 linear + 7x7 box mean, stride 6 (era5_240 area-average convention)", "internal", "Fixed; verified bit-for-bit in the D3 replay.")
    # --- state statistics / loss weights (legacy, all fitted on 2018–2020)
    add("legacy_state_stats_da12", "state normalisation", A / "normalization.json", _years_of_interval(norm.get("interval")) or [2018, 2019, 2020], "prepare_full_state_input.py (82 ch moments)", "internal",
        "Fitted on 2018–2020 AIFS backgrounds. Not admissible for the C+ NC fit or selection; for the DA fit the years match but the background (frozen new NC) differs → refit.", sha256=_sha(A / "normalization.json"))
    add("legacy_loss_weights_da09", "loss weights", DA09, _years_of_interval(da09.get("interval")) or [2018, 2019, 2020], f"error-balanced v1; data_signature {da09.get('data_signature')}", "internal",
        "Frozen da_09 weights (2018–2020). Not admissible for NC fit/selection; DA must re-estimate the same formula on 2018–2020 errors against the new NC (access.refit_loss_weights).", sha256=_sha(DA09))
    if stat_cur:
        add("v1_obs_moments_stats", "observation statistics", ROOT / "outputs/dataset_v1/stats" / stat_cur["signature"], [2018, 2019, 2020], f"dataset_v1.stats signature {stat_cur['signature'][:16]}", "internal",
            "Fitted on 2018–2020 train cycles (background = AIFS +6h). DA-only: years match, background changes → refit against the frozen new NC; never for NC.")
    # --- legacy NC / DA weights (kept, never used to initialise C+ NC)
    for name, p in (("phase1a_A_s42_best", PHASE1A / "runs/A/s42/best.pt"), ("phase1a_S_s42_best", PHASE1A / "runs/S/s42/best.pt")):
        add(name, "legacy NC weights", p, [2018, 2019, 2020], f"sha256 {_sha(p) or 'MISSING'}", "internal", "Research candidate / control of Phase 1A (AIFS background, 2018–2020). Historical reference only — not used to initialise the C+ NC (plan preamble).")
    for name, p in (("h6_s42_best", H6 / "seed42/best.pt"), ("da12_s42_da_best", A / "seed42/da/formal/best.pt")):
        add(name, "legacy DA weights", p, [2018, 2019, 2020], f"sha256 {_sha(p) or 'MISSING'}", "internal", "Historical DA line; never used for C+.")
    # --- invariant / rule-based
    add("static_1p5", "static fields", STATIC_NPZ, None, f"sha256 {_sha(STATIC_NPZ)}", "Copernicus ERA5 (open data)", "Time-invariant (lsm, orography, geometry). Same file for all roles.")
    add("metar_station_split", "station split", "offgrid_da.data.stations.station_role", None, "20 % held-out, seed 42; 7 alias groups", "internal", "Station-level, time-independent → reusable for every role; held-out stations never enter any fit.")
    add("obs_operator_qc_chains", "operator / QC", "offgrid_da.dataset_v1.{operator,views,metar_view}", None, "V1.0.1 rules (window (t−6h,t], receipt ≤ t+30 min, dedup keys, IOB* drifting-buoy family)", "internal", "Rule-based; no fitted quantity.")
    # --- raw sources
    add("arco_era5_v3", "reanalysis 0.25° (AIFS inputs)", "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", None,
        (remote or {}).get("arco", {}).get("attrs", {}), "Copernicus ERA5 — open data (GCP public dataset)", "Time index / chunking / units from .zmetadata; the 90 AIFS input channels are all present (audit.channels).")
    add("wb2_era5_conservative_1p5", "reanalysis 1.5° (targets 2008–2022)", "gs://weatherbench2/datasets/era5/1959-{2022,2023_01_10}-6h-240x121_equiangular_with_poles_conservative.zarr", None, (remote or {}).get("wb2_era5", {}), "Copernicus ERA5 — open data (WeatherBench2)",
        "Two vintages: …1959-2022 covers 2008–2021 (time axis ends 2021-12-31T18); …1959-2023_01_10 covers 2022. 2023–2025 only through the ARCO first-order conservative regrid (prepare_era5_2023_arco.py, validated on 2022).")
    add("nnja_convbufr", "observations (ACARS / drifting buoys)", "s3://noaa-reanalyses-pds/observations/reanalysis/conv/convbufr/{aircar,sfcshp}", None, (remote or {}).get("nnja", {}), "NOAA/NCEP NNJA — U.S. Government work (public domain)", "Listings 2018–2025 (fresh ListObjectsV2 for 2023–2025); archive gaps recorded per cycle in missing.csv.")
    add("wb2_metar_madis_hourly", "observations (METAR)", "gs://weatherbench2/datasets/metar/" + str((remote or {}).get("wb2_metar", {}).get("layout")), None, (remote or {}).get("wb2_metar", {}), "NOAA MADIS public data via WeatherBench2",
        "Hourly partitions 2001-07-01 → 2024-01-01T00. 2023 listed; 2024–2025 absent from this layout (UNKNOWN alternative).")
    # --- external references for out-of-sample claims
    add("external_healda_v2", "external model card (reference)", "https://huggingface.co/nvidia/healda-v2", "2025+ out-of-sample per model card", "HealDA v2", "NVIDIA (model card)", "Candidate external comparison on extended_test only; inputs contain METAR → evaluate on held-out stations.")
    rows_df = rows
    return {"experiment": "dataset_v2_cplus", "generated": timestamp(), "git_head": git_head(), "plan_sha": PLAN_SHA,
            "fit_scopes": {"nc": [ROLE_YEARS["nc_train"][0], ROLE_YEARS["nc_train"][1]], "da": [ROLE_YEARS["da_train"][0], ROLE_YEARS["da_train"][1]], "selection": [2021, 2021]},
            "rule": "NC data-driven statistics: fit only on 2008–2017. DA-specific statistics: fit only on 2018–2020 (against the frozen new NC). Old 2018–2020 input statistics and da_09 weights: historical diagnosis only.",
            "components": rows_df,
            "refit_interfaces": {"loss_weights": "offgrid_da.dataset_v2.access.refit_loss_weights(mse_by_cycle, model='nc'|'da') — same formula as scripts/error_balanced.fit_weights, signed with fit years; assert_stats_header rejects unsigned (legacy) headers",
                                 "state_stats": "compute 82-ch moments over the fit-scope backgrounds only; header {fit_years, fit_years_signature, split_version} required",
                                 "reconciliation": "access.reconcile_scales(new, old) → per-channel std ratio and mean shift; access.score_under_scale reports physical RMSE under each scale — diagnostic only",
                                 "units": "access.normalize / denormalize / round_trip_check at the model boundary (physical units ↔ normalised)"},
            "assets_table_v1": {"path": str(DATASET_V1_AUDIT / "assets.csv"), "n": len(assets.get("assets", [])) if assets else None}}


def write(doc: dict, path) -> dict:
    atomic_json(path, doc)
    import pandas as pd
    df = pd.DataFrame(doc["components"])
    p = Path(path).with_suffix(".csv"); df.to_csv(p, index=False)
    return {"json": str(path), "csv": str(p), "n": len(df), "inadmissible_for_nc": sorted({r["component"] for r in doc["components"] if str(r["nc_fit"]).startswith("INADMISSIBLE")})}
