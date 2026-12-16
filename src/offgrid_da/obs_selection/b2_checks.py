"""B2.2 checks that need no new download: S6 sparsification economics (decoded 2021-01-15 SATWND), S5 receipt-time evidence,
S3/S3q per-level time evidence.  All outputs go to ``outputs/obs_selection_h6/b2/``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, MIB, GIB, atomic_json, timestamp, git_head
from .audit import coverage_masks, h6_locations, select_strict, _xyz, _dist_km
from .b2 import B2_DIR

DECODED = OUT / "decoded"


def satwnd_thinning(cycle: str = "2021-01-15T00", cell_kms=(25.0, 50.0, 100.0)) -> tuple[pd.DataFrame, dict]:
    """Sparsify the strict SATWND group by (cell, pressure level) and report retention, 100/300 km coverage and loss, bytes/vector.
    Thinning rule: keep one vector per cell (cos-lat adjusted lon width) per 25-hPa pressure bin — the minimum needed to keep the
    vertical structure; the 50/100 km rules aggregate cells."""
    t = pd.Timestamp(cycle)
    df = pd.read_parquet(DECODED / "satwnd_d15_reports.parquet", columns=["file", "obs_time", "received", "last_image_time", "lat", "lon", "prlc_pa", "wdir", "wspd", "said", "q_pccf", "swcm"])
    f = [x for x in df.file.unique() if t.strftime("%Y%m%d") in x and f"t{t.hour:02d}z" in x][0]
    g = df.loc[df.file == f]
    strict = select_strict(g, t, last_image=True)
    raw_bytes_per_vector = g.attrs.get("bytes", None)
    rows = []
    h6 = h6_locations(t); covh = coverage_masks(*h6) if h6 else None
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    for cell in cell_kms:
        la = strict.lat.to_numpy(); lo = strict.lon.to_numpy() % 360.0; ph = strict.prlc_pa.to_numpy() / 100.0
        dlat = cell / 111.0
        ilat = np.floor((la + 90) / dlat)
        dlon = dlat / np.maximum(np.cos(np.deg2rad(la)), 0.2)
        ilon = np.floor(lo / dlon)
        ip = np.floor(ph / 25.0)
        key = pd.MultiIndex.from_arrays([ilat, ilon, ip])
        s = pd.DataFrame({"k": key, "i": np.arange(len(strict))})
        # keep the highest-confidence vector per cell/bin (tie: earliest receipt)
        s["pccf"] = strict.q_pccf.fillna(0).to_numpy(); s["recv"] = strict.received.astype("int64").to_numpy()
        chosen = s.sort_values(["k", "pccf", "recv"], ascending=[True, False, True]).drop_duplicates("k").i.to_numpy()
        th = strict.iloc[np.sort(chosen)]
        cov = coverage_masks(th.lat.to_numpy(), th.lon.to_numpy())
        full_cov = coverage_masks(strict.lat.to_numpy(), strict.lon.to_numpy())
        gla, glo = np.meshgrid(latg, lon_, indexing="ij")
        # coverage loss: grid cells within 100 km of any strict vector that are NOT within 100 km of a thinned vector
        from scipy.spatial import cKDTree
        tree_full = cKDTree(_xyz(strict.lat.to_numpy(), strict.lon.to_numpy())); tree_th = cKDTree(_xyz(th.lat.to_numpy(), th.lon.to_numpy()))
        d_full = _dist_km(tree_full, gla.ravel(), glo.ravel()).reshape(gla.shape); d_th = _dist_km(tree_th, gla.ravel(), glo.ravel()).reshape(gla.shape)
        lost = (d_full <= 100) & (d_th > 100)
        w = np.repeat(np.cos(np.deg2rad(latg))[:, None], 240, 1); w = w / w.sum()
        rows.append({"cycle": t, "cell_km": cell, "n_strict": int(len(strict)), "n_thinned": int(len(th)), "retention": round(len(th) / max(1, len(strict)), 4),
                     "area_100km_full": full_cov[100.0]["fraction_area"], "area_100km_thinned": cov[100.0]["fraction_area"], "area_300km_thinned": cov[300.0]["fraction_area"],
                     "area_100km_lost": float((lost * w).sum()), "area_100km_lost_frac_of_full": float((lost * w).sum() / max(1e-9, full_cov[100.0]["fraction_area"])),
                     "new_area_300km_vs_H6_thinned": (cov[300.0]["mask"] & ~covh[300.0]["mask"]).sum() and float(((cov[300.0]["mask"] & ~covh[300.0]["mask"]) * w).sum()) if covh else None,
                     "bins_per_cell_p50": float(pd.Series(list(zip(ilat, ilon))).map(pd.Series(list(zip(ilat, ilon))).value_counts()).median()),
                     "compact_64B_GiB_5y_thinned": round(len(th) * 64 * 7304 / GIB, 2), "compact_76B_GiB_5y_thinned": round(len(th) * 76 * 7304 / GIB, 2)})
    out = pd.DataFrame(rows)
    # bytes per vector
    man = json.loads((DECODED / "satwnd_d15_manifest.json").read_text())
    per_file = [{"file": f_["file"], "bytes": f_["bytes"], "subsets": f_["subsets"], "bufr_bytes_per_subset": round(f_["bytes"] / max(1, f_["subsets"]), 1),
                 "cpu_seconds": f_["decode_seconds_cpu_sum"], "wall_seconds": f_["decode_seconds_wall"], "skipped": f_["skipped_messages"]} for f_ in man["files"]]
    pq = DECODED / "satwnd_d15_reports.parquet"
    info = {"generated": timestamp(), "git_head": git_head(), "cycle": cycle, "bufr_per_file": per_file,
            "decoded_parquet_bytes_per_row": round(pq.stat().st_size / len(df), 2), "decoded_parquet_MiB": round(pq.stat().st_size / MIB, 1),
            "thinning_rule": "one vector per (cos-lat cell × 25 hPa bin), highest PCCF first (tie: earliest receipt)",
            "nnja_ai": {"v2_amv_satwnd": "gs://nnja-ai data/v2/amv/satwnd/NC0050xx/OBS_DATE=… daily parquet; first OBS_DATE 2025-07-10 (near-real-time), NO 2018–2022 history; schema has TSIG/PRLC/AMVQIC but no receipt time",
                        "v2_sample": "NC005081 2025-07-10: 325,980 vectors, 90.9 bytes/row (parquet)", "v2_conv_prepbufr": "ASCATW/AIRCAR/… from 2025-07-10 only; ASCATW parquet has DHR but no RCT",
                        "v1": "conv/adpsfc NC000001… + adpupa NC002001 daily parquet 2018–2022 (SYNOP/RAOB subsets, 1.6–5 MB/day), no aircraft/ASCAT/AMV"}}
    atomic_json(B2_DIR / "satwnd_thinning.json", info)
    return out, info


def ascat_receipt_evidence(cycle: str = "2021-01-15T00") -> dict:
    """Empirical evidence about availability bounds for ascatw: receipt-time distribution of the co-located streams in the same
    cycle files (what the cycle file actually contains) and the documented dump posting times.  No receipt in ascatw itself."""
    t = pd.Timestamp(cycle)
    ev = {"generated": timestamp(), "git_head": git_head(), "cycle": cycle}
    for stream, path, cols in [("aircar", DECODED / "aircar_d15_reports.parquet", ["file", "obs_time", "received"]), ("aircft", DECODED / "aircft_d15_reports.parquet", ["file", "obs_time", "received"]),
                               ("satwnd", DECODED / "satwnd_d15_reports.parquet", ["file", "obs_time", "received"])]:
        df = pd.read_parquet(path, columns=cols)
        f = [x for x in df.file.unique() if t.strftime("%Y%m%d") in x and f"t{t.hour:02d}z" in x][0]
        g = df.loc[(df.file == f) & df.obs_time.notna() & df.received.notna()]
        lag = (g.received - t).dt.total_seconds() / 3600.0
        age = (t - g.obs_time).dt.total_seconds() / 3600.0
        ev[stream] = {"n": int(len(g)), "receipt_minus_cycle_h_p50_p95_max": [round(float(lag.quantile(.5)), 2), round(float(lag.quantile(.95)), 2), round(float(lag.max()), 2)],
                      "obs_minus_cycle_h_min_max": [round(float(-age.max()), 2), round(float(-age.min()), 2)], "frac_received_within_t30": float((g.received <= t + pd.Timedelta(minutes=30)).mean())}
    a = pd.read_parquet(DECODED / "ascatw_d15_reports.parquet", columns=["file", "obs_time", "lat"])
    f = [x for x in a.file.unique() if t.strftime("%Y%m%d") in x and f"t{t.hour:02d}z" in x][0]
    a = a.loc[a.file == f]
    age = (t - a.obs_time).dt.total_seconds() / 3600.0
    ev["ascatw"] = {"n": int(len(a)), "receipt_field_present": False, "obs_minus_cycle_h_min_max": [round(float(-age.max()), 2), round(float(-age.min()), 2)],
                    "obs_age_h_bins_0_1_2_3": [int(x) for x in np.histogram(age, bins=[-0.01, 1, 2, 3, 3.5])[0]]}
    ev["conclusion"] = ("ascatw BUFR carries no receipt time and no NNJA/NNJA-AI product for 2018–2022 provides one (NNJA prepbufr subset has no ASCAT; NNJA-AI v2 ASCATW parquet exists only from 2025-07 and has DHR but no RCT). "
                        "The cycle file is the GDAS dump (earth2studio documents the GDAS dump as posted ≈6 h after the cycle vs ≈3 h for the GFS early dump), consistent with receipt times up to t+5.8 h in the same file; "
                        "therefore the file name/upload time is NOT an availability bound. With the t+30 min rule the strict group is unprovable → retrospective only; the earliest defensible use is the next cycle with a 12 h window.")
    atomic_json(B2_DIR / "ascat_receipt_evidence.json", ev)
    return ev


def s3_per_level_time(decoded_dir: Path) -> dict:
    """S3/S3q time evidence: per-part receipt (RCTS per TEMP part) exists; per-level measurement time does not (adpupa), IGRA ETIME
    ~absent (2026-12-13 audit).  HRDR (per-level time) exists only in the operational prepbufr format, which the NNJA prepbufr subset
    does not carry for sondes (B2 §5.5 of the first round)."""
    from offgrid_da.obs_time import radiosonde as rs
    rep, parts, lev = rs.read_decoded(Path(decoded_dir), tag="adpupa48")
    out = {"generated": timestamp(), "git_head": git_head(), "adpupa_per_level_time": False, "adpupa_per_part_receipt": bool(parts.received.notna().any()),
           "n_levels": int(len(lev)), "n_parts": int(len(parts)), "receipt_available_fraction_parts": float(parts.received.notna().mean()),
           "level_columns": list(lev.columns), "igra_etime_available_fraction_2018_2022": "<0.1 % (2026-12-13 audit)", "prepbufr_HRDR": "present in the operational prepbufr format (acft_profiles sample carries HRDR per level) but the NNJA prepbufr subset has no RAOB reports (first-round §5.5) → not available for S3/S3q from NNJA",
           "conclusion": "Only per-part receipt is provable; whether an individual level was observed before t cannot be shown from NNJA adpupa. S3/S3q keep the whole-profile receipt bound (strict group = TEMP parts received ≤ t+30 min) and the retrospective group; no change to the first-round conclusion."}
    atomic_json(B2_DIR / "s3_time_evidence.json", out)
    return out
