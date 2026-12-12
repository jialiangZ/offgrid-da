#!/usr/bin/env python3
"""Reconciliation and numerical anchors for the 1.5° data rebuild (accept stage of prepare_data_1p5.sh).

    .venv/bin/python scripts/rebuild_1p5_check.py --phase inventory --out outputs/data_rebuild_1p5/reconciliation.json
    .venv/bin/python scripts/rebuild_1p5_check.py --phase anchors --dir outputs/data_rebuild_1p5

--phase inventory: every regenerated family is compared with what the old machine archived
    (experiments/*/data_manifests/) and with what its consumers need.

      era5_240 2017-2023   per shard: verified status and byte count vs the archived prepare_*_report.json.
                           A shard whose byte count differs is checked value-by-value against the
                           cloud zarr on a few timestamps instead (netCDF headers differ between
                           library versions; values must not).
      ArchesWeather T2M    train / val: sample count and the root sha256 over "<valid_utc> <file sha256>"
                           vs the archived fingerprint; bitwise identity is reported, not required
                           (different GPU model). Numerical anchor: T2M RMSE of the val family
                           against era5_240 2021 must match the P2 / da_09 background value.
      AIFS inputs          per year: shard count; meta.json identical to the archived copy; year tails.
      AIFS backgrounds     per year: checkpoint sha256 and channel_names identical to the archived
                           manifest; counts; every state_*.npz opens with the expected arrays (a file cut
                           short by an interrupted write is skipped by the generator by name and would
                           otherwise go unnoticed). Assembled set complete = true with 5844 samples and
                           the archived header. 2022 evaluation manifest complete.
      legacy cache         MultivarMetarDataset(train / val) for da_12 construct with 4384 / 1460 samples; every
                           legacy .pt its base loads (LazyArchesDataset.sample_path) is on disk.
      METAR tokens         all 7304 token files of train / val / 2022 exist.

--phase anchors: the re-run 2021 and 2022 stride-4 evaluations with the shipped da_12 weights
    (forward pass only, outputs under --dir/anchor_step6_<year>) are compared with the archived
    step7 results, 82 channels x 5 arms x 2 years.

Exit status: 0 when every check passes, 1 otherwise. WARN lines are informational.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

EXP = ROOT / "outputs/single_da_12_aifs_background"
AIFS = ROOT / "experiments/aifs-background"
ARCH = ROOT / "experiments/archesweather-reproduction"
ERA5 = ARCH / "data/era5_240"
ERA5_SNAP = ARCH / "data_manifests/era5_240"
BG_SNAP = ARCH / "data_manifests/backgrounds"
AIFS_SNAP = AIFS / "data_manifests"
ANCHOR_SRC = {2021: "outputs/step7_nc_gain_da12/results_2021_o0.json",
              2022: "outputs/step7_nc_gain_da12/results_2022_o0.json"}
ERA5_VARIABLES = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure",
                  "geopotential", "u_component_of_wind", "v_component_of_wind", "temperature",
                  "specific_humidity", "vertical_velocity"]

YEARS_CORE = range(2017, 2023)
HOURS = (0, 6, 12, 18)
AIFS_YEARS = {  # year -> (background dir, minimum backgrounds, archived manifest)
    2018: ("bg_aifs_train_2018", 1460, "bg_aifs_train_2018_manifest.json"),
    2019: ("bg_aifs_train_2019", 1460, "bg_aifs_train_2019_manifest.json"),
    2020: ("bg_aifs_train_2020", 1464, "bg_aifs_train_2020_manifest.json"),
    2021: ("bg_aifs_2021", 1460, "bg_aifs_2021_manifest.json"),
    2022: ("bg_aifs_2022", 1460, "bg_aifs_2022_manifest_summary.json"),
}
ANCHOR_SRC = {2021: "outputs/step7_nc_gain_da12/results_2021_o0.json",
              2022: "outputs/step7_nc_gain_da12/results_2022_o0.json"}


def record(report, name, ok, detail, warn=(), problems=()):
    """One check: informational warnings, the problems that make it fail, and the verdict line."""
    report[name] = {"ok": bool(ok), "detail": detail, "warn": list(warn), "problems": list(problems)}
    for w in warn:
        print(f"WARN  {name}: {w}")
    for problem in problems[:6]:
        print(f"      - {problem}")
    print(f"{'OK   ' if ok else 'FAIL  '}{name}: {detail}")
    return ok


# ---------------------------------------------------------------- era5_240
def load_shards(directory, names):
    out = {}
    for name in names:
        path = directory / name
        if path.exists():
            for shard in json.loads(path.read_text())["shards"]:
                out[(shard.get("year", 2023), shard["hour"])] = shard
    return out


def era5_source(year):
    wb = "gs://weatherbench2/datasets/era5/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
    wb_ext = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
    return wb if year <= 2021 else wb_ext


def era5_values_match(path, year, hour, n_times=2):
    """Compare n_times timestamps of a local shard with the cloud zarr (exact float32 equality)."""
    import xarray as xr

    ds = xr.open_zarr(era5_source(year), storage_options={"token": "anon"}, chunks=None)
    with xr.open_dataset(path) as local:
        times = local.time.values
        rng = np.random.default_rng(year * 100 + hour)
        picks = np.unique(rng.choice(len(times), size=min(n_times, len(times)), replace=False))
        for i in picks:
            t = times[i]
            sub = ds[ERA5_VARIABLES].sel(time=[t]).chunk().load()
            for name in ERA5_VARIABLES:
                a = sub[name].values[0]
                b = local[name].isel(time=i).values
                if a.shape != b.shape or not np.array_equal(a, b):
                    return False, f"{name} at {t}"
    return True, f"{len(picks)} timestamps x {len(ERA5_VARIABLES)} variables identical to the cloud zarr"


def check_era5(report):
    names = ["prepare_1998_2020_report.json", "prepare_2021_2022_report.json", "prepare_2023_report.json"]
    new = load_shards(ERA5, names)
    old = load_shards(ERA5_SNAP, names)
    problems, warns, value_checked = [], [], []
    for year in (*YEARS_CORE, 2023):
        for hour in HOURS:
            key = (year, hour)
            shard, ref = new.get(key), old.get(key)
            path = ERA5 / "full" / f"era5_240_{year}_{hour}h.nc"
            label = f"{year}_{hour}h"
            if shard is None or ref is None or not path.is_file():
                problems.append(f"{label}: missing")
                continue
            if shard["status"] not in ("downloaded_verified", "existing_verified"):
                problems.append(f"{label}: status {shard['status']}")
            if shard["bytes"] != ref["bytes"] or path.stat().st_size != ref["bytes"]:
                msg = f"{label}: {path.stat().st_size} bytes vs archived {ref['bytes']}"
                if year == 2023:
                    warns.append(msg + " (ARCO regrid: no cloud twin; see era5_2023_validate.log)")
                    continue
                ok, detail = era5_values_match(path, year, hour)
                (value_checked if ok else problems).append(f"{msg} -> values {'OK: ' + detail if ok else 'DIFFER at ' + detail}")
    detail = f"{28 - len(problems)}/28 shards verified"
    if value_checked:
        detail += f"; {len(value_checked)} byte-different shards value-checked against the cloud"
    return record(report, "era5_240", not problems, detail, warns, problems)


# ---------------------------------------------------------------- ArchesWeather T2M
def check_t2m(report):
    from migration_check_backgrounds import digest, files_root

    warns, problems = [], []
    for directory, name in (("bg_t2m_train_2018_2020", "bg_t2m_train_2018_2020"),
                            ("bg_t2m_val_2021", "bg_t2m_val_2021")):
        work = ROOT / "outputs" / directory
        archived = json.loads((BG_SNAP / f"{name}_manifest_summary.json").read_text())
        path = work / "manifest.json"
        if not path.is_file():
            problems.append(f"{directory}: manifest missing")
            continue
        samples = json.loads(path.read_text())["samples"]
        if len(samples) != archived["n_samples"] or not all((work / s["file"]).is_file() for s in samples):
            problems.append(f"{directory}: {len(samples)}/{archived['n_samples']} samples or files missing")
            continue
        root = files_root((s["valid_utc"], digest(work / s["file"])) for s in samples)
        if root == archived["files_root_sha256"]:
            print(f"      {directory}: bit-identical to the old machine (files_root {root[:16]}...)")
        else:
            warns.append(f"{directory}: not bit-identical to the old machine (different GPU model); "
                         "numerical anchor below is the acceptance criterion")
    # numerical anchor: pooled cos-lat T2M RMSE of the val family vs era5_240 2021.
    # Files are named by INIT time; the valid time (init + 6 h, the one era5 is read at) comes from the manifest.
    import xarray as xr

    work = ROOT / "outputs/bg_t2m_val_2021"
    w = np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None]
    sse, n = 0.0, 0
    shards = {}
    for row in json.loads((work / "manifest.json").read_text())["samples"]:
        valid = row["valid_utc"]                      # YYYY-MM-DDTHH:MM:SSZ
        t = np.datetime64(valid[:19])
        hour = int(valid[11:13])
        if hour not in shards:
            shards[hour] = xr.open_dataset(ERA5 / "full" / f"era5_240_2021_{hour}h.nc")
        ref = np.flipud(shards[hour].sel(time=t)["2m_temperature"].transpose("latitude", "longitude").values)
        with np.load(work / row["file"]) as data:
            e = data["surface"][2].astype(np.float64) - ref
        sse += float((e ** 2 * w).sum())
        n += 1
    rmse = float(np.sqrt(sse / (n * w.sum() * 240)))
    p2 = json.loads((AIFS / "p2_paired82/results.json").read_text())["rmse_arches"][2]
    anchor = 0.441409  # da_09 2021 full-year background T2M RMSE, 1460 cycles (MIGRATION_GUIDE section 8)
    ok = n == 1460 and abs(rmse - anchor) < 2e-3
    if not ok:
        problems.append(f"T2M val RMSE {rmse:.6f} over {n} cycles vs anchor {anchor} (P2 1458 pairs: {p2:.5f})")
    detail = f"val-family T2M RMSE {rmse:.6f} K over {n} cycles (anchors: da_09 background {anchor}, P2 {p2:.5f})"
    return record(report, "arches_t2m_backgrounds", not problems, detail, warns, problems)


# ---------------------------------------------------------------- AIFS inputs / backgrounds
def check_aifs_inputs(report):
    problems = []
    for year in range(2018, 2023):
        directory = AIFS / "data/aifs_inputs" / str(year)
        need = 1464 if year == 2020 else 1460
        if not directory.is_dir():
            problems.append(f"{year}: directory missing")
            continue
        n = len(list(directory.glob("??????????.npy.zst")))
        if n < need:
            problems.append(f"{year}: {n} shards < {need}")
        new = json.loads((directory / "meta.json").read_text()) if (directory / "meta.json").is_file() else None
        old = json.loads((AIFS_SNAP / f"aifs_inputs_{year}_meta.json").read_text())
        if new != old:
            problems.append(f"{year}: meta.json differs from the archived copy")
        tails = [f"{year - 1}123112", f"{year - 1}123118"]
        missing = [s for s in tails if not (directory / f"{s}.npy.zst").exists()]
        if missing:
            problems.append(f"{year}: year-boundary inputs missing {missing}")
    total = sum(len(list((AIFS / "data/aifs_inputs" / str(y)).glob("??????????.npy.zst"))) for y in range(2018, 2023))
    return record(report, "aifs_inputs", not problems, f"2018-2022: {total} shards incl. year-boundary tails; "
                    "meta.json identical to the archived copies", (), problems)


def npz_opens(path) -> bool:
    """A background file that was cut short (np.savez_compressed is not an atomic write) does not
    open at all: the zip central directory sits at the end of the file. The generator skips any
    existing file by name, so such a file would otherwise travel into the assembled set unseen."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return (data["surface"].shape == (4, 1, 121, 240) and data["level"].shape == (6, 13, 121, 240)
                    and all(k in data for k in ("latitude", "longitude", "pressure_hpa")))
    except Exception:  # noqa: BLE001
        return False


def check_aifs_bg(report):
    from offgrid_da.data.full_state_data import CHANNELS

    problems, counts = [], {}
    for year, (name, need, snapshot) in AIFS_YEARS.items():
        directory = AIFS / "data" / name
        path = directory / "manifest.json"
        n = len(list(directory.glob("state_*.npz")))
        counts[year] = n
        if not path.is_file() or n < need:
            problems.append(f"{year}: {n} backgrounds < {need} or manifest missing")
            continue
        new, old = json.loads(path.read_text()), json.loads((AIFS_SNAP / snapshot).read_text())
        old_header = old.get("header", old)
        if new["checkpoint_sha256"] != old_header["checkpoint_sha256"]:
            problems.append(f"{year}: checkpoint sha256 differs")
        if year != 2022 and new["channel_names"] != old_header["channel_names"]:
            problems.append(f"{year}: channel_names differ from the archived manifest")
        if year == 2022:
            rows_2022 = [r for r in new["samples"] if r["valid_utc"].startswith("2022")]
            if not new.get("complete") or len(rows_2022) != 1460 or new["channel_names"] != CHANNELS:
                problems.append("2022: evaluation manifest incomplete or in the wrong channel order")
        broken = [f.name for f in sorted(directory.glob("state_*.npz")) if not npz_opens(f)]
        if broken:
            problems.append(f"{year}: {len(broken)} background file(s) do not open (cut short by an interrupted "
                            f"write?); delete them and rerun the stage: {broken[:3]}")
    assembled = EXP / "backgrounds/manifest.json"
    archived = json.loads((AIFS_SNAP / "da12_assembled_backgrounds_manifest_summary.json").read_text())
    if not assembled.is_file():
        problems.append("assembled manifest missing")
    else:
        new = json.loads(assembled.read_text())
        if not new.get("complete") or new.get("n_samples") != archived["n_samples"] or new["channel_names"] != CHANNELS:
            problems.append(f"assembled set complete={new.get('complete')} n={new.get('n_samples')} "
                            f"(archived {archived['n_samples']})")
        for key, value in archived["header"].items():
            if key != "source_dirs" and new.get(key) != value:
                problems.append(f"assembled header field {key} differs from the archived one")
        for row in new["samples"]:
            if not (assembled.parent / row["file"]).is_file():
                problems.append(f"assembled file missing: {row['file']}")
                break
    detail = ("backgrounds " + ", ".join(f"{y}={n}" for y, n in counts.items())
              + f"; assembled {archived['n_samples']} samples, complete")
    return record(report, "aifs_backgrounds", not problems, detail, (), problems)


# ---------------------------------------------------------------- caches
def da12_datasets():
    from offgrid_da.data.multivar_dataset import MultivarMetarDataset

    return {s: MultivarMetarDataset(ROOT, s, experiment=EXP) for s in ("train", "val")}


def check_legacy(report):
    problems = []
    try:
        # The da_12 adapter's base (FullStateInputDataset) builds its sample list from LazyArchesDataset and
        # refuses to construct unless every legacy .pt is on disk. sample_path belongs to that lazy dataset,
        # not to the adapter: on 2026-12-12 21:11 this check called it on the adapter and the stage failed.
        data = da12_datasets()
        sizes = {s: len(d) for s, d in data.items()}
        files = len(list((ROOT / "outputs/da_sample_cache").glob("*/arches_*.pt")))
        if sizes != {"train": 4384, "val": 1460} or files != 5844:
            problems.append(f"{sizes}, {files} sample files")
        missing = {s: sum(not p.is_file() for p in d.base.cache_paths) for s, d in data.items()}
        if any(missing.values()):
            problems.append(f"legacy sample files missing: {missing}")
        sigs = {s: d.base.legacy_signature[:12] for s, d in data.items()}
    except Exception as error:  # noqa: BLE001
        sizes, files, sigs, missing = {}, 0, {}, {}
        problems = [f"dataset construction failed: {error!r}"]
    return record(report, "legacy_sample_cache", not problems,
                  f"MultivarMetarDataset(da_12) train={sizes.get('train')} val={sizes.get('val')} on legacy caches "
                  f"{sigs}; {files} .pt files, {sum(missing.values())} missing", (), problems)


def token_stamps():
    assembled = json.loads((EXP / "backgrounds/manifest.json").read_text())
    stamps = [r["valid_utc"] for r in assembled["samples"]]
    stamps += [r["valid_utc"] for r in json.loads((AIFS / "data/bg_aifs_2022/manifest.json").read_text())["samples"]
               if r["valid_utc"].startswith("2022")]
    return stamps


def check_tokens(report):
    try:
        cache = da12_datasets()["val"].cache
    except Exception as error:  # noqa: BLE001
        return record(report, "metar_tokens", False, f"dataset construction failed: {error!r}")
    stamps = token_stamps()
    missing = [s for s in stamps if not (cache / (s[:10].replace("-", "") + "T" + s[11:13] + ".pt")).exists()]
    n = len(list(cache.glob("20*.pt")))
    return record(report, "metar_tokens", len(stamps) == 7304 and not missing,
                  f"{n - len(missing)}/{len(stamps)} token files in {cache.name[:16]}... "
                  f"(train 4384 / val 1460 / 2022 1460)", (), [f"missing {m}" for m in missing[:3]])


# ---------------------------------------------------------------- anchors
def check_anchors(run_dir):
    report, ok = {}, True
    for year, src in ANCHOR_SRC.items():
        name = f"anchors_{year}"
        path = run_dir / f"anchor_step6_{year}" / f"results_{year}_o0.json"
        if not path.is_file():
            ok &= record(report, name, False, f"{path} missing")
            continue
        new, old = json.loads(path.read_text()), json.loads((ROOT / src).read_text())
        problems = []
        if new["cycles"] != old["cycles"] or new["groups"] != old["groups"] or new["channels"] != old["channels"]:
            problems.append("cycles / groups / channels differ from the archived run")
        worst = 0.0
        for group in old["groups"]:
            for channel, before in old["global_surface_rmse"][group].items():
                after = new["global_surface_rmse"][group][channel]
                delta = abs(after - before)
                worst = max(worst, delta)
                if delta > 1e-4 + 1e-4 * abs(before):
                    problems.append(f"{group}/{channel}: {after:.6g} vs archived {before:.6g}")
            if abs(new["global_score"][group] - old["global_score"][group]) > 1e-4:
                problems.append(f"{group}: score {new['global_score'][group]:.6f} vs {old['global_score'][group]:.6f}")
        t2m = {g: f"{new['global_surface_rmse'][g]['t2m']:.6f}" for g in old["groups"]}
        ok &= record(report, name, not problems,
                     f"{new['cycles']} cycles x {len(old['groups'])} arms x {len(old['channels'])} channels; "
                     f"max |delta| {worst:.2e}; T2M {t2m}", (), problems)
    return report, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("inventory", "anchors"), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs/data_rebuild_1p5")
    args = ap.parse_args()
    if args.phase == "anchors":
        report, ok = check_anchors(args.dir)
        args.dir.mkdir(parents=True, exist_ok=True)
        (args.dir / "anchors_check.json").write_text(json.dumps(report, indent=1) + "\n")
    else:
        report = {}
        ok = True
        for check in (check_era5, check_t2m, check_aifs_inputs, check_aifs_bg, check_legacy, check_tokens):
            try:
                ok &= check(report)
            except Exception as error:  # noqa: BLE001
                ok &= record(report, check.__name__, False, f"check crashed: {error!r}")
        if args.out:
            args.out.write_text(json.dumps({"passed": ok, "checks": report}, indent=1) + "\n")
    print("RESULT:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
