"""D3 — restricted pilot: replay the old background chain on 2019-01-15 (bitwise target), then 2008-01-01 / 2012-02-29 / 2017-12-31.

The background files that are *compared* come from the unmodified ``experiments/aifs-background/run_aifs_background.py`` run in the
AIFS venv (``venv-aifs-v1.1``: anemoi-inference 0.6.3, earthkit-regrid 0.4.0, torch 2.8.0+cu128, bf16 autocast patch) with the
pinned checkpoint; the driver only stages inputs (symlinks into an independent HDD run directory), launches, measures and compares.
A separate stage profiler (``stage_profile``) times the chain steps on one shard pair to split wall time into download / decode /
regrid / inference / write — it never produces compared artefacts.

Budget (plan §D0): ≤ 16 GiB new external transfer, ≤ 32 GiB new data peak, ≤ 1 GPU·h on one idle physical GPU 2 or 3 (pinned by
UUID), one heavy-I/O job, ≤ 4 CPU workers.  Every stage records bytes, wall time, GPU seconds, peak RSS / VRAM and cache state.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, RUN_DIR, AIFS_INPUTS, AIFS_DIR, AIFS_VENV_PY, BUDGET, atomic_json, read_json, timestamp, git_head, sha256_file
from .split import make_cycle, shard_stamp, background_name, role_of_time, OPEN_ROLES
from .access import POLICY_PILOT, AccessError

AIFS_EXP = ROOT / "experiments/aifs-background"
OLD_SCRIPT = AIFS_EXP / "run_aifs_background.py"
PREPARE_SCRIPT = AIFS_EXP / "prepare_aifs_inputs.py"
CONSTANTS = AIFS_INPUTS / "constants_0p25.npy.zst"
CKPT_SHA_EXPECTED = "6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c"

# tolerance locked *before* the run: the compared files were produced on this host (2026-12-11/12) in the same venv with the same
# checkpoint, so the target is bitwise equality; any non-zero difference is reported per channel (no auto-acceptance).
TOLERANCE = {"bitwise": True, "max_abs_diff": 0.0, "rationale": "same host / venv / checkpoint as the 2026-12-11 generation; deviation is reported, not tolerated"}

PILOTS = {  # name → (valid day, frames to stage: stamps, which must be downloaded)
    "replay_2019": {"day": "2019-01-15", "role": "da_train", "stamps": ["2019011412", "2019011418", "2019011500", "2019011506", "2019011512", "2019011518"], "download": []},
    "y2008": {"day": "2008-01-01", "role": "nc_train", "stamps": ["2007123112", "2007123118", "2008010100", "2008010106", "2008010112"], "download": "2007-12-31T12..2008-01-01T12", "year_dir": "2008", "start": "2007-12-31T12", "end": "2008-01-01T18"},
    "y2012": {"day": "2012-02-29", "role": "nc_train", "stamps": ["2012022812", "2012022818", "2012022900", "2012022906", "2012022912"], "download": "2012-02-28T12..2012-02-29T12", "year_dir": "2012", "start": "2012-02-28T12", "end": "2012-02-29T18"},
    "y2017": {"day": "2017-12-31", "role": "nc_train", "stamps": ["2017123012", "2017123018", "2017123100", "2017123106", "2017123112"], "download": "2017-12-30T12..2017-12-31T06", "year_dir": "2017", "start": "2017-12-30T12", "end": "2017-12-31T12", "link_existing": {"2017123112": AIFS_INPUTS / "2018" / "2017123112.npy.zst"}},
}
PHASES = (0, 6, 12, 18)


# ---------------------------------------------------------------------------------------------- budget ledger
def budget_snapshot(pilot_root: Path) -> dict:
    """Actual bytes on disk under the pilot root (new persistent data) + the external transfer recorded in the stage ledgers."""
    led = pilot_root / "pilot_ledger.jsonl"
    transfer = 0; entries = []
    if led.exists():
        for line in led.read_text().splitlines():
            e = json.loads(line); entries.append(e)
            if e.get("stage") == "download" and e.get("status") == "ok":
                transfer += int(e.get("bytes_new", 0))
    on_disk = sum(p.stat().st_size for p in pilot_root.rglob("*") if p.is_file() and not p.is_symlink()) if pilot_root.exists() else 0
    gpu_s = sum(float(e.get("gpu_seconds", 0)) for e in entries)
    return {"external_transfer_bytes": transfer, "external_transfer_GiB": round(transfer / 2 ** 30, 3), "external_transfer_limit_GiB": BUDGET["external_transfer_GiB"],
            "new_data_on_disk_bytes": on_disk, "new_data_GiB": round(on_disk / 2 ** 30, 3), "new_data_limit_GiB": BUDGET["new_data_peak_GiB"],
            "gpu_seconds": gpu_s, "gpu_hours": round(gpu_s / 3600, 4), "gpu_limit_hours": BUDGET["gpu_hours"], "gpus_used": 1, "cpu_workers_max": BUDGET["cpu_workers"]}


def _ledger(pilot_root: Path, stage: str, status: str, **kw):
    pilot_root.mkdir(parents=True, exist_ok=True)
    e = {"at": timestamp(), "stage": stage, "status": status, "git_head": git_head(), **kw}
    with (pilot_root / "pilot_ledger.jsonl").open("a") as f:
        f.write(json.dumps(e, default=C_default, ensure_ascii=False) + "\n")
    return e


def C_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def _check_budget(pilot_root: Path, planned_transfer_bytes: int = 0):
    b = budget_snapshot(pilot_root)
    if b["external_transfer_bytes"] + planned_transfer_bytes > BUDGET["external_transfer_GiB"] * 2 ** 30:
        raise AccessError(f"external transfer budget would be exceeded: {b['external_transfer_GiB']} GiB + {planned_transfer_bytes / 2 ** 30:.2f} GiB > {BUDGET['external_transfer_GiB']} GiB")
    if b["new_data_on_disk_bytes"] + planned_transfer_bytes > BUDGET["new_data_peak_GiB"] * 2 ** 30:
        raise AccessError(f"new-data peak budget would be exceeded ({b['new_data_GiB']} GiB on disk)")
    if b["gpu_seconds"] + 1800 > BUDGET["gpu_hours"] * 3600:
        raise AccessError(f"GPU budget nearly exhausted: {b['gpu_hours']} h used of {BUDGET['gpu_hours']} h")
    return b


# ---------------------------------------------------------------------------------------------- staging
def _existing_shard(stamp: str) -> Path | None:
    for yd in AIFS_INPUTS.glob("[0-9][0-9][0-9][0-9]"):
        for suf in (".npy.zst", ".npy"):
            p = yd / (stamp + suf)
            if p.exists():
                return p
    return None


def stage(name: str, pilot_root: Path, download_root: Path | None = None) -> dict:
    """Build ``<pilot_root>/<name>/inputs/<year_dir>/`` with symlinks to every frame needed for the four phases of the pilot day
    (+ ``constants_0p25.npy.zst`` one level up, as the old script expects).  Frames not on disk are left to ``download_frames``."""
    spec = PILOTS[name]; day = pd.Timestamp(spec["day"])
    for h in PHASES:
        role_of_time(day + pd.Timedelta(hours=h))                        # raises for unassigned years
        POLICY_PILOT.authorize(day + pd.Timedelta(hours=h), "numeric", f"pilot {name}")  # sealed years are never staged
    year_dir = spec.get("year_dir", str(day.year))
    in_dir = pilot_root / name / "inputs" / year_dir; in_dir.mkdir(parents=True, exist_ok=True)
    (pilot_root / name / "inputs" / "constants_0p25.npy.zst").unlink(missing_ok=True)
    os.symlink(CONSTANTS, pilot_root / name / "inputs" / "constants_0p25.npy.zst")
    linked, missing = {}, []
    for st in spec["stamps"]:
        dst = in_dir / f"{st}.npy.zst"
        if dst.exists() or dst.is_symlink():
            linked[st] = str(dst.resolve()); continue
        src = spec.get("link_existing", {}).get(st) or _existing_shard(st)
        if src is not None:
            os.symlink(src, dst); linked[st] = str(src)
        else:
            missing.append(st)
    out_dir = pilot_root / name / "out"; out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"name": name, "day": spec["day"], "role": spec["role"], "year_dir": year_dir, "inputs_dir": str(in_dir), "out_dir": str(out_dir), "linked": linked, "to_download": missing,
           "expected_outputs": [background_name(day + pd.Timedelta(hours=h)) for h in PHASES], "download_root": str(download_root) if download_root else None}
    _ledger(pilot_root, "stage", "ok", pilot=name, **{k: v for k, v in rec.items() if k != "linked"})
    return rec


def download_frames(name: str, pilot_root: Path, workers: int = 2, log: Path | None = None) -> dict:
    """Fetch the missing frames with the *unmodified* ``prepare_aifs_inputs.py`` (idempotent: existing shards are skipped) into the
    pilot's own HDD directory; records bytes and wall time.  Then links them into the staging directory."""
    spec = PILOTS[name]; rec = stage(name, pilot_root)
    if not rec["to_download"]:
        return {"status": "nothing_to_download", "pilot": name}
    planned = 220 * 2 ** 20 * len(rec["to_download"])                   # ≈ 207 MiB per shard observed on 2018–2022, +margin
    _check_budget(pilot_root, planned)
    data_root = pilot_root / name / "download"; log = log or pilot_root / "logs" / f"download_{name}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    before = {p.name: p.stat().st_size for p in (data_root / spec["year_dir"]).glob("*.npy.zst")} if (data_root / spec["year_dir"]).exists() else {}
    cmd = [str(ROOT / ".venv/bin/python"), str(PREPARE_SCRIPT), "--year", spec["year_dir"], "--start", spec["start"], "--end", spec["end"], "--data-root", str(data_root), "--workers", str(workers)]
    t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n### {timestamp()} cmd={' '.join(cmd)}\n"); f.flush()
        p = subprocess.run(cmd, cwd=str(AIFS_EXP), stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    after = {q.name: q.stat().st_size for q in (data_root / spec["year_dir"]).glob("*.npy.zst")}
    new_bytes = sum(v for k, v in after.items() if before.get(k) != v)
    # link into staging
    in_dir = Path(rec["inputs_dir"]); linked = {}
    for st in rec["to_download"]:
        src = data_root / spec["year_dir"] / f"{st}.npy.zst"
        if src.exists():
            dst = in_dir / f"{st}.npy.zst"; dst.unlink(missing_ok=True); os.symlink(src, dst); linked[st] = str(src)
    out = {"pilot": name, "exit_code": p.returncode, "wall_s": round(wall, 1), "shards_requested": rec["to_download"], "shards_new": sorted(k for k, v in after.items() if before.get(k) != v),
           "bytes_new": new_bytes, "MiB_per_s": round(new_bytes / 2 ** 20 / wall, 2) if wall else None, "workers": workers, "log": str(log), "linked": linked}
    _ledger(pilot_root, "download", "ok" if p.returncode == 0 else "failed", **{k: v for k, v in out.items() if k != "linked"})
    if p.returncode != 0:
        raise RuntimeError(f"download failed for {name}: see {log}")
    return out


# ---------------------------------------------------------------------------------------------- GPU run of the old chain
class VramSampler(threading.Thread):
    def __init__(self, gpu_id: str, interval: float = 0.5):
        super().__init__(daemon=True); self.gpu_id = gpu_id; self.interval = interval; self.peak_mib = 0; self._stop = threading.Event(); self.samples = 0

    def run(self):
        while not self._stop.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--id=" + self.gpu_id], capture_output=True, text=True, timeout=10)
                self.peak_mib = max(self.peak_mib, int(r.stdout.strip().splitlines()[0])); self.samples += 1
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()


def _parse_time_v(text: str) -> dict:
    def grab(key):
        m = re.search(rf"{key}:\s+([0-9.]+)", text); return float(m.group(1)) if m else None
    return {"max_rss_KiB": grab("Maximum resident set size"), "elapsed_h_mm_ss": (re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s+(\S+)", text) or [None, None])[1],
            "user_s": grab("User time \\(seconds\\)"), "sys_s": grab("System time \\(seconds\\)")}


def run_chain(name: str, pilot_root: Path, gpu_uuid: str, gpu_index: int) -> dict:
    """Launch the unmodified old chain on the staged inputs with the GPU pinned by UUID; measure wall, GPU seconds, peak RSS and VRAM."""
    _check_budget(pilot_root)
    rec = stage(name, pilot_root)
    if rec["to_download"] and any(not (Path(rec["inputs_dir"]) / f"{s}.npy.zst").exists() for s in rec["to_download"]):
        raise AccessError(f"{name}: frames missing — run download_frames first")
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout
    busy = [l for l in gpus.splitlines() if l.split(",")[1].strip() == gpu_uuid and (int(l.split(",")[2].strip().split()[0]) > 1024 or int(l.split(",")[3].strip().split()[0]) > 10)]
    if busy:
        raise AccessError(f"GPU {gpu_uuid} is not idle: {busy}")
    if gpu_index not in (2, 3):
        raise AccessError(f"physical GPU {gpu_index} is not allowed (only 2 or 3)")
    log = pilot_root / "logs" / f"chain_{name}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["/usr/bin/time", "-v", str(AIFS_VENV_PY), str(OLD_SCRIPT), "--inputs", rec["inputs_dir"], "--out", rec["out_dir"], "--device", "cuda"]
    env = {"CUDA_VISIBLE_DEVICES": gpu_uuid}
    sampler = VramSampler(gpu_uuid); t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n### {timestamp()} CUDA_VISIBLE_DEVICES={gpu_uuid} (physical {gpu_index}) cmd={' '.join(cmd)}\n"); f.flush()
        sampler.start()
        p = subprocess.run(cmd, cwd=str(AIFS_EXP), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env})
    sampler.stop(); wall = time.time() - t0
    tv = _parse_time_v(log.read_text(errors="replace"))
    outputs = sorted(Path(rec["out_dir"]).glob("state_*.npz"))
    out = {"pilot": name, "cmd": cmd, "cwd": str(AIFS_EXP), "gpu_uuid": gpu_uuid, "gpu_index_physical": gpu_index, "exit_code": p.returncode, "wall_s": round(wall, 1), "gpu_seconds": round(wall, 1),
           "gpu_hours": round(wall / 3600, 4), "peak_rss_GiB": round(tv["max_rss_KiB"] / 2 ** 20, 2) if tv["max_rss_KiB"] else None, "peak_vram_MiB": sampler.peak_mib, "vram_samples": sampler.samples,
           "n_outputs": len(outputs), "outputs": [q.name for q in outputs], "output_bytes": sum(q.stat().st_size for q in outputs), "user_s": tv["user_s"], "sys_s": tv["sys_s"], "log": str(log),
           "seconds_per_output": round(wall / len(outputs), 1) if outputs else None, "cache_state": "shards read from the HDD array for the first time in this run (cold page cache for these files); constants reused (HDD)"}
    _ledger(pilot_root, "chain", "ok" if p.returncode == 0 else "failed", **{k: v for k, v in out.items() if k != "cmd"})
    if p.returncode != 0:
        raise RuntimeError(f"chain failed for {name}: see {log}")
    return out


# ---------------------------------------------------------------------------------------------- comparison (2019) and structural checks
def _load_bg(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def structural_checks(arr: dict, label: str) -> dict:
    """Units / level order / lat-lon direction / poles / longitude seam — same conventions as full_state_data.py and the ArchesWeather
    writer: lat 90→−90 (121), lon 0→358.5 (240), pressure 50…1000 (13), surface [4,1,121,240], level [6,13,121,240]."""
    lat, lon, p = arr["latitude"], arr["longitude"], arr["pressure_hpa"]
    s, l = arr["surface"], arr["level"]
    out = {"label": label, "surface_shape": list(s.shape), "level_shape": list(l.shape), "finite": bool(np.isfinite(s).all() and np.isfinite(l).all()),
           "lat_ok": bool(np.allclose(lat, np.linspace(90, -90, 121))), "lon_ok": bool(np.allclose(lon, np.arange(240) * 1.5)), "pressure_ok": bool(p.tolist() == [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]),
           "dtype": str(s.dtype)}
    f = np.concatenate([s[:, 0], l.reshape(-1, 121, 240)], axis=0)   # [82,121,240]
    gstd = f.std(axis=(1, 2), keepdims=True) + 1e-12
    out["pole_row_spread_rel"] = {"north": float((np.ptp(f[:, 0, :], axis=1) / gstd[:, 0, 0]).max()), "south": float((np.ptp(f[:, -1, :], axis=1) / gstd[:, 0, 0]).max())}
    seam = np.abs(f[:, :, 0] - f[:, :, -1]); nbr = np.abs(f[:, :, 1] - f[:, :, 0])
    out["seam_to_neighbour_ratio_median"] = float(np.median(seam / (nbr + 1e-12)))
    out["surface_t2m_K_range"] = [float(s[2].min()), float(s[2].max())]; out["surface_msl_Pa_range"] = [float(s[3].min()), float(s[3].max())]
    out["units_plausible"] = bool(180 < s[2].min() and s[2].max() < 340 and 85000 < s[3].min() and s[3].max() < 110000 and np.abs(l[1]).max() < 150)  # K, Pa, m/s
    return out


def compare_one(new: Path, ref: Path) -> dict:
    a, b = _load_bg(new), _load_bg(ref)
    fa = np.concatenate([a["surface"][:, 0], a["level"].reshape(-1, 121, 240)]).astype(np.float64)
    fb = np.concatenate([b["surface"][:, 0], b["level"].reshape(-1, 121, 240)]).astype(np.float64)
    diff = np.abs(fa - fb)
    from .common import ROOT as _R
    names = read_json(AIFS_DIR / "bg_aifs_train_2019/manifest.json")["channel_names"]
    per = [{"channel": n, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "ref_std": float(fb[i].std()), "bitwise_equal": bool(np.array_equal(fa[i], fb[i]))} for i, (n, d) in enumerate(zip(names, diff))]
    return {"new": str(new), "ref": str(ref), "keys_equal": sorted(a) == sorted(b), "shapes_equal": all(a[k].shape == b[k].shape for k in a), "grid_equal": bool(np.array_equal(a["latitude"], b["latitude"]) and np.array_equal(a["longitude"], b["longitude"]) and np.array_equal(a["pressure_hpa"], b["pressure_hpa"])),
            "finite_both": bool(np.isfinite(fa).all() and np.isfinite(fb).all()), "bitwise_equal_all_channels": all(c["bitwise_equal"] for c in per), "max_abs_diff_overall": float(diff.max()),
            "n_channels_bitwise": int(sum(c["bitwise_equal"] for c in per)), "n_channels": len(per), "per_channel": per, "raw_float_bytes_sha_equal": bool(fa.astype(np.float32).tobytes() == fb.astype(np.float32).tobytes()),
            "new_sha256": sha256_file(new), "ref_sha256": sha256_file(ref)}


def compare_pilot(name: str, pilot_root: Path) -> dict:
    """replay_2019: new vs raw 2019 generator output and vs the assembled da_12 background (manifest sha).  Old years: structural checks
    and pairing only (no reference background exists; no error-based selection)."""
    out_dir = pilot_root / name / "out"; spec = PILOTS[name]; day = pd.Timestamp(spec["day"])
    res = {"pilot": name, "day": spec["day"], "role": spec["role"], "tolerance": TOLERANCE, "cycles": []}
    if name == "replay_2019":
        raw_dir = AIFS_DIR / "bg_aifs_train_2019"; assembled = read_json(ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json")
        asm_idx = {r["valid_utc"]: r for r in assembled["samples"]}
        for h in PHASES:
            v = day + pd.Timedelta(hours=h); sid = background_name(v)
            new = out_dir / sid; ref = raw_dir / sid
            c = {"valid": v.isoformat(), "sample_id": f"{v:%Y%m%d}T{v.hour:02d}Z", "new_exists": new.exists(), "ref_exists": ref.exists()}
            if new.exists() and ref.exists():
                cmp = compare_one(new, ref); r = asm_idx.get(v.strftime("%Y-%m-%dT%H:%M:%SZ"))
                cmp["assembled_manifest_sha256"] = r["sha256"] if r else None; cmp["ref_file_sha_matches_assembled_manifest"] = bool(r and r["sha256"] == cmp["ref_sha256"])
                asm_path = ROOT / "outputs/single_da_12_aifs_background/backgrounds" / r["file"] if r else None
                if asm_path and asm_path.exists():
                    cmp["assembled_file_sha_matches_manifest"] = sha256_file(asm_path) == r["sha256"]
                cmp["structural"] = structural_checks(_load_bg(new), f"replay {sid}")
                cmp["within_tolerance"] = bool(cmp["bitwise_equal_all_channels"]) if TOLERANCE["bitwise"] else cmp["max_abs_diff_overall"] <= TOLERANCE["max_abs_diff"]
                c.update(cmp)
            res["cycles"].append(c)
        # the staging also yields 2019-01-16T00 (frames 15 12 + 15 18): extra free check
        extra = out_dir / "state_20190116T00.npz"
        if extra.exists() and (raw_dir / extra.name).exists():
            res["extra_cycle"] = {"valid": "2019-01-16T00:00", **{k: v for k, v in compare_one(extra, raw_dir / extra.name).items() if k != "per_channel"}}
        res["all_within_tolerance"] = all(c.get("within_tolerance", False) for c in res["cycles"] if c["new_exists"] and c["ref_exists"])
        res["n_compared"] = sum(1 for c in res["cycles"] if c["new_exists"] and c["ref_exists"])
    else:
        for h in PHASES:
            v = day + pd.Timedelta(hours=h); new = out_dir / background_name(v); cyc = make_cycle(v)
            c = {"valid": v.isoformat(), "sample_id": cyc.sample_id, "frames": list(cyc.aifs_frames), "frames_present": all((Path(pilot_root / name / "inputs" / spec.get("year_dir", str(day.year))) / f"{s}.npy.zst").exists() for s in cyc.aifs_frames),
                 "new_exists": new.exists(), "pairing": "frames t-12h & t-6h staged → +6h background written (no ERA5 target read, no NC/DA evaluation)"}
            if new.exists():
                a = _load_bg(new); c["structural"] = structural_checks(a, f"{name} {new.name}"); c["sha256"] = sha256_file(new); c["bytes"] = new.stat().st_size
                c["structural_ok"] = bool(c["structural"]["lat_ok"] and c["structural"]["lon_ok"] and c["structural"]["pressure_ok"] and c["structural"]["finite"] and c["structural"]["units_plausible"])
                del a
            res["cycles"].append(c)
        res["all_structural_ok"] = all(c.get("structural_ok", False) for c in res["cycles"])
        res["n_generated"] = sum(1 for c in res["cycles"] if c["new_exists"])
    atomic_json(pilot_root / name / "comparison.json", res)
    _ledger(pilot_root, "compare", "ok", pilot=name, n=len(res["cycles"]), all_ok=res.get("all_within_tolerance", res.get("all_structural_ok")))
    return res


# ---------------------------------------------------------------------------------------------- summary
def summarize(pilot_root: Path) -> dict:
    entries = [json.loads(l) for l in (pilot_root / "pilot_ledger.jsonl").read_text().splitlines()] if (pilot_root / "pilot_ledger.jsonl").exists() else []
    stages = {}
    for e in entries:
        stages.setdefault(e["stage"], []).append(e)
    cmp = {n: read_json(pilot_root / n / "comparison.json") for n in PILOTS if (pilot_root / n / "comparison.json").exists()}
    out = {"generated": timestamp(), "git_head": git_head(), "tolerance": TOLERANCE, "budget": budget_snapshot(pilot_root), "stages": stages, "comparisons": {}}
    det = pilot_root / "determinism.json"
    if det.exists():
        d = read_json(det); pn = d.get("pairwise_bf16_default", {})
        out["determinism"] = {"pairwise_bf16_default_max_abs": max((v["max_abs"] for v in pn.values()), default=None), "pairwise_bf16_default_rms": max((v["rms"] for v in pn.values()), default=None),
                              "replay_new_vs_old": {k: d["replay_new_vs_old"][k] for k in ("max_abs", "mean_abs", "rms", "per_group_max_abs")} if "replay_new_vs_old" in d else None,
                              "deterministic_mode": d.get("deterministic_mode"), "verdict": d.get("verdict"), "run_times_s": d.get("run_times_s"), "env": d.get("env")}
        for e in stages.get("profile", []):
            pass
    for n, c in cmp.items():
        out["comparisons"][n] = {k: v for k, v in c.items() if k != "cycles"}
        out["comparisons"][n]["cycles"] = [{k: v for k, v in cy.items() if k not in ("per_channel", "structural")} | ({"structural": {kk: vv for kk, vv in cy["structural"].items() if kk != "label"}} if "structural" in cy else {}) for cy in c["cycles"]]
        if "cycles" in c and c["cycles"] and "per_channel" in c["cycles"][0]:
            worst = sorted(((ch["channel"], ch["max_abs_diff"]) for cy in c["cycles"] for ch in cy.get("per_channel", [])), key=lambda x: -x[1])[:5]
            out["comparisons"][n]["worst_channels"] = worst
    atomic_json(pilot_root / "pilot_summary.json", out)
    return out
