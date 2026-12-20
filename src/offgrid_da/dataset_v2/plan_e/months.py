"""D5.0 / D5.1 — the month pipeline (download → generate → verify → replay → publish → prune), resumable at every step.

Two cooperating loops (both idempotent, both append to the same ledger):
  downloader  ensure_year(ERA5) → link reusable frames → download the month's frames with the *unmodified* ``prepare_aifs_inputs.py``
              (2 workers, skip-existing) → sha-ledger every frame → ``frames/<Y>/done_<Y-M>.json`` marker
  processor   wait for the marker → stage symlinks → run the *unmodified* ``run_aifs_background.py`` (GPU pinned by UUID, skips existing)
              → R3 piece verification (quarantine + rebuild of bad pieces) → sampled replay under the locked thresholds → target pairing
              → atomic publish (manifest with per-file sha, chain signature) → prune this month's frames except the last one (needed by the next month)

Months are isolated: a failing month is marked ``failed`` and the loop continues with independent months; nothing is frozen until all
120 months are published (D5.2).  Frames are transient (rotated), backgrounds and ERA5 targets persistent; nothing outside the Plan E
run directory is written.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import era5, verify as V, compare as CMP, calibrate as CAL
from .binding import Binding
from ..pilot import VramSampler, _parse_time_v
from ..pilot import structural_checks

FRAME_GIB = 0.202                                                    # measured mean shard size (C+ audit), for budget planning
DOWNLOAD_WORKERS = 2
REUSABLE_PILOT = {"2008": C.CPLUS_RUN / "pilot/y2008/download/2008", "2012": C.CPLUS_RUN / "pilot/y2012/download/2012", "2017": C.CPLUS_RUN / "pilot/y2017/download/2017"}


class MonthError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- planning / paths
def month_dir(year: int, month: int) -> Path:
    return C.RUN_DIR / "months" / C.month_key(year, month)


def plan(year: int, month: int, cal: dict | None = None, role: str = "nc_train") -> dict:
    cal = cal or C.active_calendar()
    cyc = [c for c in cal["cycles"] if c["year"] == year and c["month"] == month and c["role"] == role]
    frames = C.month_frames(year, month)
    return {"year": year, "month": month, "key": C.month_key(year, month), "n_cycles": len(cyc), "sample_ids": [c["sample_id"] for c in cyc],
            "cycles": [{"sample_id": c["sample_id"], "valid_utc": c["valid_utc"], "frames": list(c["aifs_frames"])} for c in cyc], "frames": frames, "n_frames": len(frames),
            "per_phase": {str(h): sum(1 for c in cyc if c["hour"] == h) for h in (0, 6, 12, 18)}}


def frames_ledger() -> dict:
    p = C.RUN_DIR / "frames/sha.json"
    return C.read_json(p) if p.exists() else {}


def frames_ledger_update(entries: dict) -> None:
    led = frames_ledger(); led.update(entries)
    C.atomic_json(C.RUN_DIR / "frames/sha.json", led)


def frame_file(stamp: str, year_dir: int | None = None) -> Path:
    return C.RUN_DIR / "frames" / (str(year_dir) if year_dir is not None else stamp[:4]) / f"{stamp}.npy.zst"


def existing_frame(stamp: str) -> Path | None:
    """A frame already on disk somewhere reusable (Plan E frames tree, C+ pilot downloads, AIFS input archive) — same HDD file system."""
    for root in [C.RUN_DIR / "frames" / stamp[:4], *[C.RUN_DIR / "frames" / d for d in sorted({p.name for p in (C.RUN_DIR / "frames").glob("[0-9]*")})],
                 REUSABLE_PILOT.get(stamp[:4], Path("/nonexistent")), C.AIFS_INPUTS / stamp[:4], C.AIFS_INPUTS / str(int(stamp[:4]) + 1)]:
        p = root / f"{stamp}.npy.zst"
        if p.exists():
            return p
    return None


def link_reusable(frames: list[str]) -> dict:
    """Hard-link (same file system) every month frame that already exists elsewhere; record its sha.  Returns stamp → source."""
    led = frames_ledger(); linked = {}
    for st in frames:
        dst = frame_file(st)
        if dst.exists():
            continue
        src = existing_frame(st)
        if src is None:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if os.stat(src).st_dev == os.stat(dst.parent).st_dev:
            os.link(src, dst)
        else:
            os.symlink(src, dst)
        sha = led.get(st, {}).get("sha256") or C.sha256_file(dst)
        led[st] = {"sha256": sha, "bytes": dst.stat().st_size, "path": str(dst), "reused_from": str(src), "at": C.timestamp()}
        linked[st] = str(src)
    C.atomic_json(C.RUN_DIR / "frames/sha.json", led)
    return linked


# ---------------------------------------------------------------------------------------------- downloader
def download(year: int, month: int, workers: int = DOWNLOAD_WORKERS, dry_run: bool = False) -> dict:
    """Download the month's frames with the unmodified WB2/ARCO preparation script (skip-existing, fail-fast); hash and ledger them."""
    md = month_dir(year, month); md.mkdir(parents=True, exist_ok=True)
    pl = plan(year, month); frames = pl["frames"]
    marker = C.RUN_DIR / "frames" / str(year) / f"done_{C.month_key(year, month)}.json"
    if marker.exists():
        return {"status": "already_downloaded", **C.read_json(marker)}
    linked = link_reusable(frames)
    led = frames_ledger()
    missing = [f for f in frames if not frame_file(f, year).exists() and not frame_file(f).exists()]
    C.check_budget(planned_transfer_bytes=int(len(missing) * FRAME_GIB * 2 ** 30))
    if dry_run:
        return {"status": "dry_run", "missing": len(missing), "linked": len(linked), "planned_GiB": round(len(missing) * FRAME_GIB, 2)}
    before = {f: (frame_file(f, year).stat().st_size if frame_file(f, year).exists() else None) for f in frames}
    log = C.RUN_DIR / "logs" / f"download_{C.month_key(year, month)}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    # make frames living in another year directory visible to the script's skip-existing check (same stamp, target dir of --year)
    for f in frames:
        dst = frame_file(f, year)
        if not dst.exists():
            alt = frame_file(f)
            if alt.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); os.symlink(alt, dst)
    t0 = time.time(); retries = 0
    cmd = [str(C.REPO_PY), str(C.PREPARE_SCRIPT), "--year", str(year), "--start", _iso_from_stamp(frames[0]), "--end", _iso_from_stamp(_add6(frames[-1])), "--data-root", str(C.RUN_DIR / "frames"), "--workers", str(workers)]
    for attempt in range(3):
        with log.open("a") as f:
            f.write(f"\n### {C.timestamp()} attempt {attempt} cwd={C.AIFS_EXP} cmd={' '.join(cmd)}\n"); f.flush()
            p = subprocess.run(cmd, cwd=str(C.AIFS_EXP), stdout=f, stderr=subprocess.STDOUT)
        if p.returncode == 0:
            break
        retries += 1; time.sleep(60)
    wall = time.time() - t0
    tail = log.read_text(errors="replace").splitlines()[-5:]
    new_bytes = 0; new_stamps = []; entries = {}
    for f in frames:
        pth = frame_file(f, year)
        if not pth.exists():
            raise MonthError(f"{C.month_key(year, month)}: frame {f} missing after download (rc={p.returncode}); log {log}")
        size = pth.stat().st_size
        if before.get(f) != size:
            new_bytes += size; new_stamps.append(f)
        if f not in led or led[f].get("bytes") != size:
            sha = C.sha256_file(pth)
            entries[f] = {"sha256": sha, "bytes": size, "path": str(pth.resolve()), "at": C.timestamp()}
    if entries:
        frames_ledger_update(entries)
    C.ledger_add("download", stage="D5.1-frames", month=C.month_key(year, month), kind="aifs_input_0p25_frame", bytes=new_bytes, wall_s=round(wall, 1), parallelism=f"{workers} workers",
                 cache="cold", retries=retries, objects=len(new_stamps), linked_reusable=len(linked), exit_code=p.returncode)
    out = {"status": "downloaded" if p.returncode == 0 else "failed", "month": C.month_key(year, month), "n_frames": len(frames), "n_new": len(new_stamps), "n_linked_reused": len(linked),
           "bytes_new": new_bytes, "wall_s": round(wall, 1), "MiB_per_s": round(new_bytes / 2 ** 20 / wall, 2) if wall else None, "retries": retries, "exit_code": p.returncode, "cmd": cmd, "log": str(log), "tail": tail}
    if p.returncode == 0:
        C.atomic_json(marker, {**out, "at": C.timestamp()})
    else:
        raise MonthError(f"download failed for {C.month_key(year, month)}: {tail}")
    return out


def _iso_from_stamp(stamp: str) -> str:
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[8:10]}"


def _add6(stamp: str) -> str:
    t = pd.Timestamp(_iso_from_stamp(stamp)) + pd.Timedelta(hours=6); return f"{t:%Y%m%d%H}"


# ---------------------------------------------------------------------------------------------- processor
def stage(year: int, month: int) -> Path:
    md = month_dir(year, month); pl = plan(year, month)
    in_dir = md / "inputs" / str(year); in_dir.mkdir(parents=True, exist_ok=True)
    link = md / "inputs" / "constants_0p25.npy.zst"; link.unlink(missing_ok=True); os.symlink(C.CONSTANTS, link)
    led = frames_ledger()
    for f in pl["frames"]:
        dst = in_dir / f"{f}.npy.zst"
        if dst.exists() or dst.is_symlink():
            continue
        src = Path(led.get(f, {}).get("path") or frame_file(f, year))
        if not src.exists():
            src = frame_file(f, year)
        if not src.exists():
            raise MonthError(f"frame {f} not found for staging ({src})")
        os.symlink(src, dst)
    return in_dir


def wait_for_gpu(preferred: int, timeout_s: int = 6 * 3600) -> dict:
    t0 = time.time()
    while True:
        try:
            return C.pick_idle_gpu(preferred)
        except RuntimeError as e:
            if time.time() - t0 > timeout_s:
                raise
            print(f"waiting for an idle allowed GPU: {e}", flush=True); time.sleep(120)


def generate(year: int, month: int, gpu: dict, subset_stamps: list[str] | None = None) -> dict:
    """Run the unmodified chain on the staged month (or on a subset staging for rebuilds).  Resume = skip-existing inside the script."""
    md = month_dir(year, month)
    if subset_stamps is None:
        in_dir = stage(year, month); out_dir = md / "raw"; tag = ""
    else:
        in_dir = md / "rebuild_inputs" / str(year); in_dir.mkdir(parents=True, exist_ok=True)
        (md / "rebuild_inputs" / "constants_0p25.npy.zst").unlink(missing_ok=True); os.symlink(C.CONSTANTS, md / "rebuild_inputs" / "constants_0p25.npy.zst")
        for s in subset_stamps:                                           # frames of the target cycles: t−12 h and t−6 h
            t = pd.Timestamp(_iso_from_stamp(s))
            for off in (12, 6):
                fst = C.frame_stamp(t - pd.Timedelta(hours=off)); dst = in_dir / f"{fst}.npy.zst"; dst.unlink(missing_ok=True)
                src = Path(frames_ledger().get(fst, {}).get("path") or frame_file(fst)); os.symlink(src, dst)
        out_dir = md / "raw"; tag = "-rebuild"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = C.RUN_DIR / "logs" / f"chain_{C.month_key(year, month)}{tag}.log"
    cmd = ["/usr/bin/time", "-v", str(C.AIFS_VENV_PY), str(C.OLD_CHAIN), "--inputs", str(in_dir), "--out", str(out_dir), "--device", "cuda"]
    sampler = VramSampler(gpu["uuid"]); t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} CUDA_VISIBLE_DEVICES={gpu['uuid']} (physical {gpu['index']}) cwd={C.AIFS_EXP} cmd={' '.join(cmd)}\n"); f.flush()
        sampler.start()
        p = subprocess.run(cmd, cwd=str(C.AIFS_EXP), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu["uuid"]})
    sampler.stop(); wall = time.time() - t0
    tv = _parse_time_v(log.read_text(errors="replace"))
    outs = sorted(out_dir.glob("state_*.npz"))
    rec = {"month": C.month_key(year, month), "exit_code": p.returncode, "wall_s": round(wall, 1), "gpu_seconds": round(wall, 1), "gpu_uuid": gpu["uuid"], "gpu_index": gpu["index"],
           "peak_vram_MiB": sampler.peak_mib, "peak_rss_GiB": round(tv["max_rss_KiB"] / 2 ** 20, 2) if tv.get("max_rss_KiB") else None, "n_outputs_in_dir": len(outs), "log": str(log), "subset": subset_stamps,
           "cmd": cmd, "cache": "hot (month frames just written / page cache)"}
    C.ledger_add("inference", stage="D5.1-backgrounds", month=C.month_key(year, month), kind="aifs_background_6h", gpu_seconds=round(wall, 1), wall_s=round(wall, 1), parallelism="serial", cache=rec["cache"],
                 peak_vram_MiB=sampler.peak_mib, peak_rss_GiB=rec["peak_rss_GiB"], objects=len(outs), subset=bool(subset_stamps), exit_code=p.returncode)
    if p.returncode != 0:
        raise MonthError(f"chain failed for {C.month_key(year, month)} rc={p.returncode}; see {log}")
    return rec


def replay_cycle(year: int, month: int) -> tuple[str, pd.Timestamp]:
    """Fixed sample: the 15th of the month, phase rotating with the month index (00/06/12/18)."""
    idx = (year - 2008) * 12 + (month - 1); h = (0, 6, 12, 18)[idx % 4]
    v = pd.Timestamp(f"{year}-{month:02d}-15 {h:02d}:00"); return C.sample_id(v), v


def replay(year: int, month: int, gpu: dict, thresholds: dict) -> dict:
    md = month_dir(year, month); sid, v = replay_cycle(year, month)
    raw_file = md / "raw" / f"state_{C.stamp_of(v)}.npz"
    raw_sha = C.sha256_file(raw_file)
    rp = md / "replay" / f"{sid}.json"
    if rp.exists():
        rec = C.read_json(rp)
        if rec.get("raw_sha256") == raw_sha and rec.get("thresholds_sha256") == thresholds["sha256"] and rec.get("status") == "ok":
            return rec
    out = md / "replay" / sid; out.mkdir(parents=True, exist_ok=True)
    frames = [C.frame_stamp(v - pd.Timedelta(hours=12)), C.frame_stamp(v - pd.Timedelta(hours=6))]
    log = C.RUN_DIR / "logs" / f"replay_{C.month_key(year, month)}.log"
    recA = CAL.run_forward(md / "inputs" / str(year), frames, out, 1, "P", gpu["uuid"], log)
    exp = {"sample_id": sid, "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "aifs_frames": frames, "checkpoint_sha256": C.CKPT_SHA, "weight_matrices": recA["weight_matrices"], "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "shapes": [82, 121, 240]}
    comp = CMP.compare_states(out / "P0.npz", raw_file, exp, recA); exc = CMP.exceedances(comp, thresholds)
    C.ledger_add("replay", stage="D5.1-replay", month=C.month_key(year, month), sample_id=sid, gpu_seconds=recA["wall_s"], wall_s=recA["wall_s"], gpu_uuid=gpu["uuid"], cache="warm")
    res = {"sample_id": sid, "valid_utc": exp["valid_utc"], "frames": frames, "frame_sha256": recA["frame_sha256"], "raw_sha256": raw_sha, "thresholds_sha256": thresholds["sha256"], "forward_record": recA,
           "identity_all": comp["identity_all"], "identity_failures": {k: v for k, v in comp["identity"].items() if not v and k != "all"}, "exceedances": exc,
           "key_channels": {ch: next({st: r[st] for st in C.STATS} for r in comp["per_channel"] if r["channel"] == ch) for ch in ("2t", "10u", "10v", "msl", "t_850", "u_500", "z_500", "q_850", "w_500")},
           "by_unit_reporting_only": comp["by_unit_reporting_only"], "status": "ok" if comp["identity_all"] and not exc else "exceeded"}
    if res["status"] == "exceeded":                                   # exactly one same-input re-check; record kept; thresholds untouched
        recR = CAL.run_forward(md / "inputs" / str(year), frames, out, 1, "Q", gpu["uuid"], log)
        comp2 = CMP.compare_states(out / "Q0.npz", raw_file, exp, recR); exc2 = CMP.exceedances(comp2, thresholds)
        res["recheck"] = {"exceedances": exc2, "identity_all": comp2["identity_all"]}; res["status"] = "ok" if comp2["identity_all"] and not exc2 else "exceeded_after_recheck"
    C.atomic_json(rp, res)
    return res


def targets_present(year: int, month: int, sample_ids: list[str]) -> dict:
    ti = era5.time_index(year); missing = []
    for sid in sample_ids:
        v = pd.Timestamp(sid.replace("T", " ").replace("Z", "")); h = v.hour
        if v not in ti.get(h, set()):
            missing.append(sid)
    return {"n": len(sample_ids), "missing": missing, "ok": not missing}


def structural_pair_check(year: int, month: int, v: pd.Timestamp) -> dict:
    """Target and background of the replay cycle: ID / levels / units / poles / seam / lat-lon direction (same diagnostics as C+)."""
    bg, _ = CMP.load_state(month_dir(year, month) / "raw" / f"state_{C.stamp_of(v)}.npz")
    tg = era5.target(v)
    b = structural_checks({"surface": bg[:4, None].astype(np.float32), "level": bg[4:].reshape(6, 13, 121, 240).astype(np.float32), "latitude": np.linspace(90, -90, 121), "longitude": np.arange(240) * 1.5, "pressure_hpa": np.array(C.PRESSURES)}, f"bg {v}")
    t = structural_checks({"surface": tg[:4, None], "level": tg[4:].reshape(6, 13, 121, 240), "latitude": np.linspace(90, -90, 121), "longitude": np.arange(240) * 1.5, "pressure_hpa": np.array(C.PRESSURES)}, f"target {v}")
    return {"background": b, "target": t, "both_ok": all(x["lat_ok"] and x["lon_ok"] and x["pressure_ok"] and x["finite"] and x["units_plausible"] for x in (b, t))}


def chain_signature() -> dict:
    cal = C.read_json(C.RUN_DIR / "calibration/calibration.json") if (C.RUN_DIR / "calibration/calibration.json").exists() else None
    wm = (cal["records"][0]["env_A"] and C.read_json(C.RUN_DIR / "calibration" / cal["records"][0]["sample_id"] / "A_record.json")["weight_matrices"]) if cal else {}
    d = {"old_chain_sha256": C.sha256_file(C.OLD_CHAIN), "prepare_script_sha256": C.sha256_file(C.PREPARE_SCRIPT), "forward_script_sha256": C.sha256_file(C.FORWARD) if (C.ROOT / "scripts/dataset_v2_plan_e_forward.py").exists() else None,
         "checkpoint_sha256": C.sha256_file(C.AIFS_CKPT) if C.AIFS_CKPT.exists() else C.CKPT_SHA, "weight_matrices": wm, "aifs_venv": (cal["env_A_first"] if cal else C.env_versions().get("aifs_venv"))}
    d["signature"] = C.sha256_text(json.dumps(d, sort_keys=True))
    return d


def publish(year: int, month: int, pl: dict, verify_res: dict, replay_res: dict, targets: dict, chain: dict, thresholds: dict, structural: dict) -> dict:
    md = month_dir(year, month); bdir = md / "backgrounds"; bdir.mkdir(exist_ok=True)
    led = C.read_json(md / "raw/sha.json")
    samples = []
    for c in pl["cycles"]:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); st = C.stamp_of(v)
        src = md / "raw" / f"state_{st}.npz"; dst = bdir / f"background_{st}.npz"
        if not dst.exists():
            os.link(src, dst)
        samples.append({"sample_id": c["sample_id"], "valid_utc": c["valid_utc"], "init_utc": c["valid_utc"], "frames": c["frames"], "frame_sha256": [frames_ledger().get(f, {}).get("sha256") for f in c["frames"]],
                        "file": dst.name, "sha256": led[f"state_{st}.npz"]["sha256"], "bytes": dst.stat().st_size})
    manifest = {"plan": {"version": C.PLAN_VERSION, "path": C.PLAN_PATH, "sha": C.PLAN_SHA}, "month": pl["key"], "year": year, "month_of_year": month, "status": "published", "published_at": C.timestamp(), "git_head": C.git_head(),
                "n_cycles": pl["n_cycles"], "per_phase": pl["per_phase"], "samples": samples, "frames": pl["frames"], "frames_sha256": {f: frames_ledger().get(f, {}).get("sha256") for f in pl["frames"]},
                "chain": chain, "thresholds_sha256": thresholds["sha256"], "verify": {"sets": verify_res["sets"], "n_pieces_ok": verify_res["n_pieces_ok"], "bad_pieces_handled": verify_res["bad_pieces"]},
                "replay": {k: v for k, v in replay_res.items() if k != "forward_record"}, "targets": targets, "structural_pair_check": structural,
                "format": {"surface": [4, 1, 121, 240], "level": [6, 13, 121, 240], "latitude": "90 to -90", "longitude": "0 to 358.5", "pressure_hpa": C.PRESSURES, "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "precision": "float32", "lead_hours": 6, "init_history": "frames t-12h, t-6h -> AIFS-single-1.1 -> valid t"}}
    tmp = md / "manifest.json.tmp"; tmp.write_text(json.dumps(manifest, indent=1, default=C._json_default) + "\n"); os.replace(tmp, md / "manifest.json")
    (md / "PUBLISHED").write_text(C.timestamp() + "\n")
    C.ledger_add("publish", stage="D5.1-publish", month=pl["key"], objects=len(samples), bytes=int(sum(s["bytes"] for s in samples)), manifest_sha256=C.sha256_file(md / "manifest.json"))
    return manifest


def prune(year: int, month: int) -> dict:
    """Delete this month's frames except the last one (``last t − 6 h`` = first frame of the next month's set; the next month's second
    frame ``last t`` is not part of this month and is fetched by the next download).  The next month's prune removes the kept frame."""
    pl = plan(year, month); keep = set(pl["frames"][-1:]); led = frames_ledger(); freed = 0; removed = []
    for f in pl["frames"]:
        if f in keep:
            continue
        p = led.get(f, {}).get("path"); p = Path(p) if p else frame_file(f, year)
        for cand in {p, frame_file(f, year), frame_file(f)}:
            try:
                if cand.is_symlink():
                    cand.unlink()
                elif cand.exists():
                    freed += cand.stat().st_size; cand.unlink(); removed.append(f)
            except OSError:
                pass
        led.pop(f, None)
    C.atomic_json(C.RUN_DIR / "frames/sha.json", led)
    C.ledger_add("prune", stage="D5.1-prune", month=pl["key"], bytes=-freed, objects=len(removed), kept_boundary=sorted(keep))
    return {"month": pl["key"], "freed_bytes": freed, "removed": len(removed), "kept": sorted(keep)}


def process(year: int, month: int, gpu_index: int = 3, dry_run: bool = False) -> dict:
    """Processor step for one month (resume-aware).  Returns the month summary; raises MonthError on a hard failure (month isolated)."""
    md = month_dir(year, month); md.mkdir(parents=True, exist_ok=True)
    pl = plan(year, month); key = pl["key"]
    state_p = md / "state.json"; state = C.read_json(state_p) if state_p.exists() else {}
    thresholds = C.read_json(C.RUN_DIR / "calibration/thresholds.json")
    marker = C.RUN_DIR / "frames" / str(year) / f"done_{key}.json"
    if not marker.exists():
        raise MonthError(f"{key}: frames not downloaded (no marker)")
    if (md / "PUBLISHED").exists() and C.read_json(md / "manifest.json").get("status") == "published":
        pv = V.verify_published(md, pl["sample_ids"])
        state["published"] = pv; C.atomic_json(state_p, state)
        return {"month": key, "status": "published", "verify": pv}
    gpu = wait_for_gpu(gpu_index)
    t0 = time.time()
    gen = generate(year, month, gpu)
    ver = V.verify_month_pieces(md, pl["sample_ids"], quarantine=C.RUN_DIR / "quarantine")
    rebuilt = []
    if ver["bad_pieces"]:
        bad_stamps = [b["stamp"] for b in ver["bad_pieces"]]
        generate(year, month, gpu, subset_stamps=bad_stamps); rebuilt = bad_stamps
        ver = V.verify_month_pieces(md, pl["sample_ids"], quarantine=C.RUN_DIR / "quarantine")
    if not ver["ok"]:
        state["verify_failed"] = ver; C.atomic_json(state_p, state)
        raise MonthError(f"{key}: piece verification failed after rebuild: {json.dumps(ver['sets'])[:300]} bad={ver['bad_pieces'][:3]}")
    chain = chain_signature()
    rep = replay(year, month, gpu, thresholds)
    if rep["status"] != "ok":
        state["replay_failed"] = rep; C.atomic_json(state_p, state)
        raise MonthError(f"{key}: replay {rep['status']} ({len(rep['exceedances'])} exceedances) — month isolated, not published")
    tg = targets_present(year, month, pl["sample_ids"])
    if not tg["ok"]:
        raise MonthError(f"{key}: ERA5 targets missing for {len(tg['missing'])} cycles")
    _, v = replay_cycle(year, month); st = structural_pair_check(year, month, v)
    if not st["both_ok"]:
        raise MonthError(f"{key}: structural pair check failed {st}")
    man = publish(year, month, pl, ver, rep, tg, chain, thresholds, st)
    pr = prune(year, month)
    summary = {"month": key, "status": "published", "n_cycles": pl["n_cycles"], "per_phase": pl["per_phase"], "generate": {k: v for k, v in gen.items() if k != "cmd"}, "verify": {"sets": ver["sets"], "n_pieces_ok": ver["n_pieces_ok"], "rebuilt": rebuilt},
               "replay": {"sample_id": rep["sample_id"], "status": rep["status"], "identity_all": rep["identity_all"], "n_exceedances": len(rep["exceedances"])}, "targets": tg, "structural_ok": st["both_ok"],
               "prune": pr, "wall_s": round(time.time() - t0, 1), "manifest_sha256": C.sha256_file(md / "manifest.json"), "chain_signature": chain["signature"]}
    C.atomic_json(md / "summary.json", summary); state.clear(); C.atomic_json(state_p, state)
    C.storage_checkpoint(stage="D5.1-month", month=key)
    return summary


# ---------------------------------------------------------------------------------------------- loops (driver)
def downloader_loop(months: list[tuple[int, int]], workers: int = DOWNLOAD_WORKERS, stop_file: Path | None = None) -> list[dict]:
    out = []
    for (y, m) in months:
        if stop_file and stop_file.exists():
            out.append({"month": C.month_key(y, m), "status": "stopped"}); break
        if m == 1:
            C.check_budget(planned_transfer_bytes=0)
            e = era5.ensure_year(y)
            if e["bytes_new"]:
                C.storage_checkpoint(stage="D5-era5", year=y)
        r = download(y, m, workers)
        out.append({k: v for k, v in r.items() if k in ("month", "status", "n_new", "n_linked_reused", "bytes_new", "wall_s", "MiB_per_s", "retries")})
        C.storage_checkpoint(stage="D5.1-download", month=C.month_key(y, m))
    return out


def processor_loop(months: list[tuple[int, int]], gpu_index: int = 3, stop_file: Path | None = None, wait_marker_s: int = 7 * 24 * 3600) -> list[dict]:
    out = []
    for (y, m) in months:
        if stop_file and stop_file.exists():
            out.append({"month": C.month_key(y, m), "status": "stopped"}); break
        marker = C.RUN_DIR / "frames" / str(y) / f"done_{C.month_key(y, m)}.json"
        t0 = time.time()
        while not marker.exists():
            if time.time() - t0 > wait_marker_s:
                out.append({"month": C.month_key(y, m), "status": "marker_timeout"}); return out
            time.sleep(60)
        try:
            r = process(y, m, gpu_index)
        except MonthError as e:
            md = month_dir(y, m); (md / "FAILED").write_text(f"{C.timestamp()} {e}\n")
            out.append({"month": C.month_key(y, m), "status": "failed", "error": str(e)[:500]})
            C.ledger_add("note", stage="D5.1-month-failed", month=C.month_key(y, m), error=str(e)[:500])
            continue
        out.append(r)
    return out


def all_months_status() -> dict:
    res = {}
    for (y, m) in C.NC_MONTHS:
        md = month_dir(y, m); k = C.month_key(y, m)
        if (md / "FAILED").exists():
            res[k] = "failed"
        elif (md / "PUBLISHED").exists():
            res[k] = "published"
        elif md.exists() and any(md.glob("raw/state_*.npz")):
            res[k] = "generating"
        elif (C.RUN_DIR / "frames" / str(y) / f"done_{k}.json").exists():
            res[k] = "downloaded"
        else:
            res[k] = "pending"
    return res
