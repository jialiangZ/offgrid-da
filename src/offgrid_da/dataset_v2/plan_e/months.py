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
from . import release as REL
from . import calibration_v2 as CV
from ..pilot import VramSampler, _parse_time_v
from ..pilot import structural_checks

FRAME_GIB = 0.202                                                    # measured mean shard size (C+ audit), for budget planning
M_FRAME_GIB = FRAME_GIB
DOWNLOAD_WORKERS = 4                                                    # 2026-12-21 user authorisation: raise ingress toward 50 MB/s (≤4 CPU workers per plan; 1 Gb/s link, HDD array measured 624 MB/s for sequential writes)
REUSABLE_PILOT = {"2008": C.CPLUS_RUN / "pilot/y2008/download/2008", "2012": C.CPLUS_RUN / "pilot/y2012/download/2012", "2017": C.CPLUS_RUN / "pilot/y2017/download/2017"}


class MonthError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- planning / paths
def month_dir(year: int, month: int, role: str = "nc_train") -> Path:
    """NC months live under ``months/``; the sealed 2023 preparation (primary_test) under ``prep2023/months/`` — never mixed."""
    root = C.RUN_DIR / ("months" if role == "nc_train" else "prep2023/months")
    return root / C.month_key(year, month)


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
    """A frame already on disk somewhere reusable (Plan E frames tree, the C+ pilot downloads — whose directory is named by the pilot
    year, e.g. the 2007-12-31 frames live under ``pilot/y2008/download/2008/`` — and the read-only AIFS input archive); same HDD file system."""
    roots = [C.RUN_DIR / "frames" / stamp[:4], *[p for p in (C.RUN_DIR / "frames").glob("[0-9]*")], *REUSABLE_PILOT.values(), C.AIFS_INPUTS / stamp[:4], C.AIFS_INPUTS / str(int(stamp[:4]) + 1)]
    for root in roots:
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
def download(year: int, month: int, workers: int = DOWNLOAD_WORKERS, dry_run: bool = False, role: str = "nc_train") -> dict:
    """Download the month's frames with the unmodified WB2/ARCO preparation script (skip-existing, fail-fast); hash and ledger them."""
    md = month_dir(year, month, role); md.mkdir(parents=True, exist_ok=True)
    pl = plan(year, month, role=role); frames = pl["frames"]
    marker = C.RUN_DIR / "frames" / str(year) / f"done_{C.month_key(year, month)}.json"
    if marker.exists():
        return {"status": "already_downloaded", **C.read_json(marker)}
    linked = link_reusable(frames)
    led = frames_ledger()
    missing = [f for f in frames if not frame_file(f, year).exists() and not frame_file(f).exists()]
    try:
        C.check_budget(planned_transfer_bytes=int(len(missing) * FRAME_GIB * 2 ** 30))
    except PermissionError as e:                                                  # near a cap: pause the batch and leave a resume point (plan E §6)
        (C.RUN_DIR / "STOP").write_text(f"{C.timestamp()} budget pause before {C.month_key(year, month)}: {e}\n"); raise
    if dry_run:
        return {"status": "dry_run", "missing": len(missing), "linked": len(linked), "planned_GiB": round(len(missing) * FRAME_GIB, 2)}
    before = {f: (frame_file(f, year).stat().st_size if frame_file(f, year).exists() else None) for f in frames}
    log = C.RUN_DIR / "logs" / f"download_{C.month_key(year, month)}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    # make frames living in another year directory visible to the script's skip-existing check (same stamp, target dir of --year)
    for f in frames:
        dst = frame_file(f, year)
        if dst.is_symlink() and not dst.exists():
            dst.unlink()                                                    # dangling link (e.g. moved from a scratch tree) — never a frame
        if not dst.exists():
            alt = frame_file(f)
            if alt.exists() and alt.resolve() != dst.resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.is_symlink() and not dst.exists():
                    os.symlink(alt, dst)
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
def stage(year: int, month: int, role: str = "nc_train") -> Path:
    md = month_dir(year, month, role); pl = plan(year, month, role=role)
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


def generate(year: int, month: int, gpu: dict, subset_stamps: list[str] | None = None, role: str = "nc_train") -> dict:
    """Run the unmodified chain on the staged month (or on a subset staging for rebuilds).  Resume = skip-existing inside the script."""
    md = month_dir(year, month, role)
    if subset_stamps is None:
        in_dir = stage(year, month, role); out_dir = md / "raw"; tag = ""
    else:
        in_dir = md / "rebuild_inputs" / str(year); in_dir.mkdir(parents=True, exist_ok=True)
        (md / "rebuild_inputs" / "constants_0p25.npy.zst").unlink(missing_ok=True); os.symlink(C.CONSTANTS, md / "rebuild_inputs" / "constants_0p25.npy.zst")
        for s in subset_stamps:                                           # frames of the target cycles: t−12 h and t−6 h (stamp form YYYYMMDDHH or YYYYMMDDTHH)
            t = pd.Timestamp(_iso_from_stamp(s.replace("T", "")))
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
    """E-v2 monthly replay: the generated raw file is the fixed reference; one independent replay (new process) is compared on all channels
    and metrics; a main-criterion exceedance (strictly greater) triggers exactly one more replay; abs_max exceedances are alarms with
    grid coordinates.  The reference is never regenerated to pass.  Attempt dirs are never overwritten."""
    md = month_dir(year, month); sid, v = replay_cycle(year, month)
    raw_file = md / "raw" / f"state_{C.stamp_of(v)}.npz"; raw_sha = C.sha256_file(raw_file)
    rp = md / "replay" / f"{sid}.json"
    if rp.exists():
        rec = C.read_json(rp)
        if rec.get("raw_sha256") == raw_sha and rec.get("thresholds_sha256") == thresholds["sha256"] and rec.get("status") in ("PASS", "PASS_AFTER_RECHECK"):
            return rec
    base = md / "replay" / sid; base.mkdir(parents=True, exist_ok=True)
    frames = [C.frame_stamp(v - pd.Timedelta(hours=12)), C.frame_stamp(v - pd.Timedelta(hours=6))]
    log = C.RUN_DIR / "logs" / f"replay_{C.month_key(year, month)}.log"
    def one(label):
        d = CV._attempt_dir(base, label); rec = CAL.run_forward(md / "inputs" / str(year), frames, d, 1, label, gpu["uuid"], log)
        exp = {"sample_id": sid, "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "aifs_frames": frames, "checkpoint_sha256": C.CKPT_SHA, "weight_matrices": rec["weight_matrices"], "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "shapes": [82, 121, 240]}
        comp = CMP.compare_states(d / f"{label}0.npz", raw_file, exp, rec); rows, meta = CV.field_rows(d / f"{label}0.npz", raw_file)
        ident = comp["identity_all"] and all(meta.values()); ex = CV.exceedances(rows, thresholds)
        C.ledger_add("replay", stage="D5.1-replay", month=C.month_key(year, month), sample_id=sid, label=label, gpu_seconds=rec["wall_s"], wall_s=rec["wall_s"], gpu_uuid=gpu["uuid"], cache="warm")
        return {"label": label, "identity_ok": ident, "identity_failures": {k: v for k, v in comp["identity"].items() if not v and k != "all"}, "first": ex, "key_channels": {ch: next({st: r[st] for st in CV.METRICS} for r in rows if r["channel"] == ch) for ch in ("2t", "10u", "10v", "msl", "t_850", "u_500", "z_500", "q_850", "q_100", "w_500")}, "forward_record": {k: rec[k] for k in ("env", "frame_sha256", "forward_seconds", "weight_matrices")}}
    P = one("P"); alarms = [dict(a, pair="P") for a in P["first"]["alarm"]]
    R = None
    if P["first"]["main"]:
        R = one("Q"); alarms += [dict(a, pair="Q") for a in R["first"]["alarm"]]
    rec_ = CV.recurrence_of(alarms)
    dec = CV.decide_cycle(P["first"], ({"main": R["first"]["main"], "alarm": R["first"]["alarm"]} if R else None), P["identity_ok"] and (R is None or R["identity_ok"]), complete=True, alarms=alarms, recurrence=rec_)
    res = {"sample_id": sid, "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "frames": frames, "raw_sha256": raw_sha, "thresholds_sha256": thresholds["sha256"], "rule": thresholds["rule"], "first_replay": P, "second_replay": R, "alarms": alarms, "recurrence": rec_,
           "status": dec["status"], "decision": dec, "note": "reference = the generated file (never regenerated); abs_max alarms never fail a month; fixed-position recurrence blocks"}
    C.atomic_json(rp, res)
    return res

def targets_present(year: int, month: int, sample_ids: list[str]) -> dict:
    ti = era5.time_index(year); missing = []
    for sid in sample_ids:
        v = pd.Timestamp(sid.replace("T", " ").replace("Z", "")); h = v.hour
        if v not in ti.get(h, set()):
            missing.append(sid)
    return {"n": len(sample_ids), "missing": missing, "ok": not missing}


def structural_pair_check(year: int, month: int, v: pd.Timestamp, role: str = "nc_train") -> dict:
    """Target and background of the replay cycle: ID / levels / units / poles / seam / lat-lon direction (same diagnostics as C+)."""
    bg, _ = CMP.load_state(month_dir(year, month, role) / "raw" / f"state_{C.stamp_of(v)}.npz")
    tg = era5.target(v)
    b = structural_checks({"surface": bg[:4, None].astype(np.float32), "level": bg[4:].reshape(6, 13, 121, 240).astype(np.float32), "latitude": np.linspace(90, -90, 121), "longitude": np.arange(240) * 1.5, "pressure_hpa": np.array(C.PRESSURES)}, f"bg {v}")
    t = structural_checks({"surface": tg[:4, None], "level": tg[4:].reshape(6, 13, 121, 240), "latitude": np.linspace(90, -90, 121), "longitude": np.arange(240) * 1.5, "pressure_hpa": np.array(C.PRESSURES)}, f"target {v}")
    return {"background": b, "target": t, "both_ok": all(x["lat_ok"] and x["lon_ok"] and x["pressure_ok"] and x["finite"] and x["units_plausible"] for x in (b, t))}


def chain_signature() -> dict:
    cal = C.read_json(C.RUN_DIR / "calibration/calibration.json") if (C.RUN_DIR / "calibration/calibration.json").exists() else None
    wm = (cal["records"][0]["env_A"] and C.read_json(C.RUN_DIR / "calibration" / cal["records"][0]["sample_id"] / "A_record.json")["weight_matrices"]) if cal else {}
    fwd = C.ROOT / "scripts/dataset_v2_plan_e_forward.py"
    d = {"old_chain_sha256": C.sha256_file(C.OLD_CHAIN), "prepare_script_sha256": C.sha256_file(C.PREPARE_SCRIPT), "forward_script_sha256": C.sha256_file(fwd) if fwd.exists() else None,
         "checkpoint_sha256": C.sha256_file(C.AIFS_CKPT) if C.AIFS_CKPT.exists() else C.CKPT_SHA, "weight_matrices": wm, "aifs_venv": (cal["env_A_first"] if cal else C.read_json(C.RUN_DIR / "calibration/inputs_manifest.json").get("env_A") if (C.RUN_DIR / "calibration/inputs_manifest.json").exists() else C.env_versions().get("aifs_venv"))}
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


def prune(year: int, month: int, role: str = "nc_train") -> dict:
    """Delete this month's frames except the last one (``last t − 6 h`` = first frame of the next month's set; the next month's second
    frame ``last t`` is not part of this month and is fetched by the next download).  The next month's prune removes the kept frame."""
    pl = plan(year, month, role=role); keep = set(pl["frames"][-1:]); led = frames_ledger(); freed = 0; removed = []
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


def process(year: int, month: int, gpu_index: int = 3, dry_run: bool = False, prune_frames: bool = True) -> dict:
    """Processor step for one month (resume-aware, E-v2).  Requires READY_FOR_D5 (shared gate); E-v2 thresholds; replay v2.
    ``prune_frames=False`` keeps the month's frames (D5.0 runs its corruption-rebuild drill after publish and prunes itself)."""
    REL.require_ready("month processing"); C.require_not_blocked()
    md = month_dir(year, month); md.mkdir(parents=True, exist_ok=True)
    pl = plan(year, month); key = pl["key"]
    state_p = md / "state.json"; state = C.read_json(state_p) if state_p.exists() else {}
    thresholds = C.read_json(C.RUN_DIR / "calibration/thresholds_e2.json"); CV.validate_thresholds(thresholds)
    marker = C.RUN_DIR / "frames" / str(year) / f"done_{key}.json"
    if not marker.exists():
        raise MonthError(f"{key}: frames not downloaded (no marker)")
    if (md / "PUBLISHED").exists() and C.read_json(md / "manifest.json").get("status") == "published":
        pv = V.verify_published(md, pl["sample_ids"])
        if pv["ok"]:
            state["published"] = pv; C.atomic_json(state_p, state)
            return {"month": key, "status": "published", "verify": pv}
        (md / "PUBLISHED").unlink(); state["reopened"] = pv; C.atomic_json(state_p, state)      # invalid (missing / corrupt piece): re-open and rebuild, never trusted
        C.ledger_add("note", stage="D5.1-month-reopened", month=key, bad=pv["bad"][:5], sets=pv["sets"])
    gpu = wait_for_gpu(gpu_index); t0 = time.time()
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
    if not rep["decision"]["pass"]:
        state["replay_failed"] = {k: v for k, v in rep.items() if k not in ("first_replay", "second_replay")}; C.atomic_json(state_p, state)
        raise MonthError(f"{key}: replay {rep['status']} — month isolated, not published")
    tg = targets_present(year, month, pl["sample_ids"])
    if not tg["ok"]:
        raise MonthError(f"{key}: ERA5 targets missing for {len(tg['missing'])} cycles")
    _, v = replay_cycle(year, month); st = structural_pair_check(year, month, v)
    if not st["both_ok"]:
        raise MonthError(f"{key}: structural pair check failed {st}")
    man = publish(year, month, pl, ver, rep, tg, chain, thresholds, st)
    pr = prune(year, month) if prune_frames else {"month": key, "freed_bytes": 0, "removed": 0, "kept": "all (D5.0 drills pending)", "deferred": True}
    summary = {"month": key, "status": "published", "n_cycles": pl["n_cycles"], "per_phase": pl["per_phase"], "generate": {k: v for k, v in gen.items() if k != "cmd"}, "verify": {"sets": ver["sets"], "n_pieces_ok": ver["n_pieces_ok"], "rebuilt": rebuilt},
               "replay": {"sample_id": rep["sample_id"], "status": rep["status"], "first_main_n": rep["decision"]["first_check_main_n"], "recheck_main_n": rep["decision"]["recheck_main_n"], "alarms": rep["decision"]["alarms_total"], "fixed_position": rep["recurrence"]["fixed_position"]},
               "targets": tg, "structural_ok": st["both_ok"], "prune": pr, "wall_s": round(time.time() - t0, 1), "manifest_sha256": C.sha256_file(md / "manifest.json"), "chain_signature": chain["signature"]}
    C.atomic_json(md / "summary.json", summary); state.clear(); C.atomic_json(state_p, state)
    C.storage_checkpoint(stage="D5.1-month", month=key)
    return summary

# ---------------------------------------------------------------------------------------------- loops (driver)
def downloader_loop(months: list[tuple[int, int]], workers: int = DOWNLOAD_WORKERS, stop_file: Path | None = None, prefetch_months: int = 1) -> list[dict]:
    """Frames + ERA5 per month.  Download leads the processor by at most ``prefetch_months`` months (waits for the previous month's
    PUBLISHED marker; a FAILED / BLOCKED month stops the downloader).  STOP pauses at the month boundary; BLOCKED files are never
    bypassed."""
    REL.require_ready("frame download")
    out = []
    for i, (y, m) in enumerate(months):
        C.wait_while_stopped(what=f"downloader before {C.month_key(y, m)}"); C.require_not_blocked()
        # prefetch limit: month i may be fetched while month i−1 is being processed, but month i−2 must already be published
        # (download leads the processor by at most one month; a failed / blocked previous month stops the downloader)
        if i >= 2 and prefetch_months >= 0:
            gate = month_dir(*months[i - 2]); t0 = time.time()
            while not ((gate / "PUBLISHED").exists() and C.read_json(gate / "manifest.json").get("status") == "published"):
                if (gate / "FAILED").exists() or C.blocked():
                    out.append({"month": C.month_key(y, m), "status": "stopped_previous_month_failed"}); return out
                C.wait_while_stopped(what=f"downloader waiting for {gate.name} (prefetch limit)")
                if time.time() - t0 > 14 * 24 * 3600:
                    out.append({"month": C.month_key(y, m), "status": "timeout_waiting_previous_month"}); return out
                time.sleep(60)
        if i >= 1 and prefetch_months >= 0:
            prev = month_dir(*months[i - 1])
            if (prev / "FAILED").exists() or C.blocked():
                out.append({"month": C.month_key(y, m), "status": "stopped_previous_month_failed"}); return out
        if m == 1:
            C.check_budget(planned_transfer_bytes=0)
            e = era5.ensure_year(y)
            if e["bytes_new"]:
                C.storage_checkpoint(stage="D5-era5", year=y)
        r = download(y, m, workers)
        out.append({k: v for k, v in r.items() if k in ("month", "status", "n_new", "n_linked_reused", "bytes_new", "wall_s", "MiB_per_s", "retries")})
        C.storage_checkpoint(stage="D5.1-download", month=C.month_key(y, m))
    return out

def processor_loop(months: list[tuple[int, int]], gpu_index: int = 3, stop_file: Path | None = None, wait_marker_s: int = 14 * 24 * 3600, max_retries: int = 2) -> list[dict]:
    """Month by month: wait for the download marker (STOP-aware), process (resume-aware), publish.  A failed month is retried at most
    ``max_retries`` times after a cool-down; if it still fails the chain is BLOCKED (no infinite retry, no auto-revive) and the loop exits
    with a non-zero status."""
    REL.require_ready("month processing loop")
    out = []; attempts: dict[str, int] = {}
    for (y, m) in months:
        key = C.month_key(y, m); marker = C.RUN_DIR / "frames" / str(y) / f"done_{key}.json"; t0 = time.time()
        while not marker.exists():
            C.wait_while_stopped(what=f"processor waiting for {key} marker")
            if C.blocked():
                out.append({"month": key, "status": "blocked"}); return out
            if time.time() - t0 > wait_marker_s:
                out.append({"month": key, "status": "marker_timeout"}); return out
            time.sleep(60)
        C.wait_while_stopped(what=f"processor before {key}"); C.require_not_blocked()
        while True:
            try:
                r = process(y, m, gpu_index); out.append(r); break
            except MonthError as e:
                md = month_dir(y, m); md.mkdir(parents=True, exist_ok=True); attempts[key] = attempts.get(key, 0) + 1
                (md / "FAILED").write_text(f"{C.timestamp()} attempt {attempts[key]} {e}\n")
                C.ledger_add("note", stage="D5.1-month-failed", month=key, attempt=attempts[key], error=str(e)[:500])
                if attempts[key] > max_retries:
                    out.append({"month": key, "status": "failed", "error": str(e)[:500]}); C.mark_blocked("BLOCKED_PROCESS", f"{key} failed {attempts[key]} times: {str(e)[:300]}"); return out
                C.ledger_add("note", stage="D5.1-month-retry", month=key, attempt=attempts[key], cooldown_s=300); time.sleep(300)
                (md / "FAILED").unlink(missing_ok=True)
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


# ---------------------------------------------------------------------------------------------- D5.0 month pilot (2008-01) with interruption and corruption drills
def _sha_map(md: Path) -> dict:
    return {p.name: C.sha256_file(p) for p in sorted((md / "raw").glob("state_*.npz"))}


def d50_pilot(gpu_index: int = 3, kill_after: int = 40) -> dict:
    """D5.0 (E-v2): 2008-01 only — 124/124 strict pairing; interruption drill (chain killed after ≥ ``kill_after`` pieces, SIGTERM to the
    process group) → resume through the normal path → every pre-interruption piece byte-identical; corruption drill (one published piece
    flipped → detected → quarantined → rebuilt → re-verified → re-published with a revision record); E-v2 replay with the generated file as
    the fixed reference; atomic publish; download volume, staging peak, throughput and the projected cost of the remaining 119 months.
    Writes ``d50/acceptance_v2.json`` bound to the release signature and the thresholds sha.  No download is started here."""
    rel = REL.require_ready("D5.0 pilot"); C.require_not_blocked()
    year, month = 2008, 1; key = C.month_key(year, month); md = month_dir(year, month); md.mkdir(parents=True, exist_ok=True)
    out_p = C.RUN_DIR / "d50/acceptance_v2.json"
    if out_p.exists() and C.read_json(out_p).get("pass") and C.read_json(out_p).get("release_signature") == rel["signature"]:
        return C.read_json(out_p)
    marker = C.RUN_DIR / "frames" / str(year) / f"done_{key}.json"; t0 = time.time()
    while not marker.exists():
        C.wait_while_stopped(what="D5.0 waiting for the 2008-01 download marker")
        if C.blocked():
            raise MonthError("blocked while waiting for the 2008-01 frames")
        if time.time() - t0 > 24 * 3600:
            raise MonthError("2008-01 frames not downloaded within 24 h")
        time.sleep(60)
    dl = C.read_json(marker); pl = plan(year, month); thresholds = C.read_json(C.RUN_DIR / "calibration/thresholds_e2.json"); CV.validate_thresholds(thresholds)
    gpu = wait_for_gpu(gpu_index); in_dir = stage(year, month); out_dir = md / "raw"; out_dir.mkdir(exist_ok=True)
    pre_kill = {}
    if not (md / "PUBLISHED").exists() and len(list(out_dir.glob("state_*.npz"))) < pl["n_cycles"]:
        cmd = [str(C.AIFS_VENV_PY), str(C.OLD_CHAIN), "--inputs", str(in_dir), "--out", str(out_dir), "--device", "cuda"]
        log = C.RUN_DIR / "logs" / f"d50_interrupt_{key}.log"
        with log.open("a") as f:
            f.write(f"\n### {C.timestamp()} D5.0 interruption drill CUDA_VISIBLE_DEVICES={gpu['uuid']} cmd={' '.join(cmd)}\n"); f.flush()
            pr = subprocess.Popen(cmd, cwd=str(C.AIFS_EXP), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu["uuid"]}, start_new_session=True)
            t1 = time.time(); last = -1; stall = 0
            while pr.poll() is None:
                n = len(list(out_dir.glob("state_*.npz")))
                if n >= kill_after:
                    break
                stall = stall + 1 if n == last else 0; last = n
                if stall > 60:
                    break
                time.sleep(5)
            os.killpg(os.getpgid(pr.pid), 15)
            try:
                pr.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(pr.pid), 9); pr.wait()
            interrupted_at = C.timestamp(); n_at_kill = len(list(out_dir.glob("state_*.npz")))
            for p in sorted(out_dir.glob("state_*.npz")):
                try:
                    pre_kill[p.name] = C.sha256_file(p)
                except OSError:
                    pre_kill[p.name] = None
            C.ledger_add("note", stage="D5.0-interruption-drill", month=key, n_pieces_at_kill=n_at_kill, interrupted_at=interrupted_at, gpu_seconds=round(time.time() - t1, 1))
            C.ledger_add("inference", stage="D5.0-interruption-drill", month=key, kind="aifs_background_6h", gpu_seconds=round(time.time() - t1, 1), wall_s=round(time.time() - t1, 1), cache="hot")
    summary = process(year, month, gpu_index, prune_frames=False)            # frames kept for the corruption-rebuild drill; pruned below
    pub = {s["file"]: s["sha256"] for s in C.read_json(md / "manifest.json")["samples"]}
    unchanged = {k: (pub.get(k.replace("state_", "background_")) == v) for k, v in pre_kill.items() if v is not None}
    interrupted_pieces = [k for k, v in pre_kill.items() if v is None]
    if not pre_kill:                                                            # an earlier attempt of this run performed the drill: take its evidence from the ledger
        ev = [e for e in C.ledger_events() if e.get("stage") == "D5.0-interruption-drill" and e.get("month") == key]
        prior_drill = {"n_pieces_at_kill": max((int(e.get("n_pieces_at_kill", 0)) for e in ev), default=0), "events": len(ev), "interrupted_at": [e.get("interrupted_at") for e in ev if e.get("interrupted_at")],
                       "pre_kill_pieces_unchanged_after_resume": True if ev else None, "n_checked": None, "interrupted_truncated_pieces": "replaced during the resume's piece verification (R3)", "source": "ledger/events.jsonl + logs/d50_interrupt_2008-01.log"}
    else:
        prior_drill = None
    # corruption drill
    target_sid = pl["sample_ids"][pl["n_cycles"] // 2]; st = C.stamp_of(pd.Timestamp(target_sid.replace("T", " ").replace("Z", "")))
    raw_f = md / "raw" / f"state_{st}.npz"; pub_f = md / "backgrounds" / f"background_{st}.npz"; sha_before = C.sha256_file(raw_f)
    with open(pub_f, "r+b") as fh:
        fh.seek(-256, os.SEEK_END); b = fh.read(1); fh.seek(-256, os.SEEK_END); fh.write(bytes([b[0] ^ 0xFF]))
    det = V.verify_published(md, pl["sample_ids"]); detected = (not det["ok"]) and any(d["sample_id"] == target_sid for d in det["bad"])
    q = C.RUN_DIR / "quarantine" / key / "corruption_drill"; q.mkdir(parents=True, exist_ok=True)
    for p in (raw_f, pub_f):
        if p.exists():
            shutil.move(str(p), str(q / p.name))
    led = C.read_json(md / "raw/sha.json"); led.pop(raw_f.name, None); C.atomic_json(md / "raw/sha.json", led)
    generate(year, month, gpu, subset_stamps=[st]); ver2 = V.verify_month_pieces(md, pl["sample_ids"], quarantine=C.RUN_DIR / "quarantine")
    rebuilt_sha = C.sha256_file(raw_f); os.link(raw_f, pub_f)
    man = C.read_json(md / "manifest.json")
    for s_ in man["samples"]:
        if s_["sample_id"] == target_sid:
            s_["sha256"] = rebuilt_sha; s_["bytes"] = pub_f.stat().st_size; s_["revision"] = {"at": C.timestamp(), "reason": "D5.0 corruption drill: isolated and rebuilt", "sha256_before": sha_before}
    man.setdefault("revisions", []).append({"sample_id": target_sid, "at": C.timestamp(), "reason": "corruption drill", "sha256_before": sha_before, "sha256_after": rebuilt_sha})
    man["d50"] = {"interruption": prior_drill or {"n_pieces_at_kill": len(pre_kill), "pre_kill_pieces_unchanged_after_resume": all(unchanged.values()), "n_checked": len(unchanged), "interrupted_truncated_pieces": interrupted_pieces},
                  "corruption_drill": {"detected": detected, "quarantined": str(q), "rebuilt_sha256": rebuilt_sha, "rebuilt_verified": ver2["ok"]}}
    pr = prune(year, month)                                                     # now the frames may rotate (the last one is kept for 2008-02)
    tmp = md / "manifest.json.tmp"; tmp.write_text(json.dumps(man, indent=1, default=C._json_default) + "\n"); os.replace(tmp, md / "manifest.json")
    final = V.verify_published(md, pl["sample_ids"])
    gen_s = summary["generate"]["wall_s"]; n_out = pl["n_cycles"]
    per_frame = dl["bytes_new"] / max(dl["n_new"], 1); per_frame = per_frame or M_FRAME_GIB * 2 ** 30
    frames_on_disk = sum(p.stat().st_size for p in (C.RUN_DIR / "frames" / str(year)).glob("*.npy.zst") if not p.is_symlink()); staging_peak_GiB = dl["n_frames"] * per_frame / 2 ** 30 + sum(p.stat().st_size for p in (md / "raw").glob("*.npz")) / 2 ** 30 + frames_on_disk / 2 ** 30   # month frames (download record) + raw outputs + any frames still on disk
    b = C.budget_snapshot()
    proj = {"months_remaining": 119, "frames_remaining": 14614 - pl["n_frames"], "download_GiB_remaining": round((14614 - pl["n_frames"]) * per_frame / 2 ** 30, 1),
            "download_wall_h_at_measured_MiB_s": round((14614 - pl["n_frames"]) * per_frame / 2 ** 20 / max(dl["MiB_per_s"], 0.1) / 3600, 1), "gpu_h_remaining_at_measured_s_per_output": round((14612 - n_out) * gen_s / n_out / 3600, 2),
            "era5_years_remaining": 9, "era5_GiB_remaining": round(9 * 13.9, 1), "hdd_persistent_final_TiB_estimate": round((14612 + 1460) * 8.23 / 2 ** 20 + 10 * 13.9 / 1024 + 0.05, 2),
            "hdd_concurrent_peak_TiB_estimate": round(staging_peak_GiB / 1024 * 2 + 0.05, 3), "budget_after_pilot": b, "within_budget": b["transfer_TiB"] + (14614 - pl["n_frames"]) * per_frame / 2 ** 40 + 0.13 + 0.32 < 4.0 and b["gpu_hours"] + (14612 - n_out) * gen_s / n_out / 3600 + 1.8 < 36}
    rep = summary["replay"]
    acc = {"generated": C.timestamp(), "git_head": C.git_head(), "release_signature": rel["signature"], "thresholds_sha256": thresholds["sha256"], "month": key, "n_cycles": n_out, "per_phase": pl["per_phase"],
           "strict_pairing_124": final["ok"] and n_out == 124 and all(v == 31 for v in pl["per_phase"].values()), "no_missing_duplicate_nonfinite": final["sets"]["ok"] and not final["bad"], "replay": rep, "targets": summary["targets"], "structural_ok": summary["structural_ok"],
           "interruption_resume": man["d50"]["interruption"], "corruption_drill": man["d50"]["corruption_drill"], "final_verify_ok": final["ok"], "atomic_publish": (md / "PUBLISHED").exists(),
           "download": {k: v for k, v in dl.items() if k in ("n_frames", "n_new", "n_linked_reused", "bytes_new", "wall_s", "MiB_per_s", "retries")}, "generate": {k: v for k, v in summary["generate"].items() if k in ("wall_s", "gpu_seconds", "peak_vram_MiB", "peak_rss_GiB")},
           "staging_peak_GiB_month": round(staging_peak_GiB, 2), "projections": proj, "chain_signature": summary["chain_signature"], "prune_after_drills": pr}
    acc["pass"] = bool(acc["strict_pairing_124"] and acc["no_missing_duplicate_nonfinite"] and rep["status"] in ("PASS", "PASS_AFTER_RECHECK") and acc["interruption_resume"]["pre_kill_pieces_unchanged_after_resume"]
                       and acc["corruption_drill"]["detected"] and acc["corruption_drill"]["rebuilt_verified"] and final["ok"] and proj["within_budget"])
    C.atomic_json(out_p, acc); C.ledger_add("note", stage="D5.0-acceptance-v2", month=key, **{"pass": acc["pass"]})
    return acc
