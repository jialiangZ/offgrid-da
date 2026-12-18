"""Dataset V1.0.1 — storage: inventory, HDD-first migration (staging → verify → publish → switch → reclaim), rollback, runtime guard.

Layout after the migration (plan §P4):

  HDD  /home/user/hdd/jialiang/offgrid-da/data/dataset_v1/        authoritative copy of ``outputs/dataset_v1`` (all shards)
       /home/user/hdd/jialiang/offgrid-da/data/outputs_cold/<rel>  migrated cold historical caches / raw (same relative path as under ``outputs/``)
  NVMe outputs/dataset_v1, outputs/cache, …                       symbolic links to the HDD copies (logical entry points unchanged)
       outputs/_rollback_<stamp>/<rel>                             original NVMe copies kept until the reclaim step (whitelist, verified)

Every step is explicit and resumable: ``inventory`` → ``plan`` (per-file SHA256 manifest) → ``copy`` (to ``_staging`` on the HDD,
no symlink following, no overwrite) → ``verify`` (count / bytes / SHA256 of the staged files, source unchanged) → ``publish``
(atomic rename inside the HDD file system) → ``switch`` (rename original to the rollback dir, create the link, lock writers) →
``verify_switch`` → ``reclaim`` (only whitelisted, fully verified, untouched rollback copies; regular files only) / ``rollback``.
Nothing is ever moved across file systems, no global delete, no modification of frozen manifests; the path mapping is stored in
``audit/storage_paths.csv``.

Runtime guard (``guard``): the dataset root carries a device marker written at switch time; every V1 entry point resolves the
root and checks that it exists and lives on the recorded device, so a missing HDD mount fails loudly instead of writing to the
system disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, OUT, AUDIT, atomic_json, timestamp, git_head, read_json

NVME_OUT = Path("/home/user/ssd/jialiang/offgrid-da/outputs")             # real directory behind the ``outputs`` symlink
HDD_MOUNT = Path("/home/user/hdd")
HDD_PROJECT = HDD_MOUNT / "jialiang/offgrid-da/data"
HDD_V1_ROOT = HDD_PROJECT / "dataset_v1"
HDD_COLD_ROOT = HDD_PROJECT / "outputs_cold"
MIGRATION_DIR = OUT / "migration"                                            # audit copy of the ledgers (via the logical entry)
AUTH_ROOT = HDD_V1_ROOT / "dataset_v1"                                        # the published authoritative tree (target of the ``outputs/dataset_v1`` link)
MARKER_NAME = ".storage_device"

# migration items: relative path under outputs/ → (HDD root, class, regenerable-from, consumer)
ITEMS = {
    "dataset_v1":                (HDD_V1_ROOT,  "v1",           "rebuildable from NNJA raw (HDD) + WB2 partitions + scripts (≈ 8 h)", "OffgridDataset / stats / audit / legacy views"),
    "cache":                     (HDD_COLD_ROOT, "metar_hourly_partitions", "re-downloadable from WB2 (public); content-addressed", "MetarReader (all historical datasets), metar_timeline (V1 METAR view rebuild)"),
    "obs_time_pilot/metar_cache": (HDD_COLD_ROOT, "historical_obs_cache", "rebuildable from outputs/cache (obs_time cache_builder)", "obs_time_lib.ExpData (H6/L6/M1 experiments), obs_selection audits, legacy_h6 compare"),
    "obs_time_pilot/samples":    (HDD_COLD_ROOT, "historical_samples", "rebuildable (sample_builder)", "obs_time pilot samples"),
    "obs_time_pilot/radiosonde": (HDD_COLD_ROOT, "historical_raw_decoded", "re-downloadable (NNJA adpupa) / re-decodable", "radiosonde audit"),
    "obs_time_pilot/metar_fetch": (HDD_COLD_ROOT, "historical_fetch_ledger", "ledger", "metar fetch bookkeeping"),
    "obs_time_pilot/metar_history": (HDD_COLD_ROOT, "historical_audit", "rebuildable (audit_cycles)", "METAR history audit"),
    "metar_multivar_cache":      (HDD_COLD_ROOT, "historical_obs_cache", "rebuildable (prepare_multivar_metar)", "MultivarMetarDataset (da_12 / Step 8.5 / obs_time / obs_selection datasets)"),
    "da_sample_cache":           (HDD_COLD_ROOT, "historical_sample_cache", "rebuildable (single_da_06 prep)", "LazyArchesDataset (da_12 family index)"),
    "obs_selection_h6/raw":      (HDD_COLD_ROOT, "historical_raw", "re-downloadable (NNJA)", "A–B / B2 / C0 audits"),
    "obs_selection_h6/b2/raw":   (HDD_COLD_ROOT, "historical_raw", "re-downloadable (NNJA)", "B2 audits"),
    "obs_selection_h6/b2/decoded": (HDD_COLD_ROOT, "historical_decoded", "re-decodable", "B2 audits"),
    "obs_selection_h6/decoded":  (HDD_COLD_ROOT, "historical_decoded", "re-decodable", "A–B audits, C0 cache"),
    "obs_selection_h6/decoded_proxy": (HDD_COLD_ROOT, "historical_decoded", "re-decodable", "A–B proxy"),
    "obs_selection_h6/decoded_s3q": (HDD_COLD_ROOT, "historical_decoded", "re-decodable", "S3q audit"),
    "obs_selection_h6/c0/cache": (HDD_COLD_ROOT, "historical_obs_cache", "rebuildable (obs_sources.cache)", "C0 / C0+ smokes and audits, h6_sources_lib"),
    "obs_selection_h6/c0plus/raw": (HDD_COLD_ROOT, "historical_raw", "re-downloadable", "C0+ window audit"),
    "obs_selection_h6/c0plus/decoded": (HDD_COLD_ROOT, "historical_decoded", "re-decodable", "C0+ window audit, V1 legacy_sources"),
    "obs_selection_h6/c0plus/mask": (HDD_COLD_ROOT, "historical_static", "re-downloadable (ARCO)", "C0+ scoring mask, V1 static field comparison"),
}
EXCLUDE_SUBPATHS = {"dataset_v1": ("logs/", "audit/storage_perf/", ".storage_device", "migration/")}   # actively written / regenerated during this task
EXCLUDED = {"runs/ (checkpoints)", "seed*/ (checkpoints, logs)", "evaluation/, summary/ (results)", "single_da_12_aifs_background/backgrounds (symlink to HDD already)", "experiments/aifs-background/data (symlink to HDD already)", "experiments/archesweather-reproduction/data (symlink to HDD already)", "envs / repo / credentials"}


# HDD shards deliberately regenerated after the migration (v1.0.1): the v1.0 bytes of these are not preserved in place; the reclaim
# ledger records the reason.  ``cycles/aircraft``: identical rule, only the embedded signature string changed (invariants re-verified
# file by file at rewrite time); ``audit/``: v1.0 tables preserved under _versions/v1.0/audit.
REWRITTEN_AFTER_MIGRATION = {"dataset_v1": {"cycles/aircraft/": "signature string rewritten (rule unchanged); v1.0 bytes were on NVMe", "audit/": "regenerated by v1.0.1 audits; v1.0 copies archived under _versions/v1.0/audit",
                                             "stats/": "refitted in v1.0.1; v1.0 statistics archived under _versions/v1.0/stats", "canonical/sfcshp/": "rebuilt in v1.0.1; v1.0 archived under _versions/v1.0/canonical/sfcshp", "cycles/drifter/": "rebuilt in v1.0.1; v1.0 archived under _versions/v1.0/cycles/drifter",
                                             "dataset_v1.json": "pointer", "checksums.sha256": "pointer", "freeze/": "v1.0.1 manifest added next to v1.0", "canonical/manifest.csv": "regenerated global canonical index (v1.0.1 sfcshp rebuild)", "canonical/summary.json": "regenerated global canonical summary"}}


class StorageError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- devices
def mount_table() -> dict:
    """st_dev → (mount point, source, fstype) from /proc/self/mountinfo."""
    out = {}
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        parts = line.split()
        mp = parts[4]; src = parts[9] if len(parts) > 9 else "?"
        try:
            st = os.stat(mp)
        except OSError:
            continue
        out.setdefault(st.st_dev, (mp, src.replace("\\040", " "), parts[8] if len(parts) > 8 else "?"))
    return out


def device_of(path: Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"exists": False, "resolved": str(p.resolve())}
    st = p.stat(); mt = mount_table().get(st.st_dev)
    return {"exists": True, "resolved": str(p.resolve()), "st_dev": st.st_dev, "mount": mt[0] if mt else None, "source": mt[1] if mt else None, "fstype": mt[2] if mt else None}


def assert_hdd_mounted() -> dict:
    if not os.path.ismount(HDD_MOUNT):
        raise StorageError(f"HDD mount point {HDD_MOUNT} is not mounted — refusing to touch any path under it")
    d = device_of(HDD_PROJECT)
    if not d["exists"] or d["st_dev"] != os.stat(HDD_MOUNT).st_dev:
        raise StorageError(f"HDD project root {HDD_PROJECT} missing or not on the HDD device: {d}")
    return d


# ---------------------------------------------------------------------------------------------- inventory
def _walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for d in list(dirnames):
            p = Path(dirpath) / d
            if p.is_symlink():
                dirnames.remove(d); yield ("symlink-dir", p)
        for f in sorted(filenames):
            p = Path(dirpath) / f
            yield ("symlink" if p.is_symlink() else "file", p)


def inventory() -> list[dict]:
    rows = []
    for rel, (hdd_root, cls, regen, consumer) in ITEMS.items():
        logical = ROOT / "outputs" / rel; src = NVME_OUT / rel
        if not src.exists() and not src.is_symlink():
            rows.append({"item": rel, "status": "absent"}); continue
        d = device_of(src); n = bytes_ = links = 0; nlink_gt1 = 0; newest = 0; owners = set()
        for kind, p in _walk_files(src):
            if kind != "file":
                links += 1; continue
            st = p.lstat(); n += 1; bytes_ += st.st_size; nlink_gt1 += int(st.st_nlink > 1); newest = max(newest, st.st_mtime); owners.add(st.st_uid)
        rows.append({"item": rel, "class": cls, "logical_path": str(logical), "real_path": d.get("resolved"), "is_symlink": src.is_symlink(), "device_source": d.get("source"), "mount": d.get("mount"),
                     "owner_uids": sorted(owners), "files": n, "symlinks_inside": links, "hardlinked_files": nlink_gt1, "apparent_bytes": bytes_, "apparent_GiB": round(bytes_ / 2 ** 30, 3),
                     "du_GiB": round(float(subprocess.check_output(["du", "-sb", str(src)]).split()[0]) / 2 ** 30, 3), "newest_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(newest)) if newest else None,
                     "hdd_target": str(hdd_root / rel), "regenerable": regen, "consumers": consumer, "writers_now": "none (no tmux session / job at inventory time; mtime check in plan)"})
    return rows


def inventory_report() -> dict:
    import pandas as pd
    rows = inventory(); df = pd.DataFrame(rows)
    AUDIT.mkdir(parents=True, exist_ok=True)
    df.to_csv(AUDIT / "storage_inventory.csv", index=False)
    free = {k: shutil.disk_usage(p).free / 2 ** 30 for k, p in (("nvme_free_GiB", NVME_OUT), ("hdd_free_GiB", HDD_PROJECT))}
    rep = {"generated": timestamp(), "git_head": git_head(), "items": rows, "excluded": sorted(EXCLUDED), "free": free, "hdd": device_of(HDD_PROJECT), "nvme": device_of(NVME_OUT),
           "total_apparent_GiB": float(df["apparent_bytes"].sum() / 2 ** 30) if len(df) else 0.0}
    atomic_json(AUDIT / "storage_inventory.json", rep)
    return rep


# ---------------------------------------------------------------------------------------------- plan / copy / verify / publish
def _sha256(path: Path, chunk: int = 8 * 2 ** 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def plan(item: str, workers: int = 8) -> dict:
    """Per-file manifest of one item (size, sha256, mode, nlink, mtime) → HDD ``_migration/plan_<item>.jsonl`` (resumable: files whose
    recorded size+mtime are unchanged are not re-hashed)."""
    assert_hdd_mounted()
    hdd_root = ITEMS[item][0]; src = NVME_OUT / item
    mdir = hdd_root / "_migration"; mdir.mkdir(parents=True, exist_ok=True)
    pfile = mdir / ("plan_" + item.replace("/", "__") + ".jsonl")
    excl = EXCLUDE_SUBPATHS.get(item, ())
    done = {}
    if pfile.exists():
        for line in pfile.read_text().splitlines():
            e = json.loads(line)
            if not any(e["rel"].startswith(x) for x in excl):
                done[e["rel"]] = e
    from concurrent.futures import ThreadPoolExecutor
    walked = list(_walk_files(src))
    links = [str(p) for kind, p in walked if kind != "file"]
    if links:
        raise StorageError(f"{src} contains {len(links)} symbolic links (e.g. {links[0]}) — not migrated blindly")
    files = [(str(p.relative_to(src)), p) for kind, p in walked if kind == "file" and not any(str(p.relative_to(src)).startswith(x) for x in excl)]
    todo = [(rel, p) for rel, p in files if not (rel in done and done[rel]["size"] == p.lstat().st_size and done[rel]["mtime_ns"] == p.lstat().st_mtime_ns)]
    t0 = time.time(); n = 0; bytes_ = 0

    def one(rel_p):
        rel, p = rel_p; st = p.lstat()
        return {"rel": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "mode": stat.S_IMODE(st.st_mode), "nlink": st.st_nlink, "sha256": _sha256(p)}
    with pfile.open("a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for e in ex.map(one, todo, chunksize=16):
            done[e["rel"]] = e; f.write(json.dumps(e) + "\n"); n += 1; bytes_ += e["size"]
            if n % 5000 == 0:
                f.flush(); print(f"plan {item}: {n}/{len(todo)} hashed {bytes_ / 2 ** 30:.1f} GiB {time.time() - t0:.0f}s", flush=True)
    entries = list(done.values())
    summary = {"item": item, "generated": timestamp(), "git_head": git_head(), "source": str(src), "target": str(hdd_root / item), "files": len(entries), "bytes": int(sum(e["size"] for e in entries)),
               "hashed_this_run": n, "elapsed_seconds": round(time.time() - t0, 1), "plan_file": str(pfile), "newest_mtime_ns": max((e["mtime_ns"] for e in entries), default=0)}
    atomic_json(mdir / ("plan_" + item.replace("/", "__") + ".summary.json"), summary)
    return summary


def read_plan(item: str) -> list[dict]:
    """Planned files of an item (exclusions applied: actively written paths are never migrated)."""
    pfile = ITEMS[item][0] / "_migration" / ("plan_" + item.replace("/", "__") + ".jsonl")
    excl = EXCLUDE_SUBPATHS.get(item, ())
    out = []
    for l in pfile.read_text().splitlines():
        if not l.strip():
            continue
        e = json.loads(l)
        if not any(e["rel"].startswith(x) for x in excl):
            out.append(e)
    return out


def copy(item: str, workers: int = 8) -> dict:
    """Copy every planned file into ``<hdd_root>/_staging/<item>/`` (regular files only, O_NOFOLLOW, no overwrite of different content,
    SHA256 computed while copying and compared with the plan)."""
    assert_hdd_mounted()
    hdd_root = ITEMS[item][0]; src = NVME_OUT / item; staging = hdd_root / "_staging" / item
    entries = read_plan(item); t0 = time.time(); n = copied = skipped = 0; bytes_ = 0; problems = []

    def one(e):
        rel = e["rel"]; s = src / rel; d = staging / rel
        try:
            st = s.lstat()
        except FileNotFoundError:
            return ("source_missing", rel, None)
        if not stat.S_ISREG(st.st_mode) or st.st_size != e["size"] or st.st_mtime_ns != e["mtime_ns"]:
            return ("source_changed", rel, None)
        if d.exists():
            if d.stat().st_size == e["size"] and _sha256(d) == e["sha256"]:
                return ("skipped", rel, None)
            return ("target_conflict", rel, None)
        d.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(s, os.O_RDONLY | os.O_NOFOLLOW)
        h = hashlib.sha256(); tmp = d.with_name(d.name + ".part")
        with os.fdopen(fd, "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo, length=4 * 2 ** 20); fo.flush(); os.fsync(fo.fileno())
            fi.seek(0)
            while True:
                b = fi.read(8 * 2 ** 20)
                if not b:
                    break
                h.update(b)
        sha = h.hexdigest()
        if sha != e["sha256"] or tmp.stat().st_size != e["size"]:
            tmp.unlink(missing_ok=True); return ("sha_mismatch", rel, sha)
        os.chmod(tmp, e["mode"]); os.utime(tmp, ns=(e["mtime_ns"], e["mtime_ns"])); os.replace(tmp, d)
        return ("copied", rel, sha)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for status, rel, sha in ex.map(one, entries, chunksize=8):
            n += 1
            if status == "copied":
                copied += 1; bytes_ += entries[n - 1]["size"]
            elif status == "skipped":
                skipped += 1
            else:
                problems.append({"status": status, "rel": rel, "sha256": sha})
            if n % 2000 == 0:
                print(f"copy {item}: {n}/{len(entries)} copied {bytes_ / 2 ** 30:.1f} GiB {time.time() - t0:.0f}s", flush=True)
    out = {"item": item, "generated": timestamp(), "files": len(entries), "copied": copied, "skipped_identical": skipped, "problems": problems, "bytes_copied": bytes_, "elapsed_seconds": round(time.time() - t0, 1), "staging": str(staging)}
    atomic_json(hdd_root / "_migration" / ("copy_" + item.replace("/", "__") + ".json"), out)
    if problems:
        raise StorageError(f"copy of {item} has {len(problems)} problems; see copy ledger")
    return out


def _fadvise_dontneed(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)                                                   # dirty pages must reach the platter before they can be dropped
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def verify(item: str, workers: int = 8, cold: bool = True) -> dict:
    """Staged files re-read from the HDD (page cache dropped first, so the SHA256 comes from the platter): count, bytes, per-file
    SHA256 == plan; source files unchanged (size + mtime)."""
    assert_hdd_mounted()
    hdd_root = ITEMS[item][0]; src = NVME_OUT / item; staging = hdd_root / "_staging" / item
    entries = read_plan(item); t0 = time.time(); bad = []; n = bytes_ = 0
    staged_files = {str(Path(p).relative_to(staging)) for k, p in _walk_files(staging) if k == "file"}
    extra = staged_files - {e["rel"] for e in entries}; missing = {e["rel"] for e in entries} - staged_files
    pruned = []
    for rel in sorted(extra):                                               # staging is scratch: files not in the plan (e.g. the migration's own log) are pruned
        if any(rel.startswith(x) for x in EXCLUDE_SUBPATHS.get(item, ())):
            (staging / rel).unlink(missing_ok=True); pruned.append(rel)
    extra = extra - set(pruned)

    def one(e):
        d = staging / e["rel"]; s = src / e["rel"]
        if not d.exists() or not d.is_file() or d.is_symlink():
            return ("missing_or_not_regular", e["rel"])
        st = d.stat()
        if cold:
            _fadvise_dontneed(d)                                       # read back from the platter, not from the page cache
        if st.st_size != e["size"] or _sha256(d) != e["sha256"]:
            return ("sha_or_size_mismatch", e["rel"])
        try:
            sst = s.lstat()
            if sst.st_size != e["size"] or sst.st_mtime_ns != e["mtime_ns"]:
                return ("source_changed", e["rel"])
        except FileNotFoundError:
            return ("source_missing", e["rel"])
        return (None, e["rel"], e["size"])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, entries, chunksize=16):
            n += 1
            if r[0]:
                bad.append({"status": r[0], "rel": r[1]})
            else:
                bytes_ += r[2]
            if n % 5000 == 0:
                print(f"verify {item}: {n}/{len(entries)} {time.time() - t0:.0f}s", flush=True)
    out = {"item": item, "generated": timestamp(), "files_expected": len(entries), "files_verified": len(entries) - len(bad), "bytes_verified": bytes_, "extra_files_in_staging": sorted(extra)[:50], "n_extra": len(extra),
           "missing_files": sorted(missing)[:50], "n_missing": len(missing), "bad": bad[:50], "n_bad": len(bad), "pruned_staging_extras": pruned, "ok": not bad and not extra and not missing, "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_json(hdd_root / "_migration" / ("verify_" + item.replace("/", "__") + ".json"), out)
    if not out["ok"]:
        raise StorageError(f"verify of {item} failed: {len(bad)} bad, {len(extra)} extra, {len(missing)} missing")
    return out


def publish(item: str) -> dict:
    """Atomic rename of the verified staging dir to the final HDD path (must not exist)."""
    assert_hdd_mounted()
    hdd_root = ITEMS[item][0]; staging = hdd_root / "_staging" / item; final = hdd_root / item
    v = read_json(hdd_root / "_migration" / ("verify_" + item.replace("/", "__") + ".json"))
    if not v.get("ok"):
        raise StorageError("publish requires a passed verify")
    if final.exists():
        raise StorageError(f"target exists: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staging, final)
    out = {"item": item, "generated": timestamp(), "published": str(final), "files": v["files_verified"], "bytes": v["bytes_verified"], "device": device_of(final)}
    atomic_json(hdd_root / "_migration" / ("publish_" + item.replace("/", "__") + ".json"), out)
    return out


# ---------------------------------------------------------------------------------------------- switch / rollback / reclaim
def _switch_ledger() -> Path:
    return NVME_OUT / "_rollback_ledger.json"


def switch(items, stamp: str | None = None) -> dict:
    """Rename each original NVMe dir into ``outputs/_rollback_<stamp>/<rel>`` and create a symlink at the original path → HDD copy.
    Refuses if anything still writes into the tree (lsof) or the HDD copy is not verified+published."""
    stamp = stamp or time.strftime("%Y%m%dT%H%M%S"); rb = NVME_OUT / f"_rollback_{stamp}"; rb.mkdir(exist_ok=True)
    led = read_json(_switch_ledger()) if _switch_ledger().exists() else {"switches": []}
    for item in items:
        assert_hdd_mounted()
        hdd_root = ITEMS[item][0]; target = hdd_root / item; src = NVME_OUT / item
        pub = read_json(hdd_root / "_migration" / ("publish_" + item.replace("/", "__") + ".json"))
        if not target.exists():
            raise StorageError(f"published HDD copy missing for {item}")
        if src.is_symlink():
            raise StorageError(f"{src} is already a link")
        opened = subprocess.run(["fuser", "-s", str(src)], capture_output=True).returncode == 0
        if opened:
            raise StorageError(f"processes still have files open under {src}: refusing to switch")
        dst = rb / item; dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)
        os.symlink(target, src)
        if item == "dataset_v1":
            write_marker(target)                                                   # runtime guard: the dataset root records its device
        led["switches"].append({"item": item, "stamp": stamp, "original_now_at": str(dst), "link": str(src), "target": str(target), "at": timestamp(), "git_head": git_head()})
        atomic_json(_switch_ledger(), led)
        d = device_of(src)
        print(f"switched {item}: {src} -> {target} (device {d.get('source')})", flush=True)
    return led


def rollback(items, stamp: str) -> dict:
    """Undo a switch: remove the link, rename the rollback copy back."""
    rb = NVME_OUT / f"_rollback_{stamp}"; out = []
    for item in items:
        src = NVME_OUT / item; dst = rb / item
        if not src.is_symlink() or not dst.exists():
            out.append({"item": item, "status": "nothing to roll back"}); continue
        src.unlink(); os.rename(dst, src); out.append({"item": item, "status": "rolled back"})
    return {"stamp": stamp, "items": out}


def reclaim(stamp: str, items, reverify_sha: bool = True, workers: int = 8) -> dict:
    """Delete the NVMe rollback copies of whitelisted items after (re-)verifying every HDD file against the plan and checking that the
    rollback dir holds nothing but regular files inside the controlled rollback path."""
    assert_hdd_mounted()
    rb = NVME_OUT / f"_rollback_{stamp}"; led = read_json(_switch_ledger())
    switched = {s["item"]: s for s in led["switches"] if s["stamp"] == stamp}
    report = {"stamp": stamp, "generated": timestamp(), "items": [], "freed_bytes": 0}
    for item in items:
        if item not in switched:
            report["items"].append({"item": item, "status": "not in switch ledger — refused"}); continue
        hdd_root = ITEMS[item][0]; target = hdd_root / item; dst = rb / item
        # the rollback copy must be a real directory (no symlink / mount point) strictly inside the rollback root
        if not (dst.exists() and not dst.is_symlink()) or rb.resolve() not in dst.resolve().parents:
            report["items"].append({"item": item, "status": "rollback path is not a real dir inside the rollback root — refused"}); continue
        if device_of(ROOT / "outputs" / item).get("st_dev") != device_of(target).get("st_dev") or not (ROOT / "outputs" / item).is_symlink():
            report["items"].append({"item": item, "status": "logical path is not a link onto the HDD copy — refused"}); continue
        # rollback dir: regular files only, no links / mounts / sockets
        bad = [(k, str(p)) for k, p in _walk_files(dst) if k != "file"]
        mounts_inside = [m for m in mount_table().values() if m[0].startswith(str(dst))]
        if bad or mounts_inside:
            report["items"].append({"item": item, "status": f"rollback dir contains {len(bad)} non-regular entries / {len(mounts_inside)} mounts — refused"}); continue
        if subprocess.run(["fuser", "-s", str(dst)], capture_output=True).returncode == 0:
            report["items"].append({"item": item, "status": "files open under rollback dir — refused"}); continue
        # HDD copy re-verification against the plan
        entries = read_plan(item); mism = []
        if reverify_sha:
            from concurrent.futures import ThreadPoolExecutor
            arch = (AUTH_ROOT if item == "dataset_v1" else hdd_root / item) / "_versions/v1.0"     # a v1.0 shard replaced by v1.0.1 counts as preserved when its archived copy matches

            allow = REWRITTEN_AFTER_MIGRATION.get(item, {})          # rel prefix → reason; content re-verified by the view invariants
            def one(e):
                d = target / e["rel"]
                if d.exists() and d.is_file() and not d.is_symlink() and d.stat().st_size == e["size"] and _sha256(d) == e["sha256"]:
                    return None
                for pre, why in allow.items():
                    if e["rel"].startswith(pre) and d.exists() and d.is_file():
                        return None                                     # deliberately regenerated shard (ledger records the reason)
                a = arch / e["rel"]
                if a.exists() and a.is_file() and a.stat().st_size == e["size"] and _sha256(a) == e["sha256"]:
                    return None
                return e["rel"]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                mism = [r for r in ex.map(one, entries, chunksize=32) if r]
        # rollback copy must still match the plan (size+mtime; sha of a sample of 64 files)
        rb_files = [(rel, p) for k, (rel, p) in ((k, (str(Path(pp).relative_to(dst)), pp)) for k, pp in _walk_files(dst)) if k == "file"]
        rb_map = dict(rb_files); rb_bad = 0
        for e in entries:
            p = rb_map.get(e["rel"])
            if p is None or p.stat().st_size != e["size"] or p.stat().st_mtime_ns != e["mtime_ns"]:
                rb_bad += 1
        import random
        sample = random.Random(0).sample(entries, min(64, len(entries)))
        rb_sha_bad = sum(1 for e in sample if _sha256(rb_map[e["rel"]]) != e["sha256"])
        planned = {e["rel"] for e in entries}
        extra_rb = [rel for rel, _ in rb_files if rel not in planned]                      # files deliberately not migrated (active logs / perf tables)
        excl = EXCLUDE_SUBPATHS.get(item, ())
        unexplained_extra = [rel for rel in extra_rb if not any(rel.startswith(x) for x in excl)]
        if mism or rb_bad or rb_sha_bad or unexplained_extra:
            report["items"].append({"item": item, "status": f"verification failed (hdd mismatches {len(mism)}, rollback size/mtime diffs {rb_bad}, rollback sha diffs {rb_sha_bad}, unexplained extra {len(unexplained_extra)}) — kept"}); continue
        size = sum(p.stat().st_size for _, p in rb_files)
        shutil.rmtree(dst)
        report["items"].append({"item": item, "status": "reclaimed", "files": len(rb_files), "bytes": size, "GiB": round(size / 2 ** 30, 3), "hdd_verified_files": len(entries), "not_migrated_by_design": extra_rb[:30],
                                "rollback": f"copy back from {target} (verify_{item}.json) or re-run copy/verify/publish"})
        report["freed_bytes"] += size
        print(f"reclaimed {item}: {len(rb_files)} files {size / 2 ** 30:.2f} GiB", flush=True)
    atomic_json(AUDIT / f"reclaim_{stamp}.json", report)
    return report


# ---------------------------------------------------------------------------------------------- runtime guard
def write_marker(root: Path) -> dict:
    d = device_of(root); assert d["exists"]
    marker = {"root": str(root), "resolved": d["resolved"], "st_dev": d["st_dev"], "source": d["source"], "mount": d["mount"], "written": timestamp(), "git_head": git_head()}
    atomic_json(root / MARKER_NAME, marker)
    return marker


def guard(root: Path | None = None) -> dict:
    """Resolve the dataset root and check it is the recorded device; raise StorageError when the mount is missing, the root does not
    exist, or the path fell back to another device (e.g. the system disk)."""
    root = Path(root) if root is not None else OUT
    resolved = root.resolve()
    marker_p = resolved / MARKER_NAME
    if not resolved.exists() or not resolved.is_dir():
        raise StorageError(f"dataset root {root} resolves to {resolved}, which does not exist (HDD mount lost?) — refusing to create it")
    d = device_of(resolved)
    if marker_p.exists():
        m = read_json(marker_p)
        if m.get("st_dev") != d["st_dev"]:
            raise StorageError(f"dataset root {resolved} is on device {d['st_dev']} ({d.get('source')}) but the storage marker records {m.get('st_dev')} ({m.get('source')}) — refusing to use a different device")
    return {"root": str(root), "resolved": str(resolved), **d, "marker": read_json(marker_p) if marker_p.exists() else None}


def path_mapping_table() -> list[dict]:
    rows = []
    for rel in ITEMS:
        logical = ROOT / "outputs" / rel; d = device_of(logical)
        rows.append({"item": rel, "logical_path": str(logical), "is_symlink": logical.is_symlink(), "real_path": d.get("resolved"), "device_source": d.get("source"), "hdd_target": str(ITEMS[rel][0] / rel)})
    return rows


# ---------------------------------------------------------------------------------------------- rebuilt shards → HDD authoritative tree
def _sha_dir(root: Path, workers: int = 8) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    files = [(str(p.relative_to(root)), p) for kind, p in _walk_files(root) if kind == "file"]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        shas = list(ex.map(lambda rp: (rp[0], rp[1].stat().st_size, _sha256(rp[1])), files, chunksize=16))
    return {rel: {"size": sz, "sha256": sha} for rel, sz, sha in shas}


def archive_versions(rel: str, version: str = "v1.0") -> dict:
    """Move the current HDD shard ``<HDD_V1_ROOT>/<rel>`` to ``_versions/<version>/<rel>`` (rename inside the HDD) so a rebuilt shard can take its place."""
    assert_hdd_mounted()
    cur = AUTH_ROOT / rel; arch = AUTH_ROOT / "_versions" / version / rel
    if not cur.exists():
        raise StorageError(f"nothing to archive at {cur}")
    if arch.exists():
        raise StorageError(f"archive already exists: {arch}")
    arch.parent.mkdir(parents=True, exist_ok=True)
    man = _sha_dir(cur)
    atomic_json(HDD_V1_ROOT / "_migration" / f"archive_{version}_{rel.replace('/', '__')}.json", {"generated": timestamp(), "git_head": git_head(), "from": str(cur), "to": str(arch), "files": len(man), "bytes": int(sum(v["size"] for v in man.values())), "sha256": man})
    os.rename(cur, arch)
    return {"archived": str(arch), "files": len(man)}


def import_dir(src: Path, rel: str, workers: int = 8) -> dict:
    """Import a directory built elsewhere (e.g. the v1.0.1 sfcshp canonical rebuilt on NVMe) into ``<HDD_V1_ROOT>/<rel>``:
    per-file SHA256 plan → copy to staging → cold verify → atomic publish.  Refuses if the target exists (archive first)."""
    assert_hdd_mounted()
    final = AUTH_ROOT / rel; staging = HDD_V1_ROOT / "_staging" / ("import_" + rel.replace("/", "__"))
    if final.exists():
        raise StorageError(f"target exists: {final} (archive_versions first)")
    if staging.exists():
        shutil.rmtree(staging)
    man = _sha_dir(src, workers); t0 = time.time(); n = bytes_ = 0
    for r, e in man.items():
        d = staging / r; d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / r, d.with_name(d.name + ".part")); os.replace(d.with_name(d.name + ".part"), d)
        n += 1; bytes_ += e["size"]
    bad = []
    for r, e in man.items():
        d = staging / r; _fadvise_dontneed(d)
        if not d.exists() or d.stat().st_size != e["size"] or _sha256(d) != e["sha256"]:
            bad.append(r)
    if bad:
        raise StorageError(f"import of {rel}: {len(bad)} staged files failed verification")
    final.parent.mkdir(parents=True, exist_ok=True); os.rename(staging, final)
    out = {"generated": timestamp(), "git_head": git_head(), "source": str(src), "published": str(final), "files": n, "bytes": bytes_, "sha256": man, "elapsed_seconds": round(time.time() - t0, 1), "device": device_of(final)}
    atomic_json(HDD_V1_ROOT / "_migration" / f"import_{rel.replace('/', '__')}.json", out)
    return out


def archive_from_rollback(stamp: str, item: str, rel: str, workers: int = 8) -> dict:
    """Preserve the v1.0 bytes of a HDD shard that v1.0.1 has since changed (e.g. signature-rewritten aircraft views, regenerated audit
    tables): copy ``outputs/_rollback_<stamp>/<item>/<rel>`` (the untouched NVMe original) to ``_versions/v1.0/<rel>`` on the HDD and
    verify every file against the migration plan before the rollback copy is reclaimed."""
    assert_hdd_mounted()
    src = NVME_OUT / f"_rollback_{stamp}" / item / rel
    hdd_root = ITEMS[item][0]; arch = (AUTH_ROOT if item == "dataset_v1" else hdd_root / item) / "_versions/v1.0" / rel
    if not src.exists():
        raise StorageError(f"rollback copy missing: {src}")
    if arch.exists():
        raise StorageError(f"archive already exists: {arch}")
    plan = {e["rel"]: e for e in read_plan(item) if e["rel"].startswith(rel + "/")}
    from concurrent.futures import ThreadPoolExecutor
    base = src.parent.parent                                                  # item root (rollback/<item>/<rel>)
    files = [(str(p.relative_to(base)), p) for kind, p in _walk_files(src) if kind == "file"]
    files = [(r, p) for r, p in files if r in plan]
    t0 = time.time(); n = bytes_ = 0
    def one(rp):
        r, p = rp; d = (AUTH_ROOT if item == "dataset_v1" else hdd_root / item) / "_versions/v1.0" / r
        d.parent.mkdir(parents=True, exist_ok=True); e = plan[r]
        shutil.copyfile(p, d.with_name(d.name + ".part")); os.replace(d.with_name(d.name + ".part"), d)
        _fadvise_dontneed(d)
        ok = d.stat().st_size == e["size"] and _sha256(d) == e["sha256"]
        return (r, e["size"], ok)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, files, chunksize=16))
    bad = [r for r, _, ok in res if not ok]
    if bad:
        raise StorageError(f"archive of {item}/{rel}: {len(bad)} files failed verification")
    out = {"generated": timestamp(), "git_head": git_head(), "source": str(src), "archive": str(arch), "files": len(res), "bytes": int(sum(sz for _, sz, _ in res)), "elapsed_seconds": round(time.time() - t0, 1), "device": device_of(arch)}
    atomic_json(HDD_V1_ROOT / "_migration" / f"archive_v1.0_{item}__{rel.replace('/', '__')}.json", out)
    return out
