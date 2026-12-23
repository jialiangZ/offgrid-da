"""D5.3b-D — access-gate matrix on the REAL run root (entry pre-checks only).

The real 2023 materials stay sealed and are never opened: every opener is a guard that FAILS the run if reached, ``Path.read_bytes`` /
``numpy.load`` / ``xarray.open_dataset`` are replaced by guards for the duration, and the script never creates OPEN nor touches SEALED.
Output: a per-check table (purpose / kind / cycle / authorisation state / expected / actual / opener calls) + totals.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.dataset_v2.plan_e import common as C, prep2023 as P, binding as B, loader as L, stats_freeze as SF, release as REL  # noqa: E402

KINDS = ("era5", "background", "metar_view", "aircraft_view", "drifter_view", "frame", "frame_dependency", "nnja_raw", "metar_partition")
IDS = {"first": "20230101T00Z", "cross-month": "20230715T12Z", "last": "20231231T18Z"}


class Guard:
    def __init__(self): self.calls = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"OPENER REACHED (real artefact would be opened): {path}")


def main() -> int:
    CO = C.RUN_DIR / "closeout_d53b" / C.RUN_ID; CO.mkdir(parents=True, exist_ok=True)
    guard = Guard(); real_load, real_open_dataset, real_read_bytes = B.np.load, None, Path.read_bytes
    import xarray as xr
    real_open_dataset = xr.open_dataset
    def deny(tag):
        def f(*a, **k):
            guard.calls.append(f"{tag}:{a[0] if a else ''}"); raise AssertionError(f"{tag} reached — real numeric read attempted")
        return f
    NUMERIC = (".npz", ".nc", ".parquet", ".npy", ".zarr", ".bufr_d.nr")
    def guarded_read_bytes(self):
        if self.suffix in NUMERIC or self.name.endswith(NUMERIC):
            return deny("Path.read_bytes")(self)
        return real_read_bytes(self)                                                        # metadata / code reads pass through (release / stats / manifests)
    B.np.load = deny("np.load"); xr.open_dataset = deny("xr.open_dataset"); Path.read_bytes = guarded_read_bytes
    rows = []; t0 = C.timestamp()
    def rec(purpose, kind, sid, state, expected, fn):
        n0 = len(guard.calls)
        try:
            fn(); actual = "ALLOWED"
        except (B.SealedError, B.AuthorizationError, B.RoleError, B.PathError, B.StaleCacheError) as e:
            actual = type(e).__name__
        except AssertionError as e:
            actual = f"OPENER REACHED: {e}"
        except Exception as e:  # noqa: BLE001
            actual = f"{type(e).__name__}: {str(e)[:60]}"
        rows.append({"purpose": purpose, "kind": kind, "cycle": sid, "authorisation_state": state, "expected": expected, "actual": actual, "opener_calls": len(guard.calls) - n0, "pass": actual == expected and len(guard.calls) == n0})
    try:
        rel = REL.require_ready("D5.3b negative matrix"); permit = B.prep_permit(C.RUN_DIR); nc_ok = SF.nc_ready()
        state = "SEALED (original SEALED.json" + (" + successor CURRENT" if (P.P23 / "closeout/CURRENT.json").exists() else "") + "); no OPEN"
        assert permit["sealed"] and not permit["open"], permit
        b = B.Binding("prep2023", C.active_calendar())
        for kind in KINDS:
            for sid in IDS.values():
                kw = {"offset_h": 6, "stream": "sfcshp"} if kind == "nnja_raw" else ({"offset_h": 12} if kind == "frame_dependency" else {})
                rec("prep2023", kind, sid, state, "SealedError", lambda: b.bind(sid, kind, **kw))
                rec("prep2023", kind, sid, state, "SealedError", lambda: b.open_numeric(sid, kind, opener=guard, **kw) if kind in ("era5", "background", "metar_view", "aircraft_view", "drifter_view") else b.read_bytes_checked(B.Bound(sid, pd.Timestamp("2023-01-01"), "primary_test", kind, "prep2023", Path("/nonexistent"), None)))
        # a Bound forged for a 2023 artefact (as an old caller could hold) is dead under the seal
        for kind in KINDS:
            rec("prep2023", kind, "20230715T12Z", state, "SealedError", lambda: b.read_bytes_checked(B.Bound("20230715T12Z", pd.Timestamp("2023-07-15 12:00"), "primary_test", kind, "prep2023", Path("/nonexistent"), None)))
        # metadata purpose: no numeric kind at all
        m = B.Binding("metadata", C.active_calendar())
        for kind in ("era5", "background", "metar_view"):
            rec("metadata", kind, "20230101T00Z", state, "RoleError", lambda: m.bind("20230101T00Z", kind))
        # every preparation sub-entry refuses before doing anything
        for name, fn in (("backgrounds", lambda: P.backgrounds(3)), ("era5_identity", P.era5_identity), ("metar_fetch", P.metar_fetch), ("metar_view", lambda: P.metar_view(2)), ("nnja_inventory", P.nnja_inventory), ("nnja_download", lambda: P.nnja_download(2)), ("nnja_decode", lambda: P.nnja_decode(2)), ("nnja_views", lambda: P.nnja_views(2)), ("tables", P.tables), ("require_open", P.require_open)):
            rec("prep2023", f"sub-entry {name}", "-", state, "SealedError", fn)
        # NC: terminal positive (2008–2017, resolve only — no sample opened), 2018+ refused before any open
        st = L.load_nc_stats(); ncb = B.Binding("nc_fit"); ncb.load_published_manifests()
        rows.append({"purpose": "nc_fit", "kind": "status", "cycle": "-", "authorisation_state": f"NC {st['freeze']['status']} terminal={nc_ok}", "expected": "terminal", "actual": f"terminal={nc_ok}", "opener_calls": 0, "pass": nc_ok})
        for sid in ("20080101T00Z", "20080715T12Z", "20171231T18Z"):
            rec("nc_fit", "background", sid, "terminal NC_READY", "ALLOWED", lambda: (lambda bd: bd.sha256 or (_ for _ in ()).throw(AssertionError("no manifest sha")))(ncb.bind(sid, "background")))
        for sid in ("20180101T00Z", "20210101T00Z", "20230101T00Z", "20230715T12Z", "20231231T18Z"):
            rec("nc_fit", "background", sid, "terminal NC_READY", "RoleError", lambda: ncb.bind(sid, "background"))
            rec("nc_fit", "era5", sid, "terminal NC_READY", "RoleError", lambda: ncb.bind(sid, "era5"))
        for purpose in ("nc_prep", "replay_2019", "calibration_2019", "loader_test"):
            rec(purpose, "era5", "20230101T00Z", state, "RoleError", lambda: B.Binding(purpose, C.active_calendar()).bind("20230101T00Z", "era5"))
        # other purposes are refused by role even with the preparation root sealed (no permission leak through a different purpose)
        rec("prep2023", "era5", "2023071512Z(malformed)", state, "SealedError", lambda: b.bind("2023071512Z", "era5"))   # sealed refusal precedes even the ID format check
    finally:
        B.np.load = real_load; xr.open_dataset = real_open_dataset; Path.read_bytes = real_read_bytes
    df = pd.DataFrame(rows); n_pass = int(df["pass"].sum())
    out = {"generated": t0, "git_head": C.git_head(), "run_id": C.RUN_ID, "release_signature": rel["signature"], "sealed_sha256": C.sha256_file(P.P23 / "SEALED.json"),
           "authorisation_state": state, "permit": permit, "nc_terminal": nc_ok, "checks": len(df), "passed": n_pass, "failed": int((~df["pass"]).sum()),
           "opener_calls_total": len(guard.calls), "by_actual": {k: int(v) for k, v in df["actual"].value_counts().items()},
           "rule": "real root, entry pre-checks only: openers / np.load / xr.open_dataset / Path.read_bytes replaced by guards that fail the run if reached; no OPEN created, SEALED untouched"}
    df.to_csv(CO / "negative_tests_real_root.csv", index=False); C.atomic_json(CO / "negative_tests_real_root.json", out)
    print(json.dumps({k: out[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_actual")}, indent=1))
    if out["failed"]:
        print(df[~df["pass"]].to_string()[:3000])
    return 0 if out["failed"] == 0 and out["opener_calls_total"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
