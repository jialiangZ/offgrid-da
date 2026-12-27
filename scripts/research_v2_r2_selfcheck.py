#!/usr/bin/env python3
"""Research V2 · R2.1 diagnostic self-check (device-independent known answers / counter-examples / permission refusals).

Runs on the real R2 input lock without opening any numeric target: sealed/non-cohort/wrong-purpose/wrong-offset refusals
before any reader call, plus analytic checks for channel identity, pooled SSE, WS10 speed modulus vs component ambiguity,
masked denominator, and wrong-cycle/valid-time refusal.  Writes a small JSON record.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2.r2 import forecast as FC  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--lock", default=None); a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(a.lock) if a.lock else (R2.RUN_DIR / "prereg/input_lock.json")
    lock = R2.read_json(lock_path)
    checks = []
    def record(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:500]})
    # guard any reader call during refusals
    called = []
    orig_read = B2.R2Binding.read_bytes_checked; orig_verify = B2.R2Binding.verify_path; orig_era = B2.R2Binding.open_era5
    orig_fz = B2.R2Binding.frozen_bytes; orig_fp = B2.R2Binding.frozen_path_verified
    def guard(*x, **k):
        called.append("reader"); raise AssertionError("reader called on a refused request")
    B2.R2Binding.read_bytes_checked = guard; B2.R2Binding.verify_path = guard; B2.R2Binding.open_era5 = guard
    B2.R2Binding.frozen_bytes = guard; B2.R2Binding.frozen_path_verified = guard
    try:
        bindings = {p: B2.R2Binding(p, lock=lock, run_dir=R2.RUN_DIR) for p in ("r2_da_context", "r2_forecast_context", "r2_eval_target", "r2_metadata")}
        # sealed years refused before path / IO from id alone
        for sid in ("20220105T00Z", "20230105T00Z", "20240105T00Z"):
            for p, b in bindings.items():
                for kind in ("background", "era5_t", "era5_t6", "frame"):
                    try:
                        b.bind(sid, kind); ok, typ = False, "ALLOWED"
                    except B2.SealedYearError:
                        ok, typ = True, "SealedYearError"
                    except Exception as e:  # noqa: BLE001
                        ok, typ = False, type(e).__name__
                    record(f"sealed:{p}:{kind}:{sid}", ok, typ)
        # non-cohort 2021 ID refused before path / IO
        for sid in ("20210101T00Z", "20210705T06Z", "20211205T01Z"):
            for p, b in bindings.items():
                try:
                    b.bind(sid, "background"); ok, typ = False, "ALLOWED"
                except B2.RoleError:
                    ok, typ = True, "RoleError"
                except B2.PathError:
                    ok, typ = False, "PathError"
                except Exception as e:  # noqa: BLE001
                    ok, typ = False, type(e).__name__
                record(f"non_cohort:{p}:{sid}", ok, typ)
        sid = "20210105T00Z"
        # purpose / kind isolation: no ERA5 or obs/views/frames in forecast/DA; no model inputs in eval
        wrong = {
            "r2_forecast_context": ("era5_t", "era5_t6", "metar_view", "aircraft_view", "drifter_view"),
            "r2_da_context": ("frame", "frame_dependency", "constants", "aifs_checkpoint", "era5_t", "era5_t6"),
            "r2_eval_target": ("frame", "frame_dependency", "constants", "aifs_checkpoint", "metar_view", "aircraft_view", "drifter_view"),
            "r2_metadata": ("background", "era5_t", "era5_t6", "frame"),
        }
        for p, kinds in wrong.items():
            for kind in kinds:
                try:
                    bindings[p].bind(sid, kind); ok, typ = False, "ALLOWED"
                except B2.RoleError:
                    ok, typ = True, "RoleError"
                except Exception as e:  # noqa: BLE001
                    ok, typ = False, type(e).__name__
                record(f"purpose_isolation:{p}:{kind}", ok, typ)
        # frame offsets fixed to t-12 / t-6 only
        for kind, off in (("frame", 12), ("frame_dependency", 6)):
            try:
                bindings["r2_forecast_context"].bind(sid, kind, offset_h=off); ok, typ = False, "ALLOWED"
            except B2.PathError:
                ok, typ = True, "PathError"
            except Exception as e:  # noqa: BLE001
                ok, typ = False, type(e).__name__
            record(f"frame_offset_refusal:{kind}:{off}", ok, typ)
        # wrong valid time (lead/time identity) and wrong arm/seed candidate binding
        ident = FC.identity_checks_r2(cycle="20210105T00Z", valid="2021-01-05T06:00:00Z", frames=["2021010412", "2021010418"], frame_sha=["a" * 64, "b" * 64],
                                      checkpoint_sha=C.CKPT_SHA, weight_matrices={"in_0p25_to_n320_linear": "c" * 64, "out_n320_to_0p25_linear": "d" * 64},
                                      channel_order=list(C.CHANNELS_SHORT), units=dict(C.CHANNEL_UNITS), shape=[82, 121, 240],
                                      dB=np.zeros((82, 121, 240), np.float32), xb_arch=np.zeros((82, 121, 240), np.float32), archived_path="x", archived_sha="e" * 64)
        record("wrong_lead_or_valid_time_refused", ident["valid_time_matches_cycle"] is False and ident["all"] is False, ident)
        # channel identity + analytic known answers
        record("channel_identity", MT.IDX["2t"] == 2 and MT.IDX["10u"] == 0 and MT.IDX["10v"] == 1 and MT.IDX["msl"] == 3 and MT.IDX["z_500"] == 11 and MT.IDX["u_850"] == 27 and MT.IDX["v_850"] == 40)
        one = np.ones((1, 1))
        ws_same_speed_opposite = float(W.speed_sse(np.array([[3.0]]), np.array([[4.0]]), np.array([[-3.0]]), np.array([[4.0]]), one))
        record("ws10_same_speed_opposite_direction_zero", ws_same_speed_opposite == 0.0 and math.sqrt(6.0 ** 2) == 6.0, ws_same_speed_opposite)
        den = 7.0
        sse_new = np.array([[9.0 * den] + [0.0] * 81]); sse_ref = np.array([[16.0 * den] + [0.0] * 81])
        # scalar via metric_values_from_sums on channel 2t index 2
        sse_new[0, MT.IDX["2t"]] = 9.0 * den; sse_ref[0, MT.IDX["2t"]] = 16.0 * den
        got = float(RS.metric_values_from_sums("T2M", sse_new[0], None, den)[()])
        record("pooled_sse_before_sqrt", abs(got - 3.0) < 1e-12 and abs(100 * (4.0 - 3.0) / 4.0 - 25.0) < 1e-12, got)
        # masked denominator known answer: only one cell mask
        latw = MT.LAT_W[:, None]
        mask = np.zeros((121, 240), bool); mask[60, 0] = True
        dm = float(MT.den_of_mask(mask, MT.lat_weights()))
        record("mask_denominator_known_answer", abs(dm - float(MT.LAT_W[60])) < 1e-12, {"den_of_mask": dm, "expected": float(MT.LAT_W[60])})
        # candidate/obs-stats seed lock values are distinct and match the candidate manifest
        record("candidate_seed_binding_values", R2.CANDIDATES[42]["A0"]["sha256"] != R2.CANDIDATES[43]["A0"]["sha256"]
               and R2.CANDIDATES[42]["obs_stats"]["content_sha256"] != R2.CANDIDATES[43]["obs_stats"]["content_sha256"]
               and lock["frozen"]["a0_42"]["sha256"] == R2.CANDIDATES[42]["A0"]["sha256"]
               and lock["frozen"]["obs_stats_43"]["sha256"] == R2.CANDIDATE_OBS_STATS_FILE_SHA[str(R2.CANDIDATES[43]["obs_stats"]["path"])])
        # ERA5 target kind resolves t vs t+6 correctly (metadata check only)
        p_t, v_t, sha_t, e_t, _ = bindings["r2_eval_target"]._canonical(sid, "era5_t")
        p_t6, v_t6, sha_t6, e_t6, _ = bindings["r2_eval_target"]._canonical(sid, "era5_t6")
        record("target_time_t_vs_t6", e_t["target_valid"] == "2021-01-05T00:00:00Z" and e_t6["target_valid"] == "2021-01-05T06:00:00Z" and p_t.name == "era5_240_2021_0h.nc" and p_t6.name == "era5_240_2021_6h.nc",
               [e_t["target_valid"], e_t6["target_valid"]])
    finally:
        B2.R2Binding.read_bytes_checked = orig_read; B2.R2Binding.verify_path = orig_verify; B2.R2Binding.open_era5 = orig_era
        B2.R2Binding.frozen_bytes = orig_fz; B2.R2Binding.frozen_path_verified = orig_fp
    record("no_reader_called_on_refusals", len(called) == 0, called)
    ok = all(c["ok"] for c in checks)
    doc = {"schema": "research_v2_r2.selfcheck/1", "run_id": R2.RUN_ID, "at": R2.timestamp(), "lock_sha256": R2.sha_file(lock_path),
           "checks": checks, "n_checks": len(checks), "n_passed": sum(c["ok"] for c in checks), "ok": ok, "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"]}
    R2.atomic_json(out, doc)
    print("SELFCHECK", json.dumps({"ok": ok, "n": len(checks), "failed": [c["name"] for c in checks if not c["ok"]][:10]}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
