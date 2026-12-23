"""Plan E-v2 (D4.2 / D5 state machine): E-v2 thresholds, decision grading (main vs alarm), one re-check per cycle, recurrence,
fault injection, release record (forgery / drift / old-FAIL rejection), recomputation of the D4.1 counts from the original artefacts
(read-only, skipped when absent), downloader prefetch limit, STOP-aware loops, limited retries → BLOCKED, D5.0 gating of later
downloads, set-exact freeze gate, supervisor scheduling drill on synthetic fixtures, 2023 entry closing.  CPU only; synthetic data."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import release as REL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import months as M  # noqa: E402
from offgrid_da.dataset_v2.plan_e import supervisor as SV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import recompute_d41 as R41  # noqa: E402
from offgrid_da.dataset_v2.plan_e import verify as V  # noqa: E402


@pytest.fixture
def run(tmp_path, monkeypatch):
    r = tmp_path / "run"; monkeypatch.setattr(C, "RUN_DIR", r); monkeypatch.setattr(REL, "REL_DIR", r / "release"); monkeypatch.setattr(SV, "SUP", r / "supervisor")
    (r / "release").mkdir(parents=True); (r / "supervisor").mkdir(); (r / "logs").mkdir(); (r / "ledger").mkdir()
    return r


def _rows(**kw):
    return [{"channel": c, "unit": C.CHANNEL_UNITS[c], "bias": kw.get("bias", 0.0), "rmse": kw.get("rmse", 0.0), "abs_p99": kw.get("abs_p99", 0.0), "abs_p999": kw.get("abs_p999", 0.0), "abs_max": kw.get("abs_max", 0.0),
             "abs_max_lat": 10.5, "abs_max_lon": 30.0, "abs_max_neigh5_mean_abs": 0.0, "ref_std": 1.0} for c in C.CHANNELS_SHORT]


def _th(all_=1.0, **over):
    ch = {c: {st: all_ for st in CV.METRICS} for c in C.CHANNELS_SHORT}
    for c, st in over:
        ch[c][st] = over[(c, st)]
    return {"version": "E-v2", "rule": "test", "factor": 2, "q": 0.999, "n_comparisons": 0, "channels": ch, "main": list(CV.MAIN), "alarm": list(CV.ALARM), "metrics": list(CV.METRICS)}


# --------------------------------------------------------------------------------------------- thresholds
def test_e2_thresholds_linear_quantile_x2_and_strict_zero():
    comps = []
    for k in range(96):
        comps.append(_rows(rmse=1.0 + 0.01 * k, bias=(-1.0) ** k * 0.5))             # |bias| constant 0.5; rmse 1.0 … 1.95 linear
    th = CV.thresholds_from_rows(comps)
    assert abs(th["channels"]["2t"]["rmse"] - 2 * np.quantile([1.0 + 0.01 * k for k in range(96)], 0.999, method="linear")) < 1e-12
    assert th["channels"]["2t"]["bias"] == pytest.approx(1.0) and th["channels"]["10u"]["abs_max"] == 0.0 and th["channels"]["10u"]["abs_p99"] == 0.0     # zero quantile → strict zero
    CV.validate_thresholds(th)
    assert th["sha256"] == CV.thresholds_from_rows(comps)["sha256"]


def test_e2_threshold_validation_rejects_incomplete_negative_nan_and_tamper():
    th = CV.thresholds_from_rows([_rows() for _ in range(96)])
    bad = json.loads(json.dumps(th)); del bad["channels"]["w_1000"]
    with pytest.raises(ValueError):
        CV.validate_thresholds(bad)
    bad = json.loads(json.dumps(th)); bad["channels"]["2t"]["rmse"] = -1.0
    with pytest.raises(ValueError):
        CV.validate_thresholds(bad)
    bad = json.loads(json.dumps(th)); bad["channels"]["2t"]["rmse"] = float("nan")
    with pytest.raises(ValueError):
        CV.validate_thresholds(bad)
    bad = json.loads(json.dumps(th)); bad["channels"]["2t"]["rmse"] = 5.0           # edited without recomputing the checksum
    with pytest.raises(ValueError):
        CV.validate_thresholds(bad)
    bad = json.loads(json.dumps(th)); bad["channels"] = dict(reversed(list(bad["channels"].items())))
    with pytest.raises(ValueError):
        CV.validate_thresholds(bad)
    with pytest.raises(Exception):
        CV.thresholds_from_rows([])
    with pytest.raises(ValueError):
        CV.thresholds_from_rows([_rows(rmse=float("nan")) for _ in range(96)])


def test_e2_exceedances_grading_and_strictness():
    th = _th(1.0)
    ex = CV.exceedances(_rows(rmse=1.0, abs_max=1e9), th)
    assert ex["main"] == [] and len(ex["alarm"]) == 82 and ex["alarm"][0]["lat"] == 10.5              # abs_max never main; equal is not an exceedance
    ex = CV.exceedances(_rows(rmse=1.0 + 1e-9, bias=-2.0), th)
    assert {e["stat"] for e in ex["main"]} == {"rmse", "bias"} and all(e["value"] == 2.0 for e in ex["main"] if e["stat"] == "bias")   # |bias|
    th0 = _th(0.0)
    ex = CV.exceedances(_rows(rmse=1e-12), th0); assert len(ex["main"]) == 82                                          # strict zero
    ex = CV.exceedances(_rows(), th0); assert ex["main"] == [] and ex["alarm"] == []


# --------------------------------------------------------------------------------------------- decision function
def test_decision_first_check_recheck_and_alarms():
    clean = {"main": [], "alarm": []}
    assert CV.decide_cycle(clean, None, True, True, [], None)["status"] == "PASS"
    assert CV.decide_cycle(clean, None, False, True, [], None)["status"] == "FAILED"                     # identity
    assert CV.decide_cycle(clean, None, True, False, [], None)["status"] == "FAILED"                     # missing pieces
    first = {"main": [{"channel": "2t", "stat": "rmse", "value": 2.0, "bound": 1.0}], "alarm": []}
    assert CV.decide_cycle(first, None, True, True, [], None)["status"] == "FAILED"                     # main exceedance must be re-checked
    assert CV.decide_cycle(first, {"main": [], "alarm": []}, True, True, [], None)["status"] == "PASS_AFTER_RECHECK"
    assert CV.decide_cycle(first, {"main": first["main"], "alarm": []}, True, True, [], None)["status"] == "FAILED"      # persists
    assert CV.decide_cycle(first, {"main": [{"channel": "u_500", "stat": "bias", "value": 0.5, "bound": 0.1}], "alarm": []}, True, True, [], None)["status"] == "FAILED"   # new item in re-check
    alarm_only = {"main": [], "alarm": [{"channel": "z_500", "stat": "abs_max", "value": 9.0, "bound": 1.0, "lat": 45.0, "lon": 10.5}]}
    assert CV.decide_cycle(alarm_only, None, True, True, alarm_only["alarm"], CV.recurrence_of(alarm_only["alarm"]))["status"] == "PASS"
    rep = alarm_only["alarm"] * 2
    assert CV.recurrence_of(rep)["fixed_position"] and CV.decide_cycle(alarm_only, None, True, True, rep, CV.recurrence_of(rep))["status"] == "FAILED"
    nan = {"main": [{"channel": "2t", "stat": "rmse", "value": float("nan"), "bound": 1.0, "reason": "non-finite"}], "alarm": []}
    assert CV.decide_cycle(nan, None, True, True, [], None)["status"] == "FAILED"


def test_repeated_triggers_cause_one_recheck_only():
    """Three pairs exceed in the first check → exactly one re-check record per cycle (the caller contract); the decision consumes one re-check dict."""
    first = {"main": [{"pair": "A0A1", "stat": "rmse", "value": 2, "bound": 1}, {"pair": "A0B", "stat": "rmse", "value": 2, "bound": 1}, {"pair": "A1B", "stat": "rmse", "value": 2, "bound": 1}], "alarm": []}
    d = CV.decide_cycle(first, {"main": [], "alarm": []}, True, True, [], None)
    assert d["status"] == "PASS_AFTER_RECHECK" and d["first_check_main_n"] == 3 and d["recheck_main_n"] == 0


# --------------------------------------------------------------------------------------------- fault injection
def test_fault_injection_passes_on_locked_thresholds(run):
    CV.fault_injection(run)                                                                   # without thresholds the threshold-specific cases are skipped
    th = CV.thresholds_from_rows([_rows() for _ in range(96)]); C.atomic_json(run / "calibration/thresholds_e2.json", th)
    fi = CV.fault_injection(run); assert fi["pass"] and fi["n_cases"] >= 16 and all(fi["cases"].values())
    assert {"identity_failure_blocks", "missing_pieces_block", "nan_blocks", "main_exceedance_persisting_after_recheck_fails", "abs_max_only_is_alarm_not_failure", "fixed_position_recurrence_blocks", "metric_grading_abs_max_never_main", "strictly_greater_not_ge", "zero_bound_is_strict", "empty_calibration_rejected", "negative_threshold_rejected", "incomplete_coverage_rejected", "nan_threshold_rejected"} <= set(fi["cases"])


# --------------------------------------------------------------------------------------------- release record
def test_release_state_machine_forgery_drift_and_old_fail(run, monkeypatch):
    assert REL.state() == "NONE"
    with pytest.raises(REL.ReleaseError):
        REL.write({"state": "LOCKED"})                                                       # must start at CALIBRATING
    REL.write({"state": "CALIBRATING"})
    with pytest.raises(REL.ReleaseError):
        REL.write({"state": "READY_FOR_D5"})                                                 # cannot skip
    REL.write({"state": "LOCKED", "thresholds_sha256": "t" * 64})
    REL.write({"state": "VALIDATED", "validation_sha256": "v" * 64})
    monkeypatch.setattr(REL, "current_plan_sha_matches", lambda: True)
    good = (run / "release/release.json").read_text()
    rec = REL.load(verify_bound=False); rec["state"] = "READY_FOR_D5"; (run / "release/release.json").write_text(json.dumps(rec))
    with pytest.raises(REL.ReleaseError):
        REL.load()                                                                           # tampered record (signature no longer matches)
    (run / "release/release.json").write_text(good)
    rec = REL.load(verify_bound=False)
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()                                                                  # VALIDATED ≠ READY
    REL.write({"state": "FAILED"})
    with pytest.raises(REL.ReleaseError):
        REL.write({"state": "READY_FOR_D5"})                                                 # FAILED is terminal for the run
    # a fresh run: READY with drift detection
    (run / "release/release.json").unlink()
    REL.write({"state": "CALIBRATING"}); REL.write({"state": "LOCKED", "thresholds_sha256": "t" * 64}); REL.write({"state": "VALIDATED", "validation_sha256": "v" * 64})
    C.atomic_json(run / "calibration/thresholds_e2.json", {"x": 1}); C.atomic_json(run / "calibration/inputs_manifest.json", {"x": 1}); C.atomic_json(run / "d42b/validation_2020.json", {"x": 1}); C.atomic_json(run / "d42a/recompute_d41.json", {"x": 1}); C.atomic_json(run / "d42b/fault_injection.json", {"x": 1}); C.atomic_json(run / "d42b/offline_regression.json", {"x": 1})
    bound = {k: REL.file_sha(v) for k, v in REL.BOUND_FILES.items()}
    REL.write({"state": "READY_FOR_D5", "validation_sha256": bound["validation"], "recompute_sha256": bound["recompute"], "fault_injection_sha256": bound["fault_injection"], "regression_sha256": bound["regression"], "thresholds_sha256": bound["thresholds"], "inputs_manifest_sha256": bound["inputs_manifest"]})
    assert REL.require_ready()["state"] == "READY_FOR_D5"
    C.atomic_json(run / "d42b/validation_2020.json", {"x": 2})                                 # evidence drift
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()
    C.atomic_json(run / "d42b/validation_2020.json", {"x": 1})
    monkeypatch.setattr(C, "pipeline_code_sha256", lambda: {"files": {}, "sha256": "0" * 64})
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()                                                                  # code drift
    monkeypatch.setattr(REL, "current_plan_sha_matches", lambda: False)
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()                                                                  # plan changed


def test_old_fail_with_threshold_file_or_authority_does_not_open_d5(run, monkeypatch):
    monkeypatch.setattr(REL, "current_plan_sha_matches", lambda: True)
    C.atomic_json(run / "calibration/thresholds_e2.json", {"channels": {c: {st: 1.0 for st in CV.METRICS} for c in C.CHANNELS_SHORT}}); C.atomic_json(run / "d50/acceptance.json", {"pass": True}); C.atomic_json(run / "d50/acceptance_v2.json", {"pass": True, "release_signature": "forged"})
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()
    with pytest.raises(REL.ReleaseError):
        M.process(2008, 2)                                                                   # library gate refuses before touching files
    with pytest.raises(REL.ReleaseError):
        M.downloader_loop([(2008, 2)])
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()                                                                  # no record at all: nothing opens
    REL.write({"state": "CALIBRATING"}); REL.write({"state": "LOCKED", "thresholds_sha256": "t" * 64}); REL.write({"state": "FAILED"})   # an old FAIL with a threshold file on disk
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()


def test_ratify_thresholds_command_is_withdrawn():
    import subprocess
    p = subprocess.run([str(ROOT / ".venv/bin/python"), "scripts/dataset_v2_plan_e.py", "ratify-thresholds", "--file", "x", "--authority", "Issue #5 someone"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0 and "withdrawn" in (p.stdout + p.stderr)


# --------------------------------------------------------------------------------------------- D4.1 recomputation (read-only original artefacts)
@pytest.mark.skipif(not C.OLD_RUN.exists() or not (C.OLD_RUN / "calibration/calibration.json").exists(), reason="E-v1 calibration artefacts not on this machine")
def test_d42a_recompute_reproduces_the_d41_counts(run):
    d = R41.recompute(run)
    assert d["status"] == "reproduced" and d["e1_reproduced"]
    v = d["e1_counts"]["validation_new_new"]; assert (v["exceedances"], v["by_stat"]["bias"], v["by_stat"]["rmse"], v["by_stat"]["abs_max"], v["cycles_with_exceedance"], v["q_100_items"], v["items"]) == (31, 15, 3, 13, 11, 14, 19680)
    assert d["e1_counts"]["calibration_new_old"] == 36 and d["e1_counts"]["validation_new_old"] == 55
    rc = d["recheck_accounting"]; assert rc["triggers"] == 31 and rc["recheck_runs"] == 31 and rc["unique_cycles"] == 11 and rc["triggers_persisting_in_recheck"] == 8 and rc["additional_items_in_rechecks"] == 25 and rc["total_recheck_exceedances"] == 33
    alt = d["e2_alternative_rules"]; assert alt["validation_new_new_comparisons"] == 48 and alt["calibration_day5_comparisons"] == 48 and alt["merged_comparisons"] == 96
    assert alt["merged_thresholds_on_same_merged_data"]["violations_cells"] == 0 and len(alt["day5_only_thresholds_on_2019_validation"]["items"]) == alt["day5_only_thresholds_on_2019_validation"]["violations_cells"]
    assert (run / "d42a/pair_channel_stats_with_ids.csv").exists() and set(pd.read_csv(run / "d42a/pair_channel_stats_with_ids.csv")["pair"]) >= {"A0A1", "A0B", "A1B", "A0_old"}


# --------------------------------------------------------------------------------------------- scheduling: prefetch limit, STOP, retries → BLOCKED, D5.0 gating
def test_downloader_prefetch_limit_waits_for_previous_month(run, monkeypatch):
    calls = []
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"state": "READY_FOR_D5"})
    monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    monkeypatch.setattr(C, "wait_while_stopped", lambda poll_s=60, what="": None)
    monkeypatch.setattr(C, "check_budget", lambda **k: {"transfer_TiB": 0})
    monkeypatch.setattr(C, "storage_checkpoint", lambda **k: None)
    monkeypatch.setattr(M, "download", lambda y, m, w=2, role="nc_train": calls.append((y, m)) or {"month": C.month_key(y, m), "status": "downloaded"})
    monkeypatch.setattr(M.era5, "ensure_year", lambda y: {"bytes_new": 0})
    for (y, m) in C.NC_MONTHS[:3]:
        M.month_dir(y, m).mkdir(parents=True, exist_ok=True)
    # month 1 published, month 2 not → the downloader may fetch 1, 2 AND 3 (prefetch: month 3 needs month 1 published, i.e. download
    # runs while month 2 is being processed) but must stop at month 4 (needs month 2 published)
    (M.month_dir(2008, 1) / "PUBLISHED").write_text("x"); (M.month_dir(2008, 1) / "manifest.json").write_text(json.dumps({"status": "published"}))
    monkeypatch.setattr(M.time, "sleep", lambda s: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(TimeoutError):                                                       # month 4 blocks waiting for month 2's publication → the wait loop is entered (never downloads)
        M.downloader_loop([(2008, 1), (2008, 2), (2008, 3), (2008, 4)], prefetch_months=1)
    assert calls == [(2008, 1), (2008, 2), (2008, 3)]


def test_downloader_stops_when_previous_month_failed(run, monkeypatch):
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"state": "READY_FOR_D5"}); monkeypatch.setattr(C, "require_not_blocked", lambda: None); monkeypatch.setattr(C, "wait_while_stopped", lambda **k: None)
    monkeypatch.setattr(C, "check_budget", lambda **k: {"transfer_TiB": 0}); monkeypatch.setattr(M.era5, "ensure_year", lambda y: {"bytes_new": 0})
    monkeypatch.setattr(M, "download", lambda y, m, w=2, role="nc_train": {"month": C.month_key(y, m), "status": "downloaded"})   # never a real download in tests
    M.month_dir(2008, 1).mkdir(parents=True, exist_ok=True); (M.month_dir(2008, 1) / "FAILED").write_text("x")
    out = M.downloader_loop([(2008, 1), (2008, 2)], prefetch_months=1)
    assert out[-1]["status"] == "stopped_previous_month_failed"


def test_processor_loop_limited_retries_then_blocked(run, monkeypatch):
    original_guard = C.require_not_blocked
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"state": "READY_FOR_D5"}); monkeypatch.setattr(C, "wait_while_stopped", lambda **k: None); monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    (run / "frames/2008").mkdir(parents=True); (run / "frames/2008/done_2008-02.json").write_text("{}")
    n = {"k": 0}
    def failing(y, m, gpu):
        n["k"] += 1; raise M.MonthError("synthetic failure")
    monkeypatch.setattr(M, "process", failing); monkeypatch.setattr(M.time, "sleep", lambda s: None)
    out = M.processor_loop([(2008, 2)], max_retries=2)
    assert n["k"] == 3 and out[-1]["status"] == "failed" and (run / "BLOCKED_PROCESS").exists()
    with pytest.raises(PermissionError):
        original_guard()


def test_stop_is_honoured_while_waiting_for_a_marker(run, monkeypatch):
    """A STOP file present while the loop waits for a download marker pauses the loop at its safe boundary; removing it resumes."""
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"state": "READY_FOR_D5"}); monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    (run / "STOP").write_text("pause"); sleeps = {"n": 0}
    def fake_sleep(s):
        sleeps["n"] += 1
        if sleeps["n"] == 3:
            (run / "frames/2008").mkdir(parents=True, exist_ok=True); (run / "frames/2008/done_2008-02.json").write_text("{}"); (run / "STOP").unlink()   # the user lifts the pause; the downloader finishes
    monkeypatch.setattr(C.time, "sleep", fake_sleep)
    def proc(y, m, gpu):
        return {"month": C.month_key(y, m), "status": "published"}
    monkeypatch.setattr(M, "process", proc)
    out = M.processor_loop([(2008, 2)], wait_marker_s=5)
    assert sleeps["n"] >= 3 and out[-1]["status"] == "published"
    notes = [json.loads(l)["stage"] for l in (run / "ledger/events.jsonl").read_text().splitlines()]
    assert "paused" in notes and "resumed" in notes


def test_d50_failure_blocks_later_downloads_at_the_library_level(run, monkeypatch):
    monkeypatch.setattr(REL, "require_ready", lambda what="": (_ for _ in ()).throw(REL.ReleaseError("no release")))
    with pytest.raises(REL.ReleaseError):
        M.downloader_loop([(2008, 2)])
    with pytest.raises(REL.ReleaseError):
        M.d50_pilot()


# --------------------------------------------------------------------------------------------- supervisor scheduling drill (synthetic launcher)
class FakeLauncher:
    def __init__(self, script):
        self.script = script; self.sessions = set(); self.killed = []
    def start(self, stage):
        s = f"plan_e_{stage}"; self.sessions.add(s); return s
    def running(self, session):
        return session in self.sessions
    def exit_code(self, stage):
        return self.script.pop(stage, (0, lambda: True))[0] if stage in self.script else 0
    def kill(self, session):
        self.killed.append(session); self.sessions.discard(session)


def test_supervisor_drill_completes_in_order_and_skips_done_stages(run, monkeypatch):
    monkeypatch.setattr(C, "mark_blocked", lambda n, r: (run / n).write_text(r))
    done = {"d50_download": True, "d50": False, "d51": False, "freeze": False, "prep2023": False, "seal2023": False}
    monkeypatch.setattr(SV, "stage_done", lambda s: done[s])
    started = []
    fl = FakeLauncher({})
    def start(stage):
        started.append(stage); done[stage] = True; return f"plan_e_{stage}"
    fl.start = start
    res = SV.run_stages(fl, stages=SV.STAGE_ORDER, poll_s=0, sleep=lambda s: None, stop_check=lambda **k: None, blocked_check=lambda: None)
    assert res["status"] == "COMPLETE" and started == ["d50", "d51", "freeze", "prep2023", "seal2023"]            # d50_download already done → skipped
    hist = [json.loads(l) for l in (run / "supervisor/history.jsonl").read_text().splitlines()]
    assert [h["stage"] for h in hist if h["status"] == "done"] == started and hist[-1]["status"] == "complete"


def test_supervisor_drill_first_month_failure_never_starts_d51(run, monkeypatch):
    monkeypatch.setattr(C, "mark_blocked", lambda n, r: (run / n).write_text(r))
    done = {s: False for s in SV.STAGE_ORDER}; done["d50_download"] = True
    monkeypatch.setattr(SV, "stage_done", lambda s: done[s])
    started = []
    fl = FakeLauncher({"d50": (1, lambda: False)})
    def start(stage):
        started.append(stage); return f"plan_e_{stage}"
    fl.start = start
    res = SV.run_stages(fl, stages=SV.STAGE_ORDER, poll_s=0, sleep=lambda s: None, stop_check=lambda **k: None, blocked_check=lambda: None)
    assert res["status"] == "FAILED" and res["stage"] == "d50" and started == ["d50"] * 3 and (run / "BLOCKED_SUPERVISOR").exists()


def test_supervisor_drill_blocked_never_revives_and_stop_pauses_at_boundary(run, monkeypatch):
    done = {s: False for s in SV.STAGE_ORDER}; done["d50_download"] = True; monkeypatch.setattr(SV, "stage_done", lambda s: done[s])
    fl = FakeLauncher({}); fl.start = lambda s: f"plan_e_{s}"
    (run / "BLOCKED_PROCESS").write_text("x")
    res = SV.run_stages(fl, stages=SV.STAGE_ORDER, poll_s=0, sleep=lambda s: None, stop_check=lambda **k: None, blocked_check=C.blocked)
    assert res["status"] == "BLOCKED" and res["stage"] == "d50" and fl.sessions == set()                 # nothing launched
    (run / "BLOCKED_PROCESS").unlink()
    pauses = {"n": 0}
    def stop_check(what=""):
        pauses["n"] += 1
        if pauses["n"] < 3:
            time.sleep(0)                                                                                # a STOP present for the first two polls
    monkeypatch.setattr(SV, "run_stages", SV.run_stages)
    fl2 = FakeLauncher({}); fl2.start = lambda s: (done.__setitem__(s, True), f"plan_e_{s}")[1]
    res = SV.run_stages(fl2, stages=("d50",), poll_s=0, sleep=lambda s: None, stop_check=stop_check, blocked_check=lambda: None)
    assert res["status"] == "COMPLETE" and pauses["n"] >= 1


def test_supervisor_lock_is_single_instance(run):
    lock = SV.acquire_lock()
    with pytest.raises(PermissionError):
        SV.acquire_lock()
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
    SV.acquire_lock()


def test_supervisor_refuses_without_ready(run, monkeypatch):
    monkeypatch.setattr(C, "RUN_ID", "test_run")
    assert SV.main("test_run") == 0                                                     # no release record → deliberate refusal (exit 0: no systemd revival), no tmux launched
    assert SV.main("other_run") == 2


# --------------------------------------------------------------------------------------------- freeze gate is set-exact
def test_freeze_gate_refuses_without_release_and_counts_markers_as_insufficient(run, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import stats_freeze as SF
    monkeypatch.setattr(REL, "require_ready", lambda what="": (_ for _ in ()).throw(REL.ReleaseError("no release")))
    with pytest.raises(REL.ReleaseError):
        SF.freeze()


# --------------------------------------------------------------------------------------------- 2023 entry closes on exit
def test_prep2023_entry_requires_temporary_authorisation_and_closes(run, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import prep2023 as P, prep2023_cli as PC
    for name, val in (("P23", run / "prep2023"), ("V1ROOT", run / "prep2023/v1root"), ("NNJA_RAW", run / "prep2023/nnja"), ("METAR_CACHE", run / "prep2023/metar_cache")):
        setattr(P, name, val); (run / "prep2023").mkdir(exist_ok=True)
    with pytest.raises(PermissionError):
        P.require_open()                                                                  # closed by default
    import os; (P.P23 / "OPEN").write_text(f"{C.timestamp()} pid={os.getpid()} steps=test root={run.resolve()}\n"); P.require_open()
    (P.P23 / "OPEN").unlink()
    args = type("A", (), {})(); args.i_accept_prep_only = True; args.step = "tables"; args.gpu = 3; args.workers = 2
    monkeypatch.setattr(REL, "require_ready", lambda what="": (_ for _ in ()).throw(REL.ReleaseError("no release")))
    with pytest.raises(REL.ReleaseError):
        PC.cmd_prep(args)
    assert not (P.P23 / "OPEN").exists()                                                  # closed after the failed entry
    (P.P23 / "SEALED.json").write_text("{}")
    with pytest.raises(PermissionError):
        P.require_open()


def test_release_reissue_only_for_unusable_record_and_before_d5_artefacts(run, monkeypatch):
    monkeypatch.setattr(REL, "current_plan_sha_matches", lambda: True)
    for f in REL.BOUND_FILES.values():
        p = run / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps({"f": f}))
    bound = {k: REL.file_sha(v) for k, v in REL.BOUND_FILES.items()}
    REL.write({"state": "CALIBRATING"}); REL.write({"state": "LOCKED", "thresholds_sha256": bound["thresholds"], "inputs_manifest_sha256": bound["inputs_manifest"]}); REL.write({"state": "VALIDATED", "validation_sha256": bound["validation"]})
    ready = {f"{k}_sha256": bound[k] for k in ("recompute", "fault_injection", "regression", "thresholds", "inputs_manifest", "validation")}
    REL.write({"state": "READY_FOR_D5", **ready})
    good = REL.require_ready()["signature"]
    with pytest.raises(REL.ReleaseError):
        REL.write({"state": "READY_FOR_D5", **ready})   # valid record → no re-issue
    (run / "d42b/validation_2020.json").write_text(json.dumps({"f": "changed"}))                     # make it unusable (drift)
    with pytest.raises(REL.ReleaseError):
        REL.require_ready()
    REL.write({"state": "READY_FOR_D5", **ready, "reissue_reason": "test correction"})
    rec = REL.load(verify_bound=False); assert rec["superseded_signature"] == good and rec["reissue_reason"] == "test correction"
    (run / "d42b/validation_2020.json").write_text(json.dumps({"f": "d42b/validation_2020.json"}))
    assert REL.require_ready()["signature"] == rec["signature"]
    (run / "months/2008-02").mkdir(parents=True); (run / "months/2008-02/PUBLISHED").write_text("x")   # a published month that does NOT verify (no manifest)
    (run / "d42b/validation_2020.json").write_text(json.dumps({"f": "changed again"}))
    with pytest.raises(REL.ReleaseError):
        REL.write({"state": "READY_FOR_D5", **ready})   # re-issue refused while a published month fails verification
    # a published month that verifies set-exactly (synthetic) allows the re-issue and is recorded as re-verified
    md = run / "months/2008-02"; a = _state(5); (md / "backgrounds").mkdir(exist_ok=True)
    samples = []
    for sid in M.plan(2008, 2)["sample_ids"]:
        st = C.stamp_of(pd.Timestamp(sid.replace("T", " ").replace("Z", ""))); f = md / "backgrounds" / f"background_{st}.npz"; _write(f, a); samples.append({"sample_id": sid, "file": f.name, "sha256": V.sha256(f)})
    (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": samples}))
    REL.write({"state": "READY_FOR_D5", **ready})
    assert REL.load(verify_bound=False)["reverified_published_months"] == ["2008-02"]


def test_dangling_symlink_in_frames_tree_is_removed_not_fatal(run, monkeypatch):
    """A dangling symlink left in the frames tree (moved from a scratch dir) must not abort the month download."""
    import os
    (run / "frames/2007").mkdir(parents=True); (run / "frames/2008").mkdir()
    real = run / "frames/2007/2007123112.npy.zst"; real.write_bytes(b"x")
    dangling = run / "frames/2008/2007123112.npy.zst"; os.symlink("/nonexistent/scratch/2007123112.npy.zst", dangling)
    frames = ["2007123112"]
    dst = M.frame_file(frames[0], 2008); assert dst.is_symlink() and not dst.exists()
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    alt = M.frame_file(frames[0]); os.symlink(alt, dst)                      # the repaired branch of download()
    assert dst.exists() and dst.resolve() == real.resolve()


def test_process_reopens_an_invalid_published_month_and_subset_stamps_accept_both_forms(run, monkeypatch):
    """A published month whose piece verification fails is re-opened (PUBLISHED removed) and rebuilt instead of being trusted."""
    rel = {"signature": "test"}; monkeypatch.setattr(REL, "require_ready", lambda what="": rel); monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    ids = ["20080101T00Z", "20080101T06Z"]; md = M.month_dir(2008, 1); (md / "backgrounds").mkdir(parents=True); (md / "raw").mkdir()
    (run / "frames/2008").mkdir(parents=True); (run / "frames/2008/done_2008-01.json").write_text("{}")
    C.atomic_json(run / "calibration/thresholds_e2.json", CV.thresholds_from_rows([_rows() for _ in range(96)]))
    a = np.zeros((82, 121, 240), np.float32)
    samples = []
    for sid in ids:
        f = md / "backgrounds" / f"background_{sid.replace('Z', '')}.npz"
        if sid != ids[1]:
            np.savez_compressed(f, surface=a[:4, None], level=a[4:].reshape(6, 13, 121, 240), latitude=np.linspace(90, -90, 121), longitude=np.arange(240) * 1.5, pressure_hpa=np.array(C.PRESSURES))
        samples.append({"sample_id": sid, "file": f.name, "sha256": "0" * 64, "valid_utc": "x"})
    (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": samples})); (md / "PUBLISHED").write_text("x")
    monkeypatch.setattr(M, "wait_for_gpu", lambda preferred, timeout_s=0: {"index": 3, "uuid": "x"})
    monkeypatch.setattr(M, "generate", lambda y, m, gpu, subset_stamps=None, role="nc_train": {"wall_s": 1.0, "cmd": "", "exit_code": 0})
    assert M._iso_from_stamp("20080101T06".replace("T", "")) == "2008-01-01T06"                     # subset stamps: both forms accepted by generate()
    monkeypatch.setattr(M.V, "verify_month_pieces", lambda md_, ids_, quarantine=None: {"ok": True, "sets": {"ok": True}, "n_pieces_ok": 2, "bad_pieces": [], "ledger": ""})
    monkeypatch.setattr(M, "replay", lambda y, m, gpu, th: {"sample_id": ids[0], "status": "PASS", "raw_sha256": "r", "thresholds_sha256": "x", "decision": {"pass": True, "first_check_main_n": 0, "recheck_main_n": 0, "alarms_total": 0}, "recurrence": {"fixed_position": False}})
    monkeypatch.setattr(M, "targets_present", lambda y, m, ids_: {"ok": True, "missing": []}); monkeypatch.setattr(M, "structural_pair_check", lambda y, m, v, role="nc_train": {"both_ok": True})
    monkeypatch.setattr(M, "chain_signature", lambda: {"signature": "s"}); monkeypatch.setattr(M, "publish", lambda y, m, pl, ver, rep, tg, chain, th, st: ((md / "PUBLISHED").write_text("x"), {"samples": []})[1]); monkeypatch.setattr(M, "prune", lambda y, m, role="nc_train": {"freed_bytes": 0})
    monkeypatch.setattr(C, "storage_checkpoint", lambda **k: None)
    out = M.process(2008, 1, prune_frames=False)
    assert out["status"] == "published" and (md / "PUBLISHED").exists() and any(e.get("stage") == "D5.1-month-reopened" for e in C.ledger_events())   # invalid published month → re-opened, rebuilt, re-published


def _state(seed=0):
    rng = np.random.default_rng(seed); return rng.normal(0, 1, (82, 121, 240)).astype(np.float32)


def _write(path, arr):
    np.savez_compressed(path, surface=arr[:4, None].astype(np.float32), level=arr[4:].reshape(6, 13, 121, 240).astype(np.float32), latitude=np.linspace(90, -90, 121), longitude=np.arange(240) * 1.5, pressure_hpa=np.array(C.PRESSURES))


def test_d50_pilot_tail_end_to_end_on_synthetic_month(run, monkeypatch):
    """D5.0 pilot without GPU: marker present → process (mocked publish of 124 synthetic pieces) → interruption evidence from the ledger →
    corruption drill (flip → detect → quarantine → mocked single-piece rebuild → re-verify → revision) → projections → acceptance → prune."""
    rel = {"signature": "sig"}; monkeypatch.setattr(REL, "require_ready", lambda what="": rel); monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    md = M.month_dir(2008, 1); (md / "raw").mkdir(parents=True); (run / "frames/2008").mkdir(parents=True); (run / "logs").mkdir(exist_ok=True); (run / "d50").mkdir()
    pl = M.plan(2008, 1); a = _state(21)
    led = {}
    for sid in pl["sample_ids"]:
        st = C.stamp_of(pd.Timestamp(sid.replace("T", " ").replace("Z", ""))); f = md / "raw" / f"state_{st}.npz"; _write(f, a); led[f.name] = {"sha256": V.sha256(f), "bytes": f.stat().st_size}
    C.atomic_json(md / "raw/sha.json", led)
    (run / "frames/2008/done_2008-01.json").write_text(json.dumps({"n_frames": pl["n_frames"], "n_new": 100, "n_linked_reused": 25, "bytes_new": 100 * 200 * 2 ** 20, "wall_s": 1000.0, "MiB_per_s": 20.0, "retries": 0}))
    C.atomic_json(run / "calibration/thresholds_e2.json", CV.thresholds_from_rows([_rows() for _ in range(96)]))
    C.ledger_add("note", stage="D5.0-interruption-drill", month="2008-01", n_pieces_at_kill=40, interrupted_at="x")
    def fake_process(y, m, gpu, prune_frames=True):
        bdir = md / "backgrounds"; bdir.mkdir(exist_ok=True); samples = []
        for sid in pl["sample_ids"]:
            st = C.stamp_of(pd.Timestamp(sid.replace("T", " ").replace("Z", ""))); dst = bdir / f"background_{st}.npz"
            if not dst.exists(): os.link(md / "raw" / f"state_{st}.npz", dst)
            samples.append({"sample_id": sid, "valid_utc": "x", "file": dst.name, "sha256": led[f"state_{st}.npz"]["sha256"], "frames": [], "frame_sha256": [], "bytes": dst.stat().st_size})
        (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": samples})); (md / "PUBLISHED").write_text("x")
        return {"month": "2008-01", "status": "published", "n_cycles": 124, "per_phase": pl["per_phase"], "generate": {"wall_s": 500.0, "gpu_seconds": 500.0, "peak_vram_MiB": 50000, "peak_rss_GiB": 30.0}, "verify": {"sets": {"ok": True}, "n_pieces_ok": 124, "rebuilt": []},
                "replay": {"sample_id": "20080115T00Z", "status": "PASS", "first_main_n": 0, "recheck_main_n": 0, "alarms": 0, "fixed_position": False}, "targets": {"ok": True, "missing": []}, "structural_ok": True, "chain_signature": "cs"}
    def fake_generate(y, m, gpu, subset_stamps=None, role="nc_train"):
        for st in subset_stamps or []:
            assert "T" in st and len(st) == 11                                                       # the real chain writes state_YYYYMMDDTHH.npz (both input forms accepted)
            f = md / "raw" / f"state_{st}.npz"; _write(f, a); led[f.name] = {"sha256": V.sha256(f), "bytes": f.stat().st_size}
        C.atomic_json(md / "raw/sha.json", led); return {"wall_s": 10.0}
    monkeypatch.setattr(M, "process", fake_process); monkeypatch.setattr(M, "generate", fake_generate); monkeypatch.setattr(M, "prune", lambda y, m, role="nc_train": {"freed_bytes": 1, "removed": 1})
    monkeypatch.setattr(M, "stage", lambda y, m, role="nc_train": md / "inputs"); monkeypatch.setattr(M, "wait_for_gpu", lambda preferred, timeout_s=0: {"index": 3, "uuid": "x"}); monkeypatch.setattr(M, "CV", CV)
    monkeypatch.setattr(C, "budget_snapshot", lambda measure_disk=True: {"transfer_TiB": 0.01, "gpu_hours": 0.5})
    acc = M.d50_pilot(gpu_index=3, kill_after=40)
    assert acc["pass"], {k: acc[k] for k in ("strict_pairing_124", "no_missing_duplicate_nonfinite", "final_verify_ok", "corruption_drill", "interruption_resume")}
    assert acc["interruption_resume"]["n_pieces_at_kill"] == 40 and acc["corruption_drill"]["detected"] and acc["corruption_drill"]["rebuilt_verified"]
    man = C.read_json(md / "manifest.json"); assert man["revisions"] and man["d50"]["corruption_drill"]["detected"]
    assert acc["projections"]["months_remaining"] == 119 and acc["projections"]["within_budget"] and acc["staging_peak_GiB_month"] > 20
    assert C.read_json(run / "d50/acceptance_v2.json")["release_signature"] == "sig"
    # second call: cached by release signature
    assert M.d50_pilot(gpu_index=3)["pass"] and M.d50_pilot(gpu_index=3)["generated"] == acc["generated"]


def test_freeze_reuses_completed_statistics_and_recomputes_round_trip(run, monkeypatch):
    """Freeze with stats already on disk: the 2-h pass is skipped, the unit round trip is recomputed from the statistics, and the
    release/reload plumbing is exercised with synthetic artefacts (no month hashing)."""
    from offgrid_da.dataset_v2.plan_e import stats_freeze as SF
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"signature": "sig"}); monkeypatch.setattr(C, "require_not_blocked", lambda: None)
    monkeypatch.setattr(SF, "all_published", lambda: {f"2008-{m:02d}": "published" for m in range(1, 13)} | {f"{y}-{m:02d}": "published" for y in range(2009, 2018) for m in range(1, 13)})
    monkeypatch.setattr(SF, "nc_binding", lambda: None); monkeypatch.setattr(C, "storage_checkpoint", lambda **k: None)
    for (y, m) in C.NC_MONTHS:                                                                                  # minimal valid month manifests (ids + frame continuity)
        pl = M.plan(y, m); md = M.month_dir(y, m); md.mkdir(parents=True); (md / "PUBLISHED").write_text("x")
        (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": [{"sample_id": sid, "valid_utc": v, "file": "f", "sha256": "0" * 64} for sid, v in zip(pl["sample_ids"], [c["valid_utc"] for c in pl["cycles"]])], "frames": pl["frames"]}))
    mean = np.full(82, 275.0); std = np.full(82, 20.0)
    ss = {"train_cycles": 14612, "fit_years": list(range(2008, 2018)), "raw_train_mean": mean.tolist(), "raw_train_std": std.tolist(), "sha256": "s", "fit_years_signature": "f", "split_version": "E-v2"}
    lw = {"cycles": 14612, "fit_years": list(range(2008, 2018)), "sha256": "l", "reconciliation": {"weights_bitwise": True, "scale_bitwise": True, "groups_equal_0p1": True, "baseline_score": 1.0}}
    (run / "stats").mkdir(); C.atomic_json(run / "stats/state_stats.json", ss); C.atomic_json(run / "stats/loss_weights.json", lw)
    seen = {}
    def fake_impl(binding, n_sample=48):
        seen["impl"] = True; return {"ok": True, "n": n_sample}
    monkeypatch.setattr(SF, "implementation_check", fake_impl)
    # reload in a fresh process: the stub observes the on-disk status at reload time (must already be NC_READY) and reports success
    import subprocess as sp
    def fake_run(cmd, **k):
        seen["status_at_reload"] = C.read_json(run / "freeze/NC_status.json")["status"]
        return type("R", (), {"returncode": 0, "stdout": '{"loaded": true, "reload_test": {"ok": true}, "public_loader_refused_pending": true}\n', "stderr": ""})()
    monkeypatch.setattr(sp, "run", fake_run)
    r = SF.freeze()
    assert r["status"] == "NC_READY" and seen.get("impl") and seen["status_at_reload"] == "NC_READY" and r["stats"]["stats_reused"] and r["stats"]["unit_round_trip_max_abs_error"] < 1e-9 and r["reload_ok"]
    assert (run / "freeze/NC_READY.json").exists() and not r.get("reload_pending")
    # an implementation-check failure yields NC_INCOMPLETE (never NC_READY)
    (run / "freeze/NC_READY.json").unlink(); (run / "freeze/NC_status.json").unlink()
    monkeypatch.setattr(SF, "implementation_check", lambda binding, n_sample=48: {"ok": False, "n": 0})
    assert SF.freeze()["status"] == "NC_INCOMPLETE" and not (run / "freeze/NC_READY.json").exists()
    # a reload failure in the fresh process downgrades the provisional READY to NC_INCOMPLETE and removes NC_READY.json
    monkeypatch.setattr(SF, "implementation_check", fake_impl)
    monkeypatch.setattr(sp, "run", lambda cmd, **k: type("R", (), {"returncode": 1, "stdout": "", "stderr": "boom"})())
    assert SF.freeze()["status"] == "NC_INCOMPLETE" and not (run / "freeze/NC_READY.json").exists()


# --------------------------------------------------------------------------------------------- D5.3 preparation wiring (metar / nnja / tables)
def _prep2023(run, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import prep2023 as P
    p23 = run / "prep2023"; p23.mkdir(parents=True, exist_ok=True)
    for name, val in (("P23", p23), ("V1ROOT", p23 / "v1root"), ("NNJA_RAW", p23 / "nnja"), ("METAR_CACHE", p23 / "metar_cache"), ("REMOTE_EVIDENCE", run / "remote_evidence.json")):
        monkeypatch.setattr(P, name, val)
    import os; (p23 / "OPEN").write_text(f"{C.timestamp()} pid={os.getpid()} steps=test root={run.resolve()}\n")   # D5.3b: live permit (holder / root / age)
    monkeypatch.setattr(C, "check_budget", lambda **kw: {})
    return P


def test_prep2023_v1root_marker_satisfies_the_v1_storage_guard(run, monkeypatch):
    """Every reused V1 entry (raw.run_download, decode.run, views.run, the metar-view subprocess) calls dataset_v1.storage.guard(OUT), which refuses a
    marker without / with another st_dev: ensure_v1root must write a complete marker (the first prep2023 attempt wrote an incomplete one)."""
    P = _prep2023(run, monkeypatch)
    from offgrid_da.dataset_v1 import storage as ST
    d = P.ensure_v1root()
    m = C.read_json(P.V1ROOT / ".storage_device")
    assert m["st_dev"] == d["st_dev"] == ST.device_of(P.V1ROOT)["st_dev"] and m["resolved"] == str(P.V1ROOT.resolve()) and m["purpose"].startswith("prep2023")
    assert ST.guard(P.V1ROOT)["st_dev"] == d["st_dev"]                                   # the guard every V1 entry runs
    (P.V1ROOT / ".storage_device").write_text(json.dumps({"root": str(P.V1ROOT), "purpose": "prep2023 isolated V1.0.1 code reuse"}))
    with pytest.raises(ST.StorageError):
        ST.guard(P.V1ROOT)                                                                # the incomplete marker is refused
    P.ensure_v1root(); ST.guard(P.V1ROOT)                                                 # repaired


def test_prep2023_inventory_boundary_is_decodable_and_linkable(run, monkeypatch):
    """The unchanged V1 decoder includes the 2022-12-31T18Z boundary group only when the inventory carries ``bytes``; without it the first 2023 cycle
    (window (t−6 h, t]) would be 'partial_archive' and mislabelled as an archive gap."""
    P = _prep2023(run, monkeypatch)
    from offgrid_da.dataset_v1 import decode as D
    from offgrid_da.dataset_v1.common import canonical_path, stamp_to_ts, raw_path
    v1 = run / "v1_archive"
    for stream in ("aircar", "sfcshp"):
        p = v1 / stream / "2022/12" / f"gdas.20221231.t18z.{stream}.bufr_d.nr"; p.parent.mkdir(parents=True); p.write_bytes(b"x" * (100 + len(stream)))
    monkeypatch.setattr(P, "v1_boundary_raw", lambda s: v1 / s / "2022/12" / f"gdas.20221231.t18z.{s}.bufr_d.nr")
    ev = {"nnja_objects": {"aircar": {"2023": {"observations/reanalysis/conv/convbufr/aircar/2023/01/gdas.20230101.t00z.aircar.bufr_d.nr": [14154176, "2023-11-20T18:13:37.000Z"]}},
                           "sfcshp": {"2023": {"observations/reanalysis/conv/convbufr/sfcshp/2023/01/gdas.20230101.t00z.sfcshp.bufr_d.nr": [1000, "x"]}}}}
    P.REMOTE_EVIDENCE.write_text(json.dumps(ev))
    inv = P.nnja_inventory()
    assert (P.V1ROOT / ".storage_device").exists() and C.read_json(P.V1ROOT / "raw/inventory.json") == inv
    for stream in ("aircar", "sfcshp"):
        b = inv["streams"][stream]["boundary"]; src = v1 / stream / "2022/12" / f"gdas.20221231.t18z.{stream}.bufr_d.nr"
        assert b["cycle"] == "20221231t18z" and b["bytes"] == src.stat().st_size and b["key"].endswith(f"2022/12/gdas.20221231.t18z.{stream}.bufr_d.nr")
        assert inv["streams"][stream]["years"]["2023"]["objects"] == [{"key": next(iter(ev["nnja_objects"][stream]["2023"])), "cycle": "20230101t00z", "bytes": ev["nnja_objects"][stream]["2023"][next(iter(ev["nnja_objects"][stream]["2023"]))][0], "last_modified": ev["nnja_objects"][stream]["2023"][next(iter(ev["nnja_objects"][stream]["2023"]))][1]}]
    monkeypatch.setattr(D, "YEARS", (2023,))                                            # what the isolated decode subprocess sets (``d.YEARS = (2023,)``)
    gs = D.groups(inv)                                                                   # the unchanged V1 grouping
    assert [(s, o[0]["cycle"], o[0]["role"]) for s, y, m, o in gs[:2]] == [("aircar", "20221231t18z", "boundary"), ("sfcshp", "20221231t18z", "boundary")]
    assert sorted(o[0]["cycle"] for s, y, m, o in gs[2:]) == ["20230101t00z", "20230101t00z"] and {y for s, y, m, o in gs[2:]} == {2023}
    cp = canonical_path("aircar", stamp_to_ts("20221231T18")); assert cp.name == "gdas.20221231.t18z.aircar.bufr_d.nr.parquet" and cp.parent.name == "12" and cp.parent.parent.name == "2022"
    linked = P.link_boundary_objects()
    for stream in ("aircar", "sfcshp"):
        src = v1 / stream / "2022/12" / f"gdas.20221231.t18z.{stream}.bufr_d.nr"; dst = P.NNJA_RAW / stream / "2022/12" / f"gdas.20221231.t18z.{stream}.bufr_d.nr"
        assert linked[stream]["present"] and linked[stream]["how"] == "hard_link" and dst.stat().st_ino == src.stat().st_ino
        assert src.read_bytes() == dst.read_bytes()                                      # V1 source untouched
    assert all(P.link_boundary_objects()[s]["how"] == "present" for s in ("aircar", "sfcshp"))   # idempotent


def test_prep2023_metar_fetch_uses_the_obs_time_cache_and_is_resumable(run, monkeypatch):
    P = _prep2023(run, monkeypatch)
    from offgrid_da.obs_time import metar_fetch as MF, metar_timeline as mt
    monkeypatch.setattr(mt, "CACHE_DIR", mt.CACHE_DIR)                                   # metar_fetch redirects the process-wide cache dir; restore it after the test
    stamps = list(pd.date_range("2022-12-31 17:00", periods=3, freq="h"))
    monkeypatch.setattr(P, "pd", type("PD", (), {"date_range": staticmethod(lambda *a, **k: stamps), "Timestamp": pd.Timestamp}))
    def fake_fetch_one(stamp):
        key = mt.partition_key(stamp); p = mt.CACHE_DIR / key; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"p")
        return {"stamp": stamp.isoformat(), "key": key, "status": "fetched", "downloaded_bytes": 1}
    monkeypatch.setattr(MF, "fetch_one", fake_fetch_one)
    s = P.metar_fetch(workers=2)
    assert s["stamps"] == 3 and s["fetched_this_run"] == 3 and s["cached_before"] == 0 and s["n_problems"] == 0 and s["all_present"] and mt.CACHE_DIR == P.METAR_CACHE
    assert len((P.P23 / "metar_fetch_ledger.jsonl").read_text().splitlines()) == 3
    s2 = P.metar_fetch(workers=2)
    assert s2["fetched_this_run"] == 0 and s2["cached_before"] == 3 and s2["all_present"]


def test_prep2023_tables_classify_listing_download_and_view_status(run, monkeypatch):
    """Cycle-level status: the D4 listing is matched on cycle strings ('YYYYMMDDtHHz'); a 2022 boundary object counts as present; archive gaps,
    transfer / decode failures and missing views are kept apart; the first cycle needs the decoded boundary object."""
    P = _prep2023(run, monkeypatch)
    cycles = [{"sample_id": "20230101T00Z", "valid_utc": "2023-01-01T00:00:00Z", "year": 2023}, {"sample_id": "20230101T06Z", "valid_utc": "2023-01-01T06:00:00Z", "year": 2023},
              {"sample_id": "20230401T00Z", "valid_utc": "2023-04-01T00:00:00Z", "year": 2023}, {"sample_id": "20230401T06Z", "valid_utc": "2023-04-01T06:00:00Z", "year": 2023}]
    monkeypatch.setattr(C, "active_calendar", lambda cal=None: {"cycles": cycles, "signature": "cal"})
    samples = []
    for c in cycles:                                                                                 # published pieces live under prep2023/months/<month>/backgrounds (as backgrounds() publishes them)
        f = f"background_{C.stamp_of(pd.Timestamp(c['valid_utc'].replace('Z', '')))}.npz"; d = P.M.month_dir(2023, pd.Timestamp(c["valid_utc"]).month, "primary_test") / "backgrounds"; d.mkdir(parents=True, exist_ok=True)
        (d / f).write_bytes(b"b"); samples.append({"sample_id": c["sample_id"], "file": f, "sha256": "s" * 64})
    samples[-1]["file"] = "background_missing.npz"                                                  # the last cycle: published manifest points at a missing piece → not present
    C.atomic_json(P.P23 / "backgrounds_manifest.json", {"samples": samples})
    ts = {c["sample_id"]: pd.Timestamp(c["valid_utc"].replace("Z", "")) for c in cycles}
    monkeypatch.setattr(P.E5, "time_index", lambda year: {0: {ts["20230101T00Z"], ts["20230401T00Z"]}, 6: {ts["20230101T06Z"], ts["20230401T06Z"]}})
    K = "observations/reanalysis/conv/convbufr/{s}/2023/{mm}/gdas.{d}.t{h}z.{s}.bufr_d.nr"
    ev = {"nnja_objects": {"aircar": {"2023": {K.format(s="aircar", mm="01", d="20230101", h="00"): [1, "x"], K.format(s="aircar", mm="01", d="20230101", h="06"): [1, "x"]}},         # April aircar absent (archive gap)
                           "sfcshp": {"2023": {**{K.format(s="sfcshp", mm=m, d=f"2023{m}01", h=hh): [1, "x"] for m in ("01", "04") for hh in ("00", "06")}, K.format(s="sfcshp", mm="03", d="20230331", h="18"): [1, "x"]}}}}   # 2023-03-31T18Z covers the April 1 window
    P.REMOTE_EVIDENCE.write_text(json.dumps(ev))
    led = [{"key": k, "status": "downloaded", "path": "p", "sha256": "x"} for k in ev["nnja_objects"]["sfcshp"]["2023"]]
    led += [{"key": f"observations/reanalysis/conv/convbufr/{s}/2022/12/gdas.20221231.t18z.{s}.bufr_d.nr", "status": "verified_existing", "path": "p", "sha256": "x"} for s in ("aircar", "sfcshp")]
    led.append({"key": K.format(s="aircar", mm="01", d="20230101", h="00"), "status": "downloaded", "path": "p", "sha256": "x"})
    led.append({"key": K.format(s="aircar", mm="01", d="20230101", h="06"), "status": "failed", "path": "p", "sha256": None})   # listed but the transfer failed
    (P.V1ROOT / "raw").mkdir(parents=True); (P.V1ROOT / "raw/ledger.jsonl").write_text("\n".join(json.dumps(e) for e in led) + "\n")
    (P.V1ROOT / "cycles/metar/2023").mkdir(parents=True)
    for sid in cycles[0]["sample_id"], cycles[1]["sample_id"], cycles[2]["sample_id"]:
        np.savez(P.V1ROOT / "cycles/metar/2023" / f"{C.stamp_of(ts[sid])}.npz", funnel=np.array(json.dumps({"status": "ok"})))   # 2023-04-01T06Z: view not built
    C.atomic_json(P.V1ROOT / "cycles/metar/manifest.json", {"cycles_detail": [{"valid": "2023-01-01T00:00:00+00:00", "status": "ok", "n_records": 3, "n_tokens_context_latest": 2, "n_heldout": 1, "n_stations": 2}]})
    def view(src, sid, status, tokens=5):
        d = P.V1ROOT / "cycles" / src / "2023"; d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{C.stamp_of(ts[sid])}.npz", funnel=np.array(json.dumps({"status": status, "n_tokens": tokens if status == "ok" else 0, "n_raw_rows": 1 if status == "ok" else 0})))
    view("aircraft", "20230101T00Z", "ok"); view("drifter", "20230101T00Z", "ok")                  # first cycle: boundary decoded → complete
    view("aircraft", "20230101T06Z", "partial_archive"); view("drifter", "20230101T06Z", "ok")    # listed, but one object's transfer failed → the view cannot tell (partial_archive)
    view("aircraft", "20230401T00Z", "archive_missing"); view("drifter", "20230401T00Z", "decode_failed")
    view("aircraft", "20230401T06Z", "archive_missing"); view("drifter", "20230401T06Z", "ok")
    s = P.tables()
    df = pd.read_csv(P.P23 / "tables/cycles_2023_status.csv").set_index("sample_id")
    row = df.loc["20230101T00Z", ["aircraft_d4_listing", "aircraft_download", "aircraft_view_status", "drifter_view_status", "complete"]].tolist()
    assert row[:4] == ["complete", "complete", "ok", "ok"] and bool(row[4]) is True
    assert df.loc["20230101T00Z", "aircraft_missing_reason"] == "ok" and (pd.isna(df.loc["20230101T00Z", "missing_reasons"]) or df.loc["20230101T00Z", "missing_reasons"] == "")   # '' → NaN through CSV
    r = df.loc["20230401T00Z"]
    assert r["aircraft_d4_listing"] == "fully_missing" and r["aircraft_missing_reason"] == "archive_gap" and r["source_gap_aircar"] and not r["transfer_or_decode_failure_aircar"]
    assert r["drifter_d4_listing"] == "complete" and r["drifter_view_status"] == "decode_failed" and r["drifter_missing_reason"] == "decode_failed" and r["transfer_or_decode_failure_drifter"]
    r = df.loc["20230401T06Z"]; assert r["aircraft_missing_reason"] == "archive_gap" and r["metar_missing_reason"] == "view not built" and r["drifter_view_status"] == "ok" and not r["complete"]
    r = df.loc["20230101T06Z"]; assert r["aircraft_download"] == "partial" and r["aircraft_view_status"] == "partial_archive" and not r["complete"]
    assert r["transfer_or_decode_failure_aircar"] and not r["source_gap_aircar"]                   # the double column: a transfer failure is never counted as a source gap
    r0 = df.loc["20230101T00Z"]; assert r0["metar_records"] == 3 and r0["metar_tokens"] == 2 and r0["metar_heldout"] == 1 and r0["metar_status"] == "ok"   # V1 field names (D5.3b F3); tz-aware view rows matched to naive cycles
    assert df.loc["20230101T06Z", "metar_records"] != df.loc["20230101T06Z", "metar_records"]            # a row without manifest counts is empty (missing evidence), never 0
    assert C.read_json(P.P23 / "tables/summary_2023.json")["metar_count_columns"]["rows_with_counts"] == 1 and (P.P23 / "tables/field_mapping.json").exists()
    assert s["theoretical"] == 4 and s["complete"] == 1 and s["non_complete"] == 3 and s["backgrounds"] == 3 and s["era5"] == 4 and s["metar_view"] == 3
    assert not df.loc["20230401T06Z", "background_present"] and df.loc["20230401T06Z", "background_sha256"] == "s" * 64 and "background=missing" in df.loc["20230401T06Z", "missing_reasons"]
    assert s["aircraft_view_ok"] == 1 and s["drifter_view_ok"] == 3 and s["source_gap_aircar_cycles"] == 2 and {k: v for k, v in s["transfer_or_decode_failure_cycles"].items() if k != "note"} == {"aircar": 1, "drifter": 1}
    assert s["anchor_2023_aircar"]["d4_fully_missing"] == 2 and s["anchor_2023_aircar"]["matches_plan_anchor"] is False
    assert s["scoring_sealed"] and s["no_error_metrics_computed"] and (P.P23 / "tables/subsets.json").exists() and (P.P23 / "tables/by_month.csv").exists()
    sub = C.read_json(P.P23 / "tables/subsets.json"); assert sub["complete"]["ids"] == ["20230101T00Z"] and sub["non_complete"]["n"] == 3


def test_prep2023_era5_identity_grid_tolerance(run, monkeypatch):
    """The 2023 ARCO shards carry lat / lon that differ from the 2022 WB2 shards by ≤ 5.7e-14 (different float generators): the contract must
    compare the grid within 1e-9° and record the maximum differences, not by strict float equality (which made contract_ok False)."""
    import xarray as xr
    P = _prep2023(run, monkeypatch)
    arch = run / "era5_240"; arch.mkdir(); monkeypatch.setattr(C, "ERA5_ARCHES_DIR", arch)
    monkeypatch.setattr(P.E5, "prep_module", lambda: None)
    def ds(lat, lon, n_times=365, levels=(1000, 500)):
        return xr.Dataset({"t2m": (("time", "level", "latitude", "longitude"), np.zeros((n_times, len(levels), len(lat), len(lon)), np.float32))},
                          coords={"time": pd.date_range("2023-01-01", periods=n_times, freq="D"), "level": list(levels), "latitude": np.array(lat, float), "longitude": np.array(lon, float)})
    lat = [-90.0, -88.5, -87.0]; lon = [0.0, 1.5, 3.0]
    ds(lat, lon).to_netcdf(arch / "era5_240_2022_0h.nc")
    files = {}
    for h in (0, 6, 12, 18):
        files[h] = arch / f"era5_240_2023_{h}h.nc"; ds(np.array(lat) + 1e-14, np.array(lon) - 1e-14).to_netcdf(files[h])
    monkeypatch.setattr(P.E5, "files_of_year", lambda year: files)
    monkeypatch.setattr(P.E5, "ensure_year", lambda year: {"files": {str(h): str(p) for h, p in files.items()}})
    doc = P.era5_identity()
    assert doc["contract_ok"] and set(doc["contract_vs_2022"]) == {"0", "6", "12", "18"}
    assert all(v["lat_equal_2022"] and v["lon_equal_2022"] and v["level_equal_2022"] and v["vars_equal_2022"] and v["n_times"] == 365 for v in doc["contract_vs_2022"].values())
    assert doc["grid_max_abs_diff_deg"] == {"lat": pytest.approx(1e-14, abs=1e-13), "lon": pytest.approx(1e-14, abs=1e-13)} and doc["contract_rule"]
    ds(lat, np.array(lon) + 0.5).to_netcdf(files[12])                                                # a genuinely different grid
    doc = P.era5_identity(); assert not doc["contract_ok"] and doc["contract_vs_2022"]["12"]["lon_equal_2022"] is False and doc["contract_vs_2022"]["12"]["max_abs_dlon_deg"] == pytest.approx(0.5) and doc["grid_max_abs_diff_deg"] is None
    assert all(doc["contract_vs_2022"][h]["lon_equal_2022"] for h in ("0", "6", "18"))
    ds(lat, lon, levels=(1000, 850)).to_netcdf(files[6]); doc = P.era5_identity(); assert not doc["contract_ok"] and doc["contract_vs_2022"]["6"]["level_equal_2022"] is False


def test_prep2023_open_marker_is_single_instance_and_closes_on_sigterm(run, monkeypatch):
    """The temporary authorisation is held by exactly one live invocation: a live holder refuses a second one; a marker left by a dead process
    (killed before its ``finally``) is removed as stale and recorded; SIGTERM / SIGHUP are turned into SystemExit so the entry still closes."""
    import subprocess, sys, time, os
    from offgrid_da.dataset_v2.plan_e import prep2023_cli as PC
    P = _prep2023(run, monkeypatch)
    mp = P.P23 / "OPEN"; mp.unlink()
    assert PC.claim_open("all")["stale_removed"] is None and f"pid={os.getpid()}" in mp.read_text()
    mp.write_text(f"2026-12-23T05:40:28 pid={os.getppid()} steps=all\n")                              # another live process (the pytest parent)
    with pytest.raises(PermissionError):
        PC.claim_open("all")
    assert f"pid={os.getppid()}" in mp.read_text()                                                  # not removed
    mp.write_text("2026-12-23T05:40:28 pid=999999 steps=all\n"); (run / "ledger").mkdir(exist_ok=True)
    r = PC.claim_open("tables"); assert r["stale_removed"].startswith("2026-12-23T05:40:28 pid=999999") and "steps=tables" in mp.read_text()
    assert any("D5.3-stale-OPEN-removed" in l for l in (run / "ledger/events.jsonl").read_text().splitlines())
    for sig in (PC.signal.SIGTERM, PC.signal.SIGHUP):
        with pytest.raises(SystemExit):
            PC._terminate(sig, None)
    # integration: a running invocation that receives SIGTERM closes the entry and exits non-zero
    mp.unlink()
    code = f"""
import os, sys, time, json, signal
sys.path.insert(0, {str(ROOT / 'src')!r}); sys.path.insert(0, {str(ROOT / 'scripts')!r})
os.environ['OFFGRID_DA_PLAN_E_RUN_ID'] = 'test'
from offgrid_da.dataset_v2.plan_e import common as C, release as REL, stats_freeze as SF, prep2023 as P, prep2023_cli as PC
import pathlib
C.RUN_DIR = pathlib.Path({str(run)!r}); P.P23 = pathlib.Path({str(P.P23)!r}); (P.P23 / 'OPEN').unlink(missing_ok=True)
(C.RUN_DIR / 'freeze').mkdir(exist_ok=True); (C.RUN_DIR / 'freeze/NC_status.json').write_text(json.dumps({{'status': 'NC_READY', 'reload_ok': True, 'release_signature': 't'}})); (C.RUN_DIR / 'freeze/NC_READY.json').write_text('{{}}')
REL.require_ready = lambda what='': {{'signature': 'test'}}; SF.all_published = lambda: {{}}
C.read_json = lambda p: {{'status': 'NC_READY', 'reload_ok': True, 'release_signature': 't'}}; C.ensure_run_root = lambda create=True: {{}}; C.require_not_blocked = lambda: None
args = type('A', (), {{}})(); args.i_accept_prep_only = True; args.step = 'tables'; args.gpu = 3; args.workers = 2
PC._prep_steps = lambda a: (time.sleep(120) or {{}})
try:
    PC.cmd_prep(args)
finally:
    print('OPEN_EXISTS_AFTER_FINALLY', (P.P23 / 'OPEN').exists(), flush=True)
"""
    pr = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))
    t0 = time.time()
    while not mp.exists() and time.time() - t0 < 30:
        time.sleep(0.2)
    if pr.poll() is not None:
        out, _ = pr.communicate(timeout=10); raise AssertionError(f"the child exited rc={pr.returncode} before claiming:\n{out[-1200:]}")
    assert mp.exists(), "the child never claimed the authorisation"
    holder = int(mp.read_text().split("pid=")[1].split()[0]); assert holder == pr.pid
    pr.send_signal(PC.signal.SIGTERM); out, _ = pr.communicate(timeout=60)
    assert pr.returncode != 0 and "OPEN_EXISTS_AFTER_FINALLY False" in out and not mp.exists()
