"""D5.3b pre-registration (metadata-only seal closeout): baseline SHAs, access scope, expected findings, acceptance, resource caps.
Writes <run>/closeout_d53b/<run_id>/preregistration.json (+ small copy under docs/experiment_logs/dataset_v2_plan_e_tables/d53b/)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.dataset_v2.plan_e import common as C, prep2023 as P, release as REL  # noqa: E402

CO = C.RUN_DIR / "closeout_d53b" / C.RUN_ID
CO.mkdir(parents=True, exist_ok=True)
r = REL.require_ready(); nc = C.read_json(C.RUN_DIR / "freeze/NC_status.json")
plan_path = "docs/DATASET_V2_PLAN_E_D53B_CLOSEOUT.md"
plan_sha = subprocess.run(["git", "log", "-1", "--format=%H", "--", plan_path], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
doc_sha = hashlib.sha256((ROOT / plan_path).read_bytes()).hexdigest()
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
prereg = {
    "experiment_id": "dataset_v2_cplus", "stage": "D5.3b (seal closeout, metadata-only)", "run_id": C.RUN_ID, "registered_at": C.timestamp(), "registered_by": "server agent",
    "plan": {"path": plan_path, "commit": plan_sha, "document_sha256": doc_sha, "stages": ["D5.3b-A", "D5.3b-B", "D5.3b-C", "D5.3b-D"],
             "baseline_main": "4d374e121bd9570fb4442d0d0dd5617aa5ba7564", "synced_to": head},
    "frozen_inputs": {
        "release_signature": r["signature"], "run_code_sha256": r["run_code_sha256"],
        "NC_status_sha256": C.sha256_file(C.RUN_DIR / "freeze/NC_status.json"), "NC_status_status": nc["status"], "NC_release_signature_at_freeze": nc["release_signature"],
        "SEALED_sha256": C.sha256_file(P.P23 / "SEALED.json"), "SEALED_sealed_at": C.read_json(P.P23 / "SEALED.json")["sealed_at"],
        "SEALED_superseded_1_sha256": C.sha256_file(P.P23 / "SEALED_superseded_1_20261223T172049.json"),
        "thresholds_e2_sha256": r["thresholds_sha256"], "validation_sha256": r["validation_sha256"], "recompute_sha256": r["recompute_sha256"], "fault_injection_sha256": r["fault_injection_sha256"],
        "rule": "all read-only; never deleted, overwritten or re-issued; the original SEALED.json stays the closing guard throughout"},
    "access_scope": {
        "allowed": ["read existing JSON / CSV / manifest / log files of the run root (structure, calendar, counts, SHA, paths, source status)",
                    "stat() of artefact paths and reconciliation against manifests",
                    "synthetic fixtures under /tmp/opencode or the closeout dir (free read/write)",
                    "the existing 120-month NC re-verification required by the E-v2 re-issue rule (signature + structure only; no new error / statistic)"],
        "forbidden": ["opening / decoding / re-hashing any 2023 NPZ, NetCDF, parquet or BUFR artefact",
                      "regenerating backgrounds, observation views, innovations or any model output",
                      "external scientific downloads", "AIFS / GPU inference, training, scoring, D6",
                      "removing SEALED.json, creating OPEN, running the prep2023 automatic chain", "2024-2025 access"]},
    "samples": {"cycles_2023_metadata": 1460, "phases": [0, 6, 12, 18], "per_phase": 365, "nc_months_reverified_on_reissue": 120, "nc_cycles": 14612},
    "expected_findings_to_reproduce_on_old_code": {
        "F1": "Binding('prep2023') with SEALED present: era5 / metar_view / aircraft_view / drifter_view for 2023 IDs resolve and open_numeric calls the opener (no permission gate); background fails with PathError only because the canonical directory is wrong",
        "F2": "prep2023.seal() / cmd_seal accept a summary with complete=0 or missing tables and write a certificate",
        "F3": "tables() leaves metar_records / metar_tokens / metar_heldout empty (manifest fields are n_records / n_tokens_context_latest / n_heldout)",
        "F4": "load_nc_stats accepts an NC_status with reload_pending=true / reload_ok=null"},
    "acceptance_after_fix": [
        "permission refusal before path / IO for every legal 2023 kind under SEALED, no OPEN, expired OPEN, dead holder, foreign root; opener calls = 0 (spy openers)",
        "synthetic unsealed + authorised preparation state binds the real monthly directory and manifests",
        "metadata purpose grants no numeric read",
        "NC loader: terminal-only (pending / reload_ok false / sha mismatch / year scope refused; 2008-2017 positive)",
        "seal transaction: hard failures (complete=0, wrong summary, missing table, wrong SHA, duplicate ID, OPEN present, wrong root, predecessor mismatch, interrupted publish) produce no valid successor; idempotent re-run",
        "METAR three columns 1460/1460 filled from the existing manifest, join 1:1, n_heldout <= n_records",
        "offline regression 0 failed; READY re-issued per the E-v2 rules with 120 months re-verified; numeric evidence SHAs unchanged"],
    "resources": {"gpu": "<= 0.5 GPU-h, one GPU (physical 2 or 3) only, only if idle, pinned by CUDA_VISIBLE_DEVICES index/UUID; CPU-only otherwise",
                  "hdd_new": "<= 1 GiB (logs / fixtures / metadata; no raw copies)", "nvme": 0, "cpu_workers": "<= 4", "heavy_io_paths": 1, "MemoryHigh": "<= 48 GiB",
                  "long_jobs": "tmux with a unique lock and STOP awareness", "max_failures_per_stage": 3, "ledger": "appended to the existing E-v2 ledger (never reset)"},
    "stop_conditions": ["any baseline reconciliation mismatch of the real 2023 metadata", "a fix that would require new numeric / byte reads of real 2023 artefacts",
                        "resource limit about to be exceeded", "any signature conflict that cannot be shown consistent"],
    "verdict_rule": "all hard gates PASS -> D5.3b_CLOSEOUT_PASS (engineering acceptance only; not a READY_FOR_D6 and not a scoring authorisation); any FAIL -> D5.3b_BLOCKED with evidence, old seal kept; D6 never started",
}
C.atomic_json(CO / "preregistration.json", prereg)
dst = ROOT / "docs/experiment_logs/dataset_v2_plan_e_tables/d53b"; dst.mkdir(exist_ok=True)
shutil.copyfile(CO / "preregistration.json", dst / "preregistration.json")
C.ledger_add("note", stage="D5.3b-preregistration", plan_commit=plan_sha[:12], plan_doc_sha256=doc_sha[:16], head=head[:12], release=r["signature"][:16], closeout_dir=str(CO), scope="metadata-only seal closeout; no 2023 numeric reads; no D6")
print(json.dumps({"registered_at": prereg["registered_at"], "plan_commit": plan_sha[:12], "plan_doc": doc_sha[:12], "head": head[:12], "SEALED": prereg["frozen_inputs"]["SEALED_sha256"][:16], "closeout_dir": str(CO)}, indent=1))
