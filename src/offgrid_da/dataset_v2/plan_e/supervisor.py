"""D5 serial state machine (E-v2): D5.0 download (2008-01 only) → D5.0 pilot → D5.1 (download ≤ 1 month ahead + monthly processing) →
D5.2 freeze → D5.3 prep2023 → seal2023 → exit.

The supervisor is the *outer* supervisor only: every long stage runs in its own tmux session (AGENTS.md); it holds a single-instance
lock, keeps a persistent stage record (``supervisor/stage.json`` + ``history.jsonl``), polls STOP (pause at safe boundaries — the loops
pause themselves, nothing is killed) and BLOCKED (exit non-zero, never revived), limits retries per stage, records exit codes, and
exits 0 on completion so a user service with ``Restart=on-failure`` does not restart a finished run.  All subprocesses receive the
run id explicitly; every stage re-verifies its evidence on entry (resume never repeats a verified stage).  The core loop is
launcher-agnostic so the scheduling drill can run on synthetic fixtures without tmux or sealed data.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from . import common as C

SUP = C.RUN_DIR / "supervisor"
STAGE_ORDER = ("d50_download", "d50", "d51", "freeze", "prep2023", "seal2023")
MAX_ATTEMPTS = 3


class Launcher:
    """Real tmux launcher: one session per stage, explicit run id in the environment, log + EXIT line."""

    def __init__(self, repo: Path, py: Path, run_id: str, gpu: int = 3):
        self.repo, self.py, self.run_id, self.gpu = repo, py, run_id, gpu

    def _cmd(self, stage: str) -> list[str]:
        base = [str(self.py), "scripts/dataset_v2_plan_e.py"]
        return {"d50_download": base + ["download-loop", "--from", "2008-01", "--to", "2008-01"],
                "d50": base + ["d50", "--gpu", str(self.gpu)],
                "d51": base + ["d51-run", "--gpu", str(self.gpu)],
                "freeze": base + ["freeze"], "prep2023": base + ["prep2023", "--i-accept-prep-only", "--gpu", str(self.gpu)], "seal2023": base + ["seal2023"]}[stage]

    def start(self, stage: str) -> str:
        session = f"plan_e_{stage}"; log = C.RUN_DIR / "logs" / f"supervisor_{stage}.log"
        inner = f"cd {self.repo} && OFFGRID_DA_PLAN_E_RUN_ID={self.run_id} {' '.join(self._cmd(stage))} >> {log} 2>&1; echo EXIT=$? >> {log}"
        subprocess.run(["tmux", "new-session", "-d", "-s", session, inner], check=True, cwd=str(self.repo))
        return session

    def running(self, session: str) -> bool:
        return subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0

    def exit_code(self, stage: str) -> int | None:
        log = C.RUN_DIR / "logs" / f"supervisor_{stage}.log"
        if not log.exists():
            return None
        codes = [int(l.split("=")[1]) for l in log.read_text(errors="replace").splitlines() if l.startswith("EXIT=")]
        return codes[-1] if codes else None

    def kill(self, session: str) -> None:
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)


def stage_done(stage: str) -> bool:
    """Evidence-based completion (never a marker alone)."""
    if stage == "d50_download":
        return (C.RUN_DIR / "frames/2008/done_2008-01.json").exists()
    if stage == "d50":
        p = C.RUN_DIR / "d50/acceptance_v2.json"; return p.exists() and bool(C.read_json(p).get("pass"))
    if stage == "d51":
        from . import months as M
        st = M.all_months_status(); return all(v == "published" for v in st.values()) and (C.RUN_DIR / "d51/DONE").exists()
    if stage == "freeze":
        p = C.RUN_DIR / "freeze/NC_status.json"; return p.exists() and C.read_json(p).get("status") == "NC_READY"
    if stage == "prep2023":
        return (C.RUN_DIR / "prep2023/tables/summary_2023.json").exists()
    if stage == "seal2023":
        return (C.RUN_DIR / "prep2023/SEALED.json").exists()
    return False


def record(stage: str | None, status: str, **kw) -> dict:
    SUP.mkdir(parents=True, exist_ok=True)
    e = {"at": C.timestamp(), "stage": stage, "status": status, "git_head": C.git_head(), "run_id": C.RUN_ID, **kw}
    with (SUP / "history.jsonl").open("a") as f:
        f.write(json.dumps(e, default=C._json_default) + "\n")
    C.atomic_json(SUP / "stage.json", e)
    return e


def run_stages(launcher, stages: tuple[str, ...] = STAGE_ORDER, poll_s: int = 30, max_attempts: int = MAX_ATTEMPTS, stop_check=C.wait_while_stopped, blocked_check=C.blocked, sleep=time.sleep) -> dict:
    """Core loop (launcher-agnostic; used by the real supervisor and by the synthetic scheduling drill)."""
    attempts = {s: 0 for s in stages}
    for stage in stages:
        if stage_done(stage):
            record(stage, "skipped_already_done"); continue
        while True:
            stop_check(what=f"supervisor before {stage}")
            b = blocked_check()
            if b:
                record(stage, "blocked", blocked_by=b); return {"status": "BLOCKED", "stage": stage}
            attempts[stage] += 1
            record(stage, "started", attempt=attempts[stage])
            session = launcher.start(stage)
            while launcher.running(session):
                sleep(poll_s)
            code = launcher.exit_code(stage)
            if stage == "d51" and code not in (0, None):
                for s in ("plan_e_dl51", "plan_e_proc51"):                      # our own sessions only
                    if launcher.running(s):
                        launcher.kill(s)
            if stage_done(stage) and code in (0, None):
                record(stage, "done", exit_code=code, attempt=attempts[stage]); break
            if attempts[stage] >= max_attempts:
                record(stage, "failed", exit_code=code, attempt=attempts[stage]); C.mark_blocked("BLOCKED_SUPERVISOR", f"stage {stage} failed {attempts[stage]} times (exit {code})")
                return {"status": "FAILED", "stage": stage}
            record(stage, "retry", exit_code=code, attempt=attempts[stage]); sleep(60)
    record(None, "complete"); return {"status": "COMPLETE"}


def acquire_lock() -> fcntl.flock:
    SUP.mkdir(parents=True, exist_ok=True)
    fh = (SUP / "lock").open("w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise PermissionError("another supervisor holds the lock for this run — refusing to start a second instance")
    fh.write(f"{os.getpid()} {C.timestamp()}\n"); fh.flush()
    return fh


def main(run_id: str, gpu: int = 3) -> int:
    if run_id != C.RUN_ID:
        print(f"run id mismatch: env {C.RUN_ID} vs argument {run_id}"); return 2
    if run_id in C.READ_ONLY_RUN_IDS:
        print("refusing the read-only E-v1 run id"); return 2
    lock = acquire_lock()
    try:
        from . import release as REL
        try:
            rec = REL.load(verify_bound=False)
        except REL.ReleaseError as e:
            record(None, "refused", state="NONE", reason=str(e)[:200]); print(f"refused: {e}"); return 0      # deliberate refusal: no revival
        if rec["state"] != "READY_FOR_D5":
            record(None, "refused", state=rec["state"]); print(f"refused: release state {rec['state']}"); return 0
        launcher = Launcher(C.ROOT, C.REPO_PY, run_id, gpu)
        res = run_stages(launcher)
        # a deliberate stop (BLOCKED / FAILED after bounded retries) exits 0 so the user service does not revive it; only crashes are non-zero
        return 0 if res["status"] in ("COMPLETE", "BLOCKED", "FAILED") else 1
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
        except Exception:  # noqa: BLE001
            pass


def d51_run(gpu_index: int = 3) -> int:
    """D5.1 stage body (runs inside tmux ``plan_e_d51``): launch the downloader (2008-02…, prefetch ≤ 1 month) and the processor
    (2008-02…) in their own tmux sessions, wait for both, propagate failure, write ``d51/DONE`` only when all 120 months verify."""
    from . import months as M
    REL = __import__("offgrid_da.dataset_v2.plan_e.release", fromlist=["REL"])
    REL.require_ready("D5.1")
    d51 = C.RUN_DIR / "d51"; d51.mkdir(exist_ok=True); (d51 / "DONE").unlink(missing_ok=True)
    env = f"cd {C.ROOT} && OFFGRID_DA_PLAN_E_RUN_ID={C.RUN_ID}"
    dl_log = C.RUN_DIR / "logs/download_loop.log"; pr_log = C.RUN_DIR / "logs/process_loop.log"
    subprocess.run(["tmux", "new-session", "-d", "-s", "plan_e_dl51", f"{env} {C.REPO_PY} scripts/dataset_v2_plan_e.py download-loop --from 2008-02 --to 2017-12 >> {dl_log} 2>&1; echo EXIT=$? >> {dl_log}"], check=True, cwd=str(C.ROOT))
    subprocess.run(["tmux", "new-session", "-d", "-s", "plan_e_proc51", f"{env} {C.REPO_PY} scripts/dataset_v2_plan_e.py process-loop --from 2008-02 --to 2017-12 --gpu {gpu_index} >> {pr_log} 2>&1; echo EXIT=$? >> {pr_log}"], check=True, cwd=str(C.ROOT))
    def running(s):
        return subprocess.run(["tmux", "has-session", "-t", s], capture_output=True).returncode == 0
    while running("plan_e_proc51"):
        if C.blocked():
            subprocess.run(["tmux", "kill-session", "-t", "plan_e_dl51"], capture_output=True); return 1        # our own session
        time.sleep(60)
    if running("plan_e_dl51"):
        time.sleep(120)
        if running("plan_e_dl51"):
            subprocess.run(["tmux", "kill-session", "-t", "plan_e_dl51"], capture_output=True)
    st = M.all_months_status(); ok = all(v == "published" for v in st.values())
    if ok:
        (d51 / "DONE").write_text(C.timestamp() + "\n")
    return 0 if ok else 1
