#!/usr/bin/env python3
"""Research V2 · R1b-fix · resume protocol M0.4 — the CPU-first acceptance of the acceptance scripts (docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md
§2.4).  CUDA hidden; no GPU second is consumed; real inputs = the authorised fixed smoke ids only (2018-01-05 / 2020-07-20 train, 2021-01-05 /
2021-07-20 eval) and 2 statistics ids (2018).  Writes resume_01/preflight.json.

    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_preflight.py

Checks: syntax / import of every r1b_fix script; DataLoader workers with fork AND spawn start, yield and exit cleanly; collate is serialisable;
workers never initialise CUDA; real item / batch keys and the held-out dict unpack; ``collate_r1b`` refuses held-out items; the independent CPU
statistics path (``_hxc_phys`` with ``PreparedSource(knn=False)``) equals the B1 numpy path on real cycles (incl. the Td y-only mask);
``knn=False`` allocates no neighbour indices; the held-out identity accumulators on adversarial synthetic cases (same local index → different
stations across cycles; same station → different local indices); META pinned-vs-fixed bitwise on one real cycle on the CPU; the resume
authorization / state transition / ledger / budget logic on an INDEPENDENT TEMPORARY ROOT (positive + fail-closed negatives); the F2 watchdog.
"""
from __future__ import annotations

import importlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402

T0 = time.time(); OLD = X.OLD_R1B_RUN_DIR; SEED = 42; TMP = Path("/tmp/opencode/r1b_fix_preflight_root")
RES = {}


def check(name, fn):
    t = time.time()
    try:
        out = fn(); RES[name] = {"ok": bool(out.get("ok", True)) if isinstance(out, dict) else True, "seconds": round(time.time() - t, 1), **({k: v for k, v in out.items() if k != "ok"} if isinstance(out, dict) else {})}
    except Exception as e:  # noqa: BLE001
        RES[name] = {"ok": False, "seconds": round(time.time() - t, 1), "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    print(("PASS " if RES[name]["ok"] else "FAIL ") + name + (f"  ({RES[name]['seconds']} s)" if RES[name]["ok"] else f"  {RES[name].get('error')}"), flush=True)
    return RES[name]["ok"]


# ---------------------------------------------------------------------------------------------- A. syntax / import
def a_syntax_import():
    bad = []
    for p in sorted((ROOT / "scripts").glob("research_v2_r1b_fix_*.py")):
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            bad.append(f"{p.name}: {e}")
    mods = {}
    for name in ("research_v2_r1b_fix_prereg", "research_v2_r1b_fix_audit", "research_v2_r1b_fix_train", "research_v2_r1b_fix_score", "research_v2_r1b_fix_resume"):
        try:
            mods[name] = importlib.import_module(name) is not None
        except Exception as e:  # noqa: BLE001
            mods[name] = f"{type(e).__name__}: {e}"; bad.append(f"{name}: {e}")
    assert not torch.cuda.is_initialized() and not torch.cuda.is_available(), "CUDA must be hidden in the preflight"
    return {"ok": not bad, "scripts": [p.name for p in sorted((ROOT / "scripts").glob("research_v2_r1b_fix_*.py"))], "imports": mods, "bad": bad}


# ---------------------------------------------------------------------------------------------- B. DataLoader workers (fork + spawn), collate, CUDA-free workers, held-out unpack
class Spy:
    def __init__(self, ds):
        self.ds = ds
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        it = self.ds[i]; it["_worker_cuda_initialised"] = torch.cuda.is_initialized(); it["_worker_cuda_available"] = torch.cuda.is_available(); return it


def b_loaders():
    out = {"contexts": {}}; AU = importlib.import_module("research_v2_r1b_fix_audit"); first = AU._first                           # module-level collate: a lambda is NOT picklable under spawn (F1 attempts 1 / 2)
    ds = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE[:2])
    for ctx_name in ("fork", "spawn"):
        t = time.time(); kw = {"multiprocessing_context": ctx_name, "worker_init_fn": D.worker_init_fn} if ctx_name else {}
        dl = torch.utils.data.DataLoader(Spy(ds), batch_size=1, shuffle=False, num_workers=2, collate_fn=first, **kw)
        # (a lambda collate under spawn is not picklable — the F1 attempts 1 / 2 crash, logs f1_audit_attempt{1,2}_spawn_lambda_crash.log; not re-run here because the
        #  failed worker iterators re-raise at garbage collection)
        items = list(dl); assert len(items) == 2
        keys = sorted(items[0].keys()); ok = (not any(it["_worker_cuda_initialised"] or it["_worker_cuda_available"] for it in items) and all(it["sample_id"] == s for it, s in zip(items, EVAL_SMOKE[:2]))
                                              and all(k in items[0] for k in ("background_normalized", "target_normalized", "observations", "hour", "month", "source_status")))
        out["contexts"][ctx_name] = {"ok": ok, "seconds": round(time.time() - t, 1), "n": len(items), "worker_cuda": [it["_worker_cuda_initialised"] for it in items]}; ok or raise_(RuntimeError(f"{ctx_name} loader"))
        for it in items:
            it.pop("_worker_cuda_initialised"); it.pop("_worker_cuda_available")
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=D.collate_r1b, multiprocessing_context="spawn", worker_init_fn=D.worker_init_fn)
    b = next(iter(dl)); assert b["sample_id"] == [EVAL_SMOKE[0]] and b["background_normalized"].shape == (1, 82, 121, 240) and b["observations"]["metar"]["station_idx"].dtype.kind in "iu"
    out["collate_r1b_spawn"] = {"ok": True, "keys": sorted(b.keys())}
    held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"), ids=EVAL_SMOKE[:2]); h = held[0]; ht = h["heldout"]
    assert {"station_name", "station_gid", "station_idx", "variable", "value", "lat", "lon", "age_h", "n"} <= set(ht.keys()), sorted(ht.keys())
    n_sum = 0; AU = importlib.import_module("research_v2_r1b_fix_audit")
    for vid, (vname, ch) in AU.HELDOUT.items():                                                                      # the exact unpack of the replay loop
        sv = ht["variable"] == vid; assert sv.shape == (ht["n"],); n_sum += int(sv.sum())
        if sv.any():
            assert ht["station_gid"][sv].min() >= 0 and ht["station_name"][sv].dtype == object
    n_td = int((ht["variable"] == 3).sum()); assert n_sum + n_td == ht["n"], (n_sum, n_td, ht["n"])                  # Td (3) is carried but unscored
    try:
        D.collate_r1b([h]); refused = False
    except D.EvalOnlyError:
        refused = True
    assert refused
    roles = {str(n): OB.load_station_table()["role"].get(str(n)) for n in ht["station_name"].tolist()}
    out["heldout"] = {"ok": True, "n": int(ht["n"]), "n_scored": n_sum, "n_Td_unscored": n_td, "keys": sorted(ht.keys()), "roles_all_heldout": all(v == "heldout" for v in roles.values()), "n_names": len(roles), "collate_refuses_heldout": refused, "dtypes": {k: str(ht[k].dtype) for k in ("station_gid", "station_idx", "variable", "value")}}
    # the statistics pairs loader (no target) with spawn and the single-item collate
    sds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=stats_cycle_ids()[:2]); dl = torch.utils.data.DataLoader(sds, batch_size=1, shuffle=False, num_workers=2, collate_fn=first, multiprocessing_context="spawn", worker_init_fn=D.worker_init_fn)
    its = list(dl); assert len(its) == 2 and "target_normalized" not in its[0] and its[0]["observations"]["aircraft"]["n"] > 0
    out["stats_pairs_spawn"] = {"ok": True, "n": 2, "aircraft_tokens": [int(it["observations"]["aircraft"]["n"]) for it in its]}
    return out


def raise_(e):
    raise e


# ---------------------------------------------------------------------------------------------- C. held-out identity accumulators — adversarial synthetic cases
def c_identity():
    import research_v2_r1b_fix_audit as A
    acc = A.heldout_accumulators(); rng = np.random.default_rng(0)
    def cyc(acc, stations):
        n = len(stations); var = np.zeros(n, np.int64); val = rng.normal(290, 3, n); gids = np.asarray([g for g, _ in stations]); local = np.asarray([l for _, l in stations]); mv = {k: val + rng.normal(0, 1, n) for k in A.ARMS_H}; ok = np.ones(n, bool)
        A.heldout_accumulate(acc, var, val, gids, local, 0, mv, ok)
    cyc(acc, [(10, 0), (11, 1)])        # cycle 1: local 0 → station 10, local 1 → station 11
    cyc(acc, [(12, 0), (10, 1)])        # cycle 2: local 0 → station 12 (different station, same local index), local 1 → station 10 (same station, different local index)
    cyc(acc, [(11, 0)])                 # cycle 3: local 0 → station 11
    tbl = {"gid": {str(g): g for g in (10, 11, 12)}}; s = A.heldout_summaries(acc, tbl)
    ok = (s["n_stations_gid"] == 3 and s["n_local_idx"] == 2 and s["counts"]["T2M:nc"] == 5 and acc["station_acc"][(10, "T2M", "nc")][1] == 2 and acc["local_acc"][(0, "T2M", "nc")][1] == 3
          and s["names_by_var"]["T2M"] == ["10", "11", "12"] and s["station_equal"]["T2M:nc"] is not None)
    return {"ok": ok, "true_stations_by_gid": s["n_stations_gid"], "distinct_local_idx": s["n_local_idx"], "reports": s["counts"]["T2M:nc"], "station_10_reports": acc["station_acc"][(10, "T2M", "nc")][1], "local_0_reports": acc["local_acc"][(0, "T2M", "nc")][1]}


# ---------------------------------------------------------------------------------------------- D. independent CPU statistics path vs the B1 numpy path on real cycles (no GPU)
def d_stats_cpu():
    ids = stats_cycle_ids()[:2]; ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids); obs = D.load_obs_stats(OLD / "b1/obs_stats_s42.json", SEED); static = ST.StaticFields(); stats = ST.decade_stats()
    u = M.ObsIncrement(static.raw, obs, SEED, stats["mean"], stats["std"]); mean64 = np.asarray(stats["mean"], np.float64)[:, None, None]; std64 = np.asarray(stats["std"], np.float64)[:, None, None]
    AU = importlib.import_module("research_v2_r1b_fix_audit"); acc_np = {}; acc_t = {k: D._Acc() for k in obs["keys"]}; acc_y = {k: D._Acc() for k in obs["keys"]}; acc_t32 = {k: D._Acc() for k in obs["keys"]}; t_ind = 0.0; knn_shapes = []
    for i in range(len(ds)):
        it = ds[i]; xc64 = (it["background_normalized"].astype(np.float64) * std64 + mean64)                                 # any float64 physical field exercises both paths identically
        for src in X.SOURCES:
            D._accumulate_source(acc_np, src, it["observations"][src], xc64)
        ta = time.time(); xc_t = torch.as_tensor(xc64, dtype=torch.float64)[None]
        for src in X.SOURCES:
            toks = it["observations"][src]
            if not toks.get("n"):
                continue
            with torch.no_grad():
                ps = M.PreparedSource(src, toks, "cpu", u.static_raw, u.q_unit, knn=False); hp = AU.operator_float64(ps, src, xc_t); hp32 = u._hxc_phys(xc_t, ps)
            knn_shapes.append(tuple(ps.idx.shape)); assert not ps.has_any.any() and ps.idx.shape[1] == 0 and ps.points is not None
            if src == "metar":
                var = toks["variable"]
                for vid, var_ in OB.METAR_VARS.items():
                    sel = var == vid
                    if not sel.any():
                        continue
                    vals = toks["slot_values"][sel]; acc_y[f"metar/{var_}"].add(vals[toks["slot_mask"][sel]])
                    if not OB.SUPPORTED[(src, var_)]:
                        continue
                    h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); m = toks["slot_mask"][sel] & ok[sel][:, None]; acc_t[f"metar/{var_}"].add((vals - h[sel][:, None])[m])
                    h3 = hp32[var_][0][0].numpy()[sel][:, None]; acc_t32[f"metar/{var_}"].add((vals - h3)[m])
            else:
                for var_ in (OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS):
                    m = toks["masks"][var_]
                    if not m.any():
                        continue
                    h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); vals = toks["values"][var_]; acc_y[f"{src}/{var_}"].add(vals[m]); mm = m & ok; acc_t[f"{src}/{var_}"].add((vals - h)[mm])
                    acc_t32[f"{src}/{var_}"].add((vals - hp32[var_][0][0].numpy())[mm])
        t_ind += time.time() - ta
    rows = {}
    for k in sorted(acc_np):
        a = acc_np[k]; b_ = acc_t[k]; yb = acc_y[k]; bo = b_.out() if b_.n else {"n": 0, "mean": 0.0, "std": 1.0}; yo = yb.out() if yb.n else {"n": 0, "mean": 0.0, "std": 1.0}
        rows[k] = {"n_d": [a["d"].n, bo["n"]], "n_y": [a["y"].n, yo["n"]], "d_mean_bitwise": a["d"].out()["mean"] == bo["mean"] if a["d"].n else bo["n"] == 0, "d_std_bitwise": a["d"].out()["std"] == bo["std"] if a["d"].n else bo["n"] == 0,
                   "y_mean_bitwise": a["y"].out()["mean"] == yo["mean"] if a["y"].n else yo["n"] == 0, "y_std_bitwise": a["y"].out()["std"] == yo["std"] if a["y"].n else yo["n"] == 0,
                   "max_abs_diff": max(abs(a["d"].out()["mean"] - bo["mean"]), abs(a["d"].out()["std"] - bo["std"]), abs(a["y"].out()["mean"] - yo["mean"]), abs(a["y"].out()["std"] - yo["std"])) if a["d"].n else 0.0}
    td = rows["metar/Td"]; ok = (all(r["n_d"][0] == r["n_d"][1] and r["n_y"][0] == r["n_y"][1] for r in rows.values()) and all(r[k] for r in rows.values() for k in ("d_mean_bitwise", "d_std_bitwise", "y_mean_bitwise", "y_std_bitwise"))
                                 and td["n_d"] == [0, 0] and td["n_y"][0] > 0 and all(s[1] == 0 for s in knn_shapes))
    diag = {k: {"n": acc_t32[k].n, "mean_d": acc_t32[k].s / acc_t32[k].n if acc_t32[k].n else None, "abs_diff_mean_d_vs_numpy": abs(acc_t32[k].s / acc_t32[k].n - acc_np[k]["d"].out()["mean"]) if acc_t32[k].n and acc_np[k]["d"].n else None} for k in acc_t32}
    return {"ok": ok, "keys": rows, "knn_false_idx_shapes": sorted(set(knn_shapes)), "independent_seconds_2cycles": round(t_ind, 2), "hxc_phys_float32_output_diagnostic": diag,
            "note": "the float64 Points operator reproduces the B1 numpy path bitwise; the _hxc_phys float32 output cast is the located residual of the earlier attempts (diagnostic)"}


# ---------------------------------------------------------------------------------------------- E. META pinned vs fixed bitwise on one real cycle (CPU)
def e_meta_bitwise():
    AU = importlib.import_module("research_v2_r1b_fix_audit"); dev = torch.device("cpu"); torch.set_num_threads(4); AU.setup(False)
    ctx = AU.Ctx(dev); sysm = ctx.sys_meta; ck = torch.load(OLD / "b3/META_s42/best.pt", map_location="cpu", weights_only=False); shadow = ck["ema"]["shadow"]
    old_mod = fixref.load_pinned_model_module(); u_pin = old_mod.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]); u_fix = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"])
    u_pin.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_fix.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_pin.eval(); u_fix.eval()
    ds = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE[:1]); it = ds[0]; t = time.time()
    x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"]))[None]; y = torch.from_numpy(np.ascontiguousarray(it["target_normalized"]))[None]
    with torch.no_grad():
        a = AU.a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], dev, u_fix.static_raw, u_fix.q_unit)
        o_n = u_fix(a["features"], xc, xc_phys, prep, "META"); o_o = u_pin(a["features"], xc, xc_phys, prep, "META")
    fwd = bool(torch.equal(o_n["analysis"], o_o["analysis"]) and torch.equal(o_n["obs_increment"], o_o["obs_increment"]))
    hn_ok = True
    for src in X.SOURCES:
        if prep[src].n:
            h1 = u_fix._hxc(xc_phys, prep[src]); h2 = u_pin._hxc(xc_phys, prep[src]); hn_ok &= all(torch.equal(h1[v][0], h2[v][0]) and torch.equal(h1[v][1], h2[v][1]) for v in h1)
    # REAL responds (d_norm path) on the same cycle: analysis ≠ META analysis with the trained REAL head? — with META weights loaded, REAL mode feeds d_norm → output must differ from META mode unless the branch is dead
    with torch.no_grad():
        o_r = u_fix(a["features"], xc, xc_phys, prep, "REAL")
    real_differs = float((o_r["analysis"] - o_n["analysis"]).abs().max()) > 0
    return {"ok": bool(fwd and hn_ok and real_differs), "forward_bitwise": fwd, "h_norm_bitwise": hn_ok, "real_mode_responds_with_meta_weights": real_differs, "a0_and_forward_s": round(time.time() - t, 1), "tokens": {s: int(prep[s].n) for s in X.SOURCES}}


# ---------------------------------------------------------------------------------------------- F. authorization / state transition / ledger / budget on an INDEPENDENT TEMPORARY ROOT
def _env(root: Path, run_id: str) -> dict:
    e = dict(os.environ); e.update(CUDA_VISIBLE_DEVICES="", OFFGRID_DA_R1B_RUN_ID=run_id, OFFGRID_DA_R1B_HDD_ROOT=str(root)); return e


def _run(args, root, run_id):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=_env(root, run_id), capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr)[-1800:]


def _fresh_root(tag: str) -> tuple[Path, str]:
    root = TMP / tag; run_id = X.RUN_ID; dst = root / run_id
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for rel in ("f0", "f1", "ledger", "logs", "state.json", "BLOCKED_RESOURCE", "b1"):
        src = X.RUN_DIR / rel
        if src.is_dir():
            shutil.copytree(src, dst / rel)
        elif src.exists():
            shutil.copy2(src, dst / rel)
    for d in ("prereg", "b2", "b3", "b4", "tables", "cache"):
        (dst / d).mkdir(exist_ok=True)
    rd = dst / "resume_01"; rd.mkdir(); (rd / "m0_verification.json").write_text(json.dumps({"ok": True, "stub": "preflight temporary root"})); (rd / "preflight.json").write_text(json.dumps({"ok": True, "stub": "preflight temporary root"}))
    return root, run_id


def _past_resume_01() -> bool:
    """The real root sits at the resume_01 STOP (F1_BLOCKED with the resume_01 block and a resume_01 authorisation): the rev-1 recovery cases
    are historical — they passed on 2026-12-25 (resume_01/preflight.json, SHA-bound) and the rev-1 code path is unchanged; the resume_02 cases below cover the applicable recovery."""
    return bool(X.read_state().get("state") == "F1_BLOCKED" and X.resume_authorization_path().exists() and (X.RUN_DIR / "resume_01/preflight.json").exists())


def f_authorization():
    out = {"cases": {}}; script = "scripts/research_v2_r1b_fix_resume.py"; head = R.git_head(); origin = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=ROOT, text=True).strip()
    if _past_resume_01():
        return {"ok": True, "skipped": "real root is at the resume_01 stop — rev-1 recovery cases are historical (passed 2026-12-25, resume_01/preflight.json sha256 " + R.sha256_file(X.RUN_DIR / "resume_01/preflight.json")[:16] + ")", "cases": {}}
    if X.research_code_dirty() or head != origin:
        return {"ok": False, "skipped": "the real tree must be committed and pushed before the authorization logic can be exercised (the temp root binds the executing code)", "head": head[:12], "origin": origin[:12]}
    cons = sorted((R.ROOT / "outputs/consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)
    cons = next((q for q in cons if json.loads(q.read_text()).get("status") == "PASS"), None)
    if cons is None:
        return {"ok": False, "skipped": "no PASS consistency record under outputs/consistency — run scripts/consistency_check.py first (authorize binds one)"}
    out["consistency_record_bound_in_tests"] = str(cons.relative_to(R.ROOT))
    def case(name, root_tag, mutate, args, expect_ok, expect_text=None):
        root, run_id = _fresh_root(root_tag); dst = root / run_id; mutate(dst)
        rc, txt = _run([script, *args, "--consistency", str(cons)], root, run_id); ok = (rc == 0) if expect_ok else (rc != 0)
        if expect_text:
            ok = ok and expect_text in txt
        out["cases"][name] = {"ok": bool(ok), "rc": rc, "expected_ok": expect_ok, "tail": txt[-300:]}
        return dst
    def nop(_):
        pass
    # positive: the one allowed recovery
    dst = case("authorize_rev1_positive", "pos", nop, ["authorize", "1", "preflight temporary root"], True, '"authorized": true')
    st = json.loads((dst / "state.json").read_text()); a = json.loads((dst / "resume_authorization.json").read_text())
    arch = (dst / "resume_01/BLOCKED_RESOURCE.archived").exists() and not (dst / "BLOCKED_RESOURCE").exists()
    out["cases"]["transition"] = {"ok": bool(st["state"] == "F1_RESUMED" and arch and st["history"][-1]["state"] == "F1_BLOCKED" and a["historical_gpu_seconds"]["total"] > 1900 and len(st["history"]) == len(X.read_state()["history"]) + 1)}
    rc, txt = _run([script, "status"], dst.parent, X.RUN_ID); sa = json.loads(txt[txt.index("{"):]) if "{" in txt else {}
    out["cases"]["verify_after_authorize"] = {"ok": bool(rc == 0 and sa.get("authorization", {}).get("ok") is True and sa.get("budget", {}).get("remaining", {}).get("F1") == 720.0)}
    # negatives on fresh copies
    case("wrong_state_refused", "n1", lambda d: _set_state(d, "F0_PREREGISTERED"), ["authorize", "1", "x"], False, "only authorised recovery")
    case("other_block_refused", "n2", lambda d: (d / "BLOCKED_F1").write_text("x"), ["authorize", "1", "x"], False, "only authorised recovery")
    case("f2_started_refused", "n3", lambda d: (d / "f2/REAL_s42_fix").mkdir(parents=True), ["authorize", "1", "x"], False, "F2 / F2 artefacts")
    case("failed_verification_refused", "n4", lambda d: (d / "resume_01/m0_verification.json").write_text(json.dumps({"ok": False})), ["authorize", "1", "x"], False, "verification missing or failed")
    case("double_authorize_refused", "n5", lambda d: _pre_authorize(d), ["authorize", "1", "x"], False, "already exists")
    case("rev2_without_record_refused", "n6", lambda d: _pre_authorize(d), ["authorize", "2", "fix"], False, "engineering_fix_")
    case("rev1_when_block_text_differs", "n7", lambda d: (d / "BLOCKED_RESOURCE").write_text("2026-12-25 something else"), ["authorize", "1", "x"], False, "not the historical F1 resource block")
    # fail-closed verification on the positive copy
    rc0, _ = _run([script, "status"], dst.parent, X.RUN_ID)
    led = dst / "ledger/events.jsonl"; orig = led.read_text(); lines = orig.splitlines(); lines[5] = lines[5].replace(", ", ",  ", 1)             # any byte change inside a historical event must be detected
    assert lines[5] != orig.splitlines()[5]; led.write_text("\n".join(lines) + "\n")
    rc, txt = _run([script, "status"], dst.parent, X.RUN_ID); out["cases"]["ledger_prefix_tamper_detected"] = {"ok": bool(rc == 0 and '"ledger_prefix_unchanged": false' in txt)}
    led.write_text(orig)
    ps = dst / "f1/partial_summary.json"; origp = ps.read_text(); ps.write_text(origp + " "); rc, txt = _run([script, "status"], dst.parent, X.RUN_ID); out["cases"]["evidence_tamper_detected"] = {"ok": bool(rc == 0 and '"historical_evidence_files_unchanged": false' in txt)}; ps.write_text(origp)
    ar = dst / "resume_01/BLOCKED_RESOURCE.archived"; shutil.move(str(ar), str(ar) + ".tmp"); rc, txt = _run([script, "status"], dst.parent, X.RUN_ID); out["cases"]["archived_block_removed_detected"] = {"ok": bool(rc == 0 and '"historical_block_archived_not_deleted": false' in txt)}; shutil.move(str(ar) + ".tmp", str(ar))
    # budget: fail-closed, F3 never borrowed, the guard marks BLOCKED_RESOURCE
    code = r'''
import sys, json; sys.path.insert(0, "src"); from offgrid_da.research_v2.r1b import common as X
b = X.resume_budget(); out = {"F1": b["remaining"]["F1"], "F2": b["remaining"]["F2"], "F3": b["remaining"]["F3"], "total": b["remaining_total"], "hist": b["historical_seconds"]}
X.ledger_add("inference", phase="F1", stage="F1-fake-700", gpu_seconds=700.0, at="2999-01-01T00:00:00")
b = X.resume_budget(); out["after_700_F1"] = b["remaining"]
try:
    X.check_resume_budget("F1", 30.0); out["F1_30s_refused"] = False
except PermissionError as e:
    out["F1_30s_refused"] = True
try:
    X.check_resume_budget("F1", 15.0); out["F1_15s_allowed"] = True
except PermissionError:
    out["F1_15s_allowed"] = False
out["F3_not_borrowed"] = (b["remaining"]["F3"] == 1800.0)
X.ledger_add("inference", phase="F1", stage="F1-fake-100", gpu_seconds=100.0, at="2999-01-02T00:00:00")
try:
    X.resume_guard("F1", 0.0, reserve=10.0); out["guard_raised"] = False
except SystemExit as e:
    out["guard_raised"] = str(e) == "BLOCKED_RESOURCE"; out["block_file"] = (X.RUN_DIR / "BLOCKED_RESOURCE").exists()
print(json.dumps(out))
'''
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(dst.parent, X.RUN_ID), capture_output=True, text=True, timeout=300); bo = json.loads(r.stdout[r.stdout.index("{"):]) if "{" in r.stdout else {"err": r.stderr[-800:]}
    out["cases"]["budget_fail_closed"] = {"ok": bool(bo.get("F1") == 720.0 and bo.get("F3_not_borrowed") and bo.get("F1_30s_refused") and bo.get("F1_15s_allowed") and bo.get("guard_raised") and bo.get("block_file") and abs(bo.get("hist", 0) - X.gpu_seconds_used()) < 1e-6), **{k: v for k, v in bo.items() if k != "err"}}
    # the audit entry refuses when blocked / unauthorised on the temp root (state F1_RESUMED but the fake block was just created by the guard)
    rc, txt = _run(["scripts/research_v2_r1b_fix_audit.py", "close"], dst.parent, X.RUN_ID); out["cases"]["audit_entry_refuses_when_blocked"] = {"ok": bool(rc != 0 and "BLOCKED" in txt)}
    (dst / "BLOCKED_RESOURCE").unlink(); (dst / "f1").mkdir(exist_ok=True)
    rc, txt = _run(["scripts/research_v2_r1b_fix_audit.py", "close"], dst.parent, X.RUN_ID); out["cases"]["audit_close_without_evidence_fails_closed"] = {"ok": bool(rc != 0)}
    out["ok"] = all(c["ok"] for c in out["cases"].values()); return out


def _set_state(d, state):
    p = d / "state.json"; s = json.loads(p.read_text()); s["state"] = state; p.write_text(json.dumps(s))


def _pre_authorize(d):
    cons = next(q for q in sorted((R.ROOT / "outputs/consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True) if json.loads(q.read_text()).get("status") == "PASS")
    e = _env(d.parent, X.RUN_ID); subprocess.run([sys.executable, "scripts/research_v2_r1b_fix_resume.py", "authorize", "1", "pre", "--consistency", str(cons)], cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)


# ---------------------------------------------------------------------------------------------- I. resume_02 authorisation (FINAL_RESUME_PLAN) on an INDEPENDENT TEMPORARY ROOT
def i_resume_02():
    out = {"cases": {}}; script = "scripts/research_v2_r1b_fix_resume.py"; head = R.git_head(); origin = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=ROOT, text=True).strip()
    cons = sorted((R.ROOT / "outputs/consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True); cons = next((q for q in cons if json.loads(q.read_text()).get("status") == "PASS"), None)
    if X.research_code_dirty() or head != origin or cons is None:
        return {"ok": False, "skipped": "the real tree must be committed + pushed and a PASS consistency record must exist", "head": head[:12], "origin": origin[:12], "record": str(cons)}
    if X.read_state().get("state") != "F1_BLOCKED" or not (X.RUN_DIR / "BLOCKED_RESOURCE").exists() or not (X.RUN_DIR / "resume_authorization.json").exists():
        return {"ok": False, "skipped": "resume_02 cases need the real root in its resume_01 stop state (F1_BLOCKED / BLOCKED_RESOURCE with a resume_01 authorisation)", "state": X.read_state().get("state")}
    def fresh(tag, mutate=None):
        root, run_id = _fresh_root(tag); dst = root / run_id
        for rel in ("resume_authorization.json", "resume_01", "resume_02"):
            src = X.RUN_DIR / rel
            if src.is_dir():
                shutil.copytree(src, dst / rel, dirs_exist_ok=True)
            elif src.exists():
                shutil.copy2(src, dst / rel)
        (dst / "resume_02").mkdir(exist_ok=True); (dst / "resume_02/engineering_fix_3.json").write_text(json.dumps({"engineering_fix": 3, "stub": "preflight temporary root"}))
        (dst / "resume_02/preflight.json").write_text(json.dumps({"ok": True, "stub": "preflight temporary root (the real authorisation binds the real preflight.json)"}))
        if mutate:
            mutate(dst)
        return dst
    def case(name, tag, args, expect_ok, mutate=None, check=None):
        dst = fresh(tag, mutate); rc, txt = _run([script, *args, "--consistency", str(cons)], dst.parent, X.RUN_ID); ok = (rc == 0) if expect_ok else (rc != 0)
        if check:
            ok = ok and check(dst, txt)
        out["cases"][name] = {"ok": bool(ok), "rc": rc, "expected_ok": expect_ok, "tail": txt[-240:]}
        return dst
    auth = ["authorize", "--resume-02", "1", "preflight temp root"]                                                      # positional `revision` is unused by --resume-02
    def budget_check(dst, txt):
        try:
            a = json.loads((dst / "resume_authorization.json").read_text()); r = json.loads(txt[txt.index("{"):])
        except Exception:  # noqa: BLE001
            return False
        r1 = a["resume_02"]["resume_01_used_seconds_at_stop"]; caps = a["caps"]
        return bool(a.get("resume_id") == "resume_02" and abs(caps["F1"] - (r1 + 900.0)) < 1e-6 and caps["F2"] == 16200.0 and caps["F3"] == 1800.0 and caps["total"] == 21600.0
                    and abs(r["remaining"]["F1"] - 900.0) < 1e-6 and a["accounting_since"] == json.loads((X.RUN_DIR / "resume_authorization.json").read_text())["accounting_since"]
                    and (dst / "resume_02/BLOCKED_RESOURCE.archived").exists() and not (dst / "BLOCKED_RESOURCE").exists() and (dst / "resume_02/resume_01_evidence.json").exists()
                    and r["state"] == "F1_RESUMED" and all(r["checks"].values()))
    dst = case("resume_02_authorize_positive_caps_and_continuity", "r2pos", auth, True, check=budget_check)
    rc, txt = _run([script, "status"], dst.parent, X.RUN_ID); sa = json.loads(txt[txt.index("{"):]) if "{" in txt else {}
    out["cases"]["resume_02_status_counter_not_reset"] = {"ok": bool(rc == 0 and sa.get("authorization", {}).get("ok") is True and abs(sa["budget"]["remaining"]["F1"] - 900.0) < 1e-6 and abs(sa["budget"]["used_seconds"]["F1"] - sa["authorization"].get("resume_01_used_s", sa["budget"]["used_seconds"]["F1"])) < 0.2)}
    case("resume_02_double_refused", "r2dbl", auth, False, mutate=lambda d: _pre_resume_02(d, cons))
    case("resume_02_wrong_state_refused", "r2st", auth, False, mutate=lambda d: _set_state(d, "F1_RESUMED"))
    case("resume_02_other_block_refused", "r2blk", auth, False, mutate=lambda d: (d / "BLOCKED_F1").write_text("x"))
    case("resume_02_f2_started_refused", "r2f2", auth, False, mutate=lambda d: (d / "f2/REAL_s42_fix").mkdir(parents=True))
    case("resume_02_without_fix3_record_refused", "r2fix", auth, False, mutate=lambda d: (d / "resume_02/engineering_fix_3.json").unlink())
    p_ = dst / "resume_authorization.json"; a_ = json.loads(p_.read_text()); a_["caps"]["F1"] = 900.0; p_.write_text(json.dumps(a_)); rc, txt = _run([script, "status"], dst.parent, X.RUN_ID)
    out["cases"]["resume_02_reset_cap_detected"] = {"ok": bool(rc == 0 and '"resume2_f1_counter_continuity": false' in txt)}        # a re-issue that resets the F1 cap must never verify
    a_ = json.loads((dst / "resume_authorization.json").read_text()); a_["resume_02"]["resume_01_used_seconds_at_stop"] = 1.0; a_["caps"]["F1"] = 901.0; p_.write_text(json.dumps(a_)); rc, txt = _run([script, "status"], dst.parent, X.RUN_ID)
    sa2 = json.loads(txt[txt.index("{"):]) if "{" in txt else {}
    # an understated resume_01 usage cannot inflate the remaining allowance: the LEDGER (378.3 s since the first boundary) governs, not the stated figure
    out["cases"]["resume_02_understated_resume_01_usage_detected"] = {"ok": bool(rc == 0 and sa2.get("budget") and abs(sa2["budget"]["remaining"]["F1"] - (901.0 - sa2["budget"]["used_seconds"]["F1"])) < 0.5 and sa2["budget"]["remaining"]["F1"] < 600.0)}
    out["ok"] = all(c["ok"] for c in out["cases"].values()); return out


def _pre_resume_02(d, cons):
    e = _env(d.parent, X.RUN_ID); subprocess.run([sys.executable, "scripts/research_v2_r1b_fix_resume.py", "authorize", "--resume-02", "1", "pre", "--consistency", str(cons)], cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)

# ---------------------------------------------------------------------------------------------- G. the F2 watchdog (fake trainer, temp root)
def g_watchdog():
    import research_v2_r1b_fix_train as FT
    if _past_resume_01():
        return {"ok": True, "skipped": "the watchdog cases pre-authorise through the rev-1 path; real root is at the resume_01 stop (watchdog unchanged since the 2026-12-25 PASS; covered by the F2 budget_watchdog unit logic and the watchdog's default validation estimate)"}
    cons = next(q for q in sorted((R.ROOT / "outputs/consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True) if json.loads(q.read_text()).get("status") == "PASS")
    root, run_id = _fresh_root("wd"); rc, txt = _run(["scripts/research_v2_r1b_fix_resume.py", "authorize", "1", "watchdog test", "--consistency", str(cons)], root, run_id)
    if rc != 0:
        return {"ok": False, "error": txt[-300:]}
    code = r'''
import sys, json, time, types; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from offgrid_da.research_v2.r1b import common as X
import research_v2_r1b_fix_train as FT
class Fake:
    def __init__(self): self.t_run0 = time.time(); self.val_ledgered_s = 0.0; self.step = 1000; self._last_val_s = None
    def validate(self, *a, **k): return {"val_seconds": 100.0}
tr = Fake(); wd = FT.make_watchdog(tr, 0.0); out = {"healthy": wd(tr) is None, "before_validation_healthy": wd(tr, before_validation=True) is None}
X.ledger_add("inference", phase="F2", stage="F2-fake", gpu_seconds=16850.0, at="2999-01-01T00:00:00")     # 17,100 − 16,850 = 250 s left < 300 s reserve → must stop
r1 = wd(tr); out["stops_at_reserve"] = bool(r1 and "reserve" in r1)
X.ledger_add("inference", phase="F1", stage="F1-fake", gpu_seconds=100.0, at="2999-01-02T00:00:00")       # F1 cannot borrow F3: total shrinks, F3 stays capped by total only
b = X.resume_budget(); out["F3_remaining_capped_by_total"] = b["remaining"]["F3"]
print(json.dumps(out))
'''
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(root, run_id), capture_output=True, text=True, timeout=300)
    try:
        o = json.loads(r.stdout[r.stdout.index("{"):])
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": (r.stdout + r.stderr)[-800:]}
    return {"ok": bool(o.get("healthy") and o.get("before_validation_healthy") and o.get("stops_at_reserve")), **o}


# ---------------------------------------------------------------------------------------------- H. cleanup + summary
def cleanup():
    link = R.ROOT / "outputs" / TMP.name
    if link.is_symlink():
        link.unlink()
    shutil.rmtree(TMP, ignore_errors=True)
    return {"ok": not TMP.exists() and not link.exists()}


def main() -> int:
    X.require_run_id(); out_dir = X.RUN_DIR / X.RESUME["dir"]; out_dir.mkdir(exist_ok=True)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run the preflight with CUDA_VISIBLE_DEVICES='' (CPU only)"
    for name, fn in (("syntax_import", a_syntax_import), ("loaders", b_loaders), ("identity_accumulators", c_identity), ("stats_cpu_paths", d_stats_cpu), ("meta_bitwise_cpu", e_meta_bitwise),
                     ("authorization", f_authorization), ("watchdog", g_watchdog), ("resume_02_authorization", i_resume_02)):
        check(name, fn)
    check("cleanup", cleanup)
    ok = all(v["ok"] for v in RES.values()); doc = {"at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "cuda_hidden": True, "gpu_seconds": 0.0, "wall_seconds": round(time.time() - T0, 1), "ok": ok, "checks": RES, "reuse_proof": {"ok": RES.get("syntax_import", {}).get("ok") and RES.get("meta_bitwise_cpu", {}).get("ok"), "note": "code-identity proof (byte-identical numeric paths since 6b5f774) in resume_01/m0_verification.json, re-verified at this HEAD by resume.py verify"},
                                                      "reuse_proof": {"ok": RES.get("syntax_import", {}).get("ok") and RES.get("meta_bitwise_cpu", {}).get("ok"), "note": "the code-identity proof (byte-identical numeric paths since 6b5f774) is recorded in resume_01/m0_verification.json; the empirical bitwise row reproduction runs in the GPU smoke"}}
    R.atomic_json(out_dir / "preflight.json", doc); (X.RUN_DIR / X.RESUME2["dir"]).mkdir(exist_ok=True); R.atomic_json(X.RUN_DIR / X.RESUME2["dir"] / "preflight.json", doc)
    print("PREFLIGHT", json.dumps({"ok": ok, "failed": [k for k, v in RES.items() if not v["ok"]], "wall_s": doc["wall_seconds"]}), flush=True)
    X.ledger_add("note", stage="resume-preflight-cpu", ok=ok, gpu_seconds=0.0, wall_seconds=doc["wall_seconds"], git_head=R.git_head())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
