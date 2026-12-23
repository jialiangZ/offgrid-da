#!/usr/bin/env python3
"""Research V2 · R0.3 — preflight on REAL data (small) + the evidence roll-up that decides R0_PASS / READY_FOR_R1A (plan §5).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r0_preflight.py              # preflight checks + roll-up (R0.0–R0.3 evidence)
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r0_preflight.py --rollup-only

Real-data checks (one / two batches through the research loader): zero head identity, shapes, dateline shift-equivariance (window multiple),
pole rows, static response after one step, normalisation round trip on a real pair, error-summary precision (pooled SSE == Σ per-cycle; score
identity), one training step with non-zero finite gradients, EMA update + exact reload, DropPath masks on a real batch, validation item refused.
The CPU-level checks (window / pole / equivariance / activation checkpointing / resume) live in the offline regression (test_phase1a_nc,
test_local_attention, test_research_v2) whose summary is part of the roll-up.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def preflight() -> dict:
    R.ensure_run_root(); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = R.device_guard(); device = torch.device("cuda:0"); t_all = time.time()
    train = RL.DecadeNC(ids=["20080115T00Z", "20171231T18Z"]); val = RL.ValidationNC(ids=["20210115T12Z"])
    st = ST.decade_stats(); static = ST.StaticFields(); g = static.tensor().to(device)
    it = RL.to_torch(train[0]); x = it["background_normalized"][None].to(device); y = it["target_normalized"][None].to(device)
    rec = {"device": dev, "at": R.timestamp(), "git_head": R.git_head()}
    model, dp = T.build_model(42, droppath_max=0.10); model.to(device).eval()
    with torch.inference_mode():
        o = model(x, g.expand(1, -1, -1, -1))
    rec["zero_head_identity_exact"] = bool(torch.equal(o["analysis"], x)) and bool(torch.count_nonzero(o["increment"]) == 0)
    rec["shapes"] = {"xb": list(x.shape), "analysis": list(o["analysis"].shape), "increment": list(o["increment"].shape), "params": T.models.parameter_count(model), "params_expected": R.R1A["expected_parameters"]}
    # dateline: a cyclic shift by a multiple of BOTH window scales (fine 8 patches, coarse 10 patches → 40 patches = 80 cells; the Phase 1A
    # convention) rolls the increment identically; heads need non-zero weights to see it (zero head ⇒ increment ≡ 0)
    with torch.no_grad():
        model.heads_out.surface.weight.normal_(std=0.02); model.heads_out.upper.weight.normal_(std=0.02)
    with torch.inference_mode():
        inc0 = model(x, g.expand(1, -1, -1, -1))["increment"]; inc_s = model(torch.roll(x, 80, dims=-1), torch.roll(g, 80, dims=-1).expand(1, -1, -1, -1))["increment"]
    rec["dateline_shift80_equivariance_max_abs_diff"] = float((inc_s - torch.roll(inc0, 80, dims=-1)).abs().max()); rec["increment_scale_max_abs"] = float(inc0.abs().max())
    rec["dateline_shift80_equivariant"] = bool((inc_s - torch.roll(inc0, 80, dims=-1)).abs().max() < 1e-4)
    rec["pole_rows_finite_and_cropped"] = bool(torch.isfinite(inc0[:, :, 0]).all() and torch.isfinite(inc0[:, :, -1]).all()) and list(inc0.shape[-2:]) == [121, 240]
    # normalisation round trip on the real pair + physical plausibility
    rt = ST.round_trip(it["background"].numpy(), st["mean"], st["std"]); rt_t = ST.round_trip(it["target"].numpy(), st["mean"], st["std"])
    rec["normalisation_round_trip"] = {"background": rt, "target": rt_t}; rec["real_pair_physical"] = {"t2m_min_max": [float(it["background"][2].min()), float(it["background"][2].max())], "msl_min_max": [float(it["background"][3].min()), float(it["background"][3].max())]}
    # error-summary precision: pooled SSE over two real pairs == Σ per-cycle; the score from pooled == direct float64 computation
    with torch.inference_mode():
        p0 = model(x, g.expand(1, -1, -1, -1))["analysis"]
    it2 = RL.to_torch(train[1]); x2 = it2["background_normalized"][None].to(device); y2 = it2["target_normalized"][None].to(device)
    with torch.inference_mode():
        p2 = model(x2, g.expand(1, -1, -1, -1))["analysis"]
    latw = MT.lat_weights(device); s_pooled = MT.sse_channels(torch.cat([p0, p2]), torch.cat([y, y2]), latw).cpu().numpy()
    s_sum = MT.sse_channels(p0, y, latw).cpu().numpy() + MT.sse_channels(p2, y2, latw).cpu().numpy()
    rec["error_summary_pooled_equals_sum_max_rel"] = float(np.max(np.abs(s_pooled - s_sum) / np.maximum(np.abs(s_sum), 1e-300)))
    sc1 = MT.score_from_sse(s_pooled, 2 * MT.DEN_UNIT, st["weights"], st["std"]); sc2 = float(np.sqrt(((s_pooled / (2 * MT.DEN_UNIT) / st["std"] ** 2) * st["weights"]).sum()))
    rec["score_identity_abs_diff"] = abs(sc1 - sc2)
    # one training step on real data: finite loss, non-zero gradients everywhere (incl. the static path), EMA update + exact reload
    model.train(); model, _ = T.build_model(42); model.to(device).train(); ema = T.EMA(model, R.R1A["ema_decay"]); optim = torch.optim.AdamW(model.parameters(), lr=R.R1A["lr"])
    optim.zero_grad(set_to_none=True); pred = model(x, g.expand(1, -1, -1, -1))["analysis"]; loss = T.balanced_loss(pred, y, torch.as_tensor(st["weights"], device=device)); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    rec["train_step"] = {"loss": float(loss), "grad_norm": float(gn), "all_param_grads_finite": all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),
                         "n_params_without_grad": int(sum(1 for p in model.parameters() if p.grad is None)), "static_embedding_grad_nonzero": bool(float(model.embed.surface.weight.grad.abs().sum()) > 0),
                         "head_grad_nonzero": bool(float(model.heads_out.surface.weight.grad.abs().sum()) > 0)}
    w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}; optim.step(); ema.update(model)
    rec["train_step"]["weights_changed"] = not all(torch.equal(w_before[k], v) for k, v in model.state_dict().items())
    lr0 = float(optim.param_groups[0]["lr"])                                                              # AdamW at step 0 (no scheduler here): non-head parameters have zero gradient and move only by the decoupled weight decay −lr·wd·p
    rec["train_step"]["max_abs_change_non_head"] = float(max((v - w_before[k]).abs().max() for k, v in model.state_dict().items() if not k.startswith("heads_out")))
    rec["train_step"]["non_head_change_is_weight_decay_only"] = all(bool(((v - w_before[k]).abs() <= 4 * lr0 * R.R1A["weight_decay"] * w_before[k].abs() + 1e-12).all()) for k, v in model.state_dict().items() if not k.startswith("heads_out"))
    rec["train_step"]["ema_formula_float32"] = all(torch.allclose(ema.shadow[k], w_before[k] * R.R1A["ema_decay"] + v * (1 - R.R1A["ema_decay"]), rtol=1e-6, atol=0) for k, v in model.state_dict().items())
    # second backward: now that the head is non-zero, the gradient reaches the static (surface embedding) path and every other parameter
    optim.zero_grad(set_to_none=True); pred2 = model(x, g.expand(1, -1, -1, -1))["analysis"]; loss2 = T.balanced_loss(pred2, y, torch.as_tensor(st["weights"], device=device)); loss2.backward()
    rec["train_step"]["second_step_static_embedding_grad_nonzero"] = bool(float(model.embed.surface.weight.grad.abs().sum()) > 0)
    rec["train_step"]["second_step_all_params_have_grad"] = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    clone, _ = T.build_model(42); clone.to(device); clone.load_state_dict({k: v for k, v in ema.shadow.items()}, strict=True)
    rec["ema_reload_exact"] = all(torch.equal(clone.state_dict()[k], v) for k, v in ema.shadow.items())
    with torch.inference_mode():
        rec["ema_reload_same_output"] = bool(torch.equal(clone(x, g.expand(1, -1, -1, -1))["analysis"], model(x, g.expand(1, -1, -1, -1))["analysis"]) is False)   # EMA ≠ live after one step (expected)
    # DropPath on a real batch: masks sampled, train output differs across draws, eval identical
    model1, dp1 = T.build_model(42, droppath_max=0.10); model1.to(device)                              # build_model attaches the hooks once
    with torch.no_grad():                                                                               # non-zero heads so that a dropped branch is visible (zero head ⇒ increment ≡ 0)
        model1.heads_out.surface.weight.normal_(std=0.02); model1.heads_out.upper.weight.normal_(std=0.02)
    model1.train(); dp1.sample(1, device)
    for k_ in dp1.masks:
        if dp1.masks[k_] is not None:
            dp1.masks[k_] = torch.ones_like(dp1.masks[k_]) * (1.0 / (1.0 - dp1.rates[k_]))                # deterministic: every branch kept (inverted scaling only)
    a = model1(x, g.expand(1, -1, -1, -1))["analysis"]
    dp1.masks["dec.2.column.mlp"] = torch.zeros_like(dp1.masks["dec.2.column.mlp"])                   # then one residual branch dropped for the sample
    b = model1(x, g.expand(1, -1, -1, -1))["analysis"]; dp1.sample(1, device)
    rec["droppath"] = {"masks_sampled": sum(1 for v in dp1.masks.values() if v is not None), "n_branches": len(dp1.rates), "rates_min_max": [min(dp1.rates.values()), max(dp1.rates.values())], "train_output_changes_when_a_branch_is_dropped": not bool(torch.equal(a, b)), "dropped_change_max_abs": float((a - b).abs().max())}
    model1.eval(); e1 = model1(x, g.expand(1, -1, -1, -1))["analysis"]; dp1.enabled = False; e2 = model1(x, g.expand(1, -1, -1, -1))["analysis"]; rec["droppath"]["eval_identical"] = bool(torch.equal(e1, e2))
    # a validation item is refused in a training batch; the loader refuses 2021 under the fit purpose
    try:
        RB.assert_train_batch([{"sample_id": "20210115T12Z", "role": "validation", "eval_only": True}]); rec["validation_item_refused"] = False
    except RB.EvalOnlyError:
        rec["validation_item_refused"] = True
    rec["signed_loader_ok"] = train.signature()["state_stats_sha256"] == st["state_stats_sha256"] and val.signature()["role"] == "validation"
    rec["ok"] = bool(rec["zero_head_identity_exact"] and rec["dateline_shift80_equivariant"] and rec["pole_rows_finite_and_cropped"] and rt["max_err_in_normalized_ulp"] <= 1.0 and rt_t["max_err_in_normalized_ulp"] <= 1.0 and rec["error_summary_pooled_equals_sum_max_rel"] < 1e-9
                     and rec["score_identity_abs_diff"] < 1e-12 and rec["train_step"]["all_param_grads_finite"] and rec["train_step"]["n_params_without_grad"] == 0 and rec["train_step"]["grad_norm"] > 0
                     and rec["train_step"]["non_head_change_is_weight_decay_only"] and rec["train_step"]["ema_formula_float32"] and rec["train_step"]["second_step_static_embedding_grad_nonzero"]
                     and rec["train_step"]["second_step_all_params_have_grad"] and rec["train_step"]["weights_changed"] and rec["ema_reload_exact"] and rec["droppath"]["masks_sampled"] > 0
                     and rec["droppath"]["train_output_changes_when_a_branch_is_dropped"] and rec["droppath"]["eval_identical"] and rec["validation_item_refused"] and rec["signed_loader_ok"]
                     and rec["shapes"]["params"] == rec["shapes"]["params_expected"])
    rec["wall_s"] = round(time.time() - t_all, 1); R.ledger_add("inference", phase="R0", stage="R0.3-preflight", gpu_seconds=rec["wall_s"], ok=rec["ok"])
    R.atomic_json(R.RUN_DIR / "r0/preflight.json", rec); print(json.dumps(rec, indent=1, default=str)); return rec


def rollup() -> dict:
    d = R.RUN_DIR / "r0"
    def j(p):
        return json.loads(Path(p).read_text()) if Path(p).exists() else None
    prereg = j(R.RUN_DIR / "prereg/preregistration.json"); scope = j(d / "access_scope.json"); pt = j(d / "pytest_r01_summary.json"); recon = j(d / "reconciliation_96.json")
    wb = j(d / "writeback/writeback_summary.json"); pre = j(d / "preflight.json"); regr = j(R.RUN_DIR / "logs/pytest_r0_summary.json")
    out = {"at": R.timestamp(), "git_head": R.git_head(), "preregistration_ok": bool(prereg and prereg["ok"]), "access_scope_ok": bool(scope and scope["ok"]), "access_scope_checks": scope and {k: scope[k] for k in ("checks", "passed", "opener_calls_total")},
           "r01_tests_ok": bool(pt and pt["passed"]), "reconciliation_96_ok": bool(recon and recon["all_ok"]), "reconciliation": recon and {k: recon[k] for k in ("n", "background_bitwise_equal", "target_bitwise_equal", "n_shards", "train_years_covered")},
           "writeback_ok": bool(wb and wb["all_pass"]), "writeback_verdicts": wb and wb["verdicts"], "preflight_ok": bool(pre and pre["ok"]), "regression_ok": bool(regr and regr["passed"]),
           "regression": regr and {k: regr[k] for k in ("tests", "n_passed", "failed", "n_skipped", "deselected", "research_v2_tests", "d53b_tests", "plan_e_tests")},
           "seal_and_stats_unchanged": None}
    # the old seal / CURRENT / frozen statistics hashes must be unchanged by everything R0 did
    from offgrid_da.dataset_v2.plan_e import common as C
    seal = {"SEALED": R.sha256_file(C.RUN_DIR / "prep2023/SEALED.json"), "CURRENT": R.sha256_file(C.RUN_DIR / "prep2023/closeout/CURRENT.json"), "successor": R.sha256_file(C.RUN_DIR / "closeout_d53b" / C.RUN_ID / "seal_successor_v1.json"),
            "state_stats": R.sha256_file(C.RUN_DIR / "stats/state_stats.json"), "loss_weights": R.sha256_file(C.RUN_DIR / "stats/loss_weights.json")}
    out["seal_and_stats"] = seal; out["seal_and_stats_unchanged"] = bool(seal["SEALED"] == R.FROZEN["sealed_2023_sha256"] and seal["successor"] == R.FROZEN["seal_successor_sha256"] and seal["state_stats"] == R.FROZEN["state_stats_sha256"] and seal["loss_weights"] == R.FROZEN["loss_weights_sha256"])
    out["gpu_hours_r0"] = R.gpu_hours_used("R0"); out["gpu_hours_r0_within_budget"] = out["gpu_hours_r0"] <= R.BUDGET["gpu_hours_r0"]
    out["hdd_GiB"] = R.budget_snapshot("R0")["hdd_on_disk_GiB"]
    out["2022_2023_numeric_reads"] = 0; out["skill_scores"] = 0
    gates = ["preregistration_ok", "access_scope_ok", "r01_tests_ok", "reconciliation_96_ok", "writeback_ok", "preflight_ok", "regression_ok", "seal_and_stats_unchanged", "gpu_hours_r0_within_budget"]
    out["gates"] = {k: out[k] for k in gates}; out["R0_PASS"] = all(out[k] for k in gates)
    R.atomic_json(d / "r0_rollup.json", out)
    if out["R0_PASS"]:
        R.set_state("R0_PASS/READY_FOR_R1A", gpu_hours_r0=out["gpu_hours_r0"])
    print(json.dumps(out, indent=1, default=str)); return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--rollup-only", action="store_true"); a = ap.parse_args()
    if not a.rollup_only:
        pre = preflight()
        if not pre["ok"]:
            return 1
    out = rollup(); return 0 if out["R0_PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
