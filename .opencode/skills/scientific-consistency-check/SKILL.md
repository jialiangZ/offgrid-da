---
name: scientific-consistency-check
description: >-
  offgrid-da project skill: keep physical meaning, mathematical definitions, tensor semantics and code consistent along the whole
  computation pipeline (data loading, mapping, units, alignment, masks, splits, normalisation, model tensor ops, loss, metrics,
  caches, checkpoints, interfaces). Carries the device policy: GPU code is debugged only on an idle GPU 2/3, never on the CPU; the
  consistency gate is required before a formal launch, never before GPU debugging. Use for any change under src/, scripts/,
  configs/, for GPU debugging / smoke / preflight questions, before a formal run, and when a result looks too clean or wrong.
  Triggers: 一致性检查, 科学一致性, 新息, 归一化, 单位, 量纲, 张量语义, shape, 站点身份, 分母, 契约, 数据流, 调试, 冒烟, 预检,
  CPU 调试, GPU 2, GPU 3, debug, smoke, preflight, CPU, launch, 启动, consistency check, contract, innovation, normalisation,
  unit, layout, identity, denominator, interface.
---

# Scientific consistency check (offgrid-da)

A formal training / evaluation / data build launches only with a `PASS` record of `python scripts/consistency_check.py`
(AGENTS.md "Scientific Consistency Check"). Shapes match, code runs, loss falls, arms agree, one test passes — none of it is
evidence: every incident here satisfied all of that (physical observation minus a *normalised* background; *local* station indices
used as global identities; a checkpoint loaded into a hard-coded structure). Evidence = an independent reference or analytic
known-answer case **plus** a counter-example the wrong implementation fails, or an invariance oracle.

## Device policy (2026-12-26)

Debug GPU code **only on an idle GPU 2/3**, through the real device, loader, process and entry point. **Never on the CPU**: a CPU run
of GPU code (dry-run, smoke, replay, forward, "CPU-equivalent") is not a debugging step and not evidence. Device-independent checks
and the gate are formal-launch evidence, not a precondition for debugging. Keep diagnostics time-bounded, keep their output, count
GPU time.

## Procedure

1. **Scope** — `consistency_check.py --list [--diff REF]`: changed files → ledger areas → tests. An unmapped library / script /
   config change is a FAIL: add it to an area of `configs/consistency_ledger.yaml` or to `non_compute` (`--audit` lists gaps).
2. **Trace** — for every quantity touched, one line per boundary: `quantity | unit / domain (physical, or normalised + its
   statistics) | shape + dim order | identity namespace | mask / denominator`; mark domain changes, reused indices, masks,
   reshapes, broadcasts. Questions per area: `references/checklist.md`. The trace belongs to the change record.
3. **Evidence** — every contract the trace crosses needs a test with (a) an independent reference or analytic case and (b) a
   counter-example or invariance. Reuse the ledger's tests; add one only for a gap (`tests/test_consistency_contracts.py`, marker
   `consistency`). GPU behaviour is witnessed on the pinned GPU, not replicated on the CPU.
4. **Gate** — run before pushing, or with `--diff <pre-change commit>`; read the record
   (`outputs/consistency/<UTC>_<head>_<status>.json`):
   - `PASS` → attach `consistency: <path> sha256 <sha>` to the run record; launch via `scripts/launch_guarded.py` or an entry that
     calls `require_pass_record`. If GPU code changed, a formal GPU launch also needs `--gpu-evidence PATH[:LABEL]` (the pinned-GPU
     result) bound in.
   - `FAIL` → do not launch; fix each `FINDING` (contract, unmapped file, failing / skipped / missing test, non-zero pytest exit).
   - `NO_CHANGES` → the diff is empty (already pushed?); re-run with `--diff <pre-change commit>`.
   - Any edit after the record invalidates it; `--require-record [PATH|auto]` re-verifies.
5. **Old inconsistency exposed** → erratum pointer at the original passage, `INVALIDATED_BY_<cause>` on affected numbers, new result
   recorded separately, regression added. History is not rewritten.

## Evidence

| kind | meaning | example |
|---|---|---|
| reference | second implementation on another numerical path | numpy float64 `state_equiv` vs torch `Points`; `torch_split/flatten_state` vs `dataset_v1.io` |
| analytic | known answer | constant field ⇒ H = const; y = H(x) ⇒ zero innovation; single cell ⇒ unweighted |
| counter-example | the wrong implementation must fail | y_phys − h_norm ⇒ \|d_norm\| ≫ 1; local-index keys merge two stations |
| invariance | holds for every input | control arm bitwise unchanged by masked inputs; empty cycle = NC; station permutation |

Not evidence: shapes, runs, falling loss, "arms agree", a helper tested alone while its consumer uses another quantity, a negative
arm never run, a tolerance widened to pass, a reference whose default differs from production (`state_equiv` has **no** clamp
unless `surface_clamp_hpa=1050`).

## Areas (details in `references/checklist.md`)

1. **Data** — source and version, mapping, units (K, m·s⁻¹, Pa; geopotential m²·s⁻² never height; MSLP never station pressure),
   window `t−6h < obs ≤ t`, receipt `≤ t+30 min`, files must cover the window, 1.5° grid (lat 90→−90, lon [0, 360)),
   interpolation (periodic longitude, poles, log-p, 1050 hPa clamp), masks before arithmetic, splits (held-out stations and
   aliases never in inputs; sealed years refused before IO), frozen global ids, cache keys cover every content parameter.
2. **Normalisation** — train-only, sha-bound statistics; physical ↔ normalised stated at every boundary; innovation in physical
   units; frozen loss weights; no mixing of physical and dimensionless terms.
3. **Model tensors** — per module its meaning, shape and dim order; channels = 4 surface + 6 variables × 13 levels
   (variable-major); reshape / permute / broadcast / attention masks / residual / `xa = xc + Δ` proven with distinguishable
   content, not with shape.
4. **Training / evaluation** — gradients reach exactly the trainable parts; frozen parts unchanged; control arms differ only in
   the declared factor (bitwise); one stated denominator (Σcosφ·n_lon·n_cycles; strata over masked cells); pooled SSE then sqrt;
   direction fixed by name; same samples on both sides; an evaluation reproduces the trainer's own number first.
5. **Interfaces** — every interface is a ledger contract; a consumer asserts the value it receives against an independent
   reference; signatures carry every non-parameter determinant (config, schedules, statistics sha, code sha, seed).

## Commands

```bash
python scripts/consistency_check.py --list [--diff REF]        # what the diff would run (default --diff origin/main)
python scripts/consistency_check.py [--diff HEAD~1]            # the gate; pass --diff <pre-change commit> if already committed
python scripts/consistency_check.py --audit                    # ledger coverage and unmapped files
python scripts/consistency_check.py --gpu-evidence FILE:LABEL  # bind a pinned-GPU result (formal GPU launch)
python scripts/consistency_check.py --require-record [PATH|auto] [--for-gpu-run]   # launch-time re-verification
python scripts/launch_guarded.py --id <id> --gpu 2 -- <command>   # formal launch wrapper; no valid record → nothing starts
pytest -m consistency -q                                       # the contract tests alone
```

Records live in `outputs/consistency/` (git-ignored); quote path + sha256 in the run record. GPU regression tests stay outside the
ledger and run pinned to GPU 2/3.

## Boundaries

- Verifies contracts; never changes a frozen contract (Dataset V1.0.1, D5 release, thresholds, architectures, seeds, recipes) — a
  conflict is a finding for the research side.
- Model-agnostic: new models or methods add their own areas and evidence.
- Not a CPU preflight, and not a substitute for GPU execution evidence.
- Incidents generalised from: `references/incident-patterns.md`.
