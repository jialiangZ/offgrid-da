---
name: scientific-consistency-check
description: >-
  Project skill of offgrid-da: keep the physical meaning, mathematical definition, tensor semantics and code implementation of every
  quantity consistent along the whole research computation pipeline — data loading / preprocessing / variable mapping / units /
  time-space alignment / sampling / masks / splits, normalisation and statistics scope, model tensor operations (shape, dim order,
  channels, pressure levels, reshape / permute / broadcast / attention / residual / write-back), training and evaluation (gradients,
  frozen parts, control arms, targets, metric formulas, units, denominators), and the interfaces between modules. Also carries the
  project's device policy (2026-12-26): GPU code is debugged ONLY on an idle permitted GPU 2/3, NEVER on the CPU — a CPU run of GPU code
  is not a debugging step and not evidence; the consistency gate is a formal-launch requirement, not a precondition for GPU debugging.
  Use it whenever code that carries data is added or changed (src/, scripts/, configs/), when debugging or smoke-testing anything that
  runs on a GPU, BEFORE launching a formal training / evaluation / data build, and when a result looks too clean, contradictory, or
  "shape ok but wrong". Triggers: 一致性检查, 科学一致性, 新息, 归一化, 单位, 量纲, 张量语义, shape, 站点身份, 分母, 契约, 数据流,
  调试, 冒烟, 预检, CPU 调试, GPU 2, GPU 3, debug, smoke, preflight, CPU, GPU-first, launch, 启动, consistency check, contract,
  innovation, normalisation, unit, layout, identity, denominator, interface.
---

# Scientific consistency check (offgrid-da)

**Rule (AGENTS.md "Scientific Consistency Check"):** a formal training / evaluation / data build may be launched only with a `PASS`
record of `python scripts/consistency_check.py --diff <base>` attached to its run record / preregistration. Shape-correct, code that
runs, a loss that decreases, two arms that behave identically, or a single function test passing are **never** evidence that an
implementation is correct: in this project every one of those held while the physics was wrong (physical observation minus a
*normalised* background; per-cycle *local* station indices accumulated as global identities; a checkpoint loaded into a hard-coded
structure). Evidence = an independent reference or an analytic known-answer case **plus** a counter-example that the plausible wrong
implementation fails, or an invariance oracle.

## Execution device policy (2026-12-26)

Debug GPU workloads **directly on an idle permitted physical GPU 2 or 3**. **Never debug on the CPU**: for code that will execute on a GPU, a CPU run (dry-run, smoke, replay, forward pass, "CPU-equivalent" check) is not a debugging step, is not evidence about GPU behaviour, and must not be written, requested or accepted as one. No CPU-first preflight, CPU smoke or CPU duplicate replay before GPU debugging. Use a small time-bounded run through the *actual* device, loader, process model and command; verify the result on the same path intended for production. Device-independent static/reference/unit checks remain legitimate scientific evidence where appropriate and the formal consistency gate still applies before formal launch; they do not block the start of GPU diagnostics and are not a debugging stage. Record targeted GPU results with the gate evidence and avoid redundant tests. Follow AGENTS.md device, budget, data-access and authorization rules. Historic pinned protocols remain unchanged.

## When to apply

- Any new or modified code on the data path: `src/offgrid_da/**`, pipeline scripts under `scripts/`, dataset / forecast configs.
- Before a formal run (training, evaluation, data build / freeze / cache) — run the gate and attach the record.
- When reviewing results: an arm that equals its control, a suspiciously clean closure, a metric that contradicts the trainer's own
  number — treat it as a bug hypothesis first and run the gate for the touched areas.
- When a check FAILS: fix the implementation or the test's *reference*, never the tolerance without a written float-precision reason.

## Procedure (do these in order; keep the artefacts)

1. **Scope.** `python scripts/consistency_check.py --list [--diff REF]` → the changed files, the ledger areas they touch and the tests
   that will run. A changed library / script / config file that no area claims is a FAIL by design: map it to an area in
   `configs/consistency_ledger.yaml` (one line) if it carries data semantics, or to `non_compute` if it does not. `--audit` lists
   unmapped files.
2. **Trace the data flow.** Follow every quantity the change touches from its source to its consumer and write, at each boundary,
   one line: `quantity | unit or domain (physical K/Pa/m·s⁻¹, or normalised — with the statistics it refers to) | shape + dim order |
   identity namespace (global frozen id vs per-file index) | denominator / mask`. Mark every point where the domain changes
   (physical ↔ normalised), where an index is reused, where a mask is applied, where a shape is reshaped or broadcast. Use
   `references/checklist.md` for the questions per area. This trace is part of the change's record.
3. **Secure the evidence.** For every contract the trace crosses, make sure a relevant contract test or targeted GPU integration witness in the matching area
   provides (a) an independent reference or an analytic known-answer case and (b) a counter-example or invariance oracle. Reuse the
   existing tests the ledger references; add a test only for a gap (put it in `tests/test_consistency_contracts.py`, marker
   `consistency`, or next to the module's tests and reference it from the ledger). The current ledger references device-independent tests and validates their existence. For GPU code, use the real pinned-GPU path directly for diagnostic testing and record the targeted GPU evidence separately rather than requiring a CPU replica first.
4. **Run the gate.** `python scripts/consistency_check.py` while the change is still uncommitted / unpushed, or with `--diff <the
   commit before the change>` (default `--diff origin/main`; device-independent formal regression, not a preflight for GPU debugging). Read the printed
   status and the record (`outputs/consistency/<UTC>_<head7>_<status>.json`, sha256 printed):
   - `PASS` — every static check holds, every changed library / script / config file is mapped, pytest exited 0 and every collected
     test ran exactly once and passed. The record is bound to the effective code (sha256 over src/, scripts/, configs/, tests/, the
     skill), the environment, the ledger and the frozen data manifests. Attach path + sha to the run record / preregistration
     (`consistency: <path> sha256 <sha>`) and launch through `scripts/launch_guarded.py` (or an entry that calls
     `require_pass_record`); proceed. For a change to the GPU execution path (`gpu_code_touched`), a FORMAL GPU launch also needs the
     targeted pinned-GPU results bound into the record (`--gpu-evidence PATH[:LABEL]`, e.g. the JUnit XML / log of the small run on
     GPU 2/3) — the wrapper refuses otherwise; GPU debugging itself never needs the record.
   - `FAIL` — do not launch. Every line after `FINDING` is a contract violation, an unmapped file, a failing / skipped (= unverified)
     / missing test, or a non-zero pytest exit code. Fix, re-run. `STATIC_PASS` (`--no-tests`) is informational and never sufficient.
   - `NO_CHANGES` — nothing differs from the ref (e.g. already pushed and compared with `origin/main`): the change was NOT covered.
     Re-run with `--diff <pre-change commit>` (`HEAD~N`, the plan / baseline SHA).
   - Any edit after the record (code, scripts, configs, tests, skill) or a change of the ledger / data manifests invalidates it:
     `--require-record [PATH|auto]` re-verifies; `launch_guarded.py` refuses to start.
5. **If the check exposes an old inconsistency:** do not rewrite history — add an erratum pointer at the original passage, mark the
   affected numbers (`INVALIDATED_BY_<cause>`), record the new result separately (AGENTS.md "Historical records"), and add the
   regression that would have caught it.

## What counts as evidence — and what does not

| evidence | example in this repo |
|---|---|
| **reference**: a second implementation on another numerical path | `dataset_v1.operator.state_equiv` (numpy float64) vs the torch `Points` port; `torch_split/flatten_state` vs `dataset_v1.io` |
| **analytic**: a case with a known answer | constant field ⇒ H = const; y = H(x) ⇒ zero innovation; single cell ⇒ unweighted; two levels with different denominators |
| **counter-example**: the plausible wrong implementation must FAIL | y_phys − h_norm gives \|d_norm\| ≫ 1; local-index aggregation merges two stations; a config without the innovation contract is refused |
| **invariance**: must hold regardless of inputs | control arm bitwise unchanged by masked inputs; empty cycle = NC bitwise; permutation of stations changes nothing; physical innovation independent of the normalisation constants |

Not evidence: shapes match, code runs, loss decreases, "both arms agree", a helper tested in isolation while the consumer uses
another quantity, a test whose negative arm was never run, a tolerance widened to pass, a reference whose default differs from the
production rule (e.g. `state_equiv` has **no** surface clamp unless `surface_clamp_hpa=1050` is passed).

## The five areas (questions in `references/checklist.md`)

1. **Data processing / loading** — source and version, preprocessing, variable mapping, units (K / m·s⁻¹ / Pa / m, geopotential
   m²·s⁻² never height, MSLP Pa never station pressure), time window `t−6h < obs ≤ t` and receipt `≤ t+30 min` (open/closed stated),
   the files read must cover the window, spatial alignment on the 1.5° grid (lat 90→−90, lon [0, 360)), interpolation (periodic
   longitude, poles, log-p, 1050 hPa clamp), sampling / indexing, missing values and masks (applied before arithmetic), splits
   (held-out stations and aliases never in inputs, sealed years refused before IO), stable identities (frozen global ids, never
   per-cycle local indices), cache keys cover every content parameter.
2. **Normalisation / training processing** — which statistics (train-only, sha-bound, declared scope), physical ↔ normalised at
   every boundary, innovation in physical units, loss weights = frozen artefact, regularisation applied in the declared domain,
   never mixing physical and dimensionless terms.
3. **Model structure / tensor operations** — for each module the mathematical meaning, shape and dim order of inputs / outputs;
   channel order (4 surface + 6 variables × 13 levels, variable-major) and pressure-level correspondence; semantics of reshape /
   permute / broadcast / concat / attention masks / residual / zero-init identity / increment write-back `xa = xc + Δ` proven by a
   layout test with distinguishable content and an identity test, not by shape.
4. **Training / evaluation** — gradient reaches exactly the trainable parts; frozen parts unchanged (sha); control arms differ only
   in the declared factor (bitwise); prediction target; metric formula, units, ONE denominator (Σcosφ·n_lon·n_cycles; strata =
   Σcosφ over masked cells × n_cycles), pooled SSE then sqrt (never a mean of per-cycle RMSEs), comparison direction fixed by name,
   same sample set / identity / denominator on both sides of every comparison; an evaluation reproduces the trainer's own number
   before any conclusion.
5. **Cross-module / end-to-end** — every interface is a contract written in the ledger (statement + tests); a consumer asserts the
   value it receives against an independent reference on a physically scaled synthetic case; checkpoint / run signatures carry every
   non-parameter determinant of behaviour (config, schedules, statistics sha, code sha, seed) and loaders restore structure from the
   checkpoint's own config.

## Commands

```bash
python scripts/consistency_check.py --list            # what would run for the current diff (default --diff origin/main)
python scripts/consistency_check.py --diff HEAD~1    # cover a change that is already committed (HEAD~N / the plan SHA)
python scripts/consistency_check.py --area evaluation.denominators_and_pooling   # force an area
python scripts/consistency_check.py                  # the gate: static checks + collection-verified contract tests → outputs/consistency/*.json
python scripts/consistency_check.py --audit          # ledger coverage: areas, tests, unmapped library / script / config files
python scripts/consistency_check.py --require-record auto   # launch-time re-verification of the newest PASS record for THIS code
python scripts/consistency_check.py --gpu-evidence <junit-or-log>:<label>   # bind a targeted pinned-GPU result into the record (formal GPU launch)
python scripts/launch_guarded.py --id <id> --gpu 2 -- <command>   # formal launch wrapper (tmux): no valid record → nothing starts
pytest -m consistency -q                              # the contract tests alone (CPU)
```

Records go to `outputs/consistency/` (HDD, git-ignored); quote path + sha256 in the run record. GPU-only tests are excluded from
the ledger (GPU regression tests inside a touched test file are listed in the record and run pinned to GPU 2/3 per AGENTS.md).

## Boundaries

- The skill verifies contracts; it never changes a frozen scientific contract (Dataset V1.0.1, D5 release, protocol thresholds,
  model architectures, seeds, recipes). A check that disagrees with a frozen contract is a finding for the research side.
- Not model- or method-specific: new models / training methods add an area or invariant to the ledger with their own evidence.
- GPU debugging happens on the actual permitted GPU 2/3 only — never on the CPU, never with a CPU-first stage. The formal ledger regression uses device-independent checks and normally takes seconds to minutes. It is not a substitute for actual GPU execution evidence.
- Incidents this generalises from: `references/incident-patterns.md`.
