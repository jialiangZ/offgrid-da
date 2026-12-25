# Incident patterns — what went wrong here, and the check that catches it

Generalised from `docs/experiment_logs/` and `docs/`. Every incident below passed shape / run / loss / green tests at the time —
"tests passed while wrong" is the rule. Each pattern: the incidents, the counter-check, the ledger area.
Policy since 2026-12-26: these examples are historical; new GPU work is diagnosed on an idle GPU 2/3, not through CPU-first smoke
(AGENTS.md). Device-independent references still check a mathematical result on their own merit.

## P1 · Unit or domain mixing across a module boundary

- **R1b (2026-12-25)**: the state was normalised *before* interpolation (`h_norm ≈ 0.3`) and subtracted from the *physical*
  observation (290 K), then standardised with *physical* statistics — `d_norm ≈ 83.8` instead of `0.238`, REAL innovations 10²–10⁴.
  Statistics used the physical operator and replayed bitwise; the operator test passed (dimensionless field); loss fell; "REAL ≈
  META" was read as science. Found by source review. Fix: `h_phys = H(x_phys)` beside the kept `h_norm`; contract in the signature.
- **R1a.4 D1**: legacy arm evaluated with the new decade statistics instead of its own (caught by the baseline anchor).
- **step2**: dewpoint (var 3) corrected as MSLP (var 4) — `KNOWN_ISSUES.md` #7.
- **Counter-check**: name every tensor with unit / domain; test the *actual encoder input* against an independent operator on a
  physically scaled field; oracle — the physical innovation is independent of the state's normalisation constants. Ledger:
  `normalization.innovation_and_units`, `core.*`.

## P2 · Index without a namespace used as an identity

- **R1b held-out scoring**: `station_idx` is rebuilt per cycle (local); accumulated across 1,460 cycles it gave "5,150 stations"
  (frozen list 1,137) and invalid station-equal metrics.
- **Traditional DA regions**: `(south, north, west, east)` compared as `(north, south, …)` → empty region masks.
- **Plan E D53b**: wrong field names (`records/tokens/heldout` vs `n_records/…`) and a wrong directory → "0 complete".
- **step7 summariser**: `da12_s43` aligned by position, treated as NC.
- **Counter-check**: a ≥2-cycle fixture with changing membership; aggregation by the frozen global id is permutation-invariant, by
  local index it merges / splits (counter-example). Key by name, never by position. Ledger: `identity.stable_ids`.

## P3 · Structure lives outside `state_dict`

- **step5 evaluation (2026-11-12)**: `load_model` rebuilt the model from hard-coded `MODEL_CFG`; the multiscale schedules are
  non-parameter hyperparameters → weights ran in the wrong neighbourhood → T2M "worsened" vs the trainer's +3 %. Report voided.
- **Counter-check**: signature covers every behavioural argument (config, schedules, statistics sha, code sha, seed); resume / load
  refuses mismatches; structure comes from the checkpoint's own config; anchor self-check against the trainer's number. Ledger:
  `training.checkpoint_and_signature`.

## P4 · Cache / signature misses a content parameter

- **V1.0.1 P1**: cache signature lacked source set / strict mode / held-out → a single-source cache served a three-source read.
- **Plan E**: an env-var override in a signed source changed the obs_time and V1 view signatures; `load_config` resolving a symlink
  changed every historical dataset signature (now resolves the parent only).
- **Counter-check**: perturb each parameter → key must change; hit path as strict as miss path. Ledger: `data.cache_signature`,
  `utils.config_and_reproducibility`.

## P5 · Denominator / weighting convention

- **Round-1 E2**: row weights instead of broadcast cell weights (7.16 K vs 0.46 K).
- **AIFS P2**: `mean()` (N·M) vs Σcosφ·M → factor 0.798; a published 0.3513 K was incomparable (true ≈ 0.440).
- **`den_of_mask`**: a [121,1,1] weight → stratum denominator 121× too large, stratum RMSE √121 too small.
- **Traditional DA**: SSE over all context obs, denominator = thinned count → ×1.97.
- **Phase 1A.1**: "group RMSE" is a contribution sqrt(Σw·MSE), not a weighted mean (E7); best epoch hard-coded (E4); 1,460 vs
  365×00Z subsets reported as "different conventions".
- **Counter-check**: hand-computed small cases (single cell, equator-only = unweighted, two levels with different denominators);
  every number states its denominator; different denominators / subsets are never compared. Ledger:
  `evaluation.denominators_and_pooling`.

## P6 · Comparison direction and decision logic

- **Phase 1A.2 R1**: gain computed by a "high/low sorted" bootstrap → direction followed the sort order, a losing arm could be
  registered. **1A.1 E5**: `max` instead of `min`; a threshold written for "gain vs background" applied to DA−NC.
- **Counter-check**: direction fixed by name; shadow decision under adversarial orderings; thresholds bound to the exact difference
  they were written for. Ledger: `comparison_direction_and_sign`.

## P7 · Time / coverage semantics of upstream files and axes

- **C0+**: NNJA same-name files cover ≈ t−3h15…t → the 3–6 h slots were always empty (A 11,907 → 19,304 tokens after the fix).
- **AIFS P1 / R0.2**: inputs [t−6h, t] → forecast valid t+6h; continuation initialised at t−6h.
- **Phase 1A.1 F1**: per-arm time maps built from date sets → strict UTC 6 h axis; shifted, missing-phase and duplicate files refused.
- **Plan E**: a boundary object without `bytes` skipped 2022-12-31T18Z; cross-year tail shards linked late → 1,459 of 1,460 backgrounds.
- **da_11**: `topk` picks the nearest k regardless of radius → a neighbour-count schedule was interpreted as a radius schedule.
- **Counter-check**: per-cycle join manifest ↔ record ↔ cache key ↔ file name ↔ reference time; decode boundary objects explicitly;
  assert validity time on every artefact; probe "t+6h contributes 0"; prove a knob's semantics by a test, not its name. Ledger:
  `data.window_and_receipt`, `evaluation.time_axis_alignment`, `forecast_contract`.

## P8 · Masks and zeroing on the wrong dimension / variable

- **C0**: `logp` classed as numeric and would have been zeroed in the Meta arm; masked buoy platforms merged by (platform, minute)
  dedup (4,139 → 4,867 tokens after the fix). **AIFS P0**: zero-filled wave-band channels injected +0.072 K. **fp16 test**: a
  `(240,)` vs `(121, 240)` broadcast raised a false "21 K collapse".
- **Counter-check**: zeroing map tested variable by variable; an extreme value behind a mask contributes exactly 0; mask partitions
  sum to their parent; dtype range vs physical range (msl ~1e5 Pa, z up to 2e5 m²·s⁻² exceed fp16). Ledger: `data.masks_and_missing`,
  `model.control_arm_invariance`.

## P9 · A decoded quantity mapped to the wrong physical meaning

- **V1.0.1 P2**: IOB* buoy reports carry only high-precision descriptors 005001/006001; the decoder read coarse positions and
  ignored `IOB` → buoys dropped (×9 after the fix). **B2**: 011031–033 are DGOT turbulence, not u/v. **AIFS P1**: channel order and
  latitude direction reverse-engineered. **`ascatt`** is soil moisture, not wind.
- **Counter-check**: assert column ↔ quantity ↔ unit on a known report; test conventions (wind "from"); QC ranges in their written
  unit (PMSL 88000–108000 Pa). Ledger: `data.decoding_and_units`.

## P10 · Access / split isolation enforced too late

- **obs_time_pilot**: same-location stations with different ICAO codes held mixed roles → held-out not independent (7 frozen alias
  groups). **D53b F1**: SEALED / OPEN unchecked for `prep2023`; the "32/32 negative tests" held 0 seal-gate proofs. **F4**: a
  provisional `NC_READY + reload_pending` accepted by loaders. A synthetic test wrote into the real run root via a module constant.
- **Counter-check**: refusals proven before any path / IO with opener spies, classified by legal vs illegal kind; alias exclusion
  asserted on the inputs; terminal-state-only loaders; tests write only to temporary roots. Ledger: `data.split_and_access`.

## P11 · Anomaly read as science

- "REAL ≈ META" (P1); the AIFS P2 "STOP" (convention + denominator); "k ≈ 0.95 fully explains" (not reproducible, 0.78–0.83);
  the C0 "ocean proxy" (no METAR within 300 km, replaced by ERA5 lsm); best = last step (cosine-LR tail, not under-training).
- **Counter-check**: an identical control, a suspiciously clean closure or a metric contradicting the trainer is a bug hypothesis
  first; show a synthetic positive control can detect the effect; run the gate for the touched areas before interpreting.

## Also worth remembering

- **Precision**: CUDA FMA vs CPU float64 left a 1e-5 Pa residual on 1e5 Pa fields; a float32 cast rounds ≤ 0.004 Pa; bf16 run-to-run
  noise (ratio 0.79) → accept by noise envelope, not bitwise. State tolerances in the unit of the quantity and justify them.
- **Device discipline is consistency**: unpinned tests reached GPU 0 three times; a relative `CUDA_VISIBLE_DEVICES=0` is physical
  card 2 under the service pin.
- **Tests that assert the wrong thing**: an empty check that "passes", a sensitivity check that never writes back (reports 0.0), a
  gradient check that modifies the weights under test — every contract test runs its negative arm.
