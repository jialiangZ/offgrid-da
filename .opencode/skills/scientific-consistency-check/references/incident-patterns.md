# Incident patterns — what went wrong in this project, and the check that catches it

Generalised from the experiment logs (paths under `docs/experiment_logs/`, `docs/`).  Each pattern lists the incidents, how it
looked, why the existing tests missed it, and the counter-check the ledger now requires.  "Tests passed while wrong" is the rule,
not the exception — every incident below satisfied shape / run / loss / green tests at the time.

**Policy since 2026-12-26:** these incident examples are historical. For new GPU work, diagnose the actual execution path directly on an idle permitted GPU 2/3 instead of requiring CPU-first smoke or duplicate CPU replay. Pure CPU references still have value when independently checking a mathematical result; they are not a mandatory prior stage. See AGENTS.md.

## P1 · Unit or domain mixing across a module boundary

- **R1b (2026-12-25)**: the model normalised the corrected state with the decade mean/std *before* interpolating it to the stations
  (`h_norm ≈ 0.3`) and subtracted it from the *physical* observation (290 K), then standardised with *physical* innovation statistics:
  `d_norm ≈ 83.8` instead of `0.238`; REAL innovations had magnitude 10²–10⁴. META zeroed y/d and was unaffected; B1 statistics used the
  physical operator (`data.py`) and replayed bitwise; the torch operator test passed (it tested interpolation on a dimensionless
  field); the loss decreased; REAL ≈ META was *interpreted scientifically* ("measurements add nothing"). Found by a research-side
  source review. Fix: `h_phys = H(x_phys)` beside the bitwise-kept `h_norm`; `innovation_contract` in the config → signature.
- **old-A with decade statistics (R1a.4 D1)**: the legacy arm was evaluated with the new normalisation instead of its own 2018–2020
  statistics (caught by the baseline replay anchor).
- **step2 local baseline**: dewpoint (var 3) corrected as MSLP (var 4) — `KNOWN_ISSUES.md` #7.
- **Counter-check**: name every tensor with unit / domain; innovation test with the *actual encoder input* against an independent
  operator on a physically scaled field; invariance: the physical innovation does not change with the state normalisation constants;
  counter-example: the normalised-background formula fails. Ledger: `normalization.innovation_and_units`, `core.*`.

## P2 · Index without a namespace used as an identity

- **R1b held-out scoring (2026-12-25)**: `metar_view.build_cycle` rebuilds `station_id` per cycle, so `station_idx` is LOCAL; the
  scorer accumulated by that integer across 1,460 cycles → "5,150 stations" (frozen list 1,137); station-equal metrics invalid.
- **Traditional DA regions**: `(south, north, west, east)` compared as `(north, south, …)` → empty region masks.
- **Plan E D53b F3 / #19**: field names `records/tokens/heldout` vs `n_records/n_tokens_context_latest/n_heldout`; backgrounds looked
  up in the wrong directory → "0 complete".
- **step7 summariser**: `da12_s43` misaligned by position, treated as NC.
- **Counter-check**: a ≥2-cycle fixture in which membership changes; aggregate by the frozen global id → invariant to ordering; by
  local index → merged / split (counter-example). Key by name, never by position; tuple-order assertions. Ledger: `identity.stable_ids`.

## P3 · Structure lives outside `state_dict`

- **step5 evaluation (2026-11-12)**: `load_model` rebuilt the model from hard-coded `MODEL_CFG` (radius 1000 km / 80 neighbours);
  the multiscale schedules are non-parameter hyperparameters → weights ran in the wrong neighbourhood → T2M "worsened" vs the
  trainer's +3 %. First report voided.
- **Counter-check**: signature covers every behavioural argument (config, schedules, statistics sha, code sha, seed); resume / load
  refuses a mismatch; evaluator restores structure from the checkpoint's own config; anchor self-check vs the trainer's number.
  Ledger: `training.checkpoint_and_signature`.

## P4 · Cache / signature does not cover every content parameter

- **Dataset V1.0.1 P1**: the derived-cache signature lacked the source set / strict mode / held-out → a single-source cache served a
  three-source read (aircraft / drifter silently missing); the hit path skipped the strict checks.
- **Plan E signature drift**: adding an env-var override to a signed source changed the obs_time cache and V1 view signatures → 4 H6
  tests failed; `load_config` resolving a symlink changed every historical dataset signature (fixed to resolve the parent only).
- **Counter-check**: perturb each parameter → key must change; hit path == miss path strictness; stale / corrupt refused. Ledger:
  `data.cache_signature`, `utils.config_and_reproducibility`.

## P5 · Denominator / weighting convention

- **Round-1 E2**: divided by row weights instead of broadcast cell weights (7.16 K vs 0.46 K).
- **AIFS P2**: `mean()` (N·M) vs Σcosφ·M → factor 0.798; published 0.3513 K was incomparable (true ≈ 0.440).
- **`den_of_mask` (2026-12-24)**: `latw[0,0,:,None]` → [121,1,1] weight → stratum denominator 121× too large, stratum RMSE √121 too
  small (relative comparisons unaffected, absolute stratum scores wrong).
- **Traditional DA context RMSE**: SSE over all context obs, denominator = thinned count → ×1.97.
- **Phase 1A.1 E7**: "group RMSE" described as a weighted mean but is a contribution sqrt(Σw·MSE); E4 hard-coded best epoch 30.
- **1,460 vs 365×00Z subsets** reported as "different conventions" (different denominators).
- **Counter-check**: hand-computed small cases (single cell, equator-only = unweighted, two levels with different denominators,
  Σcosφ·n_lon·n_cycles exactly); every number states its denominator; numbers with different denominators / subsets never compared.
  Ledger: `evaluation.denominators_and_pooling`.

## P6 · Comparison direction and decision logic

- **Phase 1A.2 R1**: relative gain by a "high/low sorted" bootstrap → direction depended on sort order; a losing arm could be
  registered. **Phase 1A.1 E5**: `max` instead of `min` judgement; threshold written for "gain vs background" applied to DA−NC.
- **Counter-check**: direction fixed by name with metadata; shadow decision under adversarial orderings (S wins, ties, reversed dict);
  thresholds bound to the exact difference they were written for. Ledger: `comparison_direction_and_sign`.

## P7 · Time / coverage semantics of upstream files and axes

- **NNJA same-name file (C0+)**: covers ≈ t−3h15…t → the 3–6 h slots were always empty (A 11,907 → 19,304 tokens after the fix).
- **AIFS P1**: inputs [t−6h, t] → forecast valid t+6h (6 h date misalignment, RMSE 2.4 K); R0.2 continuation `init = t−6h`.
- **Phase 1A.1 F1**: a per-arm time map built from date sets → strict UTC 6 h axis validation; timezone-shifted / missing-phase /
  duplicate files refused.
- **Plan E**: a manifest boundary object without `bytes` → the decoder skipped 2022-12-31T18Z and recorded a false gap; cross-year
  tail shards linked too late → 1,459 instead of 1,460 backgrounds in 2019.
- **da_11 radius schedule**: `topk` picks the nearest k anyway; the radius is an admission mask → the experiment tested a
  neighbour-count schedule, not a radius schedule (interpreted wrong).
- **Counter-check**: per-cycle join manifest ↔ record ↔ cache key ↔ file name ↔ reference time coordinate; boundary objects decoded
  explicitly; validity-time assertion on every artefact; "t+6h contributes 0" coverage probes; semantics of a knob proven by a
  test, not by its name. Ledger: `data.window_and_receipt`, `evaluation.time_axis_alignment`, `forecast_contract`.

## P8 · Masks and zeroing applied to the wrong dimension / variable

- **C0 Meta arm**: `logp` classified as a numeric dim and would have been zeroed; **C0/C0+**: masked (MASKSTID) buoy platforms merged
  by (platform, minute) dedup (4,139 → 4,867 tokens after the fix); **AIFS P0**: zero-filling absent wave-band channels injected
  +0.072 K noise; **fp16 test**: a `(240,)` vs `(121, 240)` broadcast produced a false "21 K collapse".
- **Counter-check**: per-variable zeroing map tested variable by variable; masked record with an extreme value contributes exactly
  zero to every feature; mask partitions sum to the parent; dtype range vs physical range (msl ~1e5 Pa, z up to 2e5 m²·s⁻² exceed
  fp16). Ledger: `data.masks_and_missing`, `model.control_arm_invariance`.

## P9 · Decoding / mapping of a quantity to the wrong physical meaning

- **NNJA IOB* buoy reports (V1.0.1 P2)**: only high-precision location descriptors 005001/006001; the decoder read coarse
  positions and did not classify `IOB` → buoys dropped (×9 after the fix). **B2**: NCEP 011031–033 are DGOT turbulence, not u/v.
  **AIFS P1**: channel order reverse-engineered; latitude north-first vs south-first. **`ascatt`** is soil moisture, not wind.
- **Counter-check**: decoded column ↔ quantity ↔ unit asserted with a known report; conventions (wind "from") tested; QC ranges in
  the unit they are written in (PMSL 88000–108000 Pa). Ledger: `data.decoding_and_units`.

## P10 · Access / split isolation enforced too late

- **Alias stations (obs_time_pilot)**: same-location stations with different ICAO codes carried mixed context / held-out roles →
  held-out not independent (7 frozen alias groups). **D53b F1**: SEALED / OPEN not checked for `prep2023`; the old "32/32 negative
  tests" contained 0 seal-gate proofs (12 illegal-kind, 2 path failures, …). **D53b F4**: a provisional `NC_READY + reload_pending`
  accepted by loaders. **Synthetic test wrote into the real run root** through a module-level `CURRENT` constant.
- **Counter-check**: refusals proven before any path / IO with opener spies, classified by legal vs illegal kind; held-out / alias
  exclusion asserted on the inputs; terminal-state-only loaders; tests write only into temporary roots. Ledger: `data.split_and_access`.

## P11 · Anomaly read as science

- **R1b "REAL ≈ META"** (unit bug, P1); **AIFS P2 "STOP"** (downscaling convention + denominator); **Round 1 "k ≈ 0.95 fully
  explains"** (not reproducible; 0.78–0.83); **C0 "ocean proxy"** (no METAR within 300 km) replaced by ERA5 lsm; **da_09 / step2
  best = last step** (cosine-LR tail, not under-training).
- **Counter-check**: treat an identical control, a suspiciously clean closure, or a metric contradicting the trainer as a bug
  hypothesis; require a synthetic positive control showing the effect is detectable; run the gate for the touched areas before
  interpreting.

## Also worth remembering

- **Precision / device semantics**: CUDA FMA vs CPU float64 gave a 1e-5 Pa residual on 1e5 Pa fields; `_hxc_phys` float32 cast
  rounds ≤ 0.004 Pa; bf16 run-to-run noise (ratio 0.79) → acceptance by noise envelope, not bitwise. Compare in float64 on the CPU
  for statistics; state tolerances in the unit of the quantity and justify them.
- **Resource discipline** counts as consistency: unpinned tests landed on GPU 0 three times; `CUDA_VISIBLE_DEVICES` relative index 0
  vs physical 2; use only an idle permitted card for GPU diagnostics and keep the device-independent formal regression distinct from debugging.
- **Tests that assert the wrong thing**: an empty check that "passes", a sensitivity check that chained-indexes without writing back
  (reports 0.0), a gradient check that modifies the weights under test — every contract test needs its negative arm actually run.
