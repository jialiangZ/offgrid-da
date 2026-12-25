# Checklist — questions to answer while tracing a data flow (skill `scientific-consistency-check`)

One line per boundary: `quantity | unit / domain | shape + dim order | identity namespace | mask / denominator`.
A question the code and its docstrings cannot answer is a finding.

GPU paths are verified on the pinned GPU 2/3, never on the CPU. Analytic references and device-independent unit tests add evidence on
their own merit; they are not a prerequisite for GPU diagnostics.

## 1. Data processing and loading

- **Source**: which file / shard / release and sha; is it the frozen version (V1.0.1 views, D5 months, sealed 2023)? Does one file
  really cover the window (NNJA same-name files cover ≈ t−3h15…t → read t−6h, t, t+6h)? Does the reader assert `valid_time`, schema
  and rule fields (`window_h`, `lower_bound`, `latency_min`)?
- **Mapping and units**: variable id → name → unit → channel defined once and imported everywhere; ids are not channel indices
  (METAR id 0 = T2M = channel 2). K (never °C), m·s⁻¹, Pa (MSLP never hPa or station pressure), m²·s⁻² geopotential (never height).
  Wind u = −s·sin(dir), v = −s·cos(dir); undocumented descriptors are not wind (011031–033 = turbulence). A quantity without a state
  counterpart (Td) is kept with `supported = False`, never substituted or given an innovation.
- **Time and space**: window `t−6h < obs ≤ t`, receipt `≤ t+30 min`, slot k ∈ 1..6 ↔ (t−k h, t−(k−1) h]; grid 121 × 240, lat 90 → −90,
  lon [0, 360) (check a new source's latitude order); interpolation periodic in longitude, no pole extrapolation, log-p between
  levels, invalid outside [50, 1000] hPa, (1000, 1050] clamped to 1000 hPa (`state_equiv` needs `surface_clamp_hpa=1050` explicitly);
  forecast valid = init + lead, shortest 6 h / 12 h lead, end dates exclusive, timezones never mixed.
- **Identity**: an index local to a file / batch / cycle is never aggregated or compared across them — carry the frozen global id;
  sort order stable; permutation of inputs changes nothing.
- **Splits and access**: held-out stations, alias groups and sealed years excluded before anything is computed; eval-only items
  refused before training.
- **Masks**: applied before arithmetic; invalid values are 0 with mask False (never NaN); padded tokens never attended; masked
  platforms not merged; archive gaps are explicit status classes; strata masks partition their parent.
- **Caches**: the key covers every content parameter (sources, strict mode, held-out, format version, signed sources); the hit path
  is as strict as the miss path.

## 2. Normalisation and training processing

- Which statistics (file, sha, fit years / cycles), fitted on the declared split only, verified by the consumer, never refitted.
- Physical or normalised at every boundary, and with which (μ, σ)? Subtract / compare within one domain only: d_phys = y_phys −
  H(x_phys), d_norm = (d_phys − μ_d)/σ_d with *physical* μ_d, σ_d; a normalised background equivalent (h_norm) is a feature, never a
  subtrahend. Oracle: the physical innovation does not change with the state's normalisation constants.
- Loss weights, area weights and metric scales are the same frozen artefact in training and evaluation (sha quoted); physical RMSE =
  normalised RMSE × σ_c, never inverted with a separately fitted σ.
- Regularisation / augmentation / clipping in the declared domain, with the declared probability, shared across arms.

## 3. Model structure and tensor operations

- Per module: meaning, shape and dim order of every input / output, documented and asserted in a test.
- Channels: 4 surface + 6 level variables × 13 levels (variable-major, level-minor); token (p, var) → channel 4 + var·13 + p;
  patch (i, j) → cells (2i+a, 2j+b); the padded 122nd row is cropped, never wrapped.
- reshape / permute proven by a round trip with *distinguishable content* (channel c = c), not by shape.
- broadcast: a [121, 1, 1] weight against [121, 240] silently gives a 121× denominator — assert the denominator analytically
  (single row, single cell, Σcosφ·n_lon).
- Attention: key-padding mask excludes invalid keys; invalid slots (index 0) never overwrite a real neighbour; a query without
  neighbours returns exactly 0; dense-masked path == gathered reference (values and gradients).
- Identity: zero-initialised heads ⇒ identity at init; `xa = xc + Δ` exactly (incl. signed zero); empty observations ⇒ NC output
  bitwise; α = 1 calibration ⇒ bitwise identity; write-back changes only the declared fields and conserves a constant increment.

## 4. Training and evaluation

- Gradients reach exactly the trainable parts (non-zero after the head moves); frozen parts byte-identical (sha).
- Control arms differ only in the declared factor — bitwise invariant to any finite change of the masked-out inputs (outputs and
  gradients); "treatment ≈ control" is a bug hypothesis before it is a result.
- Target, prediction and loss in one declared domain; same batch / sample order / seed across arms.
- Every number states formula, unit and ONE denominator: score = sqrt(Σ_c w_c·SSE_c / D / σ_c²), D = Σcosφ·n_lon·n_cycles (strata:
  Σcosφ over masked cells × n_cycles); pooled SSE then sqrt, never a mean of per-cycle RMSEs; wind = pooled u/v SSE.
- Relative gain fixed by name, r = 100·(J_ref − J_new)/J_ref > 0 = improvement, never by sort order; thresholds bound to the exact
  difference they were written for; group metrics named (contribution sqrt / in-group RMS / share).
- Comparisons share sample set, time axis, backgrounds and denominators; misalignment, duplicates, missing phases or timezone shifts
  are refused even when annual totals match.
- An evaluator reproduces the trainer's own selected-validation number before any conclusion; only validation-selected weights are
  accepted; structure comes from the checkpoint's own config, never hard-coded.

## 5. Cross-module and end-to-end

- Every interface (loader → tokens → encoder → model → loss → metrics → report) is a ledger contract tested on the *consumer's*
  actual input, not only on the helper.
- Signatures / checkpoints carry every non-parameter determinant (model config incl. contracts, schedules, statistics sha, code
  sha, seed, data signatures); resume / load refuses mismatches.
- Critical operators have an independent reference (numpy float64 `state_equiv`, `dataset_v1.io` layouts, analytic OI / Kalman for
  traditional DA); a new operator adds one.
- Pipeline oracles: truth-through-the-chain (ERA5 → operator → innovation ≈ 0), empty-input identity, bitwise replay of a pinned
  implementation (`research_v2/r1b/fixref.py`).
