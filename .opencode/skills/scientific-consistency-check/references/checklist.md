# Checklist — questions to answer while tracing a data flow (skill `scientific-consistency-check`)

Use one line per boundary: `quantity | unit / domain | shape + dim order | identity namespace | mask / denominator`.
A question you cannot answer from the code and its docstrings is a finding, not a footnote.

For GPU paths, verify the relevant contracts directly through the actual pinned GPU 2/3 path; never debug on the CPU — a CPU run of GPU code is not a debugging step and says nothing about GPU behaviour. Use analytic references or device-independent unit tests where they add independent evidence, not as a prerequisite to starting GPU diagnostics.

## 1. Data processing and loading

**Source and version**
- Which file / object / shard / release, with which sha? Is the version the frozen one (V1.0.1 views, D5 months, sealed 2023)?
- Does one upstream file really cover the whole window? (NNJA same-name files cover ≈ t−3h15…t only → read t−6h, t, t+6h.)
- Does the reader assert `valid_time`, schema version and rule fields (`window_h`, `lower_bound`, `latency_min`) of what it opens?

**Variable mapping and units**
- Variable id → name → unit → state channel defined once and imported everywhere? Ids are not channel indices (METAR id 0 = T2M = channel 2).
- K (never °C), m·s⁻¹, Pa (MSLP in Pa, never hPa, never station pressure), m²·s⁻² geopotential (never height), kg·kg⁻¹, Pa·s⁻¹.
- Wind: u = −s·sin(dir), v = −s·cos(dir) ("from" convention); undocumented descriptors are not wind (011031–033 = turbulence).
- A quantity without a state counterpart (Td) is kept but marked `supported = False`; it is never substituted or given an innovation.

**Time and space alignment**
- Window `t − 6 h < obs ≤ t` (open lower, closed upper), receipt `≤ t + 30 min`; slot k ∈ 1..6 ↔ (t−k h, t−(k−1) h].
- Grid 121 × 240, lat 90 → −90, lon [0, 360) (station lon mod 360); latitude order of a new source (north-first vs south-first).
- Interpolation: periodic longitude, no extrapolation at poles, log-p between levels, exact on a level, invalid outside [50, 1000] hPa,
  (1000, 1050] clamped to 1000 hPa; the reference `state_equiv` needs `surface_clamp_hpa=1050` explicitly.
- Forecast: valid = init + lead; the shortest available 6 h / 12 h lead; end dates exclusive; timezone-aware vs naive never mixed.

**Sampling, indexing, identity**
- Is any index local to a file / batch / cycle? It must never be aggregated or compared across them — carry the frozen global id.
- Sort order stable and documented? Permutation of inputs must not change content (test it).
- Held-out stations, alias groups and sealed years excluded *before* anything is computed; eval-only items refused before training.

**Missing values and masks**
- Masks multiply before arithmetic; invalid values are 0 with mask False (never NaN); padded tokens never attended.
- Masked platforms are not merged into one station; archive gaps are explicit status classes, never silent empties.
- Strata masks partition their parent (land + ocean = all; denominators add up).

**Splits and caches**
- Statistics fitted on the declared split only; cache key includes every parameter that changes content (sources, strict mode,
  held-out, format version, signed sources); hit path = miss path strictness.

## 2. Normalisation and training processing

- Which statistics (file, sha, fit years / cycles), and does the consumer verify the sha? Train-only, never refitted.
- At every boundary: is this tensor physical or normalised, and with which (μ, σ)? Subtraction / comparison only within one domain.
  Innovation d_phys = y_phys − H(x_phys); d_norm = (d_phys − μ_d)/σ_d with *physical* μ_d, σ_d. A normalised background
  equivalent (h_norm) is a feature, never a subtrahend of a physical observation.
- Invariance oracle: the physical innovation must not change when the state's normalisation constants change.
- Loss weights / area weights / metric scales are the same frozen artefact in training and evaluation (sha quoted).
- Regularisation / augmentation / clipping applied in the declared domain, with the declared probability, shared across arms.
- Denormalisation: physical RMSE = normalised RMSE × σ_c (per channel); never invert with a separately fitted reference σ.

## 3. Model structure and tensor operations

- Per module: mathematical meaning, shape, dim order of every input / output, written in the docstring and asserted in a test.
- Channel order 4 surface + 6 level variables × 13 levels (variable-major, level-minor); token (p, var) → channel 4 + var·13 + p;
  patch (i, j) → cells (2i+a, 2j+b); the padded 122nd row cropped, never wrapped.
- reshape / permute: proven by a round trip and by *distinguishable content* (channel c = c), not by shape.
- broadcast: a weight of shape [121, 1, 1] against [121, 240] silently produces a 121× denominator — assert the denominator's value
  analytically (single row, single cell, Σcosφ·n_lon).
- Attention: key-padding mask excludes invalid keys; invalid slots carry index 0 and must not overwrite a real neighbour; a query
  without neighbours returns exactly 0; dense-masked path == gathered reference (values and gradients).
- Residual / identity: zero-initialised heads ⇒ identity at init; `xa = xc + Δ` exactly (bitwise incl. signed zero); empty
  observations ⇒ NC output bitwise; α = 1 calibration ⇒ bitwise identity.
- Write-back: only the declared fields change; a constant increment is conserved; down-sampling and seam / pole handling verified.

## 4. Training and evaluation

- Gradients reach exactly the trainable parts (per module, non-zero after the head moves); frozen parts byte-identical (sha).
- Control arms differ only in the declared factor; bitwise invariant to any finite change of the masked-out inputs (outputs and
  gradients); "treatment ≈ control" is a bug hypothesis before it is a result.
- Target, prediction and loss in the same declared domain; same batch / sample order / seed across arms.
- Metric formula, unit and ONE denominator stated with every number: score = sqrt(Σ_c w_c·SSE_c / D / σ_c²), D = Σcosφ·n_lon·n_cycles;
  strata Σcosφ over masked cells × n_cycles; pooled SSE then sqrt — never a mean of per-cycle RMSEs; wind = pooled u/v SSE.
- Relative gain fixed by name: r = 100·(J_ref − J_new)/J_ref > 0 = improvement; never by sort order; thresholds bound to the exact
  difference they were written for; group metrics named (contribution sqrt / in-group RMS / share).
- Comparisons share sample set, time axis, backgrounds and denominators; misalignment / duplicates / missing phases / timezone shift
  refused even when annual totals match.
- An evaluator reproduces the trainer's own selected-validation number (anchor self-check) before any conclusion; only
  validation-selected weights are accepted; structure restored from the checkpoint's own config, never hard-coded.

## 5. Cross-module and end-to-end

- Each interface (loader → tokens → encoder → model → loss → metrics → report) is a ledger contract with tests on the *consumer's*
  actual input (not only the helper function).
- Signature / checkpoint carries every non-parameter determinant: model config incl. contracts, schedules, statistics sha, code sha,
  seed, data signatures; resume / load refuses mismatches.
- Independent reference paths exist for the critical operators (numpy float64 `state_equiv`, `dataset_v1.io` layouts, analytic OI /
  Kalman for traditional DA); new operators add one.
- A pipeline-level oracle: truth-through-the-chain (ERA5 → operator → "innovation" ≈ 0), empty-input identity, bitwise replay of a
  pinned implementation (`research_v2/r1b/fixref.py`).
