# research_v2_r1b_fix · resume_01 · data-flow trace of the changed code paths

Skill `scientific-consistency-check` step 2 (AGENTS.md "Scientific Consistency Check"). Base `e9c710e` (resume delivery) → HEAD. Format per
boundary: `quantity | unit or domain (physical K / Pa / m·s⁻¹, or normalised w.r.t. the decade statistics) | shape + dim order | identity namespace | mask / denominator`.
Contracts crossed are listed with their ledger area; evidence is referenced, not re-asserted. No frozen contract is changed by this trace.

## 1. `audit.py xc-dump` (GPU, 288 fixed 2018–2020 train cycles)

| boundary | quantity | unit / domain | shape + dim order | identity | mask / denominator |
|---|---|---|---|---|---|
| loader → A0 | `background_normalized` | normalised (decade 2008–2017 mean/std, sha `f5c5902a…`) | [1, 82, 121, 240] = batch, channel (4 surface + 6 vars × 13 levels, variable-major), lat 90→−90, lon 0→358.5 | cycle id (288 fixed statistics ids, sha `b2cb39d8…`) | finite check per cycle |
| A0 → xc_n | `xc_n = A0(bg)['analysis']` | normalised | [1, 82, 121, 240] float32 (deterministic kernels, TF32 off) | — | — |
| xc_n → xc64 | `xc64 = (xc_n·σ + μ)` | **domain change: normalised → physical** (per-channel unit: K / Pa / m·s⁻¹ / m²·s⁻²) | [82, 121, 240] float32 arithmetic → float64 | — | every value exactly float32-representable → stored as float32 **losslessly** (`lossless_float32` asserted per cycle) |

Contract: `normalization.statistics_scope` (normalise ↔ denormalise is a float32 round trip). The B1 construction is byte-identical to
`data.fit_obs_stats` (`xc = (xc_n*std + mean).cpu().numpy().astype(np.float64)`); the F1 attempts of 16:00 / 16:06 reproduced the locked content
sha `f17ca2d6…` bitwise from exactly this construction.

## 2. `audit.py stats-cpu` (CPU-only; three paths, same inputs)

Inputs per cycle: `xc64` (float64, from 1.) and the three token tables (V1.0.1 views, sha-bound). Station / platform coordinates are float32 in
the views → cast to float64 **before** any arithmetic in every path (numpy `astype(np.float64)`, torch `np.asarray(lat, np.float64)`).

| path | operator | d accumulation | masks | Td | evidence |
|---|---|---|---|---|---|
| (a) B1 numpy | `dataset_v1.operator.state_equiv(xc64, …, mode="logp", surface_clamp_hpa=1050)` float64 | `d = y_phys − H(xc64)` per source × variable, `_Acc` (n, Σ, Σ²) float64 | token validity (`slot_mask` / `masks[var]`) ∧ operator valid; d only where H valid | y only (no operator) → d.n = 0 | **gated**: must reproduce the locked record bitwise + content sha |
| (b) float64 operator (gated) | `model.Points` (periodic-longitude bilinear; ACARS log-p between bracketing levels; 1050 hPa clamp) in float64 via `PreparedSource(knn=False)` — **no** neighbour search, **no** output cast | identical selection & accumulation as (a) | identical (indices / weights / validity bitwise equal to numpy — preflight `stats_cpu_paths`) | identical | must equal (a) bitwise / within rtol·atol 1e-6 per physical unit |
| (c) `_hxc_phys` (diagnostic) | the model's own method: same `Points` arithmetic, output cast `.float()` | — | — | — | located residual of the 16:00 / 16:06 attempts: float32 rounding of h_phys (≤ 0.004 Pa on 1e5 Pa), i.e. the model's numerics, covered by the F0 encoder-input equivalence (d_norm atol 2e-3) |

`knn=False` only skips `knn_chunked` (idx / dist / valid empty, `has_any` False); `points`, `unit`, `land` are unchanged (unit test
`test_prepared_source_without_knn_keeps_the_physical_operator_identical`). Contracts: `data.observation_operator`,
`normalization.innovation_and_units` (obs_stats_contract: μ/σ per source × variable, train-only, sha-bound, Td has no innovation statistics).
No statistic is refitted; nothing from 2021 / held-out enters.

## 3. `audit.py replay` (GPU, 1,460 cycles of 2021, four phases) + held-out identity audit

| boundary | quantity | unit / domain | shape + dim order | identity | mask / denominator |
|---|---|---|---|---|---|
| old META s42 EMA best → U | `analysis` | normalised | [1, 82, 121, 240] float32 | checkpoint sha `d10edc7b…` (and `last.pt` sha vs the old result) | — |
| → physical | `phys(t) = t·σ + μ` | **domain change** | as above | — | — |
| → SSE | `sse_channels(phys(analysis), phys(target), latw)` | physical² per channel | [82] float64 | cycle `sample_id` (1,460 = the V1 validation split) | Σ over grid of cosφ; **bitwise** equal to the old selected per-cycle record (`max_rel == 0`), strata (`land/ocean/high/low`) bitwise, NC = plan score 0.9146292425569487, BG = 1.0048160896 |
| score | `score_from_sse(Σ_cycles sse, Σ cosφ·n_lon·n_cycles, frozen weights, σ)` | dimensionless composite J | scalar | — | ONE denominator for all arms (same cycles, same masks) |
| held-out reports | `value` (T2M K, U10/V10 m·s⁻¹, MSLP Pa) | physical | [n_heldout(cycle)] | **`station_gid`** = frozen `stations.csv` (sha `74ae9963…`) sorted-name index; `−1` = unknown (audit fails); `station_idx` = per-cycle LOCAL position — accumulated only to reproduce the historical "5,150 stations" error | window t−1h < obs ≤ t, receipt ≤ t+30 min; Td (vid 3) carried, unscored; `HELDOUT = {0,1,2,4}` |
| held-out model values | `bilinear(phys(field)[0, ch], lat, lon)` | physical at the station | [n_scored] per variable | same | common validity `ok` ∧ finite for every arm (bg / nc / META_ema) → same denominators |
| accumulators | `station_acc[(gid, var, arm)] = [Σ se, n]`, `per_day[(day, var, arm)]`, `per_var_counts` | — | — | gid (global), day-of-2021, variable name, arm name | report-equal = sqrt(Σse / Σn); station-equal = sqrt(mean over stations of per-station MSE); local-index aggregation kept only as `local_index_equal_historical_error` |
| roles / aliases | `role` ∈ {heldout, context}; `METAR_ALIAS_EXCLUDED` (7 names) | — | — | station name | context ∩ held-out = ∅ by name; held-out names ⊆ frozen 1,137; context names ⊆ frozen 4,748; alias-excluded names never observed |

Partials: per cycle `replay_partial/<sid>.jsonl` (SSE record + identity row) and `<sid>.npz` (lat/lon/var/val/gid/local/day + the three
interpolated arm values + validity) — a restart rebuilds the accumulators from them and continues; no cycle is skipped or double counted
(`resumed_cycles_from_partial` recorded). Contracts: `evaluation.denominators_and_pooling`, `identity.stable_ids`
(`test_heldout_identity_accumulators_use_the_stable_gid_not_the_local_index`, `test_identity_keys_are_invariant_to_per_cycle_ordering`).

## 4. `audit.py bench` + `train.py` (Trainer) + `research_v2_r1b_fix_train.py` (F2)

- Trainer numerics are unchanged: same `System`, `balanced_loss`, optimizer, EMA, order (`sample_order`), selection. Changes are accounting /
  control only: `ledger_phase` (default `"B3"`, F2 uses `"F2"`), `watchdog(trainer)` hook (reads ledger seconds + running occupancy; returns a stop
  reason → `last.pt` saved, status `STOP_WATCHDOG`), final segment event = wall − already-ledgered validation seconds (exact seconds).
- `obs_stats_path` = the locked s42 record in the read-only old root (sha `f17ca2d6…`, verified by `load_obs_stats`); `innovation_contract` in
  the signature (old payloads refused — `test_identity_contract_and_signature_guards`, GPU regression
  `test_trainer_signature_carries_contract_and_refuses_old_payload`).
- Bench: 128 steps on `sample_order(42, 0)[:32]×4` (trial), 1 validation on 1 cycle, exact-resume round trip (signature-bound), weights
  discarded, a fresh U carries the original init sha `2a5e65ce…`. Contract: `training.checkpoint_and_signature`.
- F2 entry: authorization (fail-closed) + `ready.json` bound (evidence SHAs) + projection (p90 step + p90 wait, 11 validations × 1.15, reserve
  300 s) within `min(17,100 − used_F2, 21,600 − used − 1,800 reserved for F3)`; `--resume` only from `F2_REAL_S42_FIX_RUNNING` with `last.pt`
  and a fitting remaining-step projection; a budget stop is never auto-resumed. Contract: `utils.config_and_reproducibility` (seeding unchanged).

## 5. `score.py final / decide` (F3)

- Arms: `META_ema`/`META_raw` = old s42 best/last (read-only, sha-checked); `REAL_ema`/`REAL_raw` = `f2/REAL_s42_fix/{best,last}.pt`; all through
  the FIXED code on the same 1,460 cycles, same `phys`, same `latw`, same strata / neighbourhood masks; held-out accumulate by gid (as §3) plus
  `age ≤ 30 min` sensitivity; REAL selected-record reproduction bitwise vs `f2/REAL_s42_fix/per_cycle_val_selected.jsonl`.
- `limit` / `out_dir` / `real_dir` / `stand_in` exist for the fixed-smoke only (stand-in REAL weights = old buggy REAL s42, diagnostic, never
  scored as F3; `smoke_ok` requires the META per-cycle bitwise reproduction).
- `decide`: unchanged science (J, gains, 7-day circular block bootstrap 5,000 @ 20261223, protections, held-out paired intervals, §5.1 verdict);
  engineering checks now use the exact resumed seconds and the bound authorization; the F0 stage-cap overrun is a recorded deviation, not a gate.
  Contract: `evaluation.denominators_and_pooling`, `identity.stable_ids`.

## 6. `common.py` / `resume.py` / `preflight.py`

No numeric path: constants (plan shas, per-stage second caps, reserves), exact ledger sums, fail-closed authorization (run id, plans, code tree,
evidence SHAs, ledger prefix, archived block, frozen refs, consistency record), state transition, CPU acceptance. `STATES` gains `F1_RESUMED`.
