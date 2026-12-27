# R2-ext data flow trace (E0 lock)

- quantity | unit/domain | shape + dim order | identity namespace | mask/denominator

- **ARCO input frames t−12/t−6** | native model normalisation | 90×721×1440→[2,N320] per variable | frame stamp/sha locked in input_lock; 2021 only | none; t−6 current, t−12 previous | role: r2ext_forecast_context only
- **V1 archived xb(t)** | physical (82 channels native units) | 82×121×240 float32 | 1.5° grid lat 90→−90 lon 0..358.5; V1 sha | none | role: DA context and eval background
- **B(t) native AIFS current frame** | native model normalisation | [90 vars + 4 constants]×[2,542080] (2 frames) | same frozen AIFS checkpoint; valid UTC t | D(B) vs archived xb via E-v2 strict identity + main thresholds | role: forecast process
- **DA analysis x_arm, delta=x_arm−xb** | physical 1.5° | 82×121×240 float32 | frozen A0/META/REAL seeds 42/43; delta manifest SHA | no target read; DA context only | role: r2ext_da_context only
- **native state_cur_arm = B(t)+U(x_arm−xb)** | native model state | 90×2×542080 + 4 constants | only 82 projection channels in current frame; U explicit periodic longitude 1.5→0.25→N320 | frame0/constants/8 non-project inputs bitwise unchanged; zero path bitwise identity; post 2-ULP | role: forecast process
- **native trajectory yields** | native model output 90 vars, 6 h step | each yield 90 vars (542080,) → D→82×121×240 float32 | valid UTC = t+6…t+72 verified per yield; all from one runner.run(72h) call | finite/shape/domain checked; seam/pole check; q negatives recorded not clipped, gross fail | role: forecast process; future targets never read
- **ERA5 target(t+lead)** | physical ERA5 1.5° | 82×121×240 float32 | target UTC exact t+lead in 2021 shard coordinate; shard SHA stat-bound | full grid D=48×240×Σcosφ; strata masks land/ocean/high/low | role: r2ext_eval_target only (scoring process)
- **frozen evaluation target tensor** | decade-normalised float32→torch float32 denorm | 1×82×121×240 | same S43/R2 evaluation representation; roundtrip max recorded | float64 coslat SSE per channel | role: scoring
- **SSE/WS10/strata/mechanism** | native physical units squared (WS10 m/s speed modulus; WV850 vector sum no 0.5) | 82 channels; J scalar; mechanism per component/region | common public den=48×DEN_UNIT=880012.907264; strata den recorded; lead/cycle/arm/seed keys | pooled float64 SSE then sqrt; replicate/zero/restart noise diagnostic only 4 diag cycles | role: scoring + CPU analysis
