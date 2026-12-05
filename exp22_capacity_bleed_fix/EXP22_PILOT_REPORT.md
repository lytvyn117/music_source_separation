# EXP22 Capacity + Bleed-Fix Step-6,000 Pilot Report

Generated UTC: `2026-12-05T14:31:26.258523+00:00`
Decision: **INCONCLUSIVE**
Reason: Neither branch cleared all GO criteria, and NO-GO thresholds were not triggered on both branches.

## Step-6,000 vs Exp10 (Primary GO/NO-GO Gates, 7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 6/7 artists, Joint V-Side + Bleed Improved: 1/7 artists)

| Metric | Exp22 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.3258 | 6.2081 | +0.1176 | +0.1111 | 0.062500 | [+0.0742, +0.1571] | 6/7 |
| instrumental_sdr_db | 12.4055 | 12.1449 | +0.2606 | +0.1945 | 0.078125 | [+0.1533, +0.3261] | 5/7 |
| v_side_sdr_db | 1.5281 | 1.0163 | +0.5118 | +0.5310 | 0.031250 | [+0.4377, +0.6054] | 6/7 |
| i_side_sdr_db | 9.2789 | 8.7671 | +0.5118 | +0.5310 | 0.031250 | [+0.4377, +0.6054] | 6/7 |
| abs_vocal_bleed_coeff | 0.2083 | 0.1931 | +0.0153 | +0.0157 | 0.078125 | [+0.0098, +0.0203] | 1/7 |
| signed_vocal_bleed_coeff | 0.2083 | 0.1931 | +0.0153 | +0.0157 | 0.078125 | [+0.0098, +0.0203] | 1/7 |

### EMA (Vocal SDR Improved: 2/7 artists, Joint V-Side + Bleed Improved: 1/7 artists)

| Metric | Exp22 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.1699 | 6.2379 | -0.0680 | -0.1094 | 0.531250 | [-0.1544, -0.0196] | 2/7 |
| instrumental_sdr_db | 12.1224 | 12.6879 | -0.5655 | -0.2306 | 0.281250 | [-0.8100, -0.2048] | 2/7 |
| v_side_sdr_db | 0.8845 | 1.2474 | -0.3629 | -0.3662 | 0.031250 | [-0.4398, -0.2735] | 1/7 |
| i_side_sdr_db | 8.6353 | 8.9982 | -0.3629 | -0.3662 | 0.031250 | [-0.4398, -0.2735] | 1/7 |
| abs_vocal_bleed_coeff | 0.1168 | 0.2079 | -0.0911 | -0.0906 | 0.015625 | [-0.0986, -0.0854] | 7/7 |
| signed_vocal_bleed_coeff | 0.1161 | 0.2079 | -0.0918 | -0.0911 | 0.015625 | [-0.0986, -0.0861] | 7/7 |

## Step-6,000 vs Exp21 best_ema.pt (Step 34000)

### RAW Macro vs EXP21_BEST_EMA

| Metric | Exp22 | EXP21_BEST_EMA | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.3258 | 7.5538 | -1.2280 | 0.015625 | 0/7 |
| instrumental_sdr_db | 12.4055 | 14.9231 | -2.5177 | 0.015625 | 0/7 |
| v_side_sdr_db | 1.5281 | 2.3704 | -0.8423 | 0.015625 | 0/7 |
| i_side_sdr_db | 9.2789 | 10.1212 | -0.8423 | 0.015625 | 0/7 |
| abs_vocal_bleed_coeff | 0.2083 | 0.1600 | +0.0483 | 0.015625 | 0/7 |
| signed_vocal_bleed_coeff | 0.2083 | 0.1600 | +0.0483 | 0.015625 | 0/7 |
| inst_to_vocal_bleed_coeff | 0.0677 | 0.0553 | +0.0124 | 0.015625 | 0/7 |

### EMA Macro vs EXP21_BEST_EMA

| Metric | Exp22 | EXP21_BEST_EMA | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.1699 | 7.5926 | -1.4226 | 0.015625 | 0/7 |
| instrumental_sdr_db | 12.1224 | 14.9423 | -2.8199 | 0.015625 | 0/7 |
| v_side_sdr_db | 0.8845 | 2.4327 | -1.5482 | 0.015625 | 0/7 |
| i_side_sdr_db | 8.6353 | 10.1835 | -1.5482 | 0.015625 | 0/7 |
| abs_vocal_bleed_coeff | 0.1168 | 0.1699 | -0.0531 | 0.015625 | 7/7 |
| signed_vocal_bleed_coeff | 0.1161 | 0.1699 | -0.0538 | 0.015625 | 7/7 |
| inst_to_vocal_bleed_coeff | 0.0900 | 0.0532 | +0.0368 | 0.015625 | 0/7 |

### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`) vs EXP21_BEST_EMA

- **RAW `sunnysideup` (7 songs)**: Inst SDR 15.7617 dB (vs EXP21_BEST_EMA 22.5240, delta -6.7623 dB), Vocal SDR 10.8040 dB (vs EXP21_BEST_EMA 12.3558, delta -1.5518 dB)
- **RAW `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 26.4835 dB (vs EXP21_BEST_EMA 63.2230, delta -36.7395 dB), Vocal SDR 9.8004 dB (vs EXP21_BEST_EMA 11.0259, delta -1.2254 dB)
- **EMA `sunnysideup` (7 songs)**: Inst SDR 16.4745 dB (vs EXP21_BEST_EMA 22.4991, delta -6.0246 dB), Vocal SDR 10.7593 dB (vs EXP21_BEST_EMA 12.4044, delta -1.6451 dB)
- **EMA `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 30.9835 dB (vs EXP21_BEST_EMA 63.1318, delta -32.1482 dB), Vocal SDR 9.2670 dB (vs EXP21_BEST_EMA 11.1378, delta -1.8708 dB)

## Step-6,000 vs Exp21 (Matched Step 6,000)

### RAW Macro vs EXP21_STEP6000

| Metric | Exp22 | EXP21_STEP6000 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.3258 | 6.5056 | -0.1799 | 0.078125 | 1/7 |
| instrumental_sdr_db | 12.4055 | 13.0208 | -0.6153 | 0.265625 | 1/7 |
| v_side_sdr_db | 1.5281 | 1.8886 | -0.3606 | 0.031250 | 1/7 |
| i_side_sdr_db | 9.2789 | 9.6394 | -0.3606 | 0.031250 | 1/7 |
| abs_vocal_bleed_coeff | 0.2083 | 0.2618 | -0.0535 | 0.015625 | 7/7 |
| signed_vocal_bleed_coeff | 0.2083 | 0.2618 | -0.0535 | 0.015625 | 7/7 |
| inst_to_vocal_bleed_coeff | 0.0677 | 0.0607 | +0.0070 | 0.015625 | 0/7 |

### EMA Macro vs EXP21_STEP6000

| Metric | Exp22 | EXP21_STEP6000 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.1699 | 6.5070 | -0.3371 | 0.046875 | 1/7 |
| instrumental_sdr_db | 12.1224 | 13.0516 | -0.9292 | 0.031250 | 1/7 |
| v_side_sdr_db | 0.8845 | 1.6781 | -0.7936 | 0.015625 | 0/7 |
| i_side_sdr_db | 8.6353 | 9.4289 | -0.7936 | 0.015625 | 0/7 |
| abs_vocal_bleed_coeff | 0.1168 | 0.2276 | -0.1108 | 0.015625 | 7/7 |
| signed_vocal_bleed_coeff | 0.1161 | 0.2276 | -0.1115 | 0.015625 | 7/7 |
| inst_to_vocal_bleed_coeff | 0.0900 | 0.0705 | +0.0195 | 0.015625 | 0/7 |

### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`) vs EXP21_STEP6000

- **RAW `sunnysideup` (7 songs)**: Inst SDR 15.7617 dB (vs EXP21_STEP6000 19.2484, delta -3.4867 dB), Vocal SDR 10.8040 dB (vs EXP21_STEP6000 11.1857, delta -0.3816 dB)
- **RAW `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 26.4835 dB (vs EXP21_STEP6000 48.2311, delta -21.7475 dB), Vocal SDR 9.8004 dB (vs EXP21_STEP6000 9.9798, delta -0.1793 dB)
- **EMA `sunnysideup` (7 songs)**: Inst SDR 16.4745 dB (vs EXP21_STEP6000 19.1223, delta -2.6478 dB), Vocal SDR 10.7593 dB (vs EXP21_STEP6000 11.0800, delta -0.3206 dB)
- **EMA `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 30.9835 dB (vs EXP21_STEP6000 48.4666, delta -17.4831 dB), Vocal SDR 9.2670 dB (vs EXP21_STEP6000 9.6203, delta -0.3533 dB)
