# EXP21 Expanded Multi-Dataset Step-6,000 Pilot Report

Generated UTC: `2026-12-02T20:31:10.772404+00:00`
Decision: **NO_GO**
Reason: Both Raw and EMA triggered preregistered NO-GO regression thresholds.

## Step-6,000 vs Exp10 (Primary GO/NO-GO Gates, 7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 6/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp21 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.5056 | 6.2081 | +0.2975 | +0.3320 | 0.031250 | [+0.2538, +0.3766] | 6/7 |
| instrumental_sdr_db | 13.0208 | 12.1449 | +0.8759 | +0.5205 | 0.015625 | [+0.4171, +1.0169] | 7/7 |
| v_side_sdr_db | 1.8886 | 1.0163 | +0.8723 | +0.8831 | 0.015625 | [+0.7860, +0.9761] | 7/7 |
| i_side_sdr_db | 9.6394 | 8.7671 | +0.8723 | +0.8831 | 0.015625 | [+0.7860, +0.9761] | 7/7 |
| abs_vocal_bleed_coeff | 0.2618 | 0.1931 | +0.0688 | +0.0616 | 0.015625 | [+0.0577, +0.0723] | 0/7 |
| signed_vocal_bleed_coeff | 0.2618 | 0.1931 | +0.0688 | +0.0616 | 0.015625 | [+0.0577, +0.0723] | 0/7 |

### EMA (Vocal SDR Improved: 7/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp21 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.5070 | 6.2379 | +0.2691 | +0.2693 | 0.015625 | [+0.2369, +0.2997] | 7/7 |
| instrumental_sdr_db | 13.0516 | 12.6879 | +0.3637 | +0.3808 | 0.031250 | [+0.3158, +0.4380] | 6/7 |
| v_side_sdr_db | 1.6781 | 1.2474 | +0.4307 | +0.4394 | 0.015625 | [+0.3541, +0.4985] | 7/7 |
| i_side_sdr_db | 9.4289 | 8.9982 | +0.4307 | +0.4394 | 0.015625 | [+0.3541, +0.4985] | 7/7 |
| abs_vocal_bleed_coeff | 0.2276 | 0.2079 | +0.0197 | +0.0198 | 0.015625 | [+0.0166, +0.0221] | 0/7 |
| signed_vocal_bleed_coeff | 0.2276 | 0.2079 | +0.0197 | +0.0198 | 0.015625 | [+0.0166, +0.0221] | 0/7 |

## Step-6,000 vs Exp19 (Macro & Sparse-Vocal Silence-Bleed Recovery)

### RAW Macro vs EXP19

| Metric | Exp21 | EXP19 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.5056 | 6.2496 | +0.2561 | 0.015625 | 7/7 |
| instrumental_sdr_db | 13.0208 | 12.1212 | +0.8996 | 0.093750 | 5/7 |
| v_side_sdr_db | 1.8886 | 1.3256 | +0.5630 | 0.015625 | 7/7 |
| i_side_sdr_db | 9.6394 | 9.0764 | +0.5630 | 0.015625 | 7/7 |
| abs_vocal_bleed_coeff | 0.2618 | 0.2097 | +0.0521 | 0.015625 | 0/7 |
| signed_vocal_bleed_coeff | 0.2618 | 0.2097 | +0.0521 | 0.015625 | 0/7 |

### EMA Macro vs EXP19

| Metric | Exp21 | EXP19 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.5070 | 6.6294 | -0.1224 | 0.156250 | 2/7 |
| instrumental_sdr_db | 13.0516 | 12.4499 | +0.6017 | 0.218750 | 4/7 |
| v_side_sdr_db | 1.6781 | 1.5088 | +0.1693 | 0.250000 | 5/7 |
| i_side_sdr_db | 9.4289 | 9.2596 | +0.1693 | 0.250000 | 5/7 |
| abs_vocal_bleed_coeff | 0.2276 | 0.2031 | +0.0245 | 0.015625 | 0/7 |
| signed_vocal_bleed_coeff | 0.2276 | 0.2031 | +0.0245 | 0.015625 | 0/7 |

### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`) vs EXP19

- **RAW `sunnysideup` (7 songs)**: Inst SDR 19.2484 dB (vs EXP19 16.0586, delta +3.1899 dB), Vocal SDR 11.1857 dB (vs EXP19 11.0260, delta +0.1596 dB)
- **RAW `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 48.2311 dB (vs EXP19 26.6327, delta +21.5984 dB), Vocal SDR 9.9798 dB (vs EXP19 9.9316, delta +0.0482 dB)
- **EMA `sunnysideup` (7 songs)**: Inst SDR 19.1223 dB (vs EXP19 16.8865, delta +2.2358 dB), Vocal SDR 11.0800 dB (vs EXP19 11.4430, delta -0.3631 dB)
- **EMA `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 48.4666 dB (vs EXP19 30.8712, delta +17.5954 dB), Vocal SDR 9.6203 dB (vs EXP19 9.9393, delta -0.3191 dB)
