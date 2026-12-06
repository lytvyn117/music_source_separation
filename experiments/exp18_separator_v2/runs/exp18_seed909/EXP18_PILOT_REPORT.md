# EXP18 SeparatorV2 Step-6,000 Pilot Report

Generated UTC: `2026-11-29T19:24:24.404599+00:00`
Decision: **NO_GO**
Reason: Both Raw and EMA triggered preregistered NO-GO regression thresholds.

## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 0/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp18 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 3.8179 | 6.2081 | -2.3902 | -2.4389 | 0.015625 | [-2.5876, -2.2636] | 0/7 |
| instrumental_sdr_db | 9.3603 | 12.1449 | -2.7845 | -2.6805 | 0.015625 | [-2.9940, -2.4808] | 0/7 |
| v_side_sdr_db | -0.4944 | 1.0163 | -1.5107 | -1.4350 | 0.015625 | [-1.7205, -1.3243] | 0/7 |
| i_side_sdr_db | 7.2564 | 8.7671 | -1.5107 | -1.4350 | 0.015625 | [-1.7205, -1.3243] | 0/7 |
| abs_vocal_bleed_coeff | 0.3344 | 0.1931 | +0.1413 | +0.1226 | 0.015625 | [+0.1023, +0.1610] | 0/7 |
| signed_vocal_bleed_coeff | 0.3344 | 0.1931 | +0.1413 | +0.1226 | 0.015625 | [+0.1023, +0.1610] | 0/7 |

### EMA (Vocal SDR Improved: 0/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp18 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 3.8182 | 6.2379 | -2.4198 | -2.4559 | 0.015625 | [-2.5697, -2.3042] | 0/7 |
| instrumental_sdr_db | 9.1965 | 12.6879 | -3.4914 | -2.7875 | 0.015625 | [-3.7775, -2.7368] | 0/7 |
| v_side_sdr_db | -0.6742 | 1.2474 | -1.9216 | -1.8381 | 0.015625 | [-2.0895, -1.6945] | 0/7 |
| i_side_sdr_db | 7.0766 | 8.9982 | -1.9216 | -1.8381 | 0.015625 | [-2.0895, -1.6945] | 0/7 |
| abs_vocal_bleed_coeff | 0.3049 | 0.2079 | +0.0970 | +0.0833 | 0.109375 | [+0.0536, +0.1254] | 2/7 |
| signed_vocal_bleed_coeff | 0.3049 | 0.2079 | +0.0970 | +0.0833 | 0.109375 | [+0.0536, +0.1254] | 2/7 |

## Extended Step-6,000 Metrics (Exp18 Only)

| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |
|---|---:|---:|---:|---:|
| RAW | 1.7880 | 9.0045 | +0.33438 | +0.16330 |
| EMA | 1.8889 | 8.8860 | +0.30493 | +0.17500 |

## Step-6,000 vs Exp12

- **RAW**: Vocal SDR -2.5040 dB, V-Side SDR -1.9080 dB, Abs Bleed +8.1559 pp
- **EMA**: Vocal SDR -2.3519 dB, V-Side SDR -1.7428 dB, Abs Bleed +10.2266 pp
