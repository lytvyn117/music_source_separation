# EXP18B SeparatorV2B Step-6,000 Pilot Report

Generated UTC: `2026-11-30T00:24:13.771943+00:00`
Decision: **NO_GO**
Reason: Both Raw and EMA triggered preregistered NO-GO regression thresholds.

## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 0/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp18B | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 5.5705 | 6.2081 | -0.6377 | -0.6291 | 0.015625 | [-0.7333, -0.5497] | 0/7 |
| instrumental_sdr_db | 12.0320 | 12.1449 | -0.1129 | -0.4287 | 0.875000 | [-0.5891, +0.0463] | 2/7 |
| v_side_sdr_db | 0.8389 | 1.0163 | -0.1774 | -0.2385 | 0.203125 | [-0.2885, -0.1111] | 2/7 |
| i_side_sdr_db | 8.5897 | 8.7671 | -0.1774 | -0.2385 | 0.203125 | [-0.2885, -0.1111] | 2/7 |
| abs_vocal_bleed_coeff | 0.2642 | 0.1931 | +0.0711 | +0.0712 | 0.015625 | [+0.0675, +0.0767] | 0/7 |
| signed_vocal_bleed_coeff | 0.2642 | 0.1931 | +0.0711 | +0.0712 | 0.015625 | [+0.0675, +0.0767] | 0/7 |

### EMA (Vocal SDR Improved: 0/7 artists, Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp18B | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 5.6309 | 6.2379 | -0.6070 | -0.6582 | 0.015625 | [-0.7068, -0.5113] | 0/7 |
| instrumental_sdr_db | 11.7834 | 12.6879 | -0.9045 | -0.8007 | 0.015625 | [-1.0142, -0.7344] | 0/7 |
| v_side_sdr_db | 0.5736 | 1.2474 | -0.6738 | -0.5645 | 0.015625 | [-0.7305, -0.5090] | 0/7 |
| i_side_sdr_db | 8.3244 | 8.9982 | -0.6738 | -0.5645 | 0.015625 | [-0.7305, -0.5090] | 0/7 |
| abs_vocal_bleed_coeff | 0.2205 | 0.2079 | +0.0126 | +0.0135 | 0.046875 | [+0.0110, +0.0155] | 1/7 |
| signed_vocal_bleed_coeff | 0.2205 | 0.2079 | +0.0126 | +0.0135 | 0.046875 | [+0.0110, +0.0155] | 1/7 |

## Extended Step-6,000 Metrics (Exp18B Only)

| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |
|---|---:|---:|---:|---:|
| RAW | 4.0901 | 11.7344 | +0.26417 | +0.08803 |
| EMA | 4.2532 | 11.5235 | +0.22049 | +0.10162 |

## Step-6,000 vs Exp12

- **RAW**: Vocal SDR -0.7514 dB, V-Side SDR -0.5747 dB, Abs Bleed +1.1355 pp
- **EMA**: Vocal SDR -0.5391 dB, V-Side SDR -0.4950 dB, Abs Bleed +1.7827 pp
