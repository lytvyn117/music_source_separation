# EXP19 Data & Augmentation Step-6,000 Pilot Report

Generated UTC: `2026-11-30T15:53:17.110864+00:00`
Decision: **INCONCLUSIVE**
Reason: Neither branch cleared all GO criteria, and NO-GO thresholds were not triggered on both branches.

## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 4/7 artists, Joint V-Side + Bleed Improved: 1/7 artists)

| Metric | Exp19 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.2496 | 6.2081 | +0.0414 | +0.0266 | 0.578125 | [-0.0104, +0.0843] | 4/7 |
| instrumental_sdr_db | 12.1212 | 12.1449 | -0.0237 | +0.1630 | 1.000000 | [-0.1008, +0.2160] | 6/7 |
| v_side_sdr_db | 1.3256 | 1.0163 | +0.3093 | +0.2621 | 0.156250 | [+0.1486, +0.4038] | 5/7 |
| i_side_sdr_db | 9.0764 | 8.7671 | +0.3093 | +0.2621 | 0.156250 | [+0.1486, +0.4038] | 5/7 |
| abs_vocal_bleed_coeff | 0.2097 | 0.1931 | +0.0166 | +0.0127 | 0.234375 | [+0.0091, +0.0253] | 1/7 |
| signed_vocal_bleed_coeff | 0.2097 | 0.1931 | +0.0166 | +0.0127 | 0.234375 | [+0.0091, +0.0253] | 1/7 |

### EMA (Vocal SDR Improved: 7/7 artists, Joint V-Side + Bleed Improved: 4/7 artists)

| Metric | Exp19 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.6294 | 6.2379 | +0.3915 | +0.3982 | 0.015625 | [+0.3692, +0.4128] | 7/7 |
| instrumental_sdr_db | 12.4499 | 12.6879 | -0.2381 | +0.2485 | 0.625000 | [-0.3894, +0.1086] | 5/7 |
| v_side_sdr_db | 1.5088 | 1.2474 | +0.2614 | +0.1779 | 0.031250 | [+0.1318, +0.3050] | 6/7 |
| i_side_sdr_db | 9.2596 | 8.9982 | +0.2614 | +0.1779 | 0.031250 | [+0.1318, +0.3050] | 6/7 |
| abs_vocal_bleed_coeff | 0.2031 | 0.2079 | -0.0048 | -0.0063 | 0.484375 | [-0.0094, -0.0017] | 4/7 |
| signed_vocal_bleed_coeff | 0.2031 | 0.2079 | -0.0048 | -0.0063 | 0.484375 | [-0.0094, -0.0017] | 4/7 |

## Extended Step-6,000 Metrics (Exp19 Only)

| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |
|---|---:|---:|---:|---:|
| RAW | 5.1436 | 11.8958 | +0.20970 | +0.07038 |
| EMA | 5.5142 | 12.2551 | +0.20312 | +0.07717 |

## Step-6,000 vs Exp12

- **RAW**: Vocal SDR -0.0723 dB, V-Side SDR -0.0880 dB, Abs Bleed -4.3116 pp
- **EMA**: Vocal SDR +0.4594 dB, V-Side SDR +0.4402 dB, Abs Bleed +0.0456 pp
