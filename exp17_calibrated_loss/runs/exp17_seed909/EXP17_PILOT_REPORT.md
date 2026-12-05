# EXP17 Calibrated Loss Step-6,000 Pilot Report

Generated UTC: `2026-11-29T14:19:31.535388+00:00`
Decision: **NO_GO**
Reason: Both Raw and EMA triggered preregistered NO-GO regression thresholds.

## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp17 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 5.8560 | 6.2081 | -0.3521 | -0.3628 | 0.015625 | [-0.3923, -0.3052] | 0/7 |
| instrumental_sdr_db | 12.5501 | 12.1449 | +0.4052 | -0.2053 | 0.750000 | [-0.1425, +0.5932] | 2/7 |
| v_side_sdr_db | 1.1011 | 1.0163 | +0.0848 | +0.0561 | 0.515625 | [-0.0016, +0.1459] | 5/7 |
| i_side_sdr_db | 8.8518 | 8.7671 | +0.0848 | +0.0561 | 0.515625 | [-0.0016, +0.1459] | 5/7 |
| abs_vocal_bleed_coeff | 0.2343 | 0.1931 | +0.0412 | +0.0406 | 0.031250 | [+0.0340, +0.0484] | 1/7 |
| signed_vocal_bleed_coeff | 0.2343 | 0.1931 | +0.0412 | +0.0406 | 0.031250 | [+0.0340, +0.0484] | 1/7 |

### EMA (Joint V-Side + Bleed Improved: 0/7 artists)

| Metric | Exp17 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 5.8679 | 6.2379 | -0.3700 | -0.3767 | 0.031250 | [-0.4398, -0.3114] | 1/7 |
| instrumental_sdr_db | 12.4464 | 12.6879 | -0.2415 | -0.3023 | 0.437500 | [-0.4879, -0.0581] | 1/7 |
| v_side_sdr_db | 1.1157 | 1.2474 | -0.1317 | -0.1061 | 0.109375 | [-0.1670, -0.0644] | 2/7 |
| i_side_sdr_db | 8.8665 | 8.9982 | -0.1317 | -0.1061 | 0.109375 | [-0.1670, -0.0644] | 2/7 |
| abs_vocal_bleed_coeff | 0.2236 | 0.2079 | +0.0156 | +0.0191 | 0.109375 | [+0.0126, +0.0232] | 1/7 |
| signed_vocal_bleed_coeff | 0.2236 | 0.2079 | +0.0156 | +0.0191 | 0.109375 | [+0.0126, +0.0232] | 1/7 |

## Extended Step-6,000 Metrics (Exp17 Only)

| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |
|---|---:|---:|---:|---:|
| RAW | 4.4625 | 12.3800 | +0.23429 | +0.09722 |
| EMA | 4.4602 | 12.1921 | +0.22358 | +0.09491 |

## Step-6,000 vs Exp12

- **RAW**: Vocal SDR -0.4659 dB, V-Side SDR -0.3126 dB, Abs Bleed -1.8522 pp
- **EMA**: Vocal SDR -0.3021 dB, V-Side SDR +0.0471 dB, Abs Bleed +2.0910 pp
