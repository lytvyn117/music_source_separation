# EXP20 RMS-Equivariant + Cap-4.0 + Silence-Safe Step-6,000 Pilot Report

Generated UTC: `2026-11-30T19:19:25.762581+00:00`
Decision: **GO**
Reason: Qualifying branch(es) ['ema'] cleared all GO criteria and cross-branch guardrails.

## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)

### RAW (Vocal SDR Improved: 6/7 artists, Joint V-Side + Bleed Improved: 5/7 artists)

| Metric | Exp20 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.3346 | 6.2081 | +0.1265 | +0.0848 | 0.046875 | [+0.0598, +0.1567] | 6/7 |
| instrumental_sdr_db | 12.9103 | 12.1449 | +0.7654 | +0.4306 | 0.109375 | [+0.2924, +0.9130] | 5/7 |
| v_side_sdr_db | 1.1100 | 1.0163 | +0.0937 | +0.1055 | 0.515625 | [+0.0254, +0.1708] | 5/7 |
| i_side_sdr_db | 8.8608 | 8.7671 | +0.0937 | +0.1055 | 0.515625 | [+0.0254, +0.1708] | 5/7 |
| abs_vocal_bleed_coeff | 0.1660 | 0.1931 | -0.0271 | -0.0235 | 0.015625 | [-0.0303, -0.0206] | 7/7 |
| signed_vocal_bleed_coeff | 0.1659 | 0.1931 | -0.0272 | -0.0237 | 0.015625 | [-0.0303, -0.0207] | 7/7 |

### EMA (Vocal SDR Improved: 7/7 artists, Joint V-Side + Bleed Improved: 4/7 artists)

| Metric | Exp20 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.4561 | 6.2379 | +0.2182 | +0.2173 | 0.015625 | [+0.1977, +0.2444] | 7/7 |
| instrumental_sdr_db | 12.9325 | 12.6879 | +0.2446 | +0.2445 | 0.046875 | [+0.1873, +0.2921] | 6/7 |
| v_side_sdr_db | 1.4148 | 1.2474 | +0.1673 | +0.1574 | 0.218750 | [+0.0756, +0.2460] | 5/7 |
| i_side_sdr_db | 9.1656 | 8.9982 | +0.1673 | +0.1574 | 0.218750 | [+0.0756, +0.2460] | 5/7 |
| abs_vocal_bleed_coeff | 0.2044 | 0.2079 | -0.0035 | -0.0066 | 0.437500 | [-0.0077, -0.0019] | 6/7 |
| signed_vocal_bleed_coeff | 0.2044 | 0.2079 | -0.0035 | -0.0066 | 0.437500 | [-0.0077, -0.0019] | 6/7 |

## Extended Step-6,000 Metrics (Exp20 Only)

| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |
|---|---:|---:|---:|---:|
| RAW | 5.3017 | 12.6644 | +0.16591 | +0.08100 |
| EMA | 5.3251 | 12.7155 | +0.20443 | +0.07439 |

## Step-6,000 vs Exp19 (Macro & Sparse-Vocal Silence-Bleed Recovery)

### RAW Macro vs Exp19

| Metric | Exp20 | Exp19 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.3346 | 6.2496 | +0.0851 | 0.656250 | 4/7 |
| instrumental_sdr_db | 12.9103 | 12.1212 | +0.7891 | 0.265625 | 3/7 |
| v_side_sdr_db | 1.1100 | 1.3256 | -0.2157 | 0.265625 | 2/7 |
| i_side_sdr_db | 8.8608 | 9.0764 | -0.2157 | 0.265625 | 2/7 |
| abs_vocal_bleed_coeff | 0.1660 | 0.2097 | -0.0437 | 0.015625 | 7/7 |
| signed_vocal_bleed_coeff | 0.1659 | 0.2097 | -0.0438 | 0.015625 | 7/7 |

### EMA Macro vs Exp19

| Metric | Exp20 | Exp19 | Delta | Exact p (2-sided) | Artists Improved |
|---|---:|---:|---:|---:|---:|
| vocal_sdr_db | 6.4561 | 6.6294 | -0.1733 | 0.015625 | 0/7 |
| instrumental_sdr_db | 12.9325 | 12.4499 | +0.4826 | 0.484375 | 3/7 |
| v_side_sdr_db | 1.4148 | 1.5088 | -0.0940 | 0.437500 | 4/7 |
| i_side_sdr_db | 9.1656 | 9.2596 | -0.0940 | 0.437500 | 4/7 |
| abs_vocal_bleed_coeff | 0.2044 | 0.2031 | +0.0013 | 0.718750 | 3/7 |
| signed_vocal_bleed_coeff | 0.2044 | 0.2031 | +0.0013 | 0.718750 | 3/7 |

### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`)

- **RAW `sunnysideup` (7 songs)**: Inst SDR 19.2230 dB (vs Exp19 16.0586, delta +3.1644 dB), Vocal SDR 10.8055 dB (vs Exp19 11.0260, delta -0.2206 dB)
- **RAW `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 50.6659 dB (vs Exp19 26.6327, delta +24.0333 dB, vs Exp10 +23.1845 dB), Vocal SDR 9.5590 dB (vs Exp19 9.9316, delta -0.3726 dB)
- **EMA `sunnysideup` (7 songs)**: Inst SDR 19.3317 dB (vs Exp19 16.8865, delta +2.4452 dB), Vocal SDR 11.0231 dB (vs Exp19 11.4430, delta -0.4199 dB)
- **EMA `8a6c9c1f-4865-404f-a805-1949de36a33c`**: Inst SDR 49.9548 dB (vs Exp19 30.8712, delta +19.0835 dB, vs Exp10 -0.9978 dB), Vocal SDR 9.5511 dB (vs Exp19 9.9393, delta -0.3882 dB)
