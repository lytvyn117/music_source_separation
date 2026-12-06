# EXP15 Forensic Diagnostic, Zero-Training TTA & Gradient Calibration Report

Generated UTC: `2026-11-28T15:14:44.257763+00:00`
Checkpoint SHA-256: `bcad32866b37f98a19e1add45ae28c59f2740f88870fb0e6cad9a5fa021f1bef` (step 24000)

## Stage 1: Frozen Development Panel (16 songs, 7 artists)

| Arm | Vocal SDR (dB) | Vocal SI-SDR (dB) | Inst SDR (dB) | V-Side SDR (dB) | Active-Only V-Side (dB) | I-Side SDR (dB) | Abs Bleed (%) | Inactive Side Err (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 7.0884 | 6.0678 | 13.5646 | 1.7399 | 1.8420 | 9.4907 | 17.8318 | 2.38 |
| ema | 7.0769 | 6.0873 | 13.6123 | 1.6511 | 1.7372 | 9.4018 | 16.5456 | 2.07 |
| blend_raw_ema_0p5 | 7.0948 | 6.1126 | 13.6594 | 1.7203 | 1.8100 | 9.4711 | 17.1887 | 2.14 |
| raw_channel_swap_tta | 7.1335 | 6.0997 | 13.6060 | 1.8028 | 1.9065 | 9.5536 | 17.8557 | 2.40 |
| raw_polarity_flip_tta | 7.1050 | 6.0866 | 13.6155 | 1.7515 | 1.8497 | 9.5023 | 17.8052 | 2.30 |

### Exact 7-Artist Permutation Deltas vs Raw

| Comparison Arm | Vocal SDR Δ | exact p | Artists Improved | V-Side Δ | Active V-Side Δ | Abs Bleed Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ema | -0.0115 | 0.796875 | 3/7 | -0.0888 | -0.1048 | -1.2862 |
| blend_raw_ema_0p5 | +0.0064 | 0.859375 | 4/7 | -0.0196 | -0.0320 | -0.6431 |
| raw_channel_swap_tta | +0.0451 | 0.015625 | 7/7 | +0.0629 | +0.0645 | +0.0239 |
| raw_polarity_flip_tta | +0.0167 | 0.265625 | 5/7 | +0.0116 | +0.0077 | -0.0266 |

## Stage 2: Train Panel Generalization & 60-Song Sampling Manifest

- 16-artist train panel Raw Vocal SDR: `7.7956 dB` (generalization gap vs dev: `+0.7072 dB`)
- 60-song train inactive 1s frame fractions: `-45 dBFS=33.47%`, `-55 dBFS=31.24%`, `-80 dBFS=24.79%`
- cIRM audit (16 crops): median |M_ideal| p95=`1.467`, p99=`3.058`, cap-2 vs cap-4 oracle SDR loss=`7.2195 dB`
- Boundary RMSE ratio (edge 1024 / interior): `1.5352`

### Stage 2 Train Panel Artist-Macro Metrics & Missing-Metric Accounting

| Metric | Raw Macro | EMA Macro | valid_artist_counts (Raw / EMA) | missing_metric_artists (Raw / EMA) |
|---|---:|---:|---:|---|
| vocal_sdr_db | 7.7956 | 7.8846 | 16 / 16 | none / none |
| instrumental_sdr_db | 23.4171 | 25.0592 | 16 / 16 | none / none |
| v_side_sdr_db | 3.4682 | 3.5517 | 10 / 10 | centenary, frankopinions, greenbacks, iainkerrfriends, mansamusa, paletteface / centenary, frankopinions, greenbacks, iainkerrfriends, mansamusa, paletteface |
| i_side_sdr_db | 12.0655 | 12.1457 | 16 / 16 | none / none |
| abs_vocal_bleed_coeff | 0.1550 | 0.1412 | 16 / 16 | none / none |

## Stage 3: Gradient Calibration Summary (24 Stratified Batches)

| Term | Step 24k Param L2 | Step 0 Param L2 | Step 24k Output L2 | Calibrated Weight (GeoMean) |
|---|---:|---:|---:|---:|
| complex_mse | 0.050681 | 0.061127 | 0.005060 | - |
| logmag_l1 | 0.016700 | 0.006598 | 0.009995 | - |
| wave_l1 | 0.090067 | 0.074282 | 0.015481 | - |
| side_l1 | 0.074894 | 0.036308 | 0.015481 | - |
| leakage | 0.185904 | 0.287206 | 0.009541 | - |
| exp10_total | 0.236737 | 0.261140 | 0.037301 | - |
| asym_leak | 0.306705 | 0.301260 | 0.008799 | 0.122696 |
| inact_l2_45 | 0.002226 | 0.001814 | 0.000785 | - |
| inact_l2_55 | 0.000052 | 0.001001 | 0.000136 | 109.330256 |
| inact_l2_80 | 0.000000 | 0.000000 | 0.000000 | 24863973419.023281 |
| reflect_mr_ms_logmag | 0.016879 | 0.006807 | 0.010420 | 5.799117 |
