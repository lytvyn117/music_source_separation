# Exp07 oracle headroom

**STOP**

Scores use the original stems. Values are medians across the 15 track medians.

| Method | Vocals SDR | Vocals SI-SDR | Instrumental SDR | Instrumental SI-SDR |
| --- | ---: | ---: | ---: | ---: |
| exp04 | 6.7415 dB | 5.7730 dB | 12.7874 dB | 12.5545 dB |
| mixture_phase | 9.2976 dB | 9.2471 dB | 15.3600 dB | 15.2824 dB |
| unconstrained_complex | 105.5143 dB | 105.5170 dB | 110.3538 dB | 110.3631 dB |
| constrained_complex | 31.0939 dB | 31.0932 dB | 36.7513 dB | 36.7388 dB |

Paired vocal median gain: 23.938314889404474 dB.
Vocal wins: 15/15.
Instrumental median gain: 21.391286438632648 dB.
Recorded stem-sum mismatch: 2.6409% NRMSE.

## Projection precision

The approved gate uses the FP32 projection and summation. The wider arithmetic below is diagnostic.

| Measurement | Worst across 15 tracks |
| --- | ---: |
| fp32_max_abs | 2.1579186e-05 |
| fp32_regrouped_max_abs | 2.1579186e-05 |
| fp32_complement_max_abs | 2.1579186e-05 |
| fp32_widened_sum_max_abs | 2.0171389e-05 |
| fp64_projection_max_abs | 1.4210855e-14 |
| fp64_then_cast_max_abs | 2.1579186e-05 |
| mixture_spectrum_max_abs | 248.46194 |
| fp32_scale_normalized_max | 6.5362897e-06 |
| active_bins | 65715081 |
| fp32_bins_over_1e_5 | 3892 |
| sampled_active_bins | 255567 |
| fp32_active_abs_p50 | 0 |
| fp32_active_abs_p95 | 2.3841858e-07 |
| fp32_active_abs_p99 | 9.5385587e-07 |
| fp32_active_abs_p100 | 1.7059845e-05 |
| fp32_active_relative_p50 | 0 |
| fp32_active_relative_p95 | 9.3324161e-08 |
| fp32_active_relative_p99 | 1.177409e-07 |
| fp32_active_relative_p100 | 3.3590791e-06 |
| fp32_active_ulp_p50 | 0 |
| fp32_active_ulp_p95 | 1 |
| fp32_active_ulp_p99 | 1.118034 |
| fp32_active_ulp_p100 | 4 |

## Gate failures

- James May - On The Line.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- James May - If You Say.stem: constrained_complex_max_abs=1.5288562e-05 exceeds 1e-05 or is invalid
- Traffic Experiment - Once More (With Feeling).stem: constrained_complex_max_abs=1.5728399e-05 exceeds 1e-05 or is invalid
- ANiMAL - Easy Tiger.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Music Delta - Rock.stem: constrained_complex_max_abs=1.5728399e-05 exceeds 1e-05 or is invalid
- Lushlife - Toynbee Suite.stem: constrained_complex_max_abs=2.1579186e-05 exceeds 1e-05 or is invalid
- Actions - Devil_s Words.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Patrick Talbot - Set Me Free.stem: constrained_complex_max_abs=2.1579186e-05 exceeds 1e-05 or is invalid
- Bill Chudziak - Children Of No-one.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Spike Mullings - Mike_s Sulking.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Remember December - C U Next Time.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- ANiMAL - Rockshow.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Music Delta - Beatles.stem: constrained_complex_max_abs=1.7059845e-05 exceeds 1e-05 or is invalid
- Music Delta - Britpop.stem: constrained_complex_max_abs=1.5728399e-05 exceeds 1e-05 or is invalid
- Port St Willow - Stay Even.stem: constrained_complex_max_abs=1.5728399e-05 exceeds 1e-05 or is invalid
