# Exp07 oracle headroom

**GO**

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

The approved FP32 gate checks every bin against 1e-5 + 4 × 2^-24 × (|X| + |V| + |I|).
Quiet bins are below 0.1% of the chunk/channel mixture peak, including zero bins. High-energy bins are at least 10% of that peak. The wider arithmetic below is diagnostic.

| Measurement | Worst across 15 tracks |
| --- | ---: |
| fp32_max_abs | 2.1579186e-05 |
| max_error_to_bound | 0.22308035 |
| quiet_max_error_to_bound | 0.10757754 |
| high_energy_max_error_to_bound | 0.22308035 |
| fp32_regrouped_max_abs | 2.1579186e-05 |
| fp32_complement_max_abs | 2.1579186e-05 |
| fp32_widened_sum_max_abs | 2.0171389e-05 |
| fp64_projection_max_abs | 1.4210855e-14 |
| fp64_then_cast_max_abs | 2.1579186e-05 |
| mixture_spectrum_max_abs | 248.46194 |
| fp32_scale_normalized_max | 6.5362897e-06 |
| active_bins | 65715081 |
| fp32_bins_over_1e_5 | 3892 |
| complex_violations | 0 |
| bins | 2.2150865e+08 |
| quiet_bins | 1.5704273e+08 |
| high_energy_bins | 1946393 |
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

