# Exp07 preflight findings

**Decision: STOP before the full pilot.** The scale-aware oracle passed. The CUDA preflight failed the fixed-segment learnability gate and the three-hour runtime gate.

## Oracle and reconstruction

The FP32 oracle evaluated every bin of the 15 validation tracks using `abs(X - (V + I)) <= 1e-5 + 4 * (2**-24) * (abs(X) + abs(V) + abs(I))`. Of 1,253,802,550 bins, 779,330,030 were quiet and 11,934,089 were high-energy under the report's chunk-relative definitions. There were zero violations. The worst absolute error was 2.158e-5, and the maximum error-to-bound ratio was 0.2231 overall, 0.1076 in quiet bins, and 0.2231 in high-energy bins. The largest per-track sampled active-bin p99 relative error was 1.1774e-7.

| Oracle method | Vocal SDR | Instrumental SDR |
| --- | ---: | ---: |
| Exp04 | 6.7415 dB | 12.7874 dB |
| Mixture phase | 9.2976 dB | 15.3600 dB |
| Unconstrained complex | 105.5143 dB | 110.3538 dB |
| Mixture-consistent complex | 31.0939 dB | 36.7513 dB |

Median paired vocal gain was +23.9383 dB with 15/15 track wins. Aggregate instrumental gain was +21.3913 dB. Across all tracks, the constrained waveform peak and seam errors were at most 5.364e-7, and NRMSE was at most 0.00002466%. The Exp07 full-song test preserved both stereo channels and all 568,493 samples of Music Delta's Rock. Its full and ablated outputs had peak error at most 3.576e-7 and seam error at most 2.384e-7.

## CUDA and learnability

| Measurement | Result | Gate |
| --- | ---: | ---: |
| Batch size | 4 | 4 |
| Median / p95 / mean step | 301.0 / 2870.6 / 792.1 ms | 10 warm-up and 30 measured steps |
| Peak benchmark allocated / reserved | 5.086 / 5.906 GiB | 10.5 GiB reserved |
| Highest reservation after benchmark reset through probe stop | 6.014 GiB | 10.5 GiB reserved |
| Projected 30 epochs, including validation | 3.347 hours | ≤3 hours |
| Total objective reduction after 300 steps | 0.511% | ≥20% |
| Complex loss reduction | 0.369% | ≥10% |
| Projected vocal SDR gain | +0.0063, +0.0148, +0.0772, +0.1043 dB | ≥1 dB on at least 3 of 4 segments |

The calibrated weights were 1.0 complex, 0.294987 waveform L1, 0.031112 multi-resolution STFT, and 0.00367244 leakage. The measured raw gradient norms and their scalar-weighted contributions are recorded in the JSON. The first projection gradient norm was 0.01476 while the upstream gradient was zero. The upstream gradient was 0.0008481 on step two. The learned correction RMS was 0.08305. The 300 steps had zero non-finite gradients or estimates, zero clipped samples, and zero complex violations. Maximum waveform gain deviation in the summed outputs was 1.04e-6 dB.

Exp04 initialization matched to within 1.19e-7 for vocals and 1.79e-7 for instrumentals. A real-checkpoint regression test verified that an optimizer update changed the residual head while leaving all backbone parameters and buffers identical. The actual CUDA resume probe verified immutable initialization, best/latest/snapshot recovery, and zero parameter or objective difference on its uninterrupted-versus-resumed step. Full-pilot bitwise reproducibility was not claimed.

The complete machine-readable evidence is in [preflight.json](preflight.json) and [the oracle summary](oracle_scale_aware/exp07_oracle_scale_aware_summary.json). All 36 protected checkpoint hashes matched. Both older oracle reports were preserved. The full pilot produced no model or log directory.
