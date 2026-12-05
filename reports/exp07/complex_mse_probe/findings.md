# Exp07 normalized complex MSE probe

**GO for another formal preflight with the isolated MSE configuration.** The 300-step four-segment probe passed all pre-registered thresholds. One disposable timing epoch passed the runtime ceiling. The full pilot remains separate.

The probe replaced only the complex L1 term with a mean squared real/imaginary error averaged across the two projected sources. Errors were divided by per-example, per-channel mixture complex RMS, floored at 1e-5. The loss ran in FP32. The three auxiliary terms matched the original implementation exactly in a regression test. The actual Exp04 backbone and all of its buffers remained bitwise unchanged. The optimizer was AdamW at a constant 3e-4, batch 4, seed 42, with BF16 autocast for the real CNN. Calibration used the original eight preflight segments, and optimization used the same first four segments with no augmentation or resampling.

The calibrated weights were 1.0 complex, 0.6676006 waveform L1, 0.0704089 multi-resolution STFT, and 0.00831128 leakage. The remeasured complex contribution was 62.50% of the sum of the four weighted final-layer gradient norms. Normalized complex MSE fell from 0.03947579 to 0.02881804 (27.00% reduction, gate 15%), normalized residual RMSE fell 14.56% (85.44% remained), and the weighted objective fell from 0.07581829 to 0.06029374 (20.48% reduction, gate 10%).

| Fixed segment | Projected vocal SDR gain | Original instrumental SDR gain | Vocal bleed coefficient before → after | Remaining normalized residual RMSE | Predicted / ideal residual RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper To A Scream | +0.014 dB | +0.015 dB | 20.23% → 19.14% | 101.21% | 22.41% |
| Summerghost | +1.780 dB | +1.770 dB | 10.63% → 5.42% | 87.35% | 56.49% |
| Sirens | +2.008 dB | +1.998 dB | 53.35% → 31.75% | 82.69% | 56.23% |
| Together Alone | +2.798 dB | +2.793 dB | 9.74% → 4.44% | 78.66% | 67.14% |

The peak total gradient norm was 0.03952, with zero gradient-clipping events, non-finite gradients or values, waveform clips, or complex-bound violations. At step 300 the stem/final-weight gradient norms were 0.00764/0.01226 and their update norms were 0.01189/0.000885 (0.335%/0.290% of their pre-update norms). Waveform peak was 0.7334 and the worst complex error-to-bound ratio was 0.197. Final active-bin p99 vocal amplification relative to the mixture moved from 0.980× to 1.218× (+1.89 dB), below the +3 dB gate. The peak bin over the run reached 29.60× relative to the mixture and 151.56× relative to the initial vocal estimate across training and final scoring. The probe did not record the energy of those individual bins. A formal preflight should localize amplification by mixture energy, and investigate why the first segment's residual RMSE regressed despite a small positive SDR change.

| End-to-end batch-4 timing | Result |
| --- | ---: |
| Training, 500 steps with augmented loader | 124.10 s |
| Validation, all 150 segment samples | 5.00 s |
| Temporary checkpoint writes | 0.14 s |
| Measured epoch | 129.25 s |
| 30 epochs plus initial validation, projected | 1.08 h |
| Training step median / p95 / max | 249.5 / 261.2 / 305.5 ms |

The prior 24-step profile measured 229 ms median. This run timed a complete representative epoch and still saw zero steps above 500 ms. The multi-second tail that inflated the original 3.35-hour projection did not recur. Its historical cause remains unverified. Timing peak allocated/reserved was 5.03/5.84 GiB. The largest allocation across all stages was 5.16 GiB in calibration and the largest reservation was 5.99 GiB in the four-segment probe.

All 36 protected checkpoints matched the previous manifest before and after. Existing experiment reports, data, and approved code were left in place. Only the isolated diagnostic files and a temporary checkpoint directory were used. The latter was cleaned up after timing.

[Pre-registration](preregistration.md) · [Machine-readable results](result.json) · [Per-update diagnostics](updates.jsonl) · [Probe runner](run_probe.py)
