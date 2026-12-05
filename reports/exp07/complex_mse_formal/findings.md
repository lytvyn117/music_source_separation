# Exp07 formal Complex MSE preflight

**NO-GO for the pilot.** The only failed automated gate was exact CUDA continuation under the default execution mode. An independent short replay isolated the difference to the next backward/update, and deterministic CUDA resolved it in that control. Listening remains pending. No pilot was launched.

## Gates and measurements

The run used the approved fixed weights (1.0 / 0.667601 / 0.070409 / 0.008311), frozen Exp04, existing 32-channel CNN, FP32 normalized MSE, AdamW at 3e-4, batch 4, and seed 42. The rounded weights were remeasured on eight calibration segments. The complex term accounted for 62.50% of the weighted final-projection gradient norms. See the [pre-registration](preregistration.md).

The stored 15-track oracle was revalidated against the current gate and exact Exp04 hash. Its zero-violation FP32 result still applies to the unchanged oracle, which precedes the choice of training loss. In this run the projected targets' maximum complex error-to-bound ratio was 0.2134 and waveform peak error was 4.17e-7. Exp04 zero-residual vocal/instrumental peak differences were 1.19e-7 and 1.79e-7. Exp04 parameters and BatchNorm buffers remained bitwise unchanged. Step-one gradients reached the final projection, and step-two gradients reached the stem. Peak gradient norm was 0.03874. There were zero gradient clips, waveform clips, non-finite values, or FP32 violations over the 300-step probe.

| Loss component, unweighted unless noted | Step 0 | Step 300 |
| --- | ---: | ---: |
| Normalized complex MSE | 0.03947579 | 0.02875132 |
| Waveform L1 | 0.03058489 | 0.02546287 |
| Multi-resolution STFT | 0.21588992 | 0.20161417 |
| Leakage | 0.08704393 | 0.03669438 |
| Weighted total | 0.07581831 | 0.06025078 |

MSE decreased **27.17%** against 15%, normalized residual RMSE decreased **14.66%**, and total objective decreased **20.53%** against 10%. Three of four segments cleared the unchanged +1 dB requirement.

| Segment | Projected vocal SDR | Gain | Remaining normalized residual RMSE | Original instrumental SDR gain | Original-stem bleed coefficient |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper To A Scream | 7.816 → 7.831 dB | +0.015 dB | 101.18% | +0.016 dB | 20.23% → 19.15% |
| Summerghost | 10.247 → 12.020 dB | +1.773 dB | 87.14% | +1.763 dB | 10.63% → 5.68% |
| Sirens | 3.311 → 5.315 dB | +2.003 dB | 82.59% | +1.994 dB | 53.35% → 32.16% |
| Together Alone | 11.580 → 14.363 dB | +2.783 dB | 78.58% | +2.778 dB | 9.74% → 4.62% |

Full-song inference with the trained probe state, including both ablations, preserved stereo and all 568,493 samples. Maximum seam residual was 3.58e-7 and maximum waveform NRMSE was 0.0000212%.

## Whisper and spectral outliers

On Whisper, the ideal residual's normalized squared energy was 46,182.75. The predicted correction added 2,231.12 units but its alignment with the ideal removed only 1,135.62 units from squared error. This explains the 101.18% remaining RMSE. After analyzing the waveform synthesized from the correction back into STFT space, remaining RMSE was 99.87%. A large portion of the poorly aligned raw complex correction did not survive synthesis/reanalysis, which explains why waveform SDR barely changed while raw spectral RMSE regressed.

The replay's highest localized final active-bin ratio was 29.19× (instrumental) and 29.14× (vocal) in Together Alone at 193.80 Hz, left channel, 4.458 s into the segment (313.458 s into the song). Mixture magnitude was 0.572% of its channel peak. Mixture bin energy was 0.573 in squared STFT units, compared with projected vocal reference energy 352.25 and estimated vocal energy 486.87. The tiny mixture denominator and substantial reference source energies support phase cancellation in the mixture. The vocal bin's squared error fell from 364.73 to 122.60, and its post-refinement contribution was 0.020% of total source spectral error. The peak sampled over training reached 30.10×; only final-state bins were localized.

High-energy bins (at least 10% of their mixture channel's peak) passed the +3 dB p99 gate for both sources across all tracks. The largest p99 increase was +2.16 dB. The high-energy peak review flags were real: Sirens vocal peaked at 2.57×, 279.93 Hz, 1.103 s into the segment, right channel. Mixture / estimated / projected reference energy was 220.05 / 1,454.68 / 887.90; bin error decreased from 814.71 to 294.26. Together Alone had two high-energy peaks just above 2×; both lowered their bin error. Full numerical locations and energy/error contributions are in [result.json](result.json).

No waveform clips or unstable summed output gain were observed. The largest whole-segment vocal RMS shift was +2.13 dB on Sirens. In the 100 ms window centered on its flagged bin, vocal RMS moved from 0.03948 to 0.09281, closer to the recorded reference's 0.11282, and local waveform error RMS fell from 0.09323 to 0.05069. Whisper's flagged window went the other way: vocal error RMS increased from 0.01475 to 0.01605. These are signal-level measurements. Audible artifacts were not independently assessed. The 28 matched WAVs are stereo float at the original levels and 44.1 kHz, with exactly 264,600 samples apiece.

## Exact resume and timing

Actual MSE validation-objective best selection, rejection of a worse objective, initial immutability, latest/snapshot loading, saved history, and RNG/scheduler checks passed. The original resumed step reproduced the objective exactly but did not reproduce parameter and AdamW tensors bitwise. In the short follow-up, serialized model and AdamW tensors were restored exactly twice. With default CUDA execution the two identical reloads then differed in gradient (max 4.77e-7) and next parameter (max 5.66e-7); uninterrupted versus reload differed by 1.26e-6 in parameters. With deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, gradients, parameters, and optimizer tensors matched exactly. This establishes a deterministic short-control result only. Full deterministic epoch timing was not measured.

The separate default-mode follow-up timed the full representative workload, using the approved rounded weights:

| Metric | Result |
| --- | ---: |
| 500 augmented steps with data loading | 116.40 s |
| Training median / p95 / mean | 231.3 / 237.6 / 232.8 ms |
| 150-sample validation | 5.14 s |
| Temporary checkpoint writes | 0.15 s |
| Total epoch | 121.69 s |
| 30 epochs plus initial validation | 1.015 h projected |
| Timing peak allocated / reserved | 5.06 / 5.87 GiB |
| Peak allocated / reserved across formal stages | 5.18 / 6.01 GiB |

The 10.5 GiB reservation ceiling and minimum disk check passed. All 36 protected checkpoint hashes matched, prior Exp07 report hashes matched, and all 41 Exp07 tests passed. The 3.35-hour tail did not recur in this full epoch, but the measurement applies to the default mode that failed exact continuation. Before a pilot decision, repeat exact continuation and the full timing epoch under the same deterministic configuration and review the flagged listening excerpts.

[Formal measurements](result.json) · [Resume diagnostics](resume_diagnostics.json) · [Timing follow-up](timing_followup.json)
