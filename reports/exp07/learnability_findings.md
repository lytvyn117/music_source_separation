# Exp07 learnability diagnosis

**Decision: NO-GO for a repeat of the unchanged preflight.** The approved objective and learning rate barely fit a single training segment. The same CNN with a squared complex error and a higher diagnostic learning rate cleared +1 dB on that segment, but retained 90.9% of the ideal residual's initial RMS error. This establishes partial learnability without a larger model. It does not establish four-segment performance or an architectural capacity ceiling.

## Controlled runs

All optimization controls used the first preflight training segment, Johnny Lokke's “Whisper To A Scream”, beginning at sample 4,630,500. The input was 264,600 stereo samples at 44.1 kHz. Python, NumPy, and Torch seeds were 42. All runs started from the same zero-output head and frozen Exp04 backbone, used AdamW, batch size 1 and gradient clipping at 1.0, and held the learning rate constant. Augmentation, resampling, and scheduling were disabled. Complex transforms and targets stayed FP32. Only the real head used BF16 autocast unless indicated. CUDA deterministic algorithms were disabled.

| Objective and diagnostic settings | Steps | Projected vocal SDR gain | Predicted/ideal correction RMS | Relative residual RMSE |
| --- | ---: | ---: | ---: | ---: |
| Approved complex L1 alone, 1e-4 | 200 | +0.022 dB | 3.0% | 99.77% |
| Approved composite, 1e-4 | 200 | +0.062 dB | 5.9% | 99.37% |
| Complex L1, 3e-4 | 200 | +0.091 dB | 8.8% | 99.12% |
| Complex L1, 1e-4, output gain ×0.1 | 200 | +0.011 dB | 1.7% | 99.88% |
| Squared complex error, 1e-4 | 200 | +0.266 dB | 21.0% | 97.63% |
| Complex L1, 1e-4, FP32 head | 300 | +0.047 dB | 5.0% | 99.53% |
| Squared complex error, 3e-4 | 300 | +1.055 dB | 41.0% | 90.90% |

The approved composite reduced its total loss by 0.333% and complex L1 by 0.218% at 200 steps. The strongest squared-error control improved original-stem SDR by +1.054 dB, even though the approved complex L1 rose 2.14%. A single +1 dB gain is meaningful movement, not evidence of close overfitting or passage of the approved preflight gate.

## Mechanism and exclusions

- **Loss weighting is a verified contributor.** The top 1% of bins held 60.9% of the ideal correction energy. The ideal complex correction magnitude had median 0.0428, p99 4.132, and peak 52.81. Complex L1 gave almost every real/imaginary component the same absolute derivative within its channel, approximately 9.62e-8 or 1.06e-7, regardless of its energy. Its initial descent direction had cosine 0.298 with the ideal remaining correction, versus 0.744 for waveform L1. The matched squared-error intervention improved SDR with the existing architecture and learning rate. Increasing LR helped, but increased LR alone did not make L1 fit well.
- **The head received and used gradients.** The approved composite's upstream gradients began on step two. Its stem convolution moved by 0.809 in L2 from an initial norm of 3.218 by step 200, and the final weight's step-200 update was 0.90% of its then-current norm. Full per-parameter snapshots are in the JSON. The production preflight's median final/upstream gradient norms were 0.1481 and 0.00220. The original fixed-segment probe never called the cosine scheduler.
- **The auxiliaries did not cause the stall.** Initial weighted residual-output gradient norms were 1.47e-4 complex, 1.04e-5 waveform, 2.20e-5 multi-resolution STFT and 6.25e-7 leakage. The final-layer multi-resolution and leakage gradients opposed the complex direction at initialization (cosines -0.57 and -0.31). The composite still retained 90.2% of the complex gradient's projection on that layer initially and roughly 100% at steps 2 and 200. The composite outperformed complex L1 alone on the matched run.
- **No evidence of a scaling, BF16, or target bug causing the stall.** The spectrum was 1×2×1025×517 and the feature tensor 1×12×1025×517. The per-channel RMS scales were 4.46 and 4.90, with feature RMSs from 0.286 to 0.857. For this segment the normalization and rescaling cancel algebraically in complex L1 as viewed from the normalized head output. A tenfold smaller output gain made progress worse. At 100 matched steps the BF16 and FP32 head L1 gains were +0.0083 and +0.0082 dB. Projected and original-stem SDR gains moved together. Training's per-bin L1 and evaluation's waveform energy weight the errors differently even though the projected target construction is correct.
- **Current features limit the fitted readout, but total capacity is unresolved.** The convolutional receptive field is 19×19 STFT bins/frames (18 hops, about 209 ms between outer frame centers), apart from the aggregate dependence from GroupNorm and Exp04's contextual masks. After 200 squared-error updates at 3e-4, directly fitting the existing shared 1×1 readout to those frozen features reached +0.708 dB, close to AdamW's +0.694 dB. An offline 32-band readout control on the same frozen features reached +0.800 dB. These are in-sample fits, and the banded readout was never installed in the model. The continuing improvement at step 300 argues against treating the 200-step readout as a hard limit of the CNN.

## Latency

The separately instrumented batch-4 replay used 4 warm-ups and 24 measured steps, the same augmented training split and loss, and a single-process loader. Wall median/mean/p95/max were 229.2/229.8/233.6/235.5 ms. Peak reservation was 5.84 GiB. Median times in milliseconds:

| Stage | Median |
| --- | ---: |
| Host loading / transfer | 21.31 / 2.38 |
| Target STFT and iSTFT | 2.76 |
| Exp04 forward | 26.26 |
| Residual head forward | 64.46 |
| Output iSTFT | 1.38 |
| Composite loss | 7.53 |
| Backward GPU interval | 86.86 |
| Host wait for backward completion | 79.67 |
| Diagnostics, clipping, and optimizer after synchronization | 16.08 |

The synchronization wait overlaps the GPU backward interval. The separate checkpoint serialization probe took 50 ms for 31.36 MB, and two validation batches took 264 ms. Neither operation was part of the timed training steps. The prior p95 of 2,871 ms did not recur, and the original benchmark has no per-step stage or host telemetry, so its historical spike cause is unresolved. The steady path projects to about one hour for 30 epochs including estimated validation, conditional on that timing distribution. This does not replace the blocked preflight's 3.35-hour projection. A future replay should record per-step times and correlate outliers with host I/O, CUDA event times, and device load. Safe speed candidates include batching logging transfers and prefetching input with sampler/resume equivalence checks. The FFTs, loss, checkpointing, and validation were not the dominant costs in this replay.

## Next decision

Keep the original learnability gate for the current configuration. The minimal candidate is a squared or energy-aware complex term on the existing head, followed by gradient-based recalibration and a bounded comparison of constant learning rates. Keep the waveform SDR gate and pre-register any new objective-reduction threshold before a four-segment test. Such an objective change adds no model parameters or activation shapes and should have small memory and runtime effects compared with the head and backward pass. Neither the alternative objective nor LR is approved as production configuration by these diagnostics.

Repeat the full preflight only after a proposed configuration passes the bounded four-segment probe and a timing replay supports the runtime cap. There is no measured basis to widen the CNN yet.

## Artifacts and replay

- [Matched probes and per-layer gradient/update traces](learnability_diagnostic.json)
- [FP32 head and stronger squared-error controls](learnability_controls.json)
- [Readout capacity controls](capacity_diagnostic.json)
- [Per-step latency trace](latency_diagnostic.json)
- [Diagnostic script](diagnose_learnability.py)

From the repository root, set `PYTHONPATH` to the repository root and use the existing project venv. Run the diagnostic script with `probe --steps 200`, `controls --steps 300`, `capacity --steps 200`, or `profile --steps 24`, and a fresh `--output` path. The script uses the RTX 3080 Ti and PyTorch 2.7.1+cu128, with a 10.5 GiB allocator ceiling. Every run checked the 36 protected checkpoint hashes against preflight and again after its run. No pilot checkpoints or production source edits were made.
