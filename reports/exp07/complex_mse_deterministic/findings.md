# Exp07 deterministic readiness

**Automated readiness: PASS.** The tested deterministic MSE path cleared exact continuation and the runtime, memory, disk, and numerical checks. The previous four-segment MSE learnability and spectral-quality measurements were reused. Listening and pilot authorization remain pending.

## Execution and continuation

The mode sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization, enables strict deterministic algorithms, turns off cuDNN benchmarking, and enables deterministic cuDNN. The approved MSE, fixed weights, AdamW learning rate 3e-4, CNN, frozen Exp04, and BF16 autocast for the real head were preserved. The code raises on unsupported operations. It does not fall back to a different mathematical operation.

The approved loader uses batch 4, a dedicated seeded generator, and zero workers. The loader factory also seeds Python and NumPy from Torch's seed when workers are used, with persistent workers disabled. The checkpoint wrapper restores Python, NumPy, CPU/CUDA Torch and loader RNG, AdamW, scheduler, and optional AMP scaler state. The tested BF16 path has no scaler. The optional scaler round-trip is tested separately.

Three fresh Python processes ran two trajectories on the real augmented MUSDB dataset. One ran three mini-epochs of four updates each. The interrupted trajectory saved at epoch 1/global step 4, then a fresh process restored it and ran eight more updates. Actual audio SHA-256 hashes, track/start metadata, per-component loss, optimizer-facing gradients, trainable parameters, AdamW and scheduler state, validation order/objective, epoch/global step, best epoch, patience counter and early-stopping history all matched exactly. All workers independently verified frozen Exp04 parameters and buffers. There was no first divergence. This is exact epoch-boundary evidence for the tested configuration, not a claim of identity across devices or software versions.

## Representative deterministic epoch

| Measurement | Result |
| --- | ---: |
| 500 training steps including loading | 145.08 s |
| Median / p95 / mean training step | 287.9 / 293.6 / 290.2 ms |
| Validation, 150 segment samples | 5.47 s |
| Temporary checkpoint writes | 0.14 s |
| Full disposable epoch | 150.69 s |
| 30 epochs plus initial validation | 1.257 h projected |
| Peak allocated / reserved | 5.68 / 6.23 GiB |
| Free disk | 253.92 GiB |

The deterministic epoch took approximately 24% longer than the prior default-mode timing epoch (121.69 s). The reservation stayed below 10.5 GiB and the projection stayed below three hours. The maximum observed step was 1.19 s. Maximum gradient norm before clipping was 2.977, so the existing gradient clip was exercised. Zero non-finite values, zero waveform clips and zero complex violations were recorded. Maximum complex error-to-bound ratio was 0.2078; maximum waveform peak error was 5.96e-7 and maximum waveform NRMSE was 0.0000269%.

The current 15-track oracle was verified against the exact backbone hash and approved thresholds. The fixed-segment quality and learnability experiments were not repeated. All 36 protected checkpoints and previous Exp07 reports matched their hashes. All 43 Exp07 tests passed. No pilot checkpoints or logs were created.

Review the [listening checklist](audio_review.md) before approving the full pilot. Use the tested deterministic MSE path if a pilot is later approved; the old L1 trainer entry point was left intact.

[Machine-readable results](result.json) · [Deterministic preflight runner](run_deterministic.py)
