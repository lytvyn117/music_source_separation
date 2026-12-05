# Exp07 isolated complex MSE probe

Decision rules fixed before any probe optimization.

- Optimize the mean squared real/imaginary error of both projected sources after division by per-example, per-channel mixture complex RMS, floored at 1e-5. Use FP32 throughout spectral arithmetic. Keep the frozen Exp04, existing CNN and masks, and approved waveform/additivity constraints.
- Reuse the eight recorded preflight training segments for gradient calibration and the first four for the learnability probe. Use seed 42, AdamW at constant 3e-4, gradient clip norm 1.0, 300 updates, batch size four, BF16 for the real CNN only, no augmentation or resampling.
- Calibrate auxiliaries to the approved relative gradient norms 0.25/0.25/0.10. Clamp weights as before and verify the measured weighted complex gradient share is in 50–80%.
- Require at least 15% normalized complex MSE reduction (7.80% normalized RMSE reduction, 0.71 dB reduction in normalized error power) and 10% weighted objective reduction. The MSE gate uses error power instead of reusing an L1 percentage. The composite gate checks for material improvement when the auxiliaries are included. Require at least +1 dB projected vocal SDR on three of four tracks, a nonzero residual, and finite diagnostics. Use the original additivity limits, the 10.5 GiB allocator cap, and report peak/percentile amplification and clipping.
- Stop for more than 0.1% samples over full scale or a final p99 active-bin vocal amplification relative to the mixture more than 3 dB above initialization. Record the peak over the full probe separately.
- Stop on learnability failure. If it passes, time one disposable representative 500-step augmented epoch plus the original validation workload and temporary checkpoint I/O. There is no formal preflight or full pilot in this request. Existing artifacts stay in place.
