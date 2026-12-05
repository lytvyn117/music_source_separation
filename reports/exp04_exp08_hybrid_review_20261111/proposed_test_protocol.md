# Proposed one-time MUSDB18 evaluation

**Eligibility is blocked for the official 50-song set as an untouched holdout.** Historical reports contain 10 distinct official test tracks scored using `models/checkpoints/best_model.pt`. The two-track smoke report is contained in those ten. The Exp01 configuration names that checkpoint as its initializer. Exp02, Exp03, and Exp04 continue that lineage. Exp04's recorded selection objective used development validation, Exp08 trained from scratch using the frozen training split, and the blend was fixed before its development evaluation. The records establish prior official-test exposure and leave its influence on earlier selection or tuning unresolved. [Provenance audit](test_provenance.json) · [Historical ten-track report](../tables/baseline_test_10tracks_summary.json)

The protocol below applies only if test independence can be established for an approved evaluation scope. Running the current 50-song set with the exposure disclosed would require a separately approved scope and would be reported as an official-split comparison with historical exposure. No official audio was decoded or evaluated for this review.

## Frozen inputs

- Use Exp04 and the 50/50 hybrid with the checkpoint, implementation, and listening fingerprints in the [freeze manifest](freeze_manifest.json). Exp08 epoch 53 is the fixed hybrid component.
- Use the full manifest of the approved eligible test scope in one execution. Record its ordered track IDs and mixture and stem fingerprints at authorized execution, and confirm no overlap with the 85 training and 15 development-validation songs.
- Run both methods on the same original 44.1 kHz stereo mixtures and score the original reference stems. Use deterministic FP32 inference and the fixed native overlap-add paths. Preserve both channels, exact sample indices, duration, and scale.

## Metrics and reporting

- Report median full-song vocal and instrumental SDR and vocal SI-SDR from the existing active one-second-frame scorer. Also report signed and absolute vocal bleed coefficients, bleed energy, output gain, clipping, mixture residual, and stereo side SDR and level error.
- Report per-song differences, paired median deltas, win/tie/loss counts, eligible-track counts for each metric, and paired 95% song-bootstrap intervals with 10,000 resamples and seed 42.
- Apply the decision rule fixed for the development comparison. Both the vocal SDR median and median paired delta must improve over Exp04. Median signed and absolute bleed must decrease. The instrumental SDR median and median paired delta must both stay within 0.10 dB of Exp04 or improve. Interpret intervals and listening results alongside these point gates. Require finite, sample-aligned output and mixture consistency for every hybrid track.
- Publish one paired report with all eligible tracks, frozen hashes, per-song scores, and the provenance limitation if applicable. Keep the development comparison and blind listening results clearly labeled. Production preference requires a separate decision.

The official test execution requires explicit approval after the provenance condition and evaluation scope are settled. The blend, checkpoint selection, metrics, and thresholds stay fixed before seeing any authorized test scores.
