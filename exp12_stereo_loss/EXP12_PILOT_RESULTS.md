# Exp12 matched pilot results

**NO_GO.** This review verified the existing seed-909 pilot at update 6,000. The matched comparison uses Exp10 at update 6,000, the frozen 16-song development panel and seven artist groups. Song scores are averaged within artist and the seven artist means receive equal weight. Positive SDR deltas and negative bleed deltas favor Exp12. Bleed deltas use percentage points. Paired vocal SI-SDR is unavailable because the archived Exp10 matched-step history has no SI-SDR and its numbered checkpoint is ACL-restricted.

## Matched artist macros

| Artist-macro metric | Unit | Raw Exp10 | Raw Exp12 | Raw Δ | EMA Exp10 | EMA Exp12 | EMA Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vocal SDR | dB | 6.2081 | 6.3219 | +0.1138 | 6.2379 | 6.1700 | -0.0679 |
| Instrumental SDR | dB | 12.1449 | 13.1390 | +0.9941 | 12.6879 | 13.0199 | +0.3319 |
| Vocal Side SDR | dB | 1.0163 | 1.4136 | +0.3973 | 1.2474 | 1.0686 | -0.1788 |
| Instrumental Side SDR | dB | 8.7671 | 9.1644 | +0.3973 | 8.9982 | 8.8194 | -0.1788 |
| Absolute vocal bleed | % | 19.3060 | 25.2817 | +5.9757 | 20.7934 | 20.2666 | -0.5268 |

Raw improved both whole-stem SDRs and gained +0.3973 dB on the shared Side measure across all seven groups. Bleed rose in all seven. EMA also passed both whole-stem SDR tolerances and its bleed fell slightly. Its mean Side score declined, and only three groups improved. Raw gained the most Side SDR on sunnysideup and incurred the largest bleed penalty on evolvinghabits. The largest EMA Side loss was on andybennett. These are observed extrema on the panel.

## Side SDR metric dependence

The separator returns the instrumental estimate as the mixture minus vocals. The evaluator reconstructs vocals with positive Hann overlap-add and applies that same subtraction again to the full-song mixture, which is built from the two cached references. In exact arithmetic the stereo errors are opposites sample by sample, so their Side transforms are opposites and share one squared-error sum. In `validation.side_sdr`, each stem has its own reference Side energy in the numerator, a fixed reference activity gate and the same additive epsilon. With fixed references the numerator cancels from the change in dB. Both stem deltas therefore equal `10 log10((old Side error energy + ε)/(new Side error energy + ε))` in exact arithmetic. Artist and panel averaging preserve this equality because both metrics use the same complete set of songs.

The actual evaluator gives 6.020600 and 18.061800 dB for synthetic prediction A and 12.041200 and 24.082400 dB for prediction B. Both change by +6.020600 dB with zero mixture residual. Both predictions have channel RMS errors 0.046875 and 0.015625. Between A and B, Side RMS halves from 0.03125 to 0.015625 while Mid RMS doubles from 0.015625 to 0.03125. This shows how Side error can change through the relationship between channel errors even when both channel RMS values stay fixed.

| Maximum absolute difference between the two Side deltas (dB) | Raw | EMA |
| --- | --- | --- |
| Exp11 across seven artist groups | 2.26e-07 | 6.23e-07 |
| Exp14 across 16 songs | 8.98e-07 | 7.15e-07 |
| Exp14 across seven artist groups | 5.25e-07 | 7.15e-07 |
| Exp12 across seven artist groups | 4.50e-07 | 3.82e-07 |

The small differences are consistent with independent FP32 arithmetic on the two complements. The equality is expected, and the audit found no metric blocker. Both preregistered endpoints supply one underlying reconstruction-error signal. Whole-stem SDR can differ because it takes medians over source-specific active frames. Bleed measures the projection of instrumental error onto the reference vocal.

## Per-channel and Mid/Side diagnostics

| Arm | Stem | Left RMS | Right RMS | Mid RMS | Side RMS |
| --- | --- | --- | --- | --- | --- |
| RAW | Vocal | 0.016823 | 0.017250 | 0.015183 | 0.007702 |
| RAW | Instrumental | 0.016823 | 0.017250 | 0.015183 | 0.007702 |
| EMA | Vocal | 0.016932 | 0.017483 | 0.015206 | 0.008039 |
| EMA | Instrumental | 0.016932 | 0.017483 | 0.015206 | 0.008039 |

These are artist-macro averages of per-song absolute reconstruction RMS on the Exp12 replay. For each arm the complementary stems have equal channel and Mid/Side errors at the printed precision. Mid error is larger than Side in RMS units in both arms. The largest absolute sample of the sum of the complementary errors was 2.98e-08. The archived Exp10 6,000-step metrics give paired Side error-power changes. Paired left, right and Mid absolute errors are unavailable. The earlier Exp12 diagnostics measured Mid/Side errors on 16 training crops at Exp10 update 24,000, a different panel and training boundary.

## Training and inference telemetry

- **Training.** 1 h 35 min 15 s from the first run record to the completion record, based on filesystem timestamps. Timed update computation totaled 58 min 12 s. Six paired validations totaled 25 min 20 s. The remaining elapsed time includes staging, checkpoint publication and uninstrumented overhead.
- **Training GPU.** RTX 3080 Ti, 2.133 GiB peak allocated and 3.000 GiB peak reserved in update logs. These PyTorch counters are sampled after updates and exclude a separate observation of the final validation peak.
- **Training stability.** All 6,000 update records and crop addresses match the frozen order. Logged losses and gradients are finite. The highest preclip gradient norm was 10.738. The trainer clipped gradients to 1.0 and saved valid state at every boundary. The final learning rate was 0.00026045942 with a cosine horizon of 24,000. No compute-failure record exists.

| Step-6,000 arm | Original full validation (s) | Replay inference (s) | Chunks | Peak allocated / reserved (MiB) | Largest score difference |
| --- | --- | --- | --- | --- | --- |
| RAW | 123.56 | 111.72 | 1459 | 411.41 / 556.00 | 0.00e+00 |
| EMA | 122.36 | 112.93 | 1459 | 411.41 / 556.00 | 0.00e+00 |

Original validation timing includes reference I/O and metric computation. The instrumented replay times model inference and overlap-add, with the 4-second window, 2-second hop, FP32 precision and original reconstruction. GPU peaks are PyTorch inference peaks on the replay. The pilot and baseline panel maximum mixture residual was 2.98e−8 for each arm. Every matched per-song residual passed the preregistered comparison.

## Artist and song deltas

Improvement counts use strict direction at full precision. There is no extra exploratory threshold. Extrema are descriptive. All baseline values, Exp12 values, deltas, song UUIDs and residuals are in [the results JSON](EXP12_PILOT_RESULTS.json).

### Raw

| Metric | Improved / tied / regressed | Largest improvement | Largest regression |
| --- | --- | --- | --- |
| Vocal SDR | 6 / 0 / 1 | sunnysideup (+0.3302 dB) | andybennett (-0.0586 dB) |
| Instrumental SDR | 4 / 0 / 3 | sunnysideup (+3.3525 dB) | strugzy (-0.1089 dB) |
| Vocal Side SDR | 7 / 0 / 0 | sunnysideup (+1.0100 dB) | — |
| Instrumental Side SDR | 7 / 0 / 0 | sunnysideup (+1.0100 dB) | — |
| Absolute vocal bleed | 0 / 0 / 7 | — | evolvinghabits (+7.4831 pp) |

Artist deltas

| Artist group | Songs | Vocal SDR (dB) | Instrumental SDR (dB) | Vocal Side (dB) | Instrumental Side (dB) | Bleed (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| andybennett | 1 | -0.0586 | -0.0560 | +0.1865 | +0.1865 | +6.3023 |
| evolvinghabits | 1 | +0.1523 | +3.2973 | +0.4287 | +0.4287 | +7.4831 |
| horizon | 3 | +0.0922 | +0.2669 | +0.1064 | +0.1064 | +4.6789 |
| houndedsoul | 1 | +0.0887 | -0.0744 | +0.4064 | +0.4064 | +7.3960 |
| prorata | 1 | +0.1900 | +0.2811 | +0.6390 | +0.6390 | +6.5876 |
| strugzy | 2 | +0.0015 | -0.1089 | +0.0042 | +0.0042 | +5.3274 |
| sunnysideup | 7 | +0.3302 | +3.3525 | +1.0100 | +1.0100 | +4.0548 |

Song deltas

| Artist group | Song | Vocal SDR (dB) | Instrumental SDR (dB) | Vocal Side (dB) | Instrumental Side (dB) | Bleed (pp) | Mixture residual Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| andybennett | Baby Let Me Hold You Tonight | -0.0586 | -0.0560 | +0.1865 | +0.1865 | +6.3023 | +0.00e+00 |
| evolvinghabits | Mountains Of Madness | +0.1523 | +3.2973 | +0.4287 | +0.4287 | +7.4831 | +0.00e+00 |
| horizon | Get It Together | +0.3601 | -0.1001 | -0.1573 | -0.1573 | +4.1413 | +0.00e+00 |
| horizon | Too Late | -0.1709 | +0.2104 | +0.3950 | +0.3950 | +4.6970 | -1.49e-08 |
| horizon | Up In The Air | +0.0874 | +0.6904 | +0.0816 | +0.0816 | +5.1984 | +0.00e+00 |
| houndedsoul | Dear You | +0.0887 | -0.0744 | +0.4064 | +0.4064 | +7.3960 | +0.00e+00 |
| prorata | Fight The Feeling | +0.1900 | +0.2811 | +0.6390 | +0.6390 | +6.5876 | +0.00e+00 |
| strugzy | Be OK | +0.0295 | -0.1397 | -0.0421 | -0.0421 | +3.3664 | +0.00e+00 |
| strugzy | Reach Out | -0.0264 | -0.0781 | +0.0506 | +0.0506 | +7.2885 | -1.49e-08 |
| sunnysideup | Diddle Dumpling My Son John | +0.0902 | -0.3223 | +0.8751 | +0.8751 | +3.7462 | +0.00e+00 |
| sunnysideup | Here We Go Loopty Loo | +0.2526 | +0.2063 | +1.6326 | +1.6326 | +3.6614 | +1.49e-08 |
| sunnysideup | Jack In The Box | +0.3877 | +0.7905 | +0.7506 | +0.7506 | +2.6624 | +0.00e+00 |
| sunnysideup | Little Tommy Tucker | +0.0839 | -0.2046 | +1.1506 | +1.1506 | +5.1190 | +0.00e+00 |
| sunnysideup | Old Mother Hubbard | +0.4087 | +0.3028 | +0.7399 | +0.7399 | +4.4306 | +0.00e+00 |
| sunnysideup | The Man In The Moon | +0.4010 | +22.2490 | +0.9286 | +0.9286 | +3.8525 | +0.00e+00 |
| sunnysideup | Two Little Dickie Birds | +0.6876 | +0.4461 | +0.9927 | +0.9927 | +4.9118 | +0.00e+00 |

### EMA

| Metric | Improved / tied / regressed | Largest improvement | Largest regression |
| --- | --- | --- | --- |
| Vocal SDR | 3 / 0 / 4 | horizon (+0.0932 dB) | andybennett (-0.2926 dB) |
| Instrumental SDR | 5 / 0 / 2 | evolvinghabits (+2.3332 dB) | andybennett (-0.3440 dB) |
| Vocal Side SDR | 3 / 0 / 4 | evolvinghabits (+0.1427 dB) | andybennett (-0.7600 dB) |
| Instrumental Side SDR | 3 / 0 / 4 | evolvinghabits (+0.1427 dB) | andybennett (-0.7600 dB) |
| Absolute vocal bleed | 4 / 0 / 3 | houndedsoul (-2.7097 pp) | prorata (+0.6249 pp) |

Artist deltas

| Artist group | Songs | Vocal SDR (dB) | Instrumental SDR (dB) | Vocal Side (dB) | Instrumental Side (dB) | Bleed (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| andybennett | 1 | -0.2926 | -0.3440 | -0.7600 | -0.7600 | +0.0809 |
| evolvinghabits | 1 | -0.0737 | +2.3332 | +0.1427 | +0.1427 | -0.5168 |
| horizon | 3 | +0.0932 | +0.1193 | -0.2259 | -0.2259 | +0.1115 |
| houndedsoul | 1 | +0.0750 | +0.1027 | -0.2634 | -0.2634 | -2.7097 |
| prorata | 1 | -0.0565 | +0.1816 | +0.1152 | +0.1152 | +0.6249 |
| strugzy | 2 | -0.2734 | -0.2408 | -0.2632 | -0.2632 | -0.4005 |
| sunnysideup | 7 | +0.0528 | +0.1715 | +0.0029 | +0.0029 | -0.8781 |

Song deltas

| Artist group | Song | Vocal SDR (dB) | Instrumental SDR (dB) | Vocal Side (dB) | Instrumental Side (dB) | Bleed (pp) | Mixture residual Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| andybennett | Baby Let Me Hold You Tonight | -0.2926 | -0.3440 | -0.7600 | -0.7600 | +0.0809 | +0.00e+00 |
| evolvinghabits | Mountains Of Madness | -0.0737 | +2.3332 | +0.1427 | +0.1427 | -0.5168 | +0.00e+00 |
| horizon | Get It Together | +0.5459 | -0.1043 | -0.7861 | -0.7861 | -1.5011 | +0.00e+00 |
| horizon | Too Late | -0.2186 | +0.0678 | +0.3503 | +0.3503 | +0.8799 | +0.00e+00 |
| horizon | Up In The Air | -0.0477 | +0.3944 | -0.2420 | -0.2420 | +0.9557 | +0.00e+00 |
| houndedsoul | Dear You | +0.0750 | +0.1027 | -0.2634 | -0.2634 | -2.7097 | +0.00e+00 |
| prorata | Fight The Feeling | -0.0565 | +0.1816 | +0.1152 | +0.1152 | +0.6249 | +0.00e+00 |
| strugzy | Be OK | -0.3996 | -0.2148 | -0.2099 | -0.2099 | -1.0689 | +0.00e+00 |
| strugzy | Reach Out | -0.1472 | -0.2667 | -0.3165 | -0.3165 | +0.2680 | +1.49e-08 |
| sunnysideup | Diddle Dumpling My Son John | -0.3699 | -0.6453 | -0.1656 | -0.1656 | -1.1623 | +0.00e+00 |
| sunnysideup | Here We Go Loopty Loo | +0.2640 | +0.4775 | +0.6491 | +0.6491 | -0.7019 | +1.49e-08 |
| sunnysideup | Jack In The Box | +0.1230 | +0.0281 | -0.2850 | -0.2850 | -1.6712 | +0.00e+00 |
| sunnysideup | Little Tommy Tucker | +0.0519 | -0.1443 | -0.0199 | -0.0199 | +0.3473 | +0.00e+00 |
| sunnysideup | Old Mother Hubbard | -0.2611 | +0.0249 | -0.1590 | -0.1590 | -0.8594 | +0.00e+00 |
| sunnysideup | The Man In The Moon | +0.1307 | +0.6937 | -0.1086 | -0.1086 | -0.9513 | +0.00e+00 |
| sunnysideup | Two Little Dickie Birds | +0.4311 | +0.7655 | +0.1095 | +0.1095 | -1.1479 | +0.00e+00 |

## Protocol and reproducibility

- Exp10 and Exp12 have a byte-identical roster and identical model, sampler, strict WAV loader, checkpoint, validation and metric modules. The development cache passed reference-array and file hash verification. The active split has 60 approved train songs and 16 frozen development songs, disjoint by artist, UUID and file path. The external holdout stayed sealed.
- Step zero strictly loads the Exp10 seed-909 parameter digest for the 11,662,596-parameter model. Four 4-second crops per batch, accumulation one, AdamW, gradient clipping, EMA 0.999 and the original cosine schedule all match the established code, configuration and checkpoints. There is no remix, gain/EQ augmentation, external data addition or weight transfer in the audited path.
- The only training-objective change is replacing the Side L1 denominator with `sqrt(0.25 * max(mean(x²), 1e-8) + 0.75 * mean(Side(x)²))` in FP32. Since `mean(Side(x)²) ≤ mean(x²)`, the scale is between half and all of the inherited floored mixture RMS. Amplification is at most 2×, including zero Side. The denominator is at least 5e−5 for a silent mixture. Side L1 remains weighted at 0.25 and the other loss terms and gradients passed exact parity tests on the fixture.
- The RTX 3080 Ti had about 10.5 GiB free during review and the workspace had 129.3 GiB free against a 4 GiB shard budget. The available process inventory showed no conflicting Python trainer. The 18 tests all passed, including native CUDA BF16, serialization and deterministic numbered-checkpoint resume on a synthetic fixture.
- Numbered Exp12 checkpoints at 0 through 6,000 passed SHA-256 and state verification. The step-6,000 hash is `7012f131c99e5a00a012c7349911da7f178e18b52b2093c6260a9ddf943d0dd9`. The two Exp10 matched archives and Exp14 arm files passed their recorded hashes. Windows denied access to the Exp10 numbered step-6,000 checkpoint. Existing aliases, checkpoints and run logs were preserved. The existing completion record is dated November 16, 2026, Bucharest time. This review reused that run and performed zero training updates.

Commands run from the Exp12 directory. The audit calls the prepared matched evaluator's `report()` and verifies its output equals the saved JSON. Replay used the Exp14 measurement helper at 2 s and the identical Exp12 scores, with separate exploratory RMS calculations.

```powershell
& '..\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
& '..\.venv\Scripts\python.exe' -B -u .\pilot_review_20261117\review.py audit
& '..\.venv\Scripts\python.exe' -B -u .\pilot_review_20261117\review.py profile
```

The README documents the trainer and evaluator commands for the existing run path. Its saved run directory contains structured update and validation logs. The original console transcript was unavailable there. [README](README.md) · [Audit log](pilot_review_20261117/audit.log) · [Test log](pilot_review_20261117/unittest.log) · [Replay log](pilot_review_20261117/inference_replay.log) · [Decision](EXP12_PILOT_DECISION.md) · [Completion manifest](EXP12_PILOT_COMPLETION.json)
