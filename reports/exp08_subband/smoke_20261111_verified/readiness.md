# Exp08 real-data preflight

**Recommendation — GO for full training, subject to separate authorization.** This assessment covers implementation and readiness on training audio. Promotion requires the approved full-song validation and listening checks.

## Production implementation

- [Model](../../../src/experiments/exp08_subband/model.py) implements the 653,650-parameter stereo separator, 1,021-frame temporal stack, and complementary complex masks capped at 1.176861× per bin.
- [Dataset and run manifests](../../../src/experiments/exp08_subband/data.py) preserve the ordered seed-42 85/15 split, deterministic remix, joint channel swaps, 150 fixed validation clips, and 12 listening excerpts. Training and evaluation bind the current audio and source fingerprints to the checkpoint store.
- [Objective](../../../src/experiments/exp08_subband/loss.py) computes normalized complex MSE, balanced log-magnitude, shared waveform and stereo-side errors, and vocal leakage. Accumulation preserves the active-frame denominator across the effective batch.
- [Training and validation](../../../src/experiments/exp08_subband/train.py) use deterministic CUDA, BF16 for the network, FP32 reconstruction and loss, AdamW, clipping, and the frozen warmup and decay schedule. Nonfinite gradients and reconstruction failures stop before an optimizer update.
- [Checkpoint publication and resume](../../../src/experiments/exp08_subband/checkpointing.py) commit immutable payloads through an atomic latest/best record with integrity checks.
- [Full-song inference](../../../src/experiments/exp08_subband/inference.py) and [paired evaluation](../../../src/experiments/exp08_subband/evaluate.py) implement common overlap-add, selected-checkpoint scoring, matched six-second inference, paired song bootstrap, blind stereo export, and the promotion gates.
- [Integrated preflight](../../../src/experiments/exp08_subband/preflight.py) runs only the bounded profiling, overfit, resume, and oracle checks.

The 35 Exp08 tests cover architecture and stereo shape, receptive field, band seams, quiet-bin mask enforcement, exact reconstruction, deterministic data, the frozen objective and source-weight regression, gradient accumulation, nonfinite stops, checkpoint publication and resume, and evaluation. The broader run passed 113 tests, including the 35 Exp08 tests. The legacy sample-export script was excluded because it writes into the existing data samples directory. [Tests](../../../tests/exp08)

## Real-data throughput and safety

The final run measured 100 optimizer updates after eight untimed updates at peak LR 3e-4 on the RTX 3080 Ti. Each update used four microbatches of two real 10-second MUSDB18 clips. Timing included data loading, production guards, and optimizer diagnostics. The first measurement pass was retained separately. The final measurement repeated the same workload after review tightened the quiet-bin guard and fixed failure logging and manifest binding.

| Measurement | Final result | Gate |
|---|---:|---:|
| Timed clips / elapsed time | 800 / 95.30 s | 100 optimizer updates |
| Sustained throughput | 8.395 clips/s | ≥8 clips/s |
| Median / p95 optimizer update | 0.938 / 1.010 s | |
| Peak allocated / reserved VRAM | 3.292 / 3.467 GiB | Reserved ≤8 GiB |
| Minimum sampled device headroom | 7.219 GiB | ≥2 GiB |
| Updates clipped | 40/100 | ≤50/100 |
| Nonfinite or reconstruction failures | 0 | 0 |

Worst complex residual was 0.204 of its allowed tolerance. Worst waveform residual was 6.56e-7. No sample exceeded full scale and no mask component reached 99% of its tanh range. Output peaks were 0.7714 vocal and 0.9733 instrumental. Maximum absolute RMS gain errors were 15.39 dB vocal and 13.00 dB instrumental for reference clips with RMS at least 0.005. Including near-silent references, the maxima were 95.11 and 82.65 dB. These are early-training signal diagnostics. [Timed profile](profile.json) · [Per-update telemetry](../../../outputs/logs/exp08_subband/smoke_20261111_verified/timed_steps.json)

The 60-epoch estimate is **4.07 hours for optimization** at the measured throughput. A six-clip validation timing extrapolates to roughly nine minutes for 61 passes of 150 clips, for about **4.22 hours** before checkpoint and startup overhead. The validation estimate uses a small train-only timing sample.

## Composite objective and vocal leakage

The fixed overfit probe used 32 updates on eight fitting clips. Six other songs from the same training partition measured transfer. SDR uses original recorded stems and active one-second frames. Absolute bleed is the median absolute vocal projection coefficient in instrumental error.

| Measurement | Fitting before → after | Held before → after |
|---|---:|---:|
| Total composite loss | 1.0900 → 0.8020 | 1.1538 → 0.8773 |
| Normalized complex MSE | 0.2500 → 0.1546 | 0.2522 → 0.1635 |
| Vocal SDR | 2.07 → 3.95 dB | 1.22 → 3.81 dB |
| Instrumental SDR | 4.15 → 6.68 dB | 4.30 → 5.83 dB |
| Absolute vocal bleed | 50.14% → 45.92% | 50.27% → 44.81% |
| Projected per-frame leakage loss | 0.2031 → 0.2193 | 0.2087 → 0.1758 |

The fitting-set per-frame leakage term rose despite the lower clip-level bleed coefficient. Both metrics capture different reductions over time. The composite objective improved the held panel on both measures. The bounded oracle replay on 16 fixed training clips reproduced paired gains of +9.63 dB vocal SDR, +10.11 dB instrumental SDR, and −12.06 percentage points absolute bleed against Exp04. [Overfit measurements](overfit.json) · [Bounded oracle replay](oracle_replay.json)

## Gradient clipping

Median, p95, and maximum pre-clip norms were 0.853, 2.058, and 3.786. Median and maximum AdamW displacement were 0.213% and 0.311% of the parameter-vector norm. Median displacement was 0.229% on clipped updates and 0.192% on unclipped updates.

The first clipped timed update was reproduced with exact loss, norm, parameter displacement, and reconstruction diagnostics. Its pre-clip norm was 3.564. Weighted gradient norms across its eight clips were 2.556 waveform, 1.516 complex MSE, 0.641 vocal leakage, 0.114 stereo side, and 0.031 log-magnitude. The final decoder and full-resolution logit path accounted for the largest branch norms on that update. Every major branch had finite nonzero gradients. [Clipped update replay](clipped_update_replay.json)

## Checkpoint selection and integrity

CUDA continuation after loading the epoch-one checkpoint reproduced the next batch, update metrics, model tensors, AdamW state, scheduler, RNG, selection, and history exactly. The smoke used one-update epoch fixtures. The held train-only objective changed from 1.153795 at epoch zero to 1.153772 at epoch one, below the 1e-4 improvement threshold. The selected checkpoint therefore remained epoch zero and latest advanced to epoch one. Both payload hashes verified. [Resume checks](resume.json) · [Checkpoint and manifest integrity](final_integrity.json)

All 685 protected files matched the initial snapshot, including 101 files under models and the existing uncommitted sources. Exp04 best.pt SHA-256 is `c2bddec2b084a4c022b269aa19c8460c6273dda91bf1cfe1256065edf3a8427f`. All 300 frozen WAV hashes and 21 production source fingerprints also matched. Only the 85-song training partition supplied optimization and probe data. The 15 validation songs supplied frozen manifests for future validation. [Protected hashes](../smoke_20261111/protected_after.json) · [Run manifest](manifest.json) · [Gate results](result.json)

Full-song promotion and listening are pending a trained checkpoint. Execution stopped after the isolated preflight.
