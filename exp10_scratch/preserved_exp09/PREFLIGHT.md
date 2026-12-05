# Exp09 scratch BS-RoFormer preflight

13 November 2026

## Decision

**Technical preflight passed. Full scratch training is NO-GO under the independent evaluation protocol.** The model, four-second BF16 data path and exact replay passed on the RTX 3080 Ti. The clean training allowlist supports a future research pilot. Before committing to the substantial run, freeze the candidate split and approved recordings, resolve cross-split fingerprint clearance, and obtain the external final panel and acquisition terms. No full training or held-out audio evaluation ran.

## Model and tests

The independent stereo model has **11,662,596 trainable parameters**, 62 nonuniform bands, six temporal/frequency RoPE pairs and a bounded complex vocal mask. Its instrumental output is the input minus the vocal estimate. All trainable parameters use seeded random initialization. [Architecture, diagram and tensor dimensions](ARCHITECTURE.md) · [PyTorch implementation](scratch_model.py)

**10 of 10 unit tests passed.** Tests cover ZIP manifest helpers, bounded staging and gain preservation, STFT/iSTFT round-trip, separate stereo impulse positions and silent-channel isolation, mask bound, silent input, mixture consistency, forward/backward with gradients for every trainable tensor, seed-controlled initialization, exact crop and shard addressing, PCM decode, offset/gain-invariant matching, trailing Broadcast WAV metadata, calibration, and CPU optimizer resume.

On CUDA BF16 the minimum parameter-gradient norm recorded across the 12 attention blocks at the first real update was 3.70e−6, with finite nonzero gradients in every block. Spectrum and mask were complex64 and reconstructed waveforms were float32. The original spectral-loss reflection padding had a nondeterministic backward in this PyTorch build. Changing the loss padding to constant enabled strict deterministic CUDA while preserving the model and its STFT round-trip.

## Fixed-segment learnability

A single 4 s training crop of Centenary's *Know Without Knowing* was selected by deterministic crop seed 909 and a minimum active vocal RMS. It begins at frame 1,285,510. The same stereo references and original gain were used for every step.

| Updates | Vocal SDR | Instrumental SDR | Maximum complex-mask magnitude |
|---:|---:|---:|---:|
| 0 | 0.004 dB | 4.783 dB | 0.048 |
| 10 | 1.773 dB | 6.552 dB | 0.322 |
| 20 | 5.813 dB | 10.592 dB | 0.849 |
| 40 | 7.473 dB | 12.252 dB | 1.180 |
| 80 | 8.980 dB | 13.759 dB | 1.491 |

The first-to-last weighted step loss fell from 0.04601 to 0.01995 (56.6%). Max mixture residual was 2.98e−8. The probe took 38.60 s and reserved 0.867 GiB. These are in-crop optimization results.

At update 80, a temporary 133.93 MiB checkpoint reproduced the next training crop, CUDA RNG, metric values, model tensors, AdamW moments, and scheduler exactly. The batch-four check separately reproduced identical input tensors, metrics, weights and LR in the recommended mode. The checkpoint was discarded after replay. [Calibration, training traces, GPU profiles and resume results](gpu_preflight.json)

## Loss calibration

Four seeded crops from the three previously checked strict training recordings were measured at initialization. Median raw waveform L1 was 0.04057 and median multi-resolution complex loss was 0.00800. The median output gradient L2 norms were 0.001684 and 0.000916. Their ratio set the provisional complex weight to **1.83755** with waveform L1 at **1.0**. The balancing uses gradients with respect to the predicted waveform. Recheck the weights across the frozen training allowlist before using them for model selection.

## RTX 3080 Ti real-data throughput

PyTorch 2.7.1+cu128 on Windows. Each profile uses two warm-up updates and five timed optimizer updates. End-to-end time includes random reads from the bounded reference cache, host-to-GPU transfer, BF16 forward/backward, FP32 losses, gradient clipping, AdamW and scheduler. One-time ZIP staging is outside this timing. Metrics use synchronized timings. Reserved and allocated are process-level PyTorch CUDA allocator peaks.

| Four-second configuration | Peak allocated | Peak reserved | Median seconds/update |
|---|---:|---:|---:|
| Batch 1, checkpointing off | 3.36 GiB | 3.74 GiB | 0.347 |
| Batch 1, checkpointing on | 0.67 GiB | 0.85 GiB | 0.408 |
| Batch 2, checkpointing on | 1.15 GiB | 1.63 GiB | 0.631 |
| Batch 1 × two accumulation steps, checkpointing on | 0.71 GiB | 0.87 GiB | 0.670 |
| Deterministic batch 2 × two accumulation steps, checkpointing on | 1.19 GiB | 1.64 GiB | 0.753–1.218 |
| **Deterministic batch 4, checkpointing on** | **2.09 GiB** | **2.94 GiB** | **0.706–1.127** |

Checkpointing reduced reserved memory at batch one by 77.4% and added 17.4% median step time. It recomputes activations with the same trainable parameters, bands and four-second input. At effective batch four, splitting the batch into two microbatches reduced peak reserved memory by 1.30 GiB with a slower median. Batch four was 3.55–5.67 four-second crops per second in the two profiles. The observed spread is included in the estimate. These are short local measurements from three staged training recordings, and peak device use also depends on Windows and other processes.

## Dataset eligibility and recovery

The streaming scan decoded and ZIP-CRC-checked **2,246 WAVs from all 204 recordings belonging to training artists**. It read native stereo 44.1 kHz PCM, including 15 PCM16 tracks from two songs. The 36 recordings belonging to the eight validation artists stayed sealed, including all 20 validation selections and the artist reserve. The external final panel remains to be sourced. This preserves the proposed artist grouping and leaves cross-split audio fingerprint clearance open.

The earlier count of 82 came from the metadata filter. It excluded 119 recordings with reported bleed, unknown bleed or unusual vocal labels, and three quarantined entries. It also reserved all 36 recordings from validation artists. The new audio checks split those 82 as follows.

| Disposition among the original 82 | Songs | Evidence |
|---|---:|---|
| Strict training allowlist | 60 | Equal lengths, no conflicting BWF start, both target signals, no reported/unknown bleed, and no detected duplicate |
| Shared-span recovery | 7 | Matching BWF starts and tail samples below the −100 dBFS activity threshold |
| Review active tails | 10 | Matching starts with signal above the threshold beyond the shortest source |
| Exclude from current loader | 5 | Conflicting BWF sample references. Native-start summation risks misalignment |

The 60 strict songs provide **3.62 hours across 26 artist groups and 10 genres**. Five equal-length songs across the scanned pool lacked at least one BWF timestamp. Equal frame count and the common-start export convention are the available evidence for those songs. The seven recovery candidates add **0.50 h**, bringing the potential clean pool to **67 songs and 4.11 h** under a documented common-span policy. The loader verified all seven common spans, with zero mixture reconstruction residual in the sampled windows. [Shared-span probe](tail_recovery.json) The strict allowlist retains the equal-length default. The other 13 below-threshold tail songs also carry metadata review flags. Keep all 25 active-tail recordings outside default training pending a reference policy. Zero padding from verified common starts could preserve longer tails, subject to review of the missing source coverage.

112 training-artist recordings have a positive bleed flag, including 33 with flags in both target classes. Twelve have at least one unknown flag, with three overlapping the positive group. A positive flag by itself leaves a track usable as audio and uncertain as a separation target. Prioritize source-by-source leakage listening and labeling before admitting these recordings. The 79 reported-bleed, 11 unknown-bleed, and one vocal-taxonomy rows are primary dispositions. Those counts omit songs whose primary issue is length or duplication.

- **Decoded duplicates.** Firefly's *The Long Way* and *Up Close And Personal* match across all 13 decoded PCM hashes. Keep both out while choosing a canonical recording and resolving its bleed. *The Black Dog* contains two confirmed pairs of repeated vocal PCM with conflicting bleed annotations. Recovering it requires selecting one copy from each pair and reviewing the target as a whole.
- **Acoustic screening.** A normalized PCM hash inventory, spectral candidate screening and gain/offset-tolerant waveform comparisons found no additional strong match among scanned songs. The two *Home* recordings peaked at 0.062 correlation, and Modified Freq's *Fire* versus the matching-title MUSDB18 training recording peaked at 0.058. The lightweight acoustic screen can miss heavily modified copies. The held-out audio and the rest of the MUSDB18 roster were outside its decoded comparison. Freeze selection after independent cross-split recording clearance.
- **Missing vocals and clipping.** *Nine In A Bed* is a missing-vocal metadata exclusion in the reserved artist group. Its audio stayed sealed. None of the 2,246 decoded WAVs hit integer PCM rails. Three reconstructed mixtures exceed full scale on some samples. One is on the strict allowlist, with two overs and a peak of 1.04137. The loader preserves these values in float. Apply a common gain to all signals if a downstream format requires headroom.

The strict pool fits in **three** deterministic 4 GiB staging shards with 19, 25 and 16 songs. Stored reference pairs total about **8.56 GiB** across the shards, with only one shard staged at a time. [Eligibility summary and strict allowlist](training_eligibility.json) · [Complete decoded evidence](eligibility_complete.json) · [Shard plan](training_shards.json)

## Reproduce the checks

From the Exp09 directory, run the following with the CUDA-enabled project interpreter. The full eligibility command scans training-artist source audio and one MUSDB18 training title match.

```powershell
$exp09Python = 'C:\Users\pasha\music_source_separation\.venv\Scripts\python.exe'
$exp09Archive = 'C:\Users\pasha\Downloads\moisesdb.zip'
$exp09Match = 'C:\Users\pasha\music_source_separation\data\raw\train\Night Panther - Fire.stem.mp4'
& $exp09Python -B -m unittest -v
& $exp09Python -B -u eligibility.py $exp09Archive --musdb-fire $exp09Match --output eligibility_complete.json
& $exp09Python -B summarize_eligibility.py
& $exp09Python -B shard_plan.py
& $exp09Python -B verify_tail_recovery.py $exp09Archive
& $exp09Python -B -u gpu_preflight.py $exp09Archive
& $exp09Python -B -u gpu_preflight.py $exp09Archive --effective-batch4-only
```

## Proposed substantial run

Use deterministic BF16, four-second stereo crops, batch four with activation checkpointing, 4 GiB bounded data shards rotated every 500 updates, and seed 909. Start AdamW at 3e−4 with weight decay 0.01 and clip the global gradient norm at 1.0. Use a 24,000-update cosine schedule ending at 3e−5. Save every 1,000 updates and select on the development artist-macro vocal SDR, reporting instrumental SDR alongside it. Hash the frozen data and shard plan into the run identity. The training and validation orchestration remains a separate launch step. [Proposed configuration](training_config.json)

24,000 updates at effective batch four process 96,000 four-second crops, including repeated views of recordings. The measured rate projects **4.7–7.5 h** for optimizer steps. Plan **6–10 h** on this machine with periodic validation, staging and checkpointing. Validation runtime, full-corpus shard rotation overhead and electrical energy were not measured. Three retained optimizer checkpoints take about 402 MiB. A single staging shard remains within its 4 GiB logical-payload limit.
