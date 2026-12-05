# Music Source Separation — Exp22 (`SeparatorExp22`)

Stereo vocal and instrumental music source separation trained from scratch in PyTorch, centered on the **Exp22 (`exp22_capacity_bleed_fix`)** model (**31,716,740 parameters**).

`SeparatorExp22` separates a stereo 44.1 kHz mixture into `vocals.wav` and `instrumental.wav` with exact mixture consistency (`instrumental = mixture - vocals`), cutting median vocal-into-instrumental bleed by **42.3%** across all 50 official MUSDB18-HQ test tracks compared to Exp21 while improving stereo vocal side separation (`V-Side SDR`).

---

## Architecture & Engineering Motivation

`SeparatorExp22` (`exp22_capacity_bleed_fix/model_exp22.py`) is a 62-band BS-RoFormer-inspired dual-axis Transformer operating on stereo STFT spectra (`RATE = 44100` Hz, `N_FFT = 2048`, `HOP = 441`, 4.0 s = `176,400`-sample chunks):

- **Capacity Scaling (`31,716,740` parameters)**: Scaled from Exp21's 11.66M-parameter backbone (`WIDTH=256`, `PAIRS=6`) to **`WIDTH=384`**, **`HEADS=8`** (`HEAD_DIM=48`), and **`PAIRS=8`** (16 alternating time-axis and band-axis RoPE Transformer blocks) with depth- and width-calibrated weight initialization.
- **RMS-Equivariant Input Normalization & Radial Mask Cap**: Scales each chunk relative to `RMS_ANCHOR = 0.06424` (`RMS_FLOOR = 1e-5`), compresses real/imaginary band features with `asinh`, and bounds the complex ratio mask via a slope-matched radial cap (`MASK_CAP = 4.0`, `MASK_DENOM_SQ = 64.0`, origin slope `0.5`).
- **Vocal-into-Instrumental Bleed Fix (`exp22_bleed_fix`, `loss_exp22.py`)**: Exp21 achieved strong vocal SDR (`6.9998` dB median) but retained noticeable vocal leakage into the instrumental stem (`0.15508` median Abs Vocal Bleed). Exp22 introduces two targeted FP32 loss terms alongside `complex_mse` (`1.0`), `logmag_l1` (`0.5`), `wave_l1` (`2.0`), `side_l1` (`0.25`), and `leakage` (`0.40`):
  - **`inst_logmag_l1` (`0.35`)**: Log-magnitude L1 directly on the reconstructed instrumental spectrum (`z_x - z_est`) using a soft knee (`0.10 * scale`) to penalize quiet vocal residue in instrumental passages.
  - **`asym_bleed` (`0.30`)**: Smooth-L1 penalty (`beta = 0.10`) on positive 1-second directional projections of instrumental error onto target vocals, specifically targeting vocal-into-instrumental bleed.

---

## Training Progression (`exp22_seed909`)

Trained for **36,000 steps** (`batch_size = 4`, `4.0 s` stereo segments, AdamW peak LR `1.8e-4` with 1,000-step linear warmup and cosine decay to `1.8e-5`, EMA decay `0.999`, deterministic CUDA BF16 compute with FP32 spectral/loss operations). Full per-validation logs are recorded in [`exp22_capacity_bleed_fix/runs/exp22_seed909/EXP22_PROGRESS.md`](exp22_capacity_bleed_fix/runs/exp22_seed909/EXP22_PROGRESS.md).

| Step | Arm | Vocal SDR (dB) | Inst SDR (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Bleed | Inst→Voc Bleed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,000 | EMA | 2.7101 | 9.0270 | 1.1344 | 8.8852 | 0.68965 | +0.07486 |
| 6,000 | EMA | 6.1699 | 12.1224 | 0.8845 | 8.6353 | 0.11680 | +0.09000 |
| 12,000 | EMA | 6.7867 | 13.2702 | 1.4964 | 9.2472 | 0.10490 | +0.06980 |
| 18,000 | EMA | 7.1518 | 14.0848 | 1.8948 | 9.6456 | 0.09819 | +0.06285 |
| 24,000 | EMA | 7.3550 | 14.4997 | 2.1599 | 9.9107 | 0.09476 | +0.05958 |
| 30,000 | EMA | 7.4679 | 14.6323 | 2.3047 | 10.0555 | 0.09422 | +0.05761 |
| **36,000** | **EMA** | **7.5774** | **14.6503** | **2.4450** | **10.1958** | **0.09621** | **+0.05522** |

---

## Official 50-Song MUSDB18-HQ Test Benchmark

Evaluated in `fp32` on all **50 official MUSDB18-HQ test songs** (full results in [`exp22_capacity_bleed_fix/results/MUSDB18HQ_TEST_REPORT.md`](exp22_capacity_bleed_fix/results/MUSDB18HQ_TEST_REPORT.md) and [`musdb18hq_test_report.json`](exp22_capacity_bleed_fix/results/musdb18hq_test_report.json)):

### Song Median Comparison (All 50 Test Tracks)

| Model & Mode | Overlap | Vocal cSDR (dB) | Inst cSDR (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Inst→Voc Bleed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exp22 `baseline`** | 50% | 6.9317 | 12.8602 | 4.1175 | 10.2872 | 0.08992 | 0.04722 |
| **Exp22 `dense`** | 75% | **6.9504** | **12.9133** | **4.1227** | **10.3514** | **0.08946** | **0.04712** |
| Exp21 `dense` | 75% | 6.9998 | 13.0289 | 3.9499 | 10.3514 | 0.15508 | N/A |

- **42.3% reduction in median vocal-into-instrumental bleed** (`0.15508` → `0.08946`), with Abs Vocal Bleed reduced on **50 / 50** test songs.
- **+0.1728 dB gain in stereo `V-Side SDR`** (`3.9499` → `4.1227` dB) while matching Exp21's Vocal cSDR within `0.05` dB (`26 / 50` per-song wins; `+0.0324` dB median paired song delta).
- On the **strict 47-song subset** (excluding the 3 artists overlapping with training), Exp22 `dense` achieves `6.9599` dB Vocal cSDR, `4.1227` dB V-Side SDR, and `0.08926` Abs Vocal Bleed (vs. Exp21 `0.15201`, reduced on **47 / 47** songs).

---

## Repository Layout

```text
music_source_separation/
├── infer.py                                 # Root CLI entry point for Exp22 separation
├── requirements.txt                         # Minimal runtime & test dependencies
├── README.md
├── exp22_capacity_bleed_fix/
│   ├── infer.py                             # Exp22 inference engine (fp32/fp16 loading, resampling, OverlapAdd)
│   ├── model_exp22.py                       # SeparatorExp22 (31.7M params)
│   ├── loss_exp22.py                        # exp22_bleed_fix objective (inst_logmag_l1 + asym_bleed)
│   ├── data_exp22.py                        # Training data loader & augmentations
│   ├── train_exp22.py                       # Deterministic BF16/FP32 training loop
│   ├── eval_musdb_exp22.py                  # Official MUSDB18-HQ & MoisesDB benchmark evaluator
│   ├── config_exp22.json                    # Training & validation configuration
│   ├── listen_test/                         # Separated listening-test audio demos (.wav)
│   ├── results/
│   │   ├── MUSDB18HQ_TEST_REPORT.md         # 50-song MUSDB18-HQ benchmark report
│   │   └── musdb18hq_test_report.json       # Per-song & aggregate benchmark metrics
│   ├── runs/exp22_seed909/
│   │   ├── best_ema.pt                      # Trained Exp22 EMA checkpoint (step 36,000, Git LFS / Release)
│   │   ├── EXP22_PROGRESS.md                # Training progression table (steps 1k–36k)
│   │   └── steps.jsonl                      # Step-level training logs (Git LFS)
│   └── tests/
│       ├── test_exp22.py                    # Model & loss unit tests
│       ├── test_eval_exp22.py               # Benchmark & overlap-add unit tests
│       └── test_infer_exp22.py              # CLI inference & fp32/fp16 loading tests
├── outputs/                                 # Historical experiment logs and separated audio demos
│                                            # (full-song >50 MB WAVs in outputs/my_songs/song/ are on Release v1.0.0-exp22)
├── exp10_scratch/ ... exp21_expanded_data/  # Prior experiment iterations & shared core modules
└── src/ & tests/                            # Original U-Net baseline & early experiment suite
```

---

## Quickstart

### 1. Install Dependencies & Fetch Model Weights

```bash
pip install -r requirements.txt
git lfs pull
```

If cloning without Git LFS, download `best_ema.pt` (or `best_ema_fp16.pt`) from GitHub Release `v1.0.0-exp22` and place it at `exp22_capacity_bleed_fix/runs/exp22_seed909/`. `infer.py` automatically falls back to `best_ema_fp16.pt` if `best_ema.pt` is not present.

### 2. Run Inference on a Song or Directory

```bash
# Separate a single audio file (outputs written to outputs/exp22_infer/)
python infer.py --input path/to/song.wav

# Dense 75% overlap on GPU with custom output directory
python infer.py --input path/to/song.wav --output outputs/my_track --overlap 0.75 --device cuda

# Batch-separate a directory of audio files
python infer.py --input path/to/songs_dir --output outputs/batch_infer
```

### 3. Run MUSDB18-HQ Evaluation & Unit Tests

```bash
# Official 50-song MUSDB18-HQ test benchmark
python exp22_capacity_bleed_fix/eval_musdb_exp22.py --eval-musdb --musdb-archive path/to/musdb18hq.zip

# Fast CPU unit tests for CLI inference
pytest exp22_capacity_bleed_fix/tests/test_infer_exp22.py -v
```

---

## Known Limitations & Planned Exp23 Roadmap

### Known Limitations
- **Heavy formant- or pitch-shifted vocal doubles/harmonies**: Aggressive vocal layering and vocoder/synth-like timbres can occasionally be partially suppressed or routed toward the instrumental stem.
- **Wide stereo vocal reverb and delay tails**: Lush stereo-widened vocal effects that share mid/side spatial characteristics with stereo synths or guitars remain challenging on dense mixes (e.g., `Skelpolu - Resurrection`, `PR - Oh No`).

### Planned Exp23 Data-Augmentation Roadmap
1. **Synthetic vocal doubles & pitch/formant shifts**: Generate phase-varied, formant-shifted, and micro-detuned vocal doubles on isolated vocal stems before mixing.
2. **Wide stereo vocal reverb & delay augmentation**: Apply realistic stereo reverb and ping-pong delay tails to clean vocal stems during training so the separator preserves wet spatial vocal tails without bleeding them into the instrumental stem.
3. **Hard-negative instrumental synth/lead mining**: Curate vocal-like instrumental synth/lead passages to sharpen boundary discrimination on dense electronic and rock arrangements.
