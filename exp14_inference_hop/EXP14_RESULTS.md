# EXP14 results

Paired inference on **16 songs across 7 artist groups**. Raw and EMA came from the same step 24,000 Exp10 checkpoint. The 2-second results were reproduced from the archived Exp10 evaluation on both weight sets.

Checkpoint SHA-256 `bcad32866b37f98a19e1add45ae28c59f2740f88870fb0e6cad9a5fa021f1bef`.

Delta is 1 s minus 2 s. Higher SDR and lower bleed, mixture error, time and memory are favorable. A group counts as improved on a dB metric if its favorable change exceeds 0.01 dB. The 95% percentile intervals describe variation across paired artist groups on this development panel.

## RAW

| Artist-macro metric | 2 s | 1 s | Delta | 95% interval | Groups improved / tied / regressed |
|---|---:|---:|---:|---:|---:|
| Vocal SDR (dB) | 7.0884 | 7.0942 | +0.0058 | [-0.0027, +0.0140] | 3 / 2 / 2 |
| Vocal SI-SDR (dB) | 6.0678 | 6.0758 | +0.0081 | [+0.0002, +0.0159] | 3 / 4 / 0 |
| Instrumental SDR (dB) | 13.5646 | 13.5693 | +0.0046 | [-0.0135, +0.0195] | 3 / 3 / 1 |
| Vocal Side SDR (dB) | 1.7399 | 1.7501 | +0.0102 | [+0.0002, +0.0203] | 3 / 3 / 1 |
| Instrumental Side SDR (dB) | 9.4907 | 9.5009 | +0.0102 | [+0.0002, +0.0203] | 3 / 3 / 1 |
| Absolute vocal bleed (%) | 17.8318 | 17.8261 | -0.0058 | [-0.0245, +0.0086] | 4 / 0 / 3 |
| Mixture max error (full-scale units) | 1.73e-08 | 1.70e-08 | -3.55e-10 | [-3.19e-09, +2.13e-09] | 1 / 5 / 1 |
| Inference time (s) | 7.9515 | 15.8722 | +7.9207 | [+6.3321, +9.2974] | 0 / 0 / 7 |
| Peak GPU allocated (MiB) | 411.4067 | 411.4067 | +0.0000 | [+0.0000, +0.0000] | 0 / 7 / 0 |
| Peak GPU reserved (MiB) | 556.0000 | 556.0000 | +0.0000 | [+0.0000, +0.0000] | 0 / 7 / 0 |

Total inference took **106.56 s → 212.48 s** (1.99×). Chunk count was 1,459 → 2,895. Peak GPU allocated was 411.41 → 411.41 MiB and reserved was 556.00 → 556.00 MiB. Worst song mixture error was 2.98e-08 → 2.98e-08. The largest absolute difference from the archived 2 s row metrics was 0.00e+00.

| Artist group | Songs | Vocal SDR Δ | Vocal SI-SDR Δ | Instrumental SDR Δ | Vocal Side SDR Δ | Instrumental Side SDR Δ | Bleed Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| andybennett | 1 | -0.0104 | -0.0033 | +0.0079 | -0.0118 | -0.0118 | +0.0084 |
| evolvinghabits | 1 | -0.0114 | +0.0110 | +0.0128 | +0.0019 | +0.0019 | -0.0080 |
| horizon | 3 | +0.0117 | -0.0095 | +0.0350 | +0.0116 | +0.0116 | -0.0553 |
| houndedsoul | 1 | +0.0088 | +0.0175 | +0.0171 | +0.0044 | +0.0044 | -0.0044 |
| prorata | 1 | +0.0241 | +0.0089 | +0.0013 | +0.0222 | +0.0222 | +0.0200 |
| strugzy | 2 | +0.0102 | +0.0245 | +0.0026 | +0.0094 | +0.0094 | -0.0109 |
| sunnysideup | 7 | +0.0077 | +0.0074 | -0.0443 | +0.0340 | +0.0340 | +0.0099 |

## EMA

| Artist-macro metric | 2 s | 1 s | Delta | 95% interval | Groups improved / tied / regressed |
|---|---:|---:|---:|---:|---:|
| Vocal SDR (dB) | 7.0769 | 7.0877 | +0.0108 | [+0.0003, +0.0221] | 4 / 3 / 0 |
| Vocal SI-SDR (dB) | 6.0873 | 6.1115 | +0.0242 | [+0.0122, +0.0349] | 5 / 2 / 0 |
| Instrumental SDR (dB) | 13.6123 | 13.6545 | +0.0422 | [+0.0222, +0.0675] | 6 / 1 / 0 |
| Vocal Side SDR (dB) | 1.6511 | 1.6572 | +0.0062 | [-0.0065, +0.0160] | 3 / 3 / 1 |
| Instrumental Side SDR (dB) | 9.4018 | 9.4080 | +0.0062 | [-0.0065, +0.0160] | 3 / 3 / 1 |
| Absolute vocal bleed (%) | 16.5456 | 16.5382 | -0.0074 | [-0.0250, +0.0081] | 3 / 0 / 4 |
| Mixture max error (full-scale units) | 1.80e-08 | 1.80e-08 | +0.00e+00 | [+0.00e+00, +0.00e+00] | 0 / 7 / 0 |
| Inference time (s) | 8.0171 | 15.8877 | +7.8707 | [+6.3253, +9.2007] | 0 / 0 / 7 |
| Peak GPU allocated (MiB) | 411.4067 | 411.4067 | +0.0000 | [+0.0000, +0.0000] | 0 / 7 / 0 |
| Peak GPU reserved (MiB) | 556.0000 | 556.0000 | +0.0000 | [+0.0000, +0.0000] | 0 / 7 / 0 |

Total inference took **107.33 s → 213.12 s** (1.99×). Chunk count was 1,459 → 2,895. Peak GPU allocated was 411.41 → 411.41 MiB and reserved was 556.00 → 556.00 MiB. Worst song mixture error was 2.98e-08 → 2.98e-08. The largest absolute difference from the archived 2 s row metrics was 0.00e+00.

| Artist group | Songs | Vocal SDR Δ | Vocal SI-SDR Δ | Instrumental SDR Δ | Vocal Side SDR Δ | Instrumental Side SDR Δ | Bleed Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| andybennett | 1 | -0.0032 | -0.0029 | +0.0258 | -0.0267 | -0.0267 | +0.0113 |
| evolvinghabits | 1 | -0.0065 | +0.0409 | +0.0406 | +0.0035 | +0.0035 | +0.0054 |
| horizon | 3 | -0.0038 | +0.0320 | +0.0610 | +0.0067 | +0.0067 | -0.0432 |
| houndedsoul | 1 | +0.0138 | +0.0278 | +0.0147 | +0.0024 | +0.0025 | -0.0136 |
| prorata | 1 | +0.0356 | +0.0075 | +0.0363 | +0.0213 | +0.0213 | +0.0157 |
| strugzy | 2 | +0.0252 | +0.0419 | +0.1078 | +0.0142 | +0.0142 | -0.0363 |
| sunnysideup | 7 | +0.0146 | +0.0220 | +0.0094 | +0.0220 | +0.0220 | +0.0089 |

## Files

- [Full results, hashes, per-song and per-artist pairs](EXP14_RESULTS.json)
- [Per-song pairs](per_song_paired.csv) · [Per-artist pairs](per_artist_paired.csv)
- [Frozen design](EXP14_DESIGN.md) · [Exact commands](EXP14_COMMANDS.md) · [Decision](EXP14_DECISION.md)

**KEEP_2S_HOP**
