# Exp21 MUSDB18-HQ Test Benchmark Report

- **Generated (UTC)**: `2026-12-02T22:40:43.597974+00:00`
- **Checkpoint**: `C:\Users\pasha\music_source_separation\exp21_expanded_data\runs\exp21_seed909\best_ema.pt` (step `34000`, arm `ema`, params `11,662,596`)
- **Precision / Batch Size**: `fp32` / `8`
- **Archive**: `D:\musdb18hq.zip` (`50` test songs; strict non-overlapping subset `47` songs)
- **Max Stem Linearity Residual (`|mix - (vocals+drums+bass+other)|`)**: `4.539e-01` (mean RMS `1.095e-03`)

## All 50 Official MUSDB18-HQ Test Songs

### Song Median Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.9856 | — | 12.9867 | 6.4971 | 14.5990 | 3.9420 | 10.3307 | 0.15448 | 0.15448 | 1356.0 |
| `dense` | 6.9998 | +0.0142 | 13.0289 | 6.4976 | 14.6066 | 3.9499 | 10.3514 | 0.15508 | 0.15508 | 1283.4 |
| `dense_lr_tta` | 6.9977 | +0.0120 | 13.0456 | 6.4980 | 14.6397 | 3.9794 | 10.2861 | 0.15530 | 0.15530 | 2552.9 |

### Song Mean Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.7596 | — | 13.1617 | 6.1872 | 17.2270 | 4.0777 | 10.3651 | 0.20250 | 0.20250 | 1356.0 |
| `dense` | 6.7816 | +0.0220 | 13.1839 | 6.2112 | 17.1899 | 4.0952 | 10.3827 | 0.20285 | 0.20285 | 1283.4 |
| `dense_lr_tta` | 6.7823 | +0.0227 | 13.1875 | 6.2242 | 17.2638 | 4.0950 | 10.3904 | 0.20337 | 0.20337 | 2552.9 |

## Strict 47-Song Subset (Excluding Train Artists: hollowground, skelpolu, thelongwait)

### Song Median Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 7.0752 | — | 12.9652 | 6.4821 | 14.4572 | 3.9420 | 10.4281 | 0.15202 | 0.15202 | 1356.0 |
| `dense` | 7.0839 | +0.0087 | 12.9815 | 6.4571 | 14.4422 | 3.9499 | 10.4332 | 0.15201 | 0.15201 | 1283.4 |
| `dense_lr_tta` | 7.0734 | -0.0018 | 12.9789 | 6.4471 | 14.5015 | 3.9794 | 10.2965 | 0.15211 | 0.15211 | 2552.9 |

### Song Mean Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.8633 | — | 13.0013 | 6.2738 | 16.6184 | 4.0852 | 10.2431 | 0.19402 | 0.19402 | 1356.0 |
| `dense` | 6.8864 | +0.0231 | 13.0247 | 6.2981 | 16.6289 | 4.1035 | 10.2616 | 0.19425 | 0.19425 | 1283.4 |
| `dense_lr_tta` | 6.8866 | +0.0232 | 13.0278 | 6.3109 | 16.6920 | 4.1024 | 10.2686 | 0.19477 | 0.19477 | 2552.9 |

## Per-Song Extremes (`dense_lr_tta` by Global Vocal cSDR)

### Top-5 Hardest Songs

| Song | Vocal cSDR (dB) | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed |
|---|---:|---:|---:|---:|---:|
| PR - Happy Daze | 0.0065 | 25.7938 | -0.7466 | N/A | 0.99915 |
| Skelpolu - Resurrection | 1.3061 | 15.8159 | 1.1762 | 1.1331 | 0.69655 |
| Detsky Sad - Walkie Talkie | 3.1001 | 11.3854 | 7.6161 | -0.9694 | 0.14450 |
| PR - Oh No | 3.1179 | 8.9995 | -0.0362 | 2.1558 | 0.31242 |
| Buitraker - Revo X | 3.4409 | 13.0538 | 3.6653 | -0.1448 | 0.30786 |

### Top-5 Easiest Songs

| Song | Vocal cSDR (dB) | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed |
|---|---:|---:|---:|---:|---:|
| Sambasevam Shanmugam - Kaathaadi | 11.6090 | 14.6397 | 11.3429 | 6.3487 | 0.06448 |
| Lyndsey Ollard - Catching Up | 10.8962 | 10.6543 | 9.7501 | 3.8756 | 0.08976 |
| The Sunshine Garcia Band - For I Am The Moon | 10.0507 | 13.9938 | 10.2536 | 6.1519 | 0.10070 |
| Side Effects Project - Sing With Me | 9.8658 | 11.6811 | 11.4605 | 6.6965 | 0.09342 |
| The Mountaineering Club - Mallory | 9.8286 | 18.1066 | 9.5575 | 2.0355 | 0.08924 |
