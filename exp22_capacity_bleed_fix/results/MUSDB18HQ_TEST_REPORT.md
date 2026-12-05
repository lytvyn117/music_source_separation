# Exp22 MUSDB18-HQ Test Benchmark Report

- **Generated (UTC)**: `2026-12-05T16:52:47.018831+00:00`
- **Checkpoint**: `C:\Users\pasha\music_source_separation\exp22_capacity_bleed_fix\runs\exp22_seed909\best_ema.pt` (step `36000`, arm `ema`, params `31,716,740`)
- **Precision / Batch Size**: `fp32` / `8`
- **Archive**: `D:\musdb18hq.zip` (`50` test songs; strict non-overlapping subset `47` songs)
- **Max Stem Linearity Residual (`|mix - (vocals+drums+bass+other)|`)**: `4.539e-01` (mean RMS `1.095e-03`)
- **Exp21 Dense Reference (`exp21_eval`)**: `6.9998` dB (all-50 median), `7.0839` dB (strict-47 median)

## All 50 Official MUSDB18-HQ Test Songs

### Song Median Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Inst-to-Voc Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.9317 | — | -0.0681 | 12.8602 | 6.3580 | 14.3778 | 4.1175 | 10.2872 | 0.08992 | 0.08992 | 0.04722 | 2724.7 |
| `dense` | 6.9504 | +0.0186 | -0.0494 | 12.9133 | 6.4295 | 14.4009 | 4.1227 | 10.3514 | 0.08946 | 0.08946 | 0.04712 | 4836.2 |

### Song Mean Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Inst-to-Voc Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.6705 | — | -0.1111 | 13.1043 | 6.1821 | 16.2015 | 4.1455 | 10.4303 | 0.12755 | 0.12755 | 0.05727 | 2724.7 |
| `dense` | 6.6975 | +0.0270 | -0.0841 | 13.1315 | 6.1944 | 16.2746 | 4.1749 | 10.4565 | 0.12751 | 0.12751 | 0.05737 | 4836.2 |

## Strict 47-Song Subset (Excluding Train Artists: hollowground, skelpolu, thelongwait)

### Song Median Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Inst-to-Voc Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.9445 | — | -0.1394 | 12.6163 | 6.3901 | 14.3212 | 4.1175 | 10.4820 | 0.08985 | 0.08985 | 0.04847 | 2724.7 |
| `dense` | 6.9599 | +0.0154 | -0.1240 | 12.6762 | 6.4629 | 14.3391 | 4.1227 | 10.5071 | 0.08926 | 0.08926 | 0.04875 | 4836.2 |

### Song Mean Comparison

| Mode | Vocal cSDR (dB) | Δ vs Base | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Inst-to-Voc Bleed | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.8104 | — | -0.0760 | 12.9822 | 6.2801 | 16.1025 | 4.1768 | 10.3611 | 0.12140 | 0.12140 | 0.05882 | 2724.7 |
| `dense` | 6.8373 | +0.0270 | -0.0491 | 13.0094 | 6.2903 | 16.1832 | 4.2053 | 10.3872 | 0.12149 | 0.12149 | 0.05891 | 4836.2 |

## Direct Metric Deltas vs Exp21 (`exp21_eval` Dense Mode, Exp22 `dense`)

- **All-50 Song Win Rate vs Exp21 `dense`**: Vocal cSDR improved on `26/50` songs (median song Δ `+0.0324` dB, mean song Δ `-0.0841` dB); Abs Vocal Bleed reduced on `50/50` songs.
- **Strict-47 Song Win Rate vs Exp21 `dense`**: Vocal cSDR improved on `26/47` songs (median song Δ `+0.0699` dB, mean song Δ `-0.0491` dB); Abs Vocal Bleed reduced on `47/47` songs.

### All 50 Songs (Median vs Exp21 `dense`)

| Metric | Exp22 (`dense`) | Exp21 (`dense`) | Delta (Exp22 - Exp21) |
|---|---:|---:|---:|
| Vocal cSDR (dB) | 6.9504 | 6.9998 | -0.0494 |
| Inst cSDR (dB) | 12.9133 | 13.0289 | -0.1156 |
| Vocal 1s Med (dB) | 6.4295 | 6.4976 | -0.0680 |
| Inst 1s Med (dB) | 14.4009 | 14.6066 | -0.2056 |
| V-Side SDR (dB) | 4.1227 | 3.9499 | +0.1728 |
| I-Side SDR (dB) | 10.3514 | 10.3514 | -0.0000 |
| Abs Vocal Bleed | 0.08946 | 0.15508 | -0.06562 |
| Signed Bleed | 0.08946 | 0.15508 | -0.06562 |
| Inst-to-Voc Bleed | 0.04712 | N/A | N/A |

### All 50 Songs (Mean vs Exp21 `dense`)

| Metric | Exp22 (`dense`) | Exp21 (`dense`) | Delta (Exp22 - Exp21) |
|---|---:|---:|---:|
| Vocal cSDR (dB) | 6.6975 | 6.7816 | -0.0841 |
| Inst cSDR (dB) | 13.1315 | 13.1839 | -0.0524 |
| Vocal 1s Med (dB) | 6.1944 | 6.2112 | -0.0168 |
| Inst 1s Med (dB) | 16.2746 | 17.1899 | -0.9153 |
| V-Side SDR (dB) | 4.1749 | 4.0952 | +0.0797 |
| I-Side SDR (dB) | 10.4565 | 10.3827 | +0.0739 |
| Abs Vocal Bleed | 0.12751 | 0.20285 | -0.07535 |
| Signed Bleed | 0.12751 | 0.20285 | -0.07535 |
| Inst-to-Voc Bleed | 0.05737 | N/A | N/A |

### Strict 47 Songs (Median vs Exp21 `dense`)

| Metric | Exp22 (`dense`) | Exp21 (`dense`) | Delta (Exp22 - Exp21) |
|---|---:|---:|---:|
| Vocal cSDR (dB) | 6.9599 | 7.0839 | -0.1240 |
| Inst cSDR (dB) | 12.6762 | 12.9815 | -0.3053 |
| Vocal 1s Med (dB) | 6.4629 | 6.4571 | +0.0059 |
| Inst 1s Med (dB) | 14.3391 | 14.4422 | -0.1032 |
| V-Side SDR (dB) | 4.1227 | 3.9499 | +0.1728 |
| I-Side SDR (dB) | 10.5071 | 10.4332 | +0.0739 |
| Abs Vocal Bleed | 0.08926 | 0.15201 | -0.06275 |
| Signed Bleed | 0.08926 | 0.15201 | -0.06275 |
| Inst-to-Voc Bleed | 0.04875 | N/A | N/A |

### Strict 47 Songs (Mean vs Exp21 `dense`)

| Metric | Exp22 (`dense`) | Exp21 (`dense`) | Delta (Exp22 - Exp21) |
|---|---:|---:|---:|
| Vocal cSDR (dB) | 6.8373 | 6.8864 | -0.0491 |
| Inst cSDR (dB) | 13.0094 | 13.0247 | -0.0153 |
| Vocal 1s Med (dB) | 6.2903 | 6.2981 | -0.0078 |
| Inst 1s Med (dB) | 16.1832 | 16.6289 | -0.4457 |
| V-Side SDR (dB) | 4.2053 | 4.1035 | +0.1019 |
| I-Side SDR (dB) | 10.3872 | 10.2616 | +0.1256 |
| Abs Vocal Bleed | 0.12149 | 0.19425 | -0.07276 |
| Signed Bleed | 0.12149 | 0.19425 | -0.07276 |
| Inst-to-Voc Bleed | 0.05891 | N/A | N/A |

## Per-Song Extremes (`dense` by Global Vocal cSDR)

### Top-5 Hardest Songs

| Song | Vocal cSDR (dB) | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed | Inst-to-Voc Bleed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skelpolu - Resurrection | 0.1255 | -1.1500 | 14.6349 | 1.0615 | 0.1780 | 0.53987 | 0.02802 |
| PR - Happy Daze | 0.1304 | +0.1236 | 25.9177 | -1.3168 | N/A | 0.97221 | -0.00022 |
| PR - Oh No | 1.5383 | -1.7230 | 8.8790 | -0.4042 | 2.2547 | 0.27868 | 0.00482 |
| Detsky Sad - Walkie Talkie | 2.0626 | -1.1494 | 10.3478 | 7.6242 | -1.3174 | 0.08136 | 0.12733 |
| Speak Softly - Broken Man | 3.0460 | -0.4340 | 12.5450 | 3.3023 | -1.0912 | 0.14453 | 0.06827 |

### Top-5 Easiest Songs

| Song | Vocal cSDR (dB) | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed | Inst-to-Voc Bleed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sambasevam Shanmugam - Kaathaadi | 11.8968 | +0.2981 | 14.9273 | 11.7634 | 6.4943 | 0.04180 | 0.02993 |
| Lyndsey Ollard - Catching Up | 11.0234 | +0.1408 | 10.7813 | 10.1984 | 4.1227 | 0.06858 | 0.03908 |
| Side Effects Project - Sing With Me | 10.2481 | +0.4179 | 12.0632 | 11.6112 | 7.9275 | 0.05528 | 0.04895 |
| The Sunshine Garcia Band - For I Am The Moon | 10.1379 | +0.0891 | 14.0809 | 10.6160 | 6.2646 | 0.07581 | 0.02541 |
| Little Chicago's Finest - My Own | 9.8580 | +1.1414 | 15.9641 | 10.0189 | 6.8928 | 0.06952 | 0.02217 |
