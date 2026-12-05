# Exp08 full-run results

Training completed the approved 60 epochs.
Elapsed training time was **3h 57m 26s**. The selected checkpoint was epoch **53**.
Selection used the approved full validation objective. Final validation loss was 0.396865 and best was 0.394702.

[Loss history](loss_history.csv) · [Per-track comparison](per_track_comparison.csv) · [Blind listening index](listening.md)

## Frozen 15-song comparison

| Metric | Exp04 | Exp08 |
|---|---:|---:|
| Median Vocal SDR | 6.7415 dB | 6.3202 dB |
| Median Instrumental SDR | 12.7874 dB | 12.5278 dB |
| Median Vocal SI-SDR | 5.7730 dB | 5.2300 dB |
| Median Signed vocal bleed coefficient | 21.3926% | 17.6334% |
| Median Vocal bleed energy | 4.5764% | 3.1094% |
| Median Vocal absolute side RMS error | 2.0921 dB | 1.3283 dB |
| Median Instrumental absolute side RMS error | 0.5303 dB | 0.4889 dB |
| Median Vocal RMS gain | -0.6981 dB | -0.5918 dB |
| Median Instrumental RMS gain | -0.2709 dB | -0.3417 dB |
| Median Vocal clipped samples | 0.0000% | 0.0000% |
| Median Instrumental clipped samples | 0.0000% | 0.0000% |
| Worst mixture reconstruction residual | 0.207 | 5.96e-07 |

Vocal SDR wins on **5/15** tracks. The paired 95% interval for median vocal SDR change is [-0.6271784864788756, 0.06353248945751044].

**Promotion decision — NO-GO. Retain Exp04.** The SDR, SI-SDR, and track reliability gates failed.

| Gate | Pass |
|---|---|
| vocal sdr | No |
| instrumental sdr | No |
| vocal si sdr | No |
| bleed | Yes |
| track reliability | No |
| mixture consistency | Yes |
| stereo | Yes |
| clipping | Yes |

The six-second sensitivity check gave Exp08 6.3774 dB vocal SDR, 12.5290 dB instrumental SDR, 5.2897 dB vocal SI-SDR, and 17.2248% vocal bleed.

The legacy Exp04 overlap-add weight floor attenuates up to eight samples at each song boundary. Its predicted residual matched the measured peak within 4.77e-7 across the 15 songs. Exp08's sum matched the mixture within 5.96e-7. [Endpoint check](baseline_endpoint_check.json)

## Per-track changes

All deltas are Exp08 minus Exp04. Negative bleed deltas indicate less vocal bleed.

| Track | Vocal SDR Δ dB | Instrumental SDR Δ dB | Vocal SI-SDR Δ dB | Vocal bleed Δ pp |
|---|---:|---:|---:|---:|
| James May - On The Line | -0.521 | -0.195 | -0.468 | +0.67 |
| James May - If You Say | -0.486 | -0.260 | -0.463 | +0.64 |
| Traffic Experiment - Once More (With Feeling) | +0.527 | +0.273 | +0.957 | -6.09 |
| ANiMAL - Easy Tiger | -0.627 | -0.567 | -0.810 | -6.04 |
| Music Delta - Rock | -0.660 | -0.910 | -0.784 | +4.93 |
| Lushlife - Toynbee Suite | -1.041 | -0.936 | -1.261 | -1.15 |
| Actions - Devil_s Words | -0.085 | -0.340 | -0.132 | -6.98 |
| Patrick Talbot - Set Me Free | +0.412 | -0.251 | +0.426 | -5.85 |
| Bill Chudziak - Children Of No-one | -0.803 | -0.454 | -0.995 | +2.22 |
| Spike Mullings - Mike_s Sulking | +0.791 | +1.133 | +0.952 | -4.31 |
| Remember December - C U Next Time | +0.064 | -0.353 | +0.056 | -8.14 |
| ANiMAL - Rockshow | +0.108 | +0.484 | +0.442 | -0.46 |
| Music Delta - Beatles | -0.729 | -0.940 | -1.105 | +1.67 |
| Music Delta - Britpop | -0.277 | -0.126 | -0.396 | +1.30 |
| Port St Willow - Stay Even | -0.070 | -0.058 | +0.152 | -6.81 |

## Training safety

- 15,360 updates and 1,938 gradient clips (12.62%). Median pre-clip norm was 0.596. The numerical and hardware safety guards never tripped.
- Peak allocated 3.295 GiB and reserved 3.459 GiB. Minimum sampled free memory 7.227 GiB.
- Peak sampled GPU temperature 68°C. Median sampled utilization 99%. Minimum free VRAM reported by NVIDIA SMI was 6.421 GiB.
- Verified 109 protected model files and 685 protected source and experiment artifacts.

[Full numerical evaluation](evaluation/metrics.json) · [Training state](training_result.json) · [Safety statistics](safety_summary.json) · [Run configuration](start.json) · [Frozen manifest](manifest.json)
