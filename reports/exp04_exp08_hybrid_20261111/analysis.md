# Exp04, Exp08, and the fixed 50/50 blend

**Recommendation — investigate the fixed blend further. Keep Exp04 as the preferred model.** The blend passed the preregistered vocal SDR, vocal bleed, and instrumental SDR criteria on the same 15 development-validation songs. A paired bootstrap interval for bleed included zero.

## Full-song development validation

| Median metric | Exp04 | Exp08 | 50/50 hybrid |
| --- | ---: | ---: | ---: |
| Vocal SDR | 6.74 dB | 6.32 dB | 6.95 dB |
| Instrumental SDR | 12.79 dB | 12.53 dB | 13.08 dB |
| Vocal SI-SDR | 5.77 dB | 5.23 dB | 6.06 dB |
| Vocal bleed coefficient | 21.39% | 17.63% | 18.72% |
| Vocal bleed energy | 4.58% | 3.11% | 3.51% |

The blend improved vocal SDR on 12/15 songs and instrumental SDR on 11/15. Bleed fell on 9/15. The medians above summarize each model separately. The paired statistics below summarize each song's change against Exp04.

| Paired hybrid delta | Median | 95% song-bootstrap interval |
| --- | ---: | ---: |
| Vocal SDR | +0.29 dB | +0.03 to +0.50 dB |
| Instrumental SDR | +0.17 dB | -0.07 to +0.49 dB |
| Vocal bleed | -0.57 pp | -3.02 to +0.34 pp |

## Retention and cross-source contamination

| Median across tracks | Exp04 | Exp08 | Hybrid |
| --- | ---: | ---: | ---: |
| Vocal coefficient in estimated vocals | 0.786 | 0.824 | 0.811 |
| Instrumental coefficient in estimated vocals | 0.064 | 0.075 | 0.069 |
| Vocal coefficient in estimated instrumentals | 0.214 | 0.176 | 0.187 |
| Instrumental coefficient in estimated instrumentals | 0.935 | 0.924 | 0.930 |
| Estimated vocal power outside the joint fit | 19.07% | 19.02% | 16.34% |
| Median vocal coefficient on active frames | 0.796 | 0.784 | 0.786 |
| Active frames with vocal coefficient below 0.8 | 52.29% | 52.07% | 53.79% |

Exp08's lower instrumental bleed comes with higher whole-song aligned vocal retention. Its median active-frame vocal coefficient is slightly lower and the share of frames below 0.8 is similar. Retention falls particularly in the 4–8 kHz band (0.762 to 0.675). Exp08 also puts more aligned backing into the vocal estimate and retains less aligned backing in its instrumental estimate. These measurements support a real reduction in vocal leakage alongside a tradeoff in separation, with localized vocal suppression.

## Frequency and error overlap

| Band (Hz) | Exp04 vocal | Exp08 vocal | Hybrid vocal | Exp04 inst. | Exp08 inst. | Hybrid inst. | Vocal error cosine | Inst. error cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–80 | 0.00 | -0.25 | -0.01 | 29.89 | 29.91 | 29.98 | 0.909 | 0.955 |
| 80–250 | 2.69 | 2.61 | 2.99 | 15.01 | 14.57 | 15.10 | 0.844 | 0.845 |
| 250–1,000 | 6.72 | 7.49 | 7.56 | 7.38 | 7.15 | 7.72 | 0.806 | 0.805 |
| 1,000–4,000 | 6.39 | 5.65 | 6.48 | 9.92 | 8.53 | 10.06 | 0.778 | 0.782 |
| 4,000–8,000 | 3.90 | 3.98 | 4.63 | 9.26 | 8.69 | 9.12 | 0.755 | 0.778 |
| 8,000–22,050 | 5.70 | 6.47 | 6.82 | 8.20 | 8.39 | 8.60 | 0.699 | 0.726 |

Band values are median spectral SDR in dB. The lowest vocal band had 12 eligible songs. The other entries had 15. Whole-waveform error cosine was 0.812 for vocals and 0.813 for instrumentals. Errors shared substantial structure, with the least overlap above 8 kHz. The blend reduced the estimated vocal power outside the two-reference fit from 19.07% and 19.02% to 16.34%, consistent with cancellation of some differing errors.

## Gain and stereo

| Median metric | Exp04 | Exp08 | Hybrid |
| --- | ---: | ---: | ---: |
| Vocal RMS gain (dB) | -0.70 | -0.59 | -0.88 |
| Instrumental RMS gain (dB) | -0.27 | -0.34 | -0.30 |
| Vocal absolute side RMS error (dB) | 2.09 | 1.33 | 2.05 |
| Instrumental absolute side RMS error (dB) | 0.53 | 0.49 | 0.52 |
| Vocal side SDR (dB) | 3.24 | 3.06 | 3.58 |
| Instrumental side SDR (dB) | 10.06 | 10.00 | 10.45 |

The blend's largest mixture residual was 5.96e-08 at float32 precision. The native Exp04 worst peak residual is the previously documented overlap-add attenuation at song boundaries. All 12 matched listening sets preserve stereo, sample rate, and waveform scale. Replayed model excerpts matched the saved component exports within 0.00e+00 peak error. Each new float WAV round-tripped sample-for-sample.

[Per-track scores and source fits](per_track.csv) · [Band scores and fits](frequency_bands.csv) · [Matched listening excerpts](listening.md) · [Preregistered protocol](protocol.md)
