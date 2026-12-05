# Exp04 Frequency and Sigmoid Transition Diagnostics

Checkpoint: `models\experiments\exp04_asymmetric_leakage\best.pt`

The sigmoid probe uses the exact Exp04 parameters and changes only the mask activation.

| Model | Median mask sum | Median mask product | Both masks > 0.5 | Median reconstruction residual | All finite |
|---|---:|---:|---:|---:|---|
| softmax | 1.000000 | 0.092295 | 0.000000 | 0.000094 | True |
| sigmoid | 1.025686 | 0.170971 | 0.018828 | 0.041612 | True |

## Exp04 softmax frequency bands

| Band | Median vocal spectral SDR (dB) | Median vocal bleed coefficient | Median bleed energy (%) |
|---|---:|---:|---:|
| sub_bass_20_80_hz | 0.0747 | 0.912139 | 83.199792 |
| bass_80_250_hz | 2.5635 | 0.498186 | 24.818979 |
| low_mid_250_1000_hz | 6.7178 | 0.178740 | 3.194799 |
| vocal_mid_1000_4000_hz | 6.3838 | 0.190936 | 3.645667 |
| presence_4000_8000_hz | 3.9001 | 0.232868 | 5.422764 |
| air_8000_22050_hz | 5.7051 | 0.175782 | 3.089936 |

## Exp04 softmax time-frequency regions

Prediction NMAE is normalized by total mixture magnitude within each region.

| Region | Vocal mask vs IRM MAE | Instrumental mask vs IRM MAE | Vocal prediction NMAE | Instrumental prediction NMAE |
|---|---:|---:|---:|---:|
| vocal_dominant | 0.176489 | 0.176489 | 0.145466 | 0.145466 |
| instrumental_dominant | 0.071679 | 0.071679 | 0.055798 | 0.055798 |
| overlap | 0.230841 | 0.230841 | 0.238960 | 0.238960 |
