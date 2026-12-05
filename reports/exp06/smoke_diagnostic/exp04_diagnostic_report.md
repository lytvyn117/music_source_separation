# Exp04 Frequency and Sigmoid Transition Diagnostics

Checkpoint: `models\experiments\exp04_asymmetric_leakage\best.pt`

The sigmoid probe uses the exact Exp04 parameters and changes only the mask activation.

| Model | Median mask sum | Median mask product | Both masks > 0.5 | Median reconstruction residual | All finite |
|---|---:|---:|---:|---:|---|
| softmax | 1.000000 | 0.092295 | 0.000000 | 0.000000 | True |
| sigmoid | 1.036743 | 0.170971 | 0.026917 | 0.041708 | True |

## Exp04 softmax frequency bands

| Band | Median vocal spectral SDR (dB) | Median vocal bleed coefficient | Median bleed energy (%) |
|---|---:|---:|---:|
| sub_bass_20_80_hz | 0.5635 | 0.903220 | 81.580563 |
| bass_80_250_hz | 2.5635 | 0.463054 | 21.441893 |
| low_mid_250_1000_hz | 9.3121 | 0.104112 | 1.083929 |
| vocal_mid_1000_4000_hz | 11.8035 | 0.065442 | 0.428259 |
| presence_4000_8000_hz | 9.7162 | 0.115529 | 1.334689 |
| air_8000_22050_hz | 9.3314 | 0.116150 | 1.349086 |
