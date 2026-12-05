# Exp09 first full development evaluation

14 November 2026

**Decision.** Exp09 reduces measured vocal bleed consistently. The paired vocal SDR intervals do not establish superiority over either baseline. The hybrid has better stereo side fidelity on this panel, and artist-weighted instrumental SDR favors it on the point estimate. Keep Exp09 as a research candidate. The single next step is a blind, matched listening review of the ten exported examples, focused on audible vocal bleed, stereo and backing quality.
## Checkpoint and dataset

The final Exp09 checkpoint was copied to [exp09_step24000.pt](exp09_step24000.pt), marked read-only in Windows and verified against the original before and after scoring. This is a local read-only copy with a recorded hash, without hardware-enforced write-once storage. Its internal update is **24,000**, and the strict model load used **11,662,596 trainable parameters**. The optimizer state was not used for inference.

- Exp09 SHA-256 `f4b8888aa68720778c447b926e185a9114f37f3c8f73e44746eb94a8ad230f4d`
- Run identity `f4a1a3bd8e7a81091ce571c0a7e1e07845dc1b10145b5af60e140f16c6edeadb`
- Exp04 epoch 19 SHA-256 `c2bddec2b084a4c022b269aa19c8460c6273dda91bf1cfe1256065edf3a8427f`
- Exp08 epoch 53 SHA-256 `195ec1db7ed67776be0397bcfccb312031207505ba6c5ce8a70f1633dfbb4ba3`

[Checkpoint provenance](checkpoint_provenance.json) records the full run signature. [Execution freeze](execution_freeze.json) binds the panel, protocol, code and inputs.

**16 of 20 songs** passed the audit, from **seven normalized artist groups**, five genres, and **48.97 minutes** of audio. Seven of the 16 songs are by Sunny Side Up. There were zero matching song UUIDs and zero normalized artist matches between the frozen panel and Exp09's 60 training recordings. There were also zero normalized artist matches against the MUSDB18 roster. The recording screen compared the panel internally and with the 60 Exp09 training recordings and 100 MUSDB18 official-train recordings, covering the baseline fit and legacy selection sets. It used exact source PCM hashes against Exp09 training, normalized artist and title comparisons, and offset-aware spectral fingerprints on the mixtures. It found no matching training stems or acoustic candidates requiring follow-up. Heavily altered versions can evade the screen, and artist aliases are limited to available credits. The official MUSDB18 test roster was checked by metadata. No official test or external final audio was opened.

The audit decoded 213 WAVs on the 20-song development roster, checked their ZIP CRCs, classified vocal and instrumental tracks using the source labels, and inspected BWF starts, rate, channels, lengths, and nonzero source energy. All 16 admitted songs use their strict native spans, with stereo 44.1 kHz audio and matching timestamps within each song. Independently read source sums matched the reference mixture at the tested positions with zero measured residual. MoisesDB supplies multitracks. The mixture is their sum, and the audit did not have a separate mastered mix or an independent stem annotation to compare against. [Frozen per-song audit](frozen_panel.json)

| Excluded before inference | Artist | Reason |
|---|---|---|
| End Of The Affair | Andy Bennett | BWF start timestamps missing or inconsistent and unequal lengths with active source tail |
| Broken | ProRata | BWF start timestamps missing or inconsistent |
| Let You Down Again | Andy Bennett | unequal lengths with active source tail |
| Love You And Leave You | Drawing Hands | unequal lengths with active source tail |
No replacement songs were selected. Public terms provide MoisesDB under CC BY-NC-SA 4.0 for noncommercial research. The licensed audio and derived listening clips are stored locally with attribution and modification notes. No separate acquisition agreement was available for this audit. Any broader use or redistribution should be checked against the applicable terms. [Provider terms](https://music.ai/research/#datasets) · [MoisesDB license](https://github.com/moises-ai/moises-db#licensing) · [CC legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) · [Audio attribution](ATTRIBUTION.md)

## Scoring protocol

Every arm received the same original-gain stereo input. Exp04 used the pinned native 6-second adapter and original outputs. The hybrid averaged Exp04 and Exp08 vocals at fixed 0.5/0.5 weights, with instrumental obtained by subtraction. Exp08 used its pinned 10-second adapter. Exp09 used four-second segments, 50% overlap, positive Hann overlap-add, and a complementary instrumental. Inference was deterministic FP32 on the RTX 3080 Ti. The model-specific chunk sizes are part of the frozen inference paths.

SDR and SI-SDR use the same repository implementation on complete one-second frames with reference RMS ≥ −45 dBFS. Each song contributes its median active-frame score. The artist macro averages song scores within each artist and then weights artists equally. Paired 95% intervals resample the seven artists with replacement, retaining the paired observations, over 10,000 draws with seed 42. Positive deltas favor Exp09 for SDR. Lower absolute bleed favors Exp09. No gain fitting for SDR, wave alignment adjustment, clipping, or loudness normalization was applied. SI-SDR uses its standard scale projection.

Bleed is the projection of instrumental error onto reference vocals, divided by vocal reference energy. Its squared coefficient gives the percentage of vocal reference energy in that projected component. Vocal retention is projection of the vocal output onto its reference. For complementary estimates, retention and signed bleed are nearly algebraic complements, so they provide closely related evidence. Side metrics use (L−R)/2, with −50 dBFS reference-side eligibility. Buried vocal frames have vocals at or below −10 dB relative to the backing while meeting the −45 dBFS vocal activity gate.
## Full-song results

Each cell gives the song median / artist macro.

| Metric | Exp04 | Hybrid | Exp09 |
|---|---:|---:|---:|
| Vocal SDR, dB | 7.835 / 6.801 | 8.163 / 7.080 | 8.109 / 7.088 |
| Instrumental SDR, dB | 12.379 / 13.712 | 12.591 / 13.981 | 13.051 / 13.565 |
| Vocal SI-SDR, dB | 7.107 / 5.618 | 7.463 / 6.058 | 7.490 / 6.068 |
| Signed vocal bleed coefficient, % | 18.464 / 26.481 | 18.429 / 24.985 | 11.977 / 17.832 |
| Absolute vocal bleed coefficient, % | 18.464 / 26.481 | 18.429 / 24.985 | 11.977 / 17.832 |
| Projected vocal bleed energy, % | 3.694 / 8.615 | 3.517 / 7.583 | 1.525 / 3.925 |
| Vocal retention, % | 81.536 / 73.519 | 81.571 / 75.015 | 88.023 / 82.168 |
| Vocal side SDR, dB | 2.575 / 2.171 | 3.241 / 2.643 | 1.982 / 1.740 |
| Instrumental side SDR, dB | 10.600 / 9.922 | 11.326 / 10.394 | 10.094 / 9.491 |
| Vocal RMS level error, dB | -0.971 / -1.499 | -1.057 / -1.476 | -0.340 / -0.559 |
| Instrumental RMS level error, dB | -0.090 / -0.187 | -0.168 / -0.226 | -0.188 / -0.353 |
| Vocal side level error, dB | -0.096 / -1.071 | -0.551 / -1.106 | 0.795 / 0.511 |
| Instrumental side level error, dB | -0.331 / -0.542 | -0.358 / -0.635 | -0.592 / -0.934 |
| Buried vocal SDR, dB | 2.398 / 2.789 | 2.752 / 3.110 | 2.094 / 2.539 |
### Paired Exp09 differences

Wins, ties and losses use a 0.01 dB tolerance for SDR and 0.01 percentage point for bleed. A regression below −1 dB is reported for SDR metrics.

| Metric and comparator | Artist-macro delta [95% CI] | Paired song median | W–T–L | >1 dB regressions |
|---|---:|---:|---:|---:|
| Vocal SDR vs Exp04 | +0.288 [-0.274, +0.948] | +0.262 | 10–0–6 | 0 |
| Vocal SDR vs Hybrid | +0.008 [-0.469, +0.509] | +0.248 | 10–0–6 | 0 |
| Instrumental SDR vs Exp04 | -0.148 [-1.113, +0.663] | +0.167 | 9–0–7 | 1 |
| Instrumental SDR vs Hybrid | -0.417 [-1.193, +0.219] | -0.061 | 7–0–9 | 3 |
| Vocal SI-SDR vs Exp04 | +0.450 [-0.244, +1.268] | +0.236 | 11–0–5 | 0 |
| Vocal SI-SDR vs Hybrid | +0.010 [-0.547, +0.567] | +0.196 | 10–0–6 | 1 |
| Absolute bleed, pp vs Exp04 | -8.649 [-12.812, -4.958] | -4.829 | 16–0–0 | — |
| Absolute bleed, pp vs Hybrid | -7.153 [-9.906, -4.601] | -6.072 | 16–0–0 | — |
| Bleed energy, pp vs Exp04 | -4.691 [-7.807, -1.903] | -1.543 | 16–0–0 | — |
| Bleed energy, pp vs Hybrid | -3.658 [-5.930, -1.704] | -1.595 | 16–0–0 | — |
| Vocal side SDR vs Exp04 | -0.431 [-0.989, +0.163] | -0.334 | 5–0–11 | 4 |
| Vocal side SDR vs Hybrid | -0.903 [-1.431, -0.393] | -0.658 | 2–0–14 | 7 |
### Song-level SDR and regressions

| Song | Artist | Exp04 vocal | Hybrid vocal | Exp09 vocal | Δ vocal vs Exp04 | Δ vocal vs Hybrid | Δ instrumental vs Exp04 | Δ instrumental vs Hybrid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Get It Together | Horizon | 5.71 | 5.87 | 5.99 | +0.27 | +0.12 | -0.30 | -0.04 |
| Jack In The Box | Sunny SIde Up | 9.30 | 9.27 | 9.87 | +0.57 | +0.60 | +0.46 | +0.53 |
| Here We Go Loopty Loo | Sunny SIde Up | 14.77 | 14.74 | 14.48 | -0.29 | -0.26 | -0.94 | -1.17 |
| Be OK | Strugzy ft. Mr Peabody | 5.29 | 6.23 | 7.42 | +2.13 | +1.19 | +1.69 | +1.05 |
| Little Tommy Tucker | Sunny SIde Up | 12.63 | 12.19 | 12.01 | -0.62 | -0.18 | -0.53 | -0.31 |
| Two Little Dickie Birds | Sunny SIde Up | 10.59 | 9.98 | 10.92 | +0.33 | +0.94 | +0.31 | +0.03 |
| Reach Out | Strugzy | 4.99 | 5.76 | 6.67 | +1.68 | +0.91 | +0.41 | -0.08 |
| Mountains Of Madness | Evolving Habits | 6.81 | 7.21 | 7.06 | +0.25 | -0.15 | +1.16 | +0.32 |
| Too Late | Horizon | 3.57 | 3.73 | 4.83 | +1.26 | +1.10 | +0.64 | +0.62 |
| The Man In The Moon | Sunny SIde Up | 10.64 | 10.88 | 10.96 | +0.32 | +0.08 | -17.38 | -16.71 |
| Fight The Feeling | ProRata | 6.62 | 6.63 | 5.93 | -0.69 | -0.70 | -0.94 | -1.00 |
| Up In The Air | Horizon | 4.63 | 5.31 | 6.20 | +1.56 | +0.88 | +0.90 | +0.58 |
| Dear You | HoundedSoul | 3.48 | 3.86 | 3.03 | -0.45 | -0.83 | -0.17 | -0.47 |
| Old Mother Hubbard | Sunny SIde Up | 13.17 | 12.90 | 13.27 | +0.10 | +0.38 | +0.23 | +0.40 |
| Diddle Dumpling My Son John | Sunny SIde Up | 13.25 | 12.44 | 13.03 | -0.22 | +0.59 | -0.76 | -0.32 |
| Baby Let Me Hold You Tonight | Andy Bennett | 8.86 | 9.12 | 8.80 | -0.06 | -0.32 | +0.10 | -0.13 |
[Complete song CSV](per_song.csv) · [All metrics, artist aggregates and paired bootstrap results](results.json)

### Signal integrity and artifact checks
- **Exp04** had peak output 0.6495 and maximum sample-wise mixture residual 0.0362, falling to 3.58e-07 after excluding the first and last second. Synchronized inference took 14.37 s for 2937.9 s of audio, excluding staging, metrics and file writes.
- **Hybrid** had peak output 0.6756 and maximum sample-wise mixture residual 2.98e-08, falling to 2.98e-08 after excluding the first and last second. Synchronized inference took 53.18 s for 2937.9 s of audio, excluding staging, metrics and file writes.
- **Exp09** had peak output 0.6504 and maximum sample-wise mixture residual 2.98e-08, falling to 2.98e-08 after excluding the first and last second. Synchronized inference took 107.16 s for 2937.9 s of audio, excluding staging, metrics and file writes.

No output samples reached full scale in any arm. Exp04's larger maximum full-track residual is confined to its native boundaries. The hybrid and Exp09 use a complementary sum. Median first-difference energy errors in dB for vocals were −0.79 / −1.18 / −0.59 (Exp04 / Hybrid / Exp09). For backing they were −0.38 / −0.52 / −0.61. These describe high-frequency energy differences and do not establish audible artifact rates.

On below-threshold vocal frames, median vocal-output RMS was **-62.0 / -61.4 / -52.4 dBFS**. Exp09 leaves more low-activity output and scores lower on buried vocals and stereo side detail. This can coexist with improved retention and reduced whole-song leakage into the backing. The exports support a controlled perceptual check. No listening preference is reported as measured. Peak PyTorch allocation/reservation for the evaluation process was **2.02 / 2.91 GiB**.

## Ten matched listening examples

Each folder contains nine 12-second stereo float WAVs at 44.1 kHz. Files include the original additive mixture, both references, and both outputs per model. Every clip uses the same sample range and native gain. Offsets were selected before inference based on the reference activity, with all 12 seconds jointly active in each clip. These exports emphasize overlapping vocals and accompaniment.

| Example | Song | Artist | Start |
|---|---|---|---:|
| [01](listening\01_f4d79498/mixture.wav) | Baby Let Me Hold You Tonight | Andy Bennett | 107 s |
| [02](listening\02_793b98a0/mixture.wav) | Mountains Of Madness | Evolving Habits | 92 s |
| [03](listening\03_01c8ba69/mixture.wav) | Get It Together | Horizon | 118 s |
| [04](listening\04_e1108928/mixture.wav) | Dear You | HoundedSoul | 108 s |
| [05](listening\05_9653a690/mixture.wav) | Fight The Feeling | ProRata | 130 s |
| [06](listening\06_1ee489e8/mixture.wav) | Be OK | Strugzy ft. Mr Peabody | 90 s |
| [07](listening\07_06bfc6e7/mixture.wav) | Jack In The Box | Sunny SIde Up | 22 s |
| [08](listening\08_810d7318/mixture.wav) | Too Late | Horizon | 145 s |
| [09](listening\09_4999a0bf/mixture.wav) | Reach Out | Strugzy | 100 s |
| [10](listening\10_152d4f5d/mixture.wav) | Here We Go Loopty Loo | Sunny SIde Up | 74 s |

## What limited Exp09?

The 12-song in-sample diagnostic used the prior probe's optimizer recordings and the final Exp09 weights. Artist-macro vocal SDR was **7.39 dB** in sample versus **7.09 dB** on development. The instrumental gap was larger, **16.91 versus 13.56 dB**, but backing-to-vocal ratios and song difficulty differ across the sets. The vocal gap gives little support for a broad memorization explanation. Training used 60 songs across 26 artists and about 3.62 hours. Limited coverage is plausible, particularly with gains concentrated in Strugzy and Horizon and regressions on some other artists. The measured stereo and quiet-vocal regressions are more direct findings. One final checkpoint and no validation curve cannot distinguish late overfitting from training distribution, target behavior or other causes.

The run performed inference only. No additional training, parameter tuning or final test evaluation took place.
