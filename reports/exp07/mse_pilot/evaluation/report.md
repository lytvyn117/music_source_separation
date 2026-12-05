# Exp07 MSE validation

**Pilot safety stop.** At epoch 1, batch 368, the active-bin p99 spectral amplification increase reached 3.373 dB relative to Exp04, crossing the +3 dB stop threshold. No training epoch completed. Evaluation, ablations, and matched exports use the epoch-0 initialization and therefore measure zero-residual compatibility. They provide no evidence about the quality of a trained Exp07 model. Keep Exp04 preferred.

The user’s listening notes concern the separate pre-pilot diagnostic clips. [Listening notes](../listening_feedback.md) · [Training status](../training_status.json)

| Method | Vocal SDR | Instrumental SDR | Vocal SI-SDR | Instrumental SI-SDR | Bleed coeff | Bleed energy % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exp04 | 6.7415 | 12.7874 | 5.7730 | 12.5545 | 0.2139 | 4.5764 |
| exp07 | 6.7415 | 12.7874 | 5.7730 | 12.5545 | 0.2139 | 4.5764 |
| magnitude_only | 6.7415 | 12.7874 | 5.7730 | 12.5545 | 0.2139 | 4.5764 |
| phase_only | 6.7415 | 12.7874 | 5.7730 | 12.5545 | 0.2139 | 4.5764 |

Vocal SDR wins: 0/15.

SDR and SI-SDR use medians of track-level active-frame medians. Waveform peaks, clipping, gain, DC and maximum sample differences are signal indicators. Listening remains pending.

## Gates

- vocals_sdr: FAIL
- instrumental_sdr: PASS
- vocal_bleed: FAIL
- vocal_track_wins: FAIL
- mixture_consistency: PASS
- vocals_gain: PASS
- vocals_clipping: PASS
- vocals_spectral_amplification: PASS
- instrumental_gain: PASS
- instrumental_clipping: PASS
- instrumental_spectral_amplification: PASS

## Matched audio

- James May - On The Line.stem at 184.00 s: [Exp04 vocal](audio/01/exp04_vocals.wav) · [Exp07 vocal](audio/01/exp07_vocals.wav) · [Exp04 instrumental](audio/01/exp04_instrumental.wav) · [Exp07 instrumental](audio/01/exp07_instrumental.wav)
- James May - If You Say.stem at 62.00 s: [Exp04 vocal](audio/02/exp04_vocals.wav) · [Exp07 vocal](audio/02/exp07_vocals.wav) · [Exp04 instrumental](audio/02/exp04_instrumental.wav) · [Exp07 instrumental](audio/02/exp07_instrumental.wav)
- Traffic Experiment - Once More (With Feeling).stem at 69.00 s: [Exp04 vocal](audio/03/exp04_vocals.wav) · [Exp07 vocal](audio/03/exp07_vocals.wav) · [Exp04 instrumental](audio/03/exp04_instrumental.wav) · [Exp07 instrumental](audio/03/exp07_instrumental.wav)
- ANiMAL - Easy Tiger.stem at 61.00 s: [Exp04 vocal](audio/04/exp04_vocals.wav) · [Exp07 vocal](audio/04/exp07_vocals.wav) · [Exp04 instrumental](audio/04/exp04_instrumental.wav) · [Exp07 instrumental](audio/04/exp07_instrumental.wav)
- Music Delta - Rock.stem at 0.00 s: [Exp04 vocal](audio/05/exp04_vocals.wav) · [Exp07 vocal](audio/05/exp07_vocals.wav) · [Exp04 instrumental](audio/05/exp04_instrumental.wav) · [Exp07 instrumental](audio/05/exp07_instrumental.wav)
- Lushlife - Toynbee Suite.stem at 178.00 s: [Exp04 vocal](audio/06/exp04_vocals.wav) · [Exp07 vocal](audio/06/exp07_vocals.wav) · [Exp04 instrumental](audio/06/exp04_instrumental.wav) · [Exp07 instrumental](audio/06/exp07_instrumental.wav)
- Actions - Devil_s Words.stem at 117.00 s: [Exp04 vocal](audio/07/exp04_vocals.wav) · [Exp07 vocal](audio/07/exp07_vocals.wav) · [Exp04 instrumental](audio/07/exp04_instrumental.wav) · [Exp07 instrumental](audio/07/exp07_instrumental.wav)
- Patrick Talbot - Set Me Free.stem at 169.00 s: [Exp04 vocal](audio/08/exp04_vocals.wav) · [Exp07 vocal](audio/08/exp07_vocals.wav) · [Exp04 instrumental](audio/08/exp04_instrumental.wav) · [Exp07 instrumental](audio/08/exp07_instrumental.wav)
- Bill Chudziak - Children Of No-one.stem at 147.00 s: [Exp04 vocal](audio/09/exp04_vocals.wav) · [Exp07 vocal](audio/09/exp07_vocals.wav) · [Exp04 instrumental](audio/09/exp04_instrumental.wav) · [Exp07 instrumental](audio/09/exp07_instrumental.wav)
- Spike Mullings - Mike_s Sulking.stem at 104.00 s: [Exp04 vocal](audio/10/exp04_vocals.wav) · [Exp07 vocal](audio/10/exp07_vocals.wav) · [Exp04 instrumental](audio/10/exp04_instrumental.wav) · [Exp07 instrumental](audio/10/exp07_instrumental.wav)
- Remember December - C U Next Time.stem at 195.00 s: [Exp04 vocal](audio/11/exp04_vocals.wav) · [Exp07 vocal](audio/11/exp07_vocals.wav) · [Exp04 instrumental](audio/11/exp04_instrumental.wav) · [Exp07 instrumental](audio/11/exp07_instrumental.wav)
- ANiMAL - Rockshow.stem at 124.00 s: [Exp04 vocal](audio/12/exp04_vocals.wav) · [Exp07 vocal](audio/12/exp07_vocals.wav) · [Exp04 instrumental](audio/12/exp04_instrumental.wav) · [Exp07 instrumental](audio/12/exp07_instrumental.wav)
- Music Delta - Beatles.stem at 15.00 s: [Exp04 vocal](audio/13/exp04_vocals.wav) · [Exp07 vocal](audio/13/exp07_vocals.wav) · [Exp04 instrumental](audio/13/exp04_instrumental.wav) · [Exp07 instrumental](audio/13/exp07_instrumental.wav)
- Music Delta - Britpop.stem at 10.00 s: [Exp04 vocal](audio/14/exp04_vocals.wav) · [Exp07 vocal](audio/14/exp07_vocals.wav) · [Exp04 instrumental](audio/14/exp04_instrumental.wav) · [Exp07 instrumental](audio/14/exp07_instrumental.wav)
- Port St Willow - Stay Even.stem at 135.00 s: [Exp04 vocal](audio/15/exp04_vocals.wav) · [Exp07 vocal](audio/15/exp07_vocals.wav) · [Exp04 instrumental](audio/15/exp04_instrumental.wav) · [Exp07 instrumental](audio/15/exp07_instrumental.wav)
