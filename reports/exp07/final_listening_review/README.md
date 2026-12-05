# Exp07 final listening review

**Status: awaiting listening approval.** A is Exp04. B is the Exp07 MSE diagnostic probe, before any full pilot.

Use one player at a fixed volume and disable ReplayGain, loudness normalization, and enhancement effects. The WAVs are byte-for-byte copies of the original exports and use the same unity export gain. Actual model output levels differ as shown below. No files were level-matched, clipped, or trimmed.

All 21 files are 44.1 kHz stereo float WAVs with 264,600 samples. Each mixture and reference matched its recorded source slice sample-for-sample. Both A and B source pairs summed back to the same mixture within a peak residual of 4.18e-7 across all three excerpts.

| Excerpt | Song time | Vocals B vs A RMS | Instrumental B vs A RMS |
| --- | --- | ---: | ---: |
| Whisper To A Scream | 1:45–1:51 | +0.12 dB | −0.06 dB |
| Sirens | 3:21–3:27 | +2.13 dB | −0.59 dB |
| Together Alone | 5:09–5:15 | +0.33 dB | +0.80 dB |

### Whisper To A Scream

Listen at **5.69 s** in the clip (1:50.69 in the song) for new roughness or a narrow tone near **1.03 kHz**, and compare the backing for leakage. Raw residual RMSE regressed while vocal SDR barely moved, so this is the regression check.

- Vocals: [A](Whisper_To_A_Scream/A_Exp04_vocals.wav) · [B](Whisper_To_A_Scream/B_Exp07_vocals.wav) · [Reference](Whisper_To_A_Scream/reference_vocals.wav)
- Instrumental: [A](Whisper_To_A_Scream/A_Exp04_instrumental.wav) · [B](Whisper_To_A_Scream/B_Exp07_instrumental.wav) · [Reference](Whisper_To_A_Scream/reference_instrumental.wav)
- [Mixture](Whisper_To_A_Scream/mixture.wav)

### Sirens

Listen at **1.10 s** and **3.66 s** (3:22.10 and 3:24.66). B vocals are **2.13 dB louder across the clip**. Check whether the recovered vocal sounds natural, especially near **280 Hz** at 1.10 s, and whether it leaves ringing or pumping in the backing.

- Vocals: [A](Sirens/A_Exp04_vocals.wav) · [B](Sirens/B_Exp07_vocals.wav) · [Reference](Sirens/reference_vocals.wav)
- Instrumental: [A](Sirens/A_Exp04_instrumental.wav) · [B](Sirens/B_Exp07_instrumental.wav) · [Reference](Sirens/reference_instrumental.wav)
- [Mixture](Sirens/mixture.wav)

### Together Alone

Listen from **3.77–4.46 s** (5:12.77–5:13.46) for bass ringing, pumping, or stereo shifts near **194 Hz**. The largest relative spectral amplification occurred at 4.458 s in a low-mixture bin and reduced the measured error there. Listen to both sources to judge the effect.

- Vocals: [A](Together_Alone/A_Exp04_vocals.wav) · [B](Together_Alone/B_Exp07_vocals.wav) · [Reference](Together_Alone/reference_vocals.wav)
- Instrumental: [A](Together_Alone/A_Exp04_instrumental.wav) · [B](Together_Alone/B_Exp07_instrumental.wav) · [Reference](Together_Alone/reference_instrumental.wav)
- [Mixture](Together_Alone/mixture.wav)

The flagged artifacts are listening targets, not confirmed audible defects. If you hear a new artifact, record the clip timestamp, stem, and whether it is present in Exp04 or the reference.
