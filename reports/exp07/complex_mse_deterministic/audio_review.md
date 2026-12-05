# Exp07 listening review

**Status: pending human listening.** The checks below describe measurable behavior of the existing formal MSE excerpts. They do not establish whether the changes are audible or acceptable.

## Playback checklist

Use the matched six-second stereo float WAVs at the same playback gain. Start with the mixture and reference, then switch between Exp04 and MSE vocals and instrumentals at the same timestamp. Listen once at the original levels for gain changes, then optionally level-match the playback for an artifact-only comparison. Leave the files unchanged.

- [ ] **Whisper To A Scream, around 5.69 s.** Check for new roughness, a narrow tone near 1.03 kHz, and any deterioration in the instrumental. Its raw residual RMSE regressed despite nearly unchanged vocal SDR. [Exp04 vocal](../complex_mse_formal/audio/01/exp04_vocals.wav) · [MSE vocal](../complex_mse_formal/audio/01/mse_vocals.wav) · [Reference](../complex_mse_formal/audio/01/reference_vocals.wav)
- [ ] **Summerghost, around 1.89 s.** Listen for a transient or ringing near 581 Hz, then check the rest of the clip for bleed, smearing, and stereo movement. [Exp04 vocal](../complex_mse_formal/audio/02/exp04_vocals.wav) · [MSE vocal](../complex_mse_formal/audio/02/mse_vocals.wav) · [Reference](../complex_mse_formal/audio/02/reference_vocals.wav)
- [ ] **Sirens, around 1.10 and 3.66 s.** Compare the recovered vocal, its gain, and its effect on the backing. Check for overshoot or tonal modulation near 280 Hz at 1.10 s. [Exp04 vocal](../complex_mse_formal/audio/03/exp04_vocals.wav) · [MSE vocal](../complex_mse_formal/audio/03/mse_vocals.wav) · [Reference](../complex_mse_formal/audio/03/reference_vocals.wav)
- [ ] **Together Alone, around 3.77–4.46 s.** Check for bass ringing, pumping, or leakage near 194 Hz in both sources. The largest relative ratio occurred at 4.458 s in a low-mixture bin. [Exp04 instrumental](../complex_mse_formal/audio/04/exp04_instrumental.wav) · [MSE instrumental](../complex_mse_formal/audio/04/mse_instrumental.wav) · [Reference](../complex_mse_formal/audio/04/reference_instrumental.wav)
- [ ] Record track, timestamp, source, and whether an artifact is new relative to both Exp04 and the reference. Note if it only appears at the original gain or remains after playback level matching.

## Numerical checks on the existing WAVs

All refined outputs remained below full scale. Peak magnitude was 0.7312; no output samples exceeded ±1. Worst summed-source sample residual was 4.03e-7, and summed RMS gain deviation stayed below 1.5e-6 dB. Whole-clip RMS changes relative to Exp04 were:

| Excerpt | Vocals | Instrumental |
| --- | ---: | ---: |
| Whisper To A Scream | +0.119 dB | −0.059 dB |
| Summerghost | +0.319 dB | −0.163 dB |
| Sirens | +2.129 dB | −0.594 dB |
| Together Alone | +0.332 dB | +0.799 dB |

The largest per-sample slope in Sirens instrumental decreased from 0.3995 to 0.3587, although the reference was lower at 0.2062. Its largest channel mean was 0.03789, closer to the recorded instrumental (0.03833) than Exp04 (0.03655). This mean was already present in the source material. These measurements cannot exclude localized artifacts.

From the formal spectral analysis, the high-energy-bin p99 increase was at most +2.16 dB, below the existing +3 dB gate. The high-energy Sirens peak of 2.57× and low-mixture Together Alone peak of 29.19× both reduced local spectral error. The high ratios remain listening priorities even though the numerical gates passed.
