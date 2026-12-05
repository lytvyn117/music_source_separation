# Frozen hybrid quality review

The review compares Exp04 with the fixed Exp04 + Exp08 epoch-53 hybrid on the 12 existing development-validation excerpts. The clip order is randomized. A/B assignment is randomized with six placements per model in each position. Each assignment applies to both stems in the same excerpt. The reveal key is held in the separate admin directory.

Use the [blind scorecard](blind_listening/scorecard.md) and the audio linked in each row. Play the references and both estimates with the same fixed playback volume and disable normalization or sound enhancements. Rate both estimates for vocal clarity, instrumental quality, vocal bleed, stereo image, and artifacts on the card's 1–5 scales. Finish all scoring before unblinding. Each of the 84 listening WAVs is a byte-identical copy of an existing 44.1 kHz stereo float WAV.

## Isolated full-song wrapper

The [wrapper](../../src/experiments/exp04_exp08_hybrid/inference.py) pins and verifies the two selected checkpoint fingerprints. It decodes a finite, nonempty 44.1 kHz stereo file and runs the same native overlap-add paths used for the development evaluation. Exp04 uses six-second chunks with batch size eight. Exp08 uses ten-second chunks with batch size two. Both use 50% overlap and FP32 inference. The wrapper averages the two vocal waveforms at each sample and computes the instrumental by subtraction from the original mixture. It writes stereo float WAVs at the input sample rate and original scale into a new directory.

```powershell
./.venv/Scripts/python.exe -B -m src.experiments.exp04_exp08_hybrid.inference input.wav separated --device cuda
```

The command-line test on *Music Delta – Rock* wrote exactly 568,493 stereo samples at 44.1 kHz for both stems. Both saved hybrid excerpts reproduced bit-for-bit. Peak mixture residual was 5.96e-8. The first CLI check differed by 2.18e-5 because PyTorch used its default kernel selection. Enabling the deterministic mode used by the existing development evaluation restored exact replay. The regression suite passed 47 tests. [CLI verification](cli_check.json)

All three full-song benchmark cases retained sample count and stereo alignment. Their saved excerpts matched bit-for-bit, and full-song source gains matched the frozen development results within 0.0001 dB. Hybrid output peaks were below full scale in all three cases. Maximum hybrid mixture residual was 5.96e-8.

## Inference benchmark

Measured on the RTX 3080 Ti with PyTorch 2.7.1+cu128. Three previously used development songs were chosen by duration from the listening panel, at 12.9, 242.5, and 628.4 seconds. Each arm ran in a fresh process with an untimed warm-up and two timed full-song passes. Timing includes inference, overlap-add, and hybrid arithmetic. Disk reads, model loading, validation checks, and WAV writes are outside the timed interval.

| Measurement | Exp04 | Hybrid |
|---|---:|---:|
| Median processing time for 883.8 seconds of audio | 3.45 s | 18.29 s |
| Processing speed | 256.2× real time | 48.3× real time |
| Peak PyTorch allocated VRAM | 1.948 GiB | 1.982 GiB |
| Peak PyTorch reserved VRAM | 3.053 GiB | 3.057 GiB |

The hybrid took 5.30× as long as Exp04 on this benchmark. [Exp04 measurements](benchmark_exp04.json) · [Hybrid measurements](benchmark_hybrid.json)

The prior 15-song results remain development validation. Production preference remains Exp04.
