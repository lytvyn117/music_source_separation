# Music Source Separation — Exp22

Stereo vocal/instrumental separation trained from scratch in PyTorch. The current
model is **SeparatorExp22**, a 31.7M-parameter band-split axial Transformer
(44.1 kHz stereo, 4-second chunks), with the released EMA checkpoint at step 36,000.

The working code lives in **`src/music_separation/`**. Earlier models, including
U-Net, are historical references. See [migration details](docs/MIGRATION.md) for
what moved and which parts of Exp10/Exp21 are still needed.

## Layout

```text
src/music_separation/
  models/          # Exp22 architecture, spectral constants and RoPE
  inference/       # Checkpoint loading, resampling, overlap-add, CLI
  training/        # Exp22 loss/trainer, EMA/checkpoints, selection
  data/            # Exp22 augmentations, expanded cache, frozen rosters
  evaluation/      # MUSDB/Moises metrics, evaluation and validation
  audio/           # Shared overlap-add utilities
  paths.py         # Paths independent of the working directory
configs/training/exp22.json   # Current training recipe
infer.py                     # Checkout inference entry point
train.py                     # Checkout training entry point
evaluate.py                  # Checkout evaluation entry point
tests/                       # Current package tests
experiments/                 # Original Exp10–Exp22 research and artifacts
archive/                     # Old U-Net code/tests and earlier snapshots
outputs/                     # New separated audio, runs and evaluation reports
```

The released weights remain in
`experiments/exp22_capacity_bleed_fix/runs/exp22_seed909/best_ema.pt`.
The FP16 fallback filename is `best_ema_fp16.pt` in the same directory.

## Setup

Python 3.10+ and PyTorch 2.5+ are required. From the repository root:

```powershell
.venv/Scripts/python.exe -m pip install -e ".[test]"
git lfs pull
```

With another Python environment, substitute `python` for `.venv/Scripts/python.exe`.
The editable install exposes `music_separation` and the console commands below.
The root scripts also work directly after `pip install -r requirements.txt`.
For a non-editable installation, set `MUSIC_SEPARATION_ROOT` to this checkout
so the package can find configs and research artifacts.

If Git LFS is unavailable, place the released `best_ema.pt` or `best_ema_fp16.pt`
in the directory above, or pass `--checkpoint` explicitly.

## Separate audio

Existing Exp22 listening examples are in [`outputs/exp22/listen_test/`](outputs/exp22/listen_test/).
`cream_Master_36k/` contains the latest labeled 36k example; folders ending in
`28k` or `16k` are intermediate checkpoints. Old baseline outputs and logs are in
`archive/imported_legacy_20261206/outputs/`. Benchmark reports remain with the
experiment evidence linked below.

```powershell
# CPU is selected automatically when CUDA is unavailable
.venv/Scripts/python.exe infer.py --input path/to/song.wav

# Dense 75% overlap
.venv/Scripts/python.exe infer.py --input path/to/song.wav --output outputs/my_track --overlap 0.75 --device cuda

# Directory of audio files
.venv/Scripts/python.exe infer.py --input path/to/songs --output outputs/batch
```

Outputs are `vocals.wav`, `instrumental.wav` and inference metadata.
Instrumental audio is reconstructed as `mixture - vocals`.
Mono input is expanded to stereo and other sample rates are resampled to 44.1 kHz.

After installation, `music-separate --input ...` and
`python -m music_separation --input ...` invoke the same implementation.
Use `--help` for checkpoint, chunk, device and output options.

## Training and evaluation

```powershell
.venv/Scripts/python.exe train.py --help
.venv/Scripts/python.exe evaluate.py --help

# Official MUSDB18-HQ test evaluation (requires the dataset archive)
.venv/Scripts/python.exe evaluate.py --eval-musdb --musdb-archive path/to/musdb18hq.zip

# Verify training inputs with an existing expanded cache
.venv/Scripts/python.exe train.py --preflight --cache-dir D:/path/to/exp21_train_cache
```

Installed equivalents: `music-train`, `music-evaluate`, and `music-build-cache`.
Training uses `configs/training/exp22.json`; cache construction uses the retained
Exp21 recipe. Training requires native CUDA BF16, dataset ZIPs, the expanded
training cache and frozen validation inputs. Local dataset paths can be supplied
through CLI overrides. See `python -m music_separation.data.build_cache --help`.

New training runs go to `outputs/training/exp22_seed909/`; evaluation reports go
to `outputs/evaluation/exp22/`. The preserved release run is kept separately.
Historical optimizer checkpoints carry the old provenance identity; the migration
does not bypass resume identity checks.

## Tests

```powershell
.venv/Scripts/python.exe -m pytest -q
```

Default collection runs only `tests/`, against the current package. It does not
collect archived U-Net tests or every historical experiment. CUDA-only checks
skip on CPU machines; the full-size Transformer evaluation tests can take several
minutes on CPU.

## Release results and history

On the retained 50-song MUSDB18-HQ test report, Exp22 dense inference achieves
6.9504 dB median vocal cSDR and 12.9133 dB instrumental cSDR. Median absolute vocal
bleed is 0.08946 versus Exp21's 0.15508 (42.3% lower), while median vocal cSDR is
about 0.05 dB lower than Exp21. Thus Exp22 is the current bleed-focused release,
not an improvement on every individual metric.

- [Full benchmark](experiments/exp22_capacity_bleed_fix/results/MUSDB18HQ_TEST_REPORT.md)
- [Training progression](experiments/exp22_capacity_bleed_fix/runs/exp22_seed909/EXP22_PROGRESS.md)
- [Original release description and limitations](experiments/exp22_capacity_bleed_fix/RELEASE_README.md)
- [Source origins](docs/SOURCE_ORIGINS.json) and [migration notes](docs/MIGRATION.md)

These are retained experimental results; reorganizing the package does not
constitute a new training run or benchmark.
