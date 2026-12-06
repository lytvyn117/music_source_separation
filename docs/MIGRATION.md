# Exp22 package migration — 2026-12-06

The imported release at `72a11e8` restored the old U-Net `src/` alongside the new
Exp22 experiment. The working package is now `src/music_separation`, following
the structure introduced in the earlier `19e58a7` reorganization.

## Current model and source selection

The released model is **SeparatorExp22**, a 31,716,740-parameter stereo
band-split axial Transformer. The local EMA checkpoint is step 36,000.
Exp22 supplies the architecture, objective, augmentation, trainer, inference,
and evaluator. It is not a self-contained experiment directory: the original
code imports shared machinery from Exp10 and Exp21 through `sys.path`.

| Origin | Active destination | Reason retained |
|---|---|---|
| Exp22 `model_exp22.py` | `models/bs_roformer.py` | Released 31.7M model |
| Exp22 `infer.py` | `inference/separate.py` | Current CLI and Python inference |
| Exp22 `loss_exp22.py`, `train_exp22.py` | `training/losses.py`, `training/trainer.py` | Bleed objective and 36k training recipe |
| Exp22 `data_exp22.py` | `data/augmentation.py` | Current SNR/timbre augmentation |
| Exp22 `eval_musdb_exp22.py` | `evaluation/evaluator.py` | Current benchmark metrics and overlap/TTA modes |
| Exp21 `data_exp21.py`, `build_cache_exp21.py` | `data/cache.py`, `data/build_cache.py` | Expanded cache, sampling, cache construction |
| Exp10 checkpoint/data/selection/validation | `training/`, `data/roster.py`, `evaluation/validation.py` | Frozen roster, EMA, resume, validation protocol |
| Exp10 `exp09_core` loader/metrics/chunking | `data/loader.py`, `evaluation/metrics.py`, `audio/overlap_add.py` | Shared numerical and audio functions |
| Exp10 `exp09_core/scratch_model.py` | `models/common.py` | Only spectral constants, RoPE and seeding; no old model |
| Exp10 `exp09_core/scratch_train.py` | `training/reproducibility.py` | Only `model_digest` |

Destinations above are relative to `src/music_separation/`. Exact source hashes
and extracted symbols are recorded in [SOURCE_ORIGINS.json](SOURCE_ORIGINS.json).
Exp18/18b/20 model implementations and Exp19/20 data loaders are historical;
they are not imported by the active package.

## Where existing files went

- Root `exp10_*` through `exp22_*` directories moved together to `experiments/`.
  Their original code, configs, reports, checkpoints and run logs are preserved.
  Use the package entry points for current work; experiment scripts are research
  snapshots and can retain historical paths and machine-specific assumptions.
- The restored U-Net `src/`, its `tests/`, `config.py`, root `test_separation.py`
  and obsolete `PLAN.md` moved to `archive/imported_legacy_20261206/`.
- The pre-existing `archive/research_snapshot/` was left in place.
- Root `tests/` now exercises the package, using the Exp22 tests and migration
  regressions. Default pytest discovery excludes experimental and archived tests.
- Active training settings are in `configs/training/exp22.json`. The original
  `experiments/exp22_capacity_bleed_fix/config_exp22.json` remains the release record.
- Dataset, output, report and model directories outside those moves stay in place.
  The pre-existing inaccessible/missing `outputs/demo_10s*` entries were not changed.

Follow-up output cleanup: Exp22 `listen_test/` moved to
`outputs/exp22/listen_test/`. Historical `outputs/logs`, `test_results`,
`validation_audio_exp01`, `validation_audio_exp02`, `separated_tracks` and
`spectrograms` moved to `archive/imported_legacy_20261206/outputs/`.
File hashes were checked before and after the moves. The original release README
is preserved verbatim and therefore still describes the former listening paths.

## Paths, training and compatibility

`python infer.py` keeps its existing arguments. It now imports the package
explicitly, fixing the previous root `infer` self-import collision. `train.py`
and `evaluate.py` are checkout entry points; installed commands are documented
in the README. The package does not modify `sys.path` or import experiment code.
CLI entry points configure UTF-8 output on Windows so paths containing characters
such as the `ä` in this checkout also work when output is redirected.

The released checkpoint stays at
`experiments/exp22_capacity_bleed_fix/runs/exp22_seed909/best_ema.pt`.
Git LFS rules follow its new path. FP16 fallback stays supported.

New training runs default to `outputs/training/exp22_seed909/`; new benchmark
reports default to `outputs/evaluation/exp22/`. Released evidence is not used as
a default output location. Training provenance hashes the active package.
Since code paths and provenance changed, an old optimizer/resume state is not
silently treated as a new run. The original training snapshots remain available
for exact historical reproduction. Loading the released EMA for inference is
unchanged.

Training still reads frozen Exp10 rosters/configuration and Exp10/Exp21 reference
histories from `experiments/`. Cache construction uses the Exp21 recipe. These
are data/provenance inputs, not Python code dependencies. Dataset ZIPs and caches
are local external inputs; use CLI path overrides for this machine. Full training
still requires CUDA with native BF16 support.

## Verification

Before extraction, the original code loaded the actual step-36,000 checkpoint
and separated a deterministic short stereo input. After extraction, parameter
keys matched and both outputs were bit-for-bit equal (maximum absolute error
`0.0`). Seed-909 initialization retained SHA-256
`aae29706efc0ea7d6adc7eec941b920571fab048b2ae0656302e585316200402`.

Package tests cover architecture/init, loss, sampling, scheduler, checkpoint
loading, audio resampling, non-ASCII paths, CLI, overlap-add, metrics and archive
guards. On this machine, the Exp22 suite passed 11 tests and skipped 2 CUDA/BF16
checks; all 4 additional package/import/path regression tests passed (15 passed,
2 skipped in total). The dependency check and diff whitespace check also passed.
All 474 previously tracked files covered by the moves exist at their destinations.
GPU gradient/resume checks are skipped when CUDA BF16 is unavailable.
This migration does not retrain the model or rerun the full MUSDB benchmark.
