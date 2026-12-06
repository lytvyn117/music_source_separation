# Research experiments

These are preserved research snapshots and artifacts, moved from the repository
root on 2026-12-06. The active implementation is `src/music_separation/`.
Do not copy an old experiment's model into `src/` to run a released checkpoint.

- **Exp22** is the current release: 31.7M parameters, step-36,000 EMA checkpoint.
  See [release evidence](exp22_capacity_bleed_fix/RELEASE_README.md) and
  [benchmark](exp22_capacity_bleed_fix/results/MUSDB18HQ_TEST_REPORT.md).
- **Exp21** supplies the expanded training cache and comparison results.
- **Exp10** supplies frozen rosters, validation references and historical controls.
- Other experiments retain the architecture/data/loss progression and diagnostics.

The original scripts retain their research assumptions and historical paths.
For supported commands use the [root README](../README.md); see
[migration details](../docs/MIGRATION.md) for the code dependency map.

The release README is preserved verbatim, so its root-relative links and commands
describe the pre-migration layout.
