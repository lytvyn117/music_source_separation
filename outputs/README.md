# Separation outputs

## Saved Exp22 examples

- [cream_Master_36k](exp22/listen_test/cream_Master_36k/): latest labeled checkpoint,
  approximately 18 seconds each of `vocals.wav` and `instrumental.wav`.
- `exp22/listen_test/*_28k/`: intermediate Exp22 examples (APT, Henny_plus,
  Hope_of_Deliverance, you_cant_die_young, cream_Master).
- `exp22/listen_test/cream_Master_16k/`: earlier checkpoint for comparison.

Step labels are preserved from the original directories. These files were moved
without changing their contents from `experiments/exp22_capacity_bleed_fix/listen_test/`.

New `infer.py` runs default to `outputs/exp22_infer/`; `--output` overrides that path.
The saved examples above are kept separately from new runs.

Historical baseline audio, validation samples and logs are preserved under
`archive/imported_legacy_20261206/outputs/`.
The [Exp22 benchmark report](../experiments/exp22_capacity_bleed_fix/results/MUSDB18HQ_TEST_REPORT.md)
remains with the original experiment evidence.
