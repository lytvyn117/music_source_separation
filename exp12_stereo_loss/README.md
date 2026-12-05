# Exp12 stereo-loss pilot

Prepared for authorization. The [diagnostics](EXP12_DIAGNOSTICS.md), [loss decision](EXP12_LOSS_DECISION.md) and [pilot design](EXP12_DESIGN.md) record the evidence, implementation and decision criteria. The launch path initializes from seed 909. It stops at the committed update-6,000 boundary on Exp10's 24,000-update schedule.

## Directory

- `train_exp12.py` runs or resumes the pilot after explicit authorization.
- `evaluate_pilot.py` checks the committed step-6,000 Raw and EMA records, verifies crop parity and reports paired song, artist and artist-macro results against Exp10. It uses the original inference results saved by the trainer. The paired vocal SI-SDR is unavailable.
- `config.json`, `roster.json`, `data.py`, `checkpoint.py`, `selection.py`, `validation.py` and `exp09_core/` hold the local training and evaluation implementation. The existing MoisesDB ZIP and the hash-verified Exp10 development reference cache are read-only inputs. Pilot outputs belong in this directory's `runs/`.
- `diagnose_exp10.py` and `diagnostic_results.json` contain the frozen-checkpoint probe and per-song and per-batch evidence.
- `tests/test_exp12.py` covers the Side loss, fixed sampler, deterministic resume, split isolation, matched evaluator and CUDA BF16 forward/backward.

## Verification

Run from the project root.

```powershell
Set-Location 'C:\Users\pasha\music_source_separation\exp12_stereo_loss'
& '..\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
```

The resume test uses a synthetic one-parameter fixture. The CUDA test exercises the full separator on four four-second synthetic examples with gradients and without optimizer steps. It skips if native CUDA BF16 is unavailable.

To repeat the read-only diagnostic, run from the project root with a **new** JSON output path. It uses the Exp10 step-24,000 alias and stages only approved training crops into temporary storage.

```powershell
Set-Location 'C:\Users\pasha\music_source_separation'
& '.\.venv\Scripts\python.exe' -B -u .\exp12_stereo_loss\diagnose_exp10.py .\exp12_stereo_loss\diagnostic_replay.json
```

## Commands after authorization

Run from the Exp12 directory. Use a new run directory for the initial start. Resume uses the same directory and the latest committed numbered boundary. Evaluation reads the verified step-6,000 alias and committed history, without additional audio inference.

```powershell
Set-Location 'C:\Users\pasha\music_source_separation\exp12_stereo_loss'
& '..\.venv\Scripts\python.exe' -B -u .\train_exp12.py --authorize-pilot --out .\runs\exp12_pilot_seed909

& '..\.venv\Scripts\python.exe' -B -u .\train_exp12.py --authorize-pilot --out .\runs\exp12_pilot_seed909 --resume

& '..\.venv\Scripts\python.exe' -B -u .\evaluate_pilot.py `
  --run .\runs\exp12_pilot_seed909 `
  --output .\runs\exp12_pilot_seed909\matched_step6000.json
```

