# Exp09 zero-shot preparation and decision

**Status** Blocked before music evaluation. The official Sony checkpoint is verified and passed a synthetic Windows/CUDA compatibility probe. The benchmark still needs authorized MedleyDB audio and sufficient checkpoint-specific provenance. Exp04 and the fixed Exp04 + Exp08 hybrid remain as frozen in the approved plan.

## Sony variant 1

| Item | Verified finding |
| --- | --- |
| Release | SonyResearch `mimo-audio-separation` v1.0.0, release ID 372963952, asset ID 520704849. Tag commit `cfeee6b4758eb9e4e84007808cbae91c2e45e240` |
| Official archive | `bsroformer_small.zip`, 45,139,393 bytes, SHA-256 `1308be27073d6a0c667a6a480348e0b33c9f6720d352deb0a096c79ea6d33abd`. Local bytes matched GitHub's published digest and size |
| Model bytes | `backbone_model.pth` SHA-256 `e7a705d67408f177e470b390802bd38dab9936335096ffc73eb517665e3da3ae`. Bundled `config.yaml` SHA-256 `29e7e5f5d4b191846edd61a0a962e7414483809f92702a777e18ae7f828bf9c5`. Strict load with `weights_only=True` passed |
| Architecture | SISO BS-RoFormer. 12,126,676 unique parameter elements, of which 12,126,652 are trainable in the instantiated graph. 62 frequency bands, four time/frequency block pairs with one Transformer layer per axis, width 192, eight heads of width 24. A single depth-two complex vocal mask estimator has 2× hidden expansion and tanh on mask components. The wrapper derives accompaniment by subtraction. No refinement loop |
| Audio | Stereo at 44,100 Hz, 176,400 samples per chunk. The upstream backbone uses a 2,048-point Hann STFT and 512-sample hop. The upstream SISO wrapper peak-normalizes each chunk across both channels and restores its scale. Use 50% linear crossfade, batch 1 and FP32 as specified by the approved local plan. The archive records BF16 for the upstream trainer. No output-level normalization |
| Code usage | The tagged code carries an MIT software license and retains the upstream BS-RoFormer MIT notice |
| Weight usage | Sony publicly supplies the checkpoint and documents downloading and using it for inference. The release asset contains only a config and a state dictionary. No separate weight license or broader permission for redistribution, adaptation or deployment was found. The code's MIT license supplies no verified terms for the weight file |
| Training and selection | Sony reports that the released models were trained on the official MUSDB18-HQ train split. For variant 1 it lists 1,000,000 steps at batch size 96. The tagged four-second configuration has one dataset module and a caller-supplied root. There is no validation block in that template, and the trainer optionally accepts a validation dataset. The released config omits the resolved dataset root, recording roster, selection log and original checkpoint step. Official test scoring is documented. Whether it influenced selection of this asset is unresolved. The project’s 15 MUSDB development recordings are presumed exposed to Sony through the declared training scope |

Sony reports 9.64 dB vocal and 16.80 dB accompaniment SDR with museval on the official MUSDB18-HQ test split. Those are published reference values on a different data and scoring protocol. They cannot populate the Exp09 results table.

Sources [GitHub release](https://github.com/SonyResearch/mimo-audio-separation/releases/tag/v1.0.0), [release API and asset digest](https://api.github.com/repos/SonyResearch/mimo-audio-separation/releases/tags/v1.0.0), [checkpoint table and usage example](https://github.com/SonyResearch/mimo-audio-separation#-pretrained-checkpoints), [Sony paper](https://arxiv.org/html/2609.07226v1), [tagged training data config](https://github.com/SonyResearch/mimo-audio-separation/blob/cfeee6b4758eb9e4e84007808cbae91c2e45e240/configs/data/musdb18_src-2_sec-4.yaml), [tagged software license](https://github.com/SonyResearch/mimo-audio-separation/blob/cfeee6b4758eb9e4e84007808cbae91c2e45e240/LICENSE).

## Windows compatibility

Windows Python 3.13.5 and PyTorch 2.7.1+cu128 recognized the RTX 3080 Ti (12,288 MiB). The release pins FlashAttention in its model config. The installed Windows PyTorch build reports FlashAttention unavailable and the native path raised `No available kernel`. The probe used the unchanged upstream SISO and backbone code with PyTorch’s memory-efficient scaled-dot-product attention backend instead. This is a runtime compatibility choice for the probe. Model weights, model dimensions, masks and inference hyperparameters stayed fixed.

The pinned model produced finite, exact-length stereo output on silence, a short input, and an irregular tail. Repeated outputs matched bit-for-bit. The short fixture's vocal output matched the direct upstream SISO inference path sample-for-sample with the Windows backend. Its maximum FP32 difference against PyTorch’s math attention backend was 1.49e−7. Peak mixture residual across cases was 2.98e−8.

The 220,517-sample synthetic fixture took 0.140 s after warm-up, with about 0.435 GiB peak allocated and 0.572 GiB peak reserved across the synthetic cases. These values establish short-input compatibility. Music throughput and full-track memory use remain unmeasured. Reproduce from the repository root with `./.venv/Scripts/python.exe -B reports/exp09_zero_shot_preparation/windows_probe.py`. The probe pins the downloaded code, model and five local dependency wheels by hash. The project virtual environment and production inference were untouched.

Evidence [probe script](windows_probe.py) and [measured results](windows_probe.json).

## MedleyDB 2.0 eligibility

The unauthenticated Zenodo API file listing returned HTTP 403. No authorized MedleyDB copy was found in the checked project data, downloads or user document locations. MedleyDB’s provider offers access for noncommercial research under CC BY-NC-SA 4.0 and asks researchers to obtain consent before republishing audio.

The [metadata shortlist](medleydb_candidates.json) records 17 tracks from 16 artists with separate vocal and accompaniment labels and no annotated bleed. Normalized artist/title comparisons returned zero matches against the project's 85 training, 15 development, and 50 official test titles. This is a metadata result. Audio-level duplicate and alternate-take checks, stem reconstruction, per-audio hashes, sample alignment and final assignment are pending. No panel has been frozen. Both Midnight Blue tracks must remain in one artist group.

The latest instruction makes MedleyDB 2.0 the preferred source for the Exp09 development comparison. The plan's 20-song development target and 24-song final target cannot both be supplied by the current 17-song shortlist. After access, the available eligible pool and source coverage determine whether the MedleyDB development panel can support a decision, and whether more authorized recordings are needed for the artist-disjoint sealed final panel. The original plan's 14-song minimum applies to the earlier two-system hybrid study. The final panel stays unscored.

Sources [MedleyDB 2.0 access request](https://zenodo.org/records/1715175) and [provider terms](https://medleydb.weebly.com/downloads.html).

## Benchmark and decision

No authorized music was scored, so SDR, SI-SDR, bleed, vocal retention, stereo and artifact comparisons, per-track wins and regressions, paired confidence intervals, and matched full-song time/VRAM are pending. No randomized Exp09 listening audio was generated. The synthetic figures above apply only to Sony's compatibility probe.

The approved development gate remains a paired median vocal SDR gain of at least 0.50 dB over the hybrid, an instrumental SDR loss of at most 0.10 dB, an increase of at most 0.5 percentage points in median absolute vocal bleed, and passing signal and stereo guardrails. The three comparison arms are Exp04, the unchanged 50/50 hybrid, and the pinned Sony variant. The gate is untested and adaptation is unjustified on current evidence. It is a data and provenance blocker, with model quality still unknown.

The next inputs are an authorized copy of the MedleyDB 2.0 audio and checkpoint-specific confirmation of the training/validation roster and release selection procedure, tied to the verified asset. Clarify Sony's pretrained-weight terms before any proposed adaptation or redistribution. No training, checkpoint edits, production changes or final-panel evaluation took place. The two frozen checkpoints, all 15 source and review entries and the 84 archived blind-review WAV hashes matched the freeze manifest.

Plan [Independent evaluation and Exp09](../../docs/superpowers/plans/2026-11-13-independent-evaluation-and-exp09.md).

