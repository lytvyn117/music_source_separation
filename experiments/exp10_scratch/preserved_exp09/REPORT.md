# Exp09 MoisesDB v0.1 data preparation

13 November 2026

**Decision.** The archive and bounded loader are ready for independent BS-RoFormer implementation and synthetic correctness checks. Keep real-data use within noncommercial research. Full scratch training and final evaluation remain pending split selection, recording-level eligibility checks and a sealed final panel.

## Archive and metadata

The [manifest](manifest.json) contains all 240 songs and all 2,585 individual WAV references, including source/stem IDs, track types, tri-state bleed annotations, available archive paths, ZIP CRC-32 and size. [Song table](songs.csv) is the flat view. [Integrity details](integrity.json) include the full local MUSDB18 roster and all 15 repeated WAV signature groups.

| Check | Result |
|---|---:|
| Archive size | 88,822,120,667 bytes (82.72 GiB) |
| Uncompressed member total | 148,948,560,641 bytes (138.72 GiB) |
| ZIP entries | 4,438 |
| JSONs read and ZIP CRC-checked | 240 |
| Distinct referenced WAVs present | 2,585 / 2,585 |
| Missing references, unreferenced WAVs, repeated reference paths | 0 each |
| ZIP WAV members streamed to EOF and CRC-checked in audio probe | 29 |
| Genres / raw artist strings / normalized artist groups | 12 / 47 / 42 |

The user-verified SHA-256 matches the publisher's reference, `4cde33ce416ac7c868cffcb60eb31f5c741ab7ae5601cbb9d99ed498b72c48c1`. The audit rechecked the directory and all JSONs. WAV payload CRC coverage is limited to the four-song probe. The ZIP remained at its original path and the original repository's Git status fingerprint matched before and after the work. Initial free space was 158.74 GiB, so a full raw expansion would leave about 20.0 GiB free before other costs. [Publisher archive checksum](https://github.com/moises-ai/moises-db#dataset-integrity).

### Recording and target risks

- **Likely duplicate recording.** Firefly's *The Long Way* and *Up Close And Personal* share all 13 WAV size/CRC-32 signatures with matching track roles. Both UUIDs are quarantined. This is strong central-directory evidence. Confirm decoded-content identity before retaining one entry. There were zero duplicate normalized artist/title pairs. A title-only match within MoisesDB, *Home* by Ben James and Firefly, requires fingerprinting to resolve recording identity.
- **Potential double counting.** Firefly's *The Black Dog* contains two within-song vocal WAV signature pairs, each with conflicting unknown/false bleed annotations. Quarantine the song pending adjudication. Twenty-three songs repeat a category block and 10 combine a full drum-kit track with additional drum tracks. These are review cues. The manifest preserves separate track IDs, so repeated categories do not overwrite tracks.
- **Missing vocals.** Sunny SIde Up's *Nine In A Bed* has no annotated vocal tracks and is ineligible for the two-target task. The remaining 239 songs have a labeled lead vocal and every song has instrumental tracks. Two unusual vocal labels cover vocoder or beatboxing and merit target review before admission.
- **Bleed.** 197 WAV tracks are marked true, 15 are unknown, and 2,373 are marked false. There are 118 songs with a true flag and 12 with an unknown flag, with overlap. 113 songs have only false flags before applying other filters. Instrumental bleed in a vocal track and vocal bleed in an instrumental track can each corrupt the paired targets. Flagged tracks remain visible. Review the whole song before admitting it, since dropping a track alone can alter the mixture. The publisher describes small recorded bleed as possible. [MoisesDB paper](https://archives.ismir.net/ismir2023/paper/000073.pdf).
- **MUSDB18 overlap.** Compared the local filenames for all 100 train and 50 test entries (108 normalized artist keys). There were zero normalized artist or artist/title matches and zero fuzzy artist candidates at a SequenceMatcher ratio of 0.80 or above. The title *Fire* occurs for Modified Freq and MUSDB18's Night Panther. Artist normalization handles case, spacing, punctuation, diacritics and the Strugzy featured credit. Alternate names, collaborations, relabeled recordings and re-encodes require recording-level fingerprints and credit review. The overlap check used filenames only. [Official MUSDB18 roster and source terms](https://github.com/sigsep/website/blob/master/content/datasets/assets/tracklist.csv).
- **Length risk.** 151 songs have multiple WAV member sizes. WAV container metadata alone can change file size, and the probe found both equal decoded lengths and a true mismatch among these songs. Duration and eligibility for unprobed audio remain provisional.

## Proposed artist-disjoint splits

Seed 909. Whole normalized artist groups were allocated together. Validation selects 20 songs from eight artists and spans five genres in each proposal. Holdout rows require clear metadata and no reported or unknown bleed. The internal test allocates 24 songs from 20 artists and spans four genres. Surplus songs by held-out artists stay out of training. The two files are alternative protocols. Choose one before development and retain its group assignments.

| Proposal | Clean training candidates | Training pending review | Potential training total | Validation | Final |
|---|---:|---:|---:|---|---|
| [MoisesDB development and external final](split_external_final.json) | 82 songs / 5.09 h / 30 artists | 119 / 7.48 h | 201 / 12.57 h / 34 artists | 20 songs / 8 artists / 1.07 h | Obtain 24+ songs from 20+ external artists |
| [Internal 20/24 alternative](split_internal_20_24.json) | 36 songs / 2.13 h / 10 artists | 85 / 5.31 h | 121 / 7.44 h / 14 artists | 20 / 8 / 1.18 h | 24 / 20 / 1.51 h |

Hours approximate unique recording runtime using the longest WAV member per song and the observed stereo 44.1 kHz PCM24 format. Container overhead is included in the proxy, and long or incompatible tails can reduce usable hours. The full archive proxy gives 14.42 h, close to the publisher's 14 h 24 min 46 s. Only 12.51 minutes of training audio were decoded here. [Publisher duration](https://music.ai/research/#datasets).

The internal test option costs 80 potential training songs, about 5.13 hours and 20 training artist groups. Firefly accounts for 57 of 201 potential external-final training songs versus 57 of 121 internal-split training songs. The internal split therefore has markedly less independent training material, even with the requested evaluation counts. The 20-song development set still has only eight artist groups, so model-selection uncertainty should be assessed at the artist level. The external option retains 11 genres in the clean pool and all 12 if flagged tracks are cleared. The internal clean pool has 10 genres.

**Recommendation.** Use the external-final proposal for scratch development. Reserve at least 24 full songs from at least 20 artists with written research permissions, artist and recording disjointness, aligned stems and documented exposure checks before final scoring. If comparing with historical systems, audit their fit and selection histories as well. The previous pretrained comparison called for a separate panel recorded after the pinned checkpoint release, and Sony reports MoisesDB evaluation for its model family. Use the internal proposal only as a scratch-only in-domain fallback if the external panel is unavailable. Fingerprint the candidates before freezing either split. No proposed holdout audio was opened, staged, listened to or scored. [Sony evaluation, §4.5](https://arxiv.org/html/2609.07226v1#S4.SS5).

## License and intended use

Music AI publishes MoisesDB for noncommercial research and identifies it as CC BY-NC-SA 4.0. The published terms support local scratch training and evaluation for that purpose, subject to any additional terms accepted during acquisition. No terms file was included in this ZIP, and the download confirmation or acceptance record was unavailable for review. Keep attribution, source links, track IDs and modification provenance. When sharing licensed material, retain the required notices and credit. When sharing adaptations covered by the license, apply the same or a compatible license. Commercial use, distribution of derived audio and any planned weight release need a separate rights review. Creative Commons' AI guidance explains when ShareAlike can apply to models or outputs and discusses the role of copyright permission. Use MUSDB18's track-specific restrictions separately if audio use is later proposed. [Music AI research terms](https://music.ai/research/#datasets), [dataset licensing](https://github.com/moises-ai/moises-db#licensing), [CC legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en), [CC guidance on AI training](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/), [SigSep dataset terms](https://sigsep.github.io/datasets/musdb.html).

## Bounded loader

[loader.py](loader.py) stages a chosen shard from the ZIP in archive order, one WAV at a time, and validates each member's manifest size and ZIP CRC. It validates native 44.1 kHz stereo format, checks BWF start timestamps where available, and rejects unequal frame counts by default. All approved vocal tracks go to the vocal sum, and all other approved tracks go to the instrumental sum. Accumulation uses float64 and the two references are stored in float32. Random crops read the same sample range for both references and construct the mixture as their sum. No per-source gain changes, time shifts, peak clipping, resampling, or duplication of mixture files. Keep these sums in float and use a common gain on mixture and both targets if a future downstream stage requires headroom.

The 4 GiB probe cap covers staged references plus the current source WAV, accumulator, new output, and a small file-header allowance. Payload is accounted before allocating. Temp state is removed at normal or exception exit. Budget is per shard. A future parallel loader should coordinate the total budget, use read-only readers per worker, and close all readers before rotating shards. Bounded round-robin shards can cover the eligible set without retaining all raw audio. For multiple epochs, persistent precomputed reference pairs could avoid repeated ZIP inflation. That mode was estimated here.

| Storage | Measured or estimated |
|---|---:|
| Four probed songs' individual WAVs, if retained | 1.45 GiB |
| Four staged reference pairs | 505.0 MiB measured |
| Peak reserved payload during probe | 0.81 GiB |
| One 4 GiB shard plus metadata | Under 4.01 GiB logical payload with this budget |
| External-final clean training pairs | ~12.04 GiB |
| External-final potential training pairs if all reviewed songs pass | ~29.73 GiB |
| Internal clean / potential training pairs | ~5.04 / 17.60 GiB |

Reference pairs cost 16 bytes per shared frame, or 0.706 MB/s at 44.1 kHz. The reference pairs were temporary, and the deliverables contain no audio. Persistent sizes are projections and exclude model checkpoints and filesystem overhead.

## Limited audio verification

All 29 WAVs were native **44,100 Hz, two channels, PCM24**. Each recording had one consistent Broadcast WAV start timestamp across its tracks. The loader uses the file's native sample zero and unchanged offsets. Matching timestamps support alignment, while the ZIP lacks an independent mastered mixture for comparison. The provider defines mixtures additively. Direct sums of every approved WAV at three independently read positions per song exactly matched the reconstructed mixture for all checked samples. Full waveforms were checked for peaks and nonfinite samples, and no source hit a PCM rail. Peak values are linear full-scale units. [Publisher recording and mixing method](https://archives.ismir.net/ismir2023/paper/000073.pdf).

| Clean training probe | WAVs | Shared frames | Vocals peak | Instrumental peak | Mixture peak | Result |
|---|---:|---:|---:|---:|---:|---|
| Firefly — Gloria's Swan Song | 2 | 6,438,600 | 0.30550 | 0.43652 | 0.73777 | Equal length |
| Centenary — Know Without Knowing | 7 | 8,027,781 | 0.36719 | 0.99099 | 1.04137 | Equal length, 2 mix samples above full scale |
| Rivum — Hating On Me | 13 | 9,807,410 | 0.31154 | 0.54546 | 0.63983 | Equal length |
| Modified Freq — Demise Of Bruno | 7 | 8,820,000 | 0.20130 | 0.61492 | 0.70515 | Strict rejection, explicit shared-span diagnostic |

The last song has one drum WAV with 27,360 extra frames (0.620 s). Its tail exceeds the activity threshold briefly past the shared endpoint, so trimming changes the full-song reference. Keep it out of the strict pool pending review. Float storage preserved both overs on the Centenary song. An integer export at unity gain would clip them.

### Real-data throughput

The [probe record](audio_probe.json) includes per-WAV frame counts, time references, levels, reconstruction checks and timings. The four tracks' reference pairs cover 750.43 seconds of audio. Instrumented staging took 19.43 seconds across the four successful loads, excluding the intentional strict rejection. A repeat with full waveform QC disabled took **10.78 s** for the four songs (**69.6 audio-seconds/s**, about **137 MiB/s** of uncompressed WAV input). On that repeat, ZIP-to-temporary-WAV time was about **6.12 s**. This is an archive-to-reference run with possible OS cache reuse.

Three single-process, warmed memory-mapped runs each loaded 384 random four-second stereo examples, including CPU copies and mixture addition. They delivered **743–752 windows/s**, **1.21–1.23 ms** median and **1.98–2.17 ms** p95 per window. The corresponding 2,000–2,023 MiB/s of reference reads reflects warm OS memory caching. Training batch assembly, worker contention, host-to-device transfer and GPU throughput remain unmeasured.

## Reproduce

From the Exp09 workspace, use Python 3.13 with NumPy and SoundFile. The measurements used the existing interpreter and dependencies read-only. All commands write inside the Exp09 workspace when run from there.

```powershell
$exp09Python = 'C:\Users\pasha\music_source_separation\.venv\Scripts\python.exe'
& $exp09Python -B audit.py 'C:\Users\pasha\Downloads\moisesdb.zip' 'C:\Users\pasha\music_source_separation\data\raw'
& $exp09Python -B -m unittest -v
& $exp09Python -B -u probe.py 'C:\Users\pasha\Downloads\moisesdb.zip'
```

To use the loader, open the source ZIP, select reviewed training UUIDs from the chosen split and pass their manifest rows to `Shard.stage`. Open `Shard.reader(uuid)` within the shard context and call its reader with a start frame and length. The return order is mixture, vocals, instrumental, with shape `[frames, 2]` for each float32 array. Holdout membership is enforced by the probe selection. Training integration should use the frozen split as its allowlist.

## Remaining work before training

1. Choose and freeze one split. Complete artist/credit and audio fingerprint review, adjudicate duplicate and bleed candidates, and confirm frame-count and start-time eligibility for the selected training songs.
2. Obtain and seal the external panel if using the recommended protocol. Validate the provider acceptance record and intended dissemination.
3. Implement the original [BS-RoFormer paper](https://arxiv.org/abs/2309.02612) architecture independently for stereo vocal and instrumental estimation. Start with deterministic synthetic shape, reconstruction and finite-output checks. Measure memory and input throughput before budgeting a scratch run. Initialize all parameters randomly and keep the model path free of pretrained checkpoints, distillation, teacher signals and weight transfer.

This preparation included metadata inspection and a training-only data-path probe. Model implementation, training and evaluation were outside the run.
