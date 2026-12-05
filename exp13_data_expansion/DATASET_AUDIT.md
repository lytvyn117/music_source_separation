# Exp13 dataset audit

Audit date 2026-11-16. Decision deadline 2026-11-23. The recording UUID is the unit of accounting. [Recording ledger](RECOVERABLE_RECORDINGS.csv)

## Recording inventory

| Active disposition | Recordings | Artist groups |
| --- | ---: | ---: |
| Strict Exp10 training | 60 | 26 |
| Frozen scored development | 16 | 7 |
| Assigned development, excluded from scoring | 4 | 3 |
| Development artist reserve | 16 | 4 |
| Excluded outside the protected group | 144 | — |
| **Total** | **240** | **42** |

The 20 assigned development songs and 16 reserves form a single protected set of 36 recordings across eight artist groups. The group counts in the table overlap within that protected set. The local manifest has 47 artist strings and 42 normalized groups. The frozen grouping merges whitespace and case variants and groups the Strugzy featured credit with Strugzy. All recordings of the eight protected groups are accounted for. The scoring panel and its sample addresses remain the archived 16-song panel. [Archive manifest](../exp10_scratch/preserved_exp09/manifest.json) · [Active split](../exp10_scratch/preserved_exp09/split_external_final.json) · [Frozen development panel](../exp10_scratch/preserved_exp09/dev_eval_20261114/frozen_panel.json) · [Exp10 runtime roster](../exp10_scratch/roster.json)

I joined the archive manifest, both split files, the full archived training-artist PCM scan, and the runtime rosters by UUID. Reapplying the scan's per-record rules to its measured fields and grouping the multiset of decoded source hashes reproduced every primary status for the 204 records outside the protected group, including all 60 strict records. The current ZIP contained exactly the 2,585 declared WAV entries by path, size and declared CRC. All 240 `data.json` payloads matched their archived SHA-256. These directory checks cover all recordings. CRC verification on decoded WAV payloads this turn was scoped to the 12 allowlisted Firefly WAVs. [Classification source](../exp10_scratch/preserved_exp09/eligibility.py) · [Full PCM evidence](../exp10_scratch/preserved_exp09/eligibility_complete.json) · [Strict allowlist](../exp10_scratch/preserved_exp09/training_eligibility.json)

## Why the 144 recordings were excluded

The ledger gives every UUID's primary reason and secondary evidence, including labeled bleed or unknown bleed by track, BWF conflicts, durations, active-tail counts, known duplicate UUIDs or repeated source IDs, split roles, and review requirements. The earlier 82 metadata-clean songs independently resolve to 60 strict, seven quiet-tail technical passes, ten active-tail cases and five conflicting-start cases. Other rows can have multiple issues. In particular, 112 of the 204 training-side recordings had a positive bleed flag even though bleed is the primary reason for 79. [Recording ledger](RECOVERABLE_RECORDINGS.csv)

| Primary reason | Count | Type | Prospects under the existing split |
| --- | ---: | --- | --- |
| Reported source bleed | 79 | Technical | Obtain clean exports or adjudicate each flagged source against its intended target. Bleed can put vocals into instrumental labels or accompaniment into vocal labels. |
| Active samples beyond the common span | 25 | Technical | Obtain complete aligned stems or verify source coverage before defining a reference. Trimming can discard valid signal, and padding can mislabel missing signal as silence. |
| Quiet unequal-length tail with reported bleed | 13 | Technical | Common-span cropping addresses the tail. The flagged sources still need review. |
| Unknown bleed | 11 | Technical | Resolve provenance or examine the sources before treating them as clean targets. |
| Quiet unequal-length tail, no additional technical flag | 7 | Technical and protocol | Verified common-span recovery, pending the admission conditions below. |
| Conflicting BWF starts | 5 | Technical | Obtain aligned native exports or verify the timing and resulting source coverage. An assumed common start can produce invalid targets. |
| Exact duplicate recordings | 2 | Technical and protocol | Firefly's *The Long Way* and *Up Close And Personal* share all 13 decoded source hashes. Keep both excluded pending selection of a canonical record and bleed review. |
| Repeated stems within one recording | 1 | Technical | *The Black Dog* repeats two pairs of vocal stems. Use master-session evidence to choose the intended copies and reassess bleed. |
| Ambiguous vocal taxonomy | 1 | Technical | Rivum's *Never Gonna Stop* has an `other_(vocoder,_beatboxing_etc)` source in vocals. Verify its intended routing. |
| **Total** | **144** | | |

All 36 active protected recordings are protocol-ineligible for training, even if technically repaired. Four also have explicit reference exclusions. Andy Bennett's *End Of The Affair* has conflicting starts and active unequal tails, ProRata's *Broken* has conflicting starts, and Andy Bennett's *Let You Down Again* and Drawing Hands' *Love You And Leave You* have active unequal tails. Sunny Side Up's reserve recording *Nine In A Bed* has no vocal target in its metadata. [Frozen panel and exclusions](../exp10_scratch/preserved_exp09/dev_eval_20261114/frozen_panel.json)

## Seven common-span candidates

The archived full PCM scan and common-span loader records agree for all seven candidates. All 73 declared source WAVs are accounted for and both target groups are present. Each is 44.1 kHz stereo PCM24 with all BWF starts at sample 158,760,000. The shared reference starts at native sample zero relative to that common origin and ends at the shortest source. All discarded source samples have absolute PCM24 value below 84, near −100 dBFS. The saved beginning, middle and late windows match the direct source sum with zero peak residual. All source PCM rail counts and shared-span over-full-scale mixture counts are zero. The mixture peaks in the table use the shared span. Alignment rests on BWF and available export evidence. Reconstruction checks verify arithmetic against the sources, and there is no independent mix reference to verify acoustic alignment. Full stem identities and individual durations are in the ledger. [Archived common-span checks](../../music_source_separation_exp09_scratch/tail_recovery.json) · [Recording ledger](RECOVERABLE_RECORDINGS.csv)

| Artist | Recording | Vocal / other WAVs | Native source duration range, s | Aligned duration, s | Maximum trim, ms | Mixture peak | Retired split role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Firefly | Best Of Times | 2 / 10 | 253.235–254.119 | 253.235 | 883.900 | 0.775 | Train |
| FNDEF | Lifes Changes | 2 / 17 | 206.000–206.538 | 206.000 | 538.481 | 0.581 | Development |
| Juniper | God Knows | 2 / 8 | 288.000–288.299 | 288.000 | 298.957 | 0.765 | Artist reserve |
| Ritual Slaughter | Dragons | 2 / 6 | 208.000–208.051 | 208.000 | 50.794 | 0.632 | Test |
| Ritual Slaughter | Stand Up | 1 / 6 | 366.000–367.061 | 366.000 | 1,061.043 | 0.632 | Artist reserve |
| Sour Cherry | Snow Queen | 1 / 8 | 293.000–294.243 | 293.000 | 1,243.265 | 0.611 | Test |
| The Tainted | Sleep is Easier | 2 / 6 | 170.000–170.899 | 170.000 | 898.866 | 0.340 | Test |

The audit reopened only *Best Of Times* among the seven, following the earlier precaution for retired protected roles. The CRC-checked live decode reproduced its PCM hashes, formats, timestamps, frame counts, tails, rails and RMS. The read-only loading probe reproduced first, interior and last four-second crops and rejected out-of-bounds reads. It staged one centered and one final probe in addition to the initial crop, with exact FP32 additivity for all three. The six other ZIP payloads use archived measurements. The retired proposal already overlaps with the actual baseline by 15 test UUIDs and 14 test artist groups and cannot serve as an independent final panel. [Prior expansion audit](../exp10_scratch/exp11_audit/REPORT.md) · [Retired split](../exp10_scratch/preserved_exp09/split_internal_20_24.json)

## Duplicates, artist leakage and data-use terms

- The 60 strict songs and seven candidates have no UUID or normalized artist-group intersection with the 20 assigned development songs or 16 reserves. The seven have zero exact decoded source hash matches against training, one another or the archived 20 development songs. Size/CRC and normalized-title checks found zero matches for the seven against all these rosters, including the reserves. One separate title match, Firefly's excluded *Home* and Ben James's training song *Home*, had three archived waveform correlations below 0.063. [Full PCM evidence](../exp10_scratch/preserved_exp09/eligibility_complete.json) · [Recording ledger](RECOVERABLE_RECORDINGS.csv)
- The archived acoustic screen covered the 204 training-side records and supplied no near-duplicate candidate match. The earlier cross-development acoustic screen covered the strict 60. This audit added a live comparison of *Best Of Times* against the 16 hash-verified scored-development caches. It used three 12-second mono probes per recording, allowed lag and gain, and found zero pairs at the existing criterion of two probes with absolute correlation at least 0.70. The largest probe correlation was 0.0695. The other six remain acoustically unverified against development. Active reserves have directory and metadata comparison only. Alternate versions, reused isolated sources and incomplete artist credits remain possible. [Acoustic screen implementation](../exp10_scratch/preserved_exp09/eligibility.py) · [Frozen panel](../exp10_scratch/preserved_exp09/dev_eval_20261114/frozen_panel.json)
- The seven have no exact normalized artist or title matches to the local MUSDB18 metadata inventory. This does not establish independence from an external final panel. Its recording, artist and contributor identities and approved fingerprints are absent from the active binding. No final-holdout WAVs, external final audio, official MUSDB18 test audio, or raw development WAVs were opened. The only development audio used was the existing admitted reference cache. [Prior production access rules](../exp10_scratch/README.md) · [Active split](../exp10_scratch/preserved_exp09/split_external_final.json)
- Music AI offers MoisesDB for noncommercial research under CC BY-NC-SA 4.0. Keep artist and source attribution, UUIDs, license notices and trim provenance. ShareAlike applies when sharing licensed adaptations under the terms. The local acquisition acceptance record remains unavailable. Confirm any additional accepted conditions and the intended use before admission. The audit provides no clearance for commercial use or release of weights or derived audio. [Music AI research terms](https://music.ai/research/#datasets) · [MoisesDB licensing](https://github.com/moises-ai/moises-db#licensing) · [CC BY-NC-SA legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)

## Evidence and reproducibility

The reviewed Exp10 archive manifest, active split, eligibility ledger and shard plan match the hashes in the bound configuration. All 15 Exp10 run-file hashes matched. Two further source values used here are the full PCM scan SHA-256 `6c8b3be08554fa8e4d98be9ed61e2085091a50f78fe4bf2c7fefa08f9622318c` and the sibling scratch workspace's common-span results SHA-256 `491341cfb0cd696b7b150eef7c362da5176e93d77d7bf2d475227b448ca01abf`. Both match the prior expansion audit's source hashes. The live ZIP verification covered directory signatures, metadata and the scoped payload read. It did not recompute the whole-archive hash. Reproduce the row decisions by joining these same sources on UUID, recomputing classification and duplicate matches, and overlaying the active protected roles first. [Bound training configuration](../exp10_scratch/config.json) · [Run manifest](../exp10_scratch/runs/exp10_seed909/run.json) · [Prior audit with source hashes](../exp10_scratch/exp11_audit/audit.json)

