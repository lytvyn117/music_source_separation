# Exp11 MoisesDB expansion audit

**0 additional songs meet the unchanged Exp09/Exp10 eligibility rules. Seven songs pass technical checks for a possible Exp11 common-span policy**, adding 29.74 minutes over six artists. Sour Cherry and The Tainted are new artist groups for the active roster. The seven still require recording-level clearance across splits before admission.

## Inventory under the active external-final protocol

| Disposition | Songs | Evidence |
| --- | ---: | --- |
| Existing strict training | 60 | Frozen Exp09 allowlist |
| Protected | 36 | 20 assigned to development, including four excluded from scoring, and 16 artist reserves |
| Technical pass with common-span cropping | 7 | Equal native starts and below-threshold discarded tails with no other recorded stem or metadata issue |
| Manual review | 129 | 79 reported bleed, 11 unknown bleed, 25 active tails, 13 below-threshold tails with reported bleed, and one vocal taxonomy issue |
| Exclude | 8 | Five conflicting timestamps, two duplicate recordings, and one duplicate-stem case |
| **Total** | **240** | The external final cohort sits outside this MoisesDB split |

The [per-record audit](audit.json) compares the full prior PCM audit with the frozen active and alternative split records. For each technical pass, all source tracks have consistent Broadcast WAV starts, no source rails or reported or unknown bleed, and present vocal and instrumental signals. Prior independent common-span loader checks reproduced the direct source sum exactly on their test windows. The common span preserves native sample zero, native source gains, and the length shared by every source. Discarded samples all fell below roughly −100 dBFS per source, with the threshold specified as absolute PCM24 values below 84. The longest trim is 1.243 seconds.

| Artist | Song | Longest trim | Role in the unused internal proposal |
| --- | --- | ---: | --- |
| Ritual Slaughter | Dragons | 51 ms | Test |
| Sour Cherry | Snow Queen | 1,243 ms | Test |
| Firefly | Best Of Times | 884 ms | Train |
| Ritual Slaughter | Stand Up | 1,061 ms | Artist reserve |
| The Tainted | Sleep is Easier | 899 ms | Test |
| Juniper | God Knows | 299 ms | Artist reserve |
| FNDEF | Lifes Changes | 538 ms | Development |

The current ZIP central directory matched the expected file sizes and CRC declarations for all 1,638 WAV members of the 144 remaining training-artist songs. For the single technical candidate outside both proposals' protected lists, a fresh read of all 12 ZIP WAV members matched the existing CRC, decoded PCM hashes, timestamps, lengths, tails, rails, and RMS evidence. The other six use the previously saved full PCM and common-span checks. No development, reserve, or final audio was read during this audit. The internal split was a proposal and is retired for independent evaluation because Exp09 already exposed many of its test recordings.

## Identity and rights

- Candidate source PCM hashes have zero exact matches against the 60 training songs or archived fingerprints from all 20 designated development songs. Candidate WAV size/CRC signatures and normalized titles had zero matches in that training roster, the 20 development songs, and their 16 artist reserves. Candidate normalized artists are disjoint from the active protected groups and the archived MUSDB18 artist roster.
- The earlier acoustic screening covered candidates against the other active training-artist recordings. The development acoustic screen covered the strict 60 training songs and 100 MUSDB18 official-train recordings. Alternate versions of the new candidates against development and the sealed final panel remain unverified. Available credit strings provide incomplete alias coverage. The Exp09 binding files identify an external final protocol and do not provide a final roster to clear.
- Music AI offers MoisesDB for noncommercial research and lists CC BY-NC-SA 4.0. The original acquisition acceptance record remains unavailable in this audit. Keep source attribution with any later expansion. [Music AI research terms](https://music.ai/research/#datasets) · [MoisesDB license](https://github.com/moises-ai/moises-db#licensing)

The regenerated output includes SHA-256 for its source evidence. The four data hashes match the Exp09 launch binding. Hash checks before and after the audit matched.

## Reproduce

Run from `C:\Users\pasha\music_source_separation`. Omit `--archive` for a check using the recorded evidence alone.

```powershell
& .\.venv\Scripts\python.exe -B -u .\exp10_scratch\exp11_audit\audit_exp11.py `
  --exp09 'C:\Users\pasha\music_source_separation_exp09_scratch' `
  --archive 'C:\Users\pasha\Downloads\moisesdb.zip' `
  --output .\exp10_scratch\exp11_audit\audit.json
```
