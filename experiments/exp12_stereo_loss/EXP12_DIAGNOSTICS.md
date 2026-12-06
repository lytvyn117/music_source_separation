# Exp12 diagnostics

## Dataset and baseline review

The active training/development split has no critical issue in the recorded audit that takes priority over this pilot. The 240-recording manifest accounts for 60 strict training songs from 26 artists (3.6164 hours), 20 development assignments, 16 artist reserves and 144 exclusions. Four of the 20 development assignments were dropped before scoring for BWF or active unequal-tail issues. The frozen panel has 16 songs across seven groups.

| Primary disposition of the 144 exclusions | Songs |
| --- | ---: |
| Reported stem bleed | 79 |
| Unknown bleed | 11 |
| Unequal duration with active tails | 25 |
| Unequal duration with quiet tails | 20 |
| Conflicting BWF starts | 5 |
| Duplicate recording | 2 |
| Duplicate source track | 1 |
| Vocal taxonomy review | 1 |

Thirteen of the 20 quiet-tail cases also had reported bleed. The other seven passed technical checks **under common-span cropping**. The BWF starts matched (158,760,000), the longest trim was 1.243 seconds, discarded PCM24 tails were below 84 counts (about −100 dBFS), and checked windows matched the direct sum of sources. Common-span cropping changes the strict reference policy and the audit lacks complete recording-level clearance across splits. **Zero exclusions are eligible under the frozen protocol.** No recordings were added.

Exp11 re-opened all 60 approved songs under strict loading, including archive CRC, stereo 44.1 kHz format, lengths, finite samples and compatible BWF starts. Its 1,044 baseline crops have exact FP32 reference additivity. There are no reported active train/development UUID, artist, exact PCM/size-CRC or screened acoustic matches. Track timestamps and the absence of flagged contamination cannot rule out unflagged acoustic bleed or an undocumented inter-stem offset. The retired internal split had 15 shared UUIDs and 14 shared artists with training and is unsuitable for independent testing. The sealed external cohort lacks a roster in the binding, so recording-level independence remains unverified. Its audio remained sealed. This limits external-test claims and does not affect the matched frozen development comparison.

Sources are the [baseline audit](../exp11_scratch/baseline_audit.json), [audio audit](../exp11_scratch/audio_audit.json), [eligibility manifest](../exp11_scratch/moisesdb_eligibility_manifest.json), [Exp11 report](../exp11_scratch/REPORT.md), and [common-span audit](../exp10_scratch/exp11_audit/REPORT.md).

The [Exp10 model](../exp10_scratch/exp09_core/scratch_model.py) uses 62 bands, width 256, eight attention heads, six time/band pairs, and 11,662,596 trainable parameters. Complex stereo masks have magnitude below two in exact arithmetic. The instrumental estimate is the mixture minus predicted vocals. Model analysis uses reflection padding and the loss uses constant padding. Final Exp10 Raw matches Exp09’s final model digest, and the Exp11 audit found parity across all 24,000 logged Raw crop addresses, terms and gradient norms. The [archived development history](../exp10_scratch/runs/exp10_seed909/validation_history.json) confirms final Raw/EMA vocal SDR 7.0884/7.0769 dB, instrumental SDR 13.5646/13.6123 dB, vocal Side SDR 1.7399/1.6511 dB, instrumental Side SDR 9.4907/9.4018 dB, and absolute vocal bleed 17.8318%/16.5456%. Neither arm qualified under the existing checkpoint-selection guardrails.

The [Exp11 pilot](../exp11_scratch/runs/exp11_pilot_seed909/matched_step6000.json) failed the matched update-6,000 check. Raw deltas in the same metric order were −0.0920, +0.3262, +0.3877, +0.3877 dB and +5.0218 pp. EMA deltas were −0.1203, −0.2553, −0.0739, −0.0739 dB and −0.3765 pp. This is negative evidence for 50% cross-song remixing.

## Exact Exp10 loss

Let x be mixture, v vocal target, y estimated vocals, e = y − v and i = x − v in the loss. Let Z(a) denote the per-example, per-channel, unnormalized onesided complex Hann STFT with FFT/window 2,048, hop 441 and centered constant padding. A four-second crop has 401 STFT frames and 1,025 frequency bins. Let r = sqrt(max(mean over channel and sample of x², 1e−8)) and z = sqrt(max(mean over channel, frequency and frame of |Z(x)|², 1e−8)). Both are per example. Define H(A) = log1p(|A|/z).

| Term | Exact definition, denominator and reduction | Weight | 24k log raw median | 24k log weighted median | First 6k weighted median |
| --- | --- | ---: | ---: | ---: | ---: |
| complex_mse | Mean of \|Z(y) − Z(v)\|² / z² over batch, channel, frequency, frame. Complex error includes phase and is shared with the complementary instrument up to rounding. | 1.00 | 0.039088 | 0.039088 | 0.062836 |
| logmag_l1 | Half the sum of mean absolute differences between H(Z(y)) and H(Z(v)), and between H(Z(x)−Z(y)) and H(Z(x)−Z(v)). Each mean is over batch, channel, frequency, frame. Uses the same z for each example in both stems. | 0.50 | 0.022657 | 0.011329 | 0.014961 |
| wave_l1 | Mean of \|e\| / r over batch, channel, sample. The complementary instrument has the same waveform error magnitude up to rounding. | 2.00 | 0.121099 | 0.242198 | 0.319932 |
| side_l1 | Mean of \|(eL − eR)/2\| / r over batch and sample. The complementary instrument has the opposite signed error. | 0.25 | 0.050408 | 0.012602 | 0.015393 |
| leakage | Use complete one-second frames. For each example and second, P = sum over channels and samples of (v−y)v divided by max(sum of v², 1e−8). Active when sum of v² > 0.005² × channels × 44,100. Sum active max(\|P\|−0.05, 0)² over batch and seconds and divide by max(active count, 1). | 0.25 | 0.034026 | 0.008507 | 0.024065 |

The median total loss was 0.318494 over 24,000 updates and 0.444748 over the first 6,000. Quantiles and final-1,000 values are in the JSON. The loss runs in FP32. Leakage is a gated, sign-symmetric projection penalty on complementary vocal error. Validation’s absolute bleed is the absolute value of the full-song projection, evaluated on the complete matched song. The raw log magnitudes are not a ranking of gradient importance. [Exp10 loss implementation](../exp10_scratch/exp09_core/loss_candidates.py)

## Stereo statistics on approved crops

Mid = (L + R)/2 and Side = (L − R)/2. RMS uses the mean of sample squares. Side/Mid energy is power(Side)/power(Mid) with an undefined ratio when Mid is zero. The 1,044 same-song inputs are the original baseline windows in the Exp11 audio audit at update indices 0, 23, …, 5,980, four windows each. Their UUIDs and crop addresses were checked against the actual Exp10 sampler. Per-song distributions in the [diagnostic JSON](diagnostic_results.json) give counts, artist labels, and min/p05/p25/p50/p75/p95/p99/max for each statistic across all 60 songs.

| Signal | Mid RMS p05 / p50 / p95 | Side RMS p05 / p50 / p95 | Side/Mid energy p05 / p50 / p95 | Below 0.1 ratio | Defined |
| --- | --- | --- | --- | ---: | ---: |
| Mixture | 0.02237 / 0.06424 / 0.09723 | 0.00550 / 0.01668 / 0.03881 | 0.01547 / 0.08473 / 0.33060 | 608 | 1,044 |
| Vocals | 0 / 0.02675 / 0.05649 | 0 / 0.00400 / 0.02041 | ~1e−7 / 0.07103 / 0.97324 | 558 | 958 |
| Instrumental | 0.01740 / 0.05659 / 0.08941 | 0.00490 / 0.01564 / 0.03550 | 0.01144 / 0.09062 / 0.44349 | 571 | 1,044 |

Side power is below Mid in 1,042/1,044 mixture, 933/958 defined vocal, and 1,041/1,044 instrumental crops. The median per-song median ratios were 0.08734, 0.06501 and 0.09086, respectively. The vocal ratio is heterogeneous, with 86 zero-Mid crops outside the ratio table. The archived sample describes the sampler’s windows and is not 1,044 independent recordings.

For fresh reconstruction probes, the strict Exp10 loader staged only the approved songs used at zero-based batch indices 0, 999, 2,999 and 5,999 (16 crops and 14 songs). Inputs exactly match Exp10 logged offsets. Both final checkpoint arms were probed at batch size four with the native CUDA BF16 model and FP32 loss. The JSON has every crop’s UUID, offset, reference RMS, estimated reconstruction error RMS and individual loss terms. The largest model mixture residual on these crops was 1.49e−8 in either arm.

| Weight arm | Mid error RMS p05 / p50 / p95 | Side error RMS p05 / p50 / p95 | Median relative vocal error RMS Mid / Side | Median relative instrumental error RMS Mid / Side |
| --- | --- | --- | --- | --- |
| Raw | 0.0000445 / 0.010189 / 0.017733 | 0.0000860 / 0.005056 / 0.012394 | 0.393 / 0.629 | 0.180 / 0.334 |
| EMA | 0.0000192 / 0.010135 / 0.017749 | 0.0000780 / 0.005118 / 0.012340 | 0.401 / 0.619 | 0.185 / 0.338 |

The two stems have the same absolute errors to FP32 rounding. Relative error divides by each corresponding reference RMS and uses reference RMS > 1e−4 (vocal n=12 Mid, n=11 Side, instrumental n=16 each). Per-crop component medians below are unweighted. They need not equal per-batch medians because pooling and projection gating are different.

| Weight arm | complex_mse | logmag_l1 | wave_l1 | side_l1 | leakage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 0.031307 | 0.025078 | 0.132739 | 0.055679 | 0.003871 |
| EMA | 0.031844 | 0.025710 | 0.133629 | 0.056896 | 0.002791 |

## Measured gradients

Exp10 root-level latest.pt at update 24,000 was accessible. Its SHA-256, byte count, run identity and embedded development history matched the index and archives. SHA-256 is bcad32866b37f98a19e1add45ae28c59f2740f88870fb0e6cad9a5fa021f1bef. Both weight sets strictly loaded. No optimizer or scheduler was constructed or stepped by the probe. Model digests and checkpoint SHA-256 were checked after the probe. Windows denied read access to the numbered step-6,000 checkpoint. The matched evaluator uses the hash-verified archived validation, with vocal SI-SDR unavailable for that baseline.

Each norm below uses the actual coefficient. Medians are over four batches per arm. Parameter norm is the Euclidean norm across all parameter VJPs before any gradient clipping. Relative norm is per-batch term norm divided by the norm of the vector sum of the five original terms, then median across batches. The reference total stays fixed for the counterfactual. These ratios can sum above 100% under vector cancellation. The individual vocal and instrumental gradients visible separately in the loss occur in the two log-magnitude branches. Both other reconstruction terms with a complementary output would be duplicates if split into a second instrumental copy. A combined spectral row sums the original two spectral gradients as vectors. Split and combined rows are diagnostic views and do not add to the loss.

| Weighted term or view | Output norm Raw / EMA | Parameter norm Raw / EMA | Parameter norm relative to total Raw / EMA |
| --- | --- | --- | --- |
| Complex MSE (shared) | 0.004766 / 0.004756 | 0.03110 / 0.03433 | 21.6% / 23.3% |
| Log magnitude (both) | 0.003915 / 0.003860 | 0.00820 / 0.00869 | 4.4% / 5.4% |
| Vocal log magnitude branch | 0.002346 / 0.002343 | 0.00728 / 0.00660 | 4.0% / 3.8% |
| Instrumental log magnitude branch | 0.002154 / 0.002143 | 0.00508 / 0.00524 | 2.8% / 2.8% |
| Combined spectral | 0.006623 / 0.006594 | 0.03565 / 0.03967 | 24.3% / 26.2% |
| Wave L1 (shared) | 0.024581 / 0.024581 | 0.11602 / 0.12188 | 65.5% / 77.3% |
| Side L1 (shared) | 0.003073 / 0.003073 | 0.01338 / 0.01277 | 6.2% / 7.5% |
| Leakage | 0.006199 / 0.005776 | 0.09176 / 0.07496 | 42.9% / 45.8% |
| Counterfactual Side denominator | 0.005408 / 0.005408 | 0.02243 / 0.02143 | 10.5% / 12.5% |

Existing Side versus leakage cosine in output space was +0.063 to +0.101 Raw and +0.061 to +0.111 EMA. In parameter space, the four Raw cosines were −0.274, −0.004, −0.163, +0.214 and the EMA cosines were −0.430, −0.167, +0.108, +0.100. Exact batch cosines and norms for all term pairs are in the JSON. For example, parameter cosines between the two separate log-magnitude branches spanned −0.766 to +0.504 Raw and −0.712 to +0.782 EMA. The two stems' individually smaller log-magnitude norms cannot be reconstructed by scaling the combined norm.

The bounded Side-aware denominator raised the Side parameter norm by a median factor of 1.709 Raw (range 1.658–1.849) and 1.714 EMA (1.665–1.849). Its parameter cosine to the old Side term was ≥0.996 in both arms. Its output norm rose by 1.72–1.89×. The counterfactual Side versus leakage parameter cosines remained mixed. These are local derivatives at final Exp10 weights, not simulated training or measured improvement.

## Conclusions

| Question | Classification | Evidence and limit |
| --- | --- | --- |
| Is Side energy systematically much lower than Mid? | **Confirmed** on the sampled roster | The pooled medians were 7.1–9.1% energy and almost all defined ratios were below one. Some vocal crops retain prominent Side. |
| Does whole-mixture normalization reduce explicit Side reconstruction gradients? | **Confirmed** relative to the bounded Side-aware denominator | For fixed crops it scales Side gradients by d/r relative to the candidate. Across 1,044 crops, the candidate scale gain p05/p50/p95 was 1.52/1.80/1.96×. Batch and parameter measurements agree that the perturbation is material. |
| Is the reduction large enough to explain poor development Side SDR? | **Plausible** as a contributor | Higher relative Side errors and a modest direct Side parameter gradient justify a controlled test. Total loss already has Side-sensitive waveform and spectral gradients, and the final-weight probe cannot establish that the change improves held-out Side SDR. |
| Is there conflict between Side fidelity and bleed? | **Confirmed** locally, **unsupported** as a universal trade-off | Several batch parameter dot products were negative even with positive output-space cosines. Other batches aligned. The projection penalty differs from the full-song metric. |
| Would a new stereo objective duplicate existing terms? | **Confirmed** in part | Side waveform L1 already exists. Orthogonal M/S rotation of equally weighted complex L2 at the same resolution is equivalent up to constant scaling. New weighting, resolutions, or log magnitudes change gradients. The value of those additional changes is **unsupported** by this probe. |
| Could changing the denominator destabilize quiet crops? | **Confirmed** for an unbounded inverse Side RMS; **unsupported** for the proposed capped formulation on tested inputs | Exact mono and cancellation can make raw Side power zero. The candidate limits extra amplification to 2× with an inherited absolute floor. Synthetic edge cases and a full-size BF16 backward were finite. Sustained training stability remains unmeasured. |

**Confirmed mechanism.** Whole-mixture RMS attenuates the explicit Side gradient relative to the tested Side-aware scale. The root cause of weak Side SDR remains open. Bounded-mask capacity, phase cancellation, data coverage and other gradient components could contribute. This evidence justifies one loss ablation, subject to the matched pilot gates.

