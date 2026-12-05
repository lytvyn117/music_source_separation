# Exp07 spectral amplification stop investigation

**Recommendation C. Retain NO-GO.** The instrumental trip reflects a real increase in local projected-target error, but the percentile overstates its absolute energy. The tested replacement removes that trip while flagging a separate quiet-vocal case. This single rejected training batch does not establish audible harm, justify a new architecture, or validate a replacement production guard.

## Original evidence and deterministic replay

The original log recorded a batch-level maximum of +3.3730 dB at epoch 1, batch 368. There was no saved state from that batch. The isolated replay restored `initial.pt` at epoch 0, including optimizer, scheduler, and RNG state, and reused the unchanged production training step and safety guard. It used strict deterministic CUDA, seed 42, batch size 4, the original augmented dataset and sampling order, AdamW at 0.0003, the approved loss weights, and the BF16 head with FP32 complex arithmetic. The replay matched logged losses at batches 100, 200, and 300 to six decimals and stopped before the batch-368 optimizer update with exactly the same message to four decimals. No further update or epoch ran. This reproduces the logged observations. The original failure tensors are unavailable for a bitwise comparison.

The [captured tensors](capture.pt) include the four input segments, masks, complex estimates, residual and projected targets, waveforms, and source track and start-sample metadata. [Replay summary](replay.json) · [Numerical breakdown](analysis.json) · [Batch history](history.json)

## Failure mechanism

| Amplification score relative to Exp04 | Vocals | Instrumental |
| --- | ---: | ---: |
| Original active bins, stride 17 | +1.962 dB | **+3.373 dB** |
| All active bins | +1.976 dB | +3.353 dB |
| All active bins, weighted by mixture coefficient power | +0.148 dB | +0.132 dB |
| Original high-energy bins, stride 17 | +0.143 dB | +0.120 dB |
| All high-energy bins | +0.159 dB | +0.123 dB |

The instrumental percentile moved from 1.000× to 1.475× mixture magnitude. The denominator was the local mixture magnitude, while activity was measured against the entire six-second peak per stereo channel. Each qualifying bin got the same rank weight. Bins between −60 and −40 dB relative to that peak were 77.2% of active bins and held 0.662% of total mixture coefficient power. All 17 stride offsets still tripped on the instrumental (+3.296 to +3.392 dB). The stride was a minor measurement effect. The unweighted ranking and local denominator drove the stop. For comparison, the ideal projected instrumental itself scores +6.199 dB on the original active-bin metric. A mixture-consistent stem can exceed the magnitude of the sum when the stems cancel.

The full instrumental tail applies the original sampled 99th-percentile output cutoff to every active bin. It contains 17,184 bins carrying **0.000600%** of batch mixture coefficient power. Of these, 17,152 are between −60 and −50 dB relative to their segment/channel peak. Median mixture magnitude was 0.11175 and p99 was 0.17933 in unnormalized STFT units. No tail bin exceeded −40 dB relative to that peak. The 4–16 kHz bands held 67.1% of the tail's mixture power, with 12–16 kHz alone holding 29.3%. The tail appeared in all four segments and 1,494 of 2,068 segment/frame pairs after pooling the stereo channels. The ten largest frames accounted for 3.72% of its mixture power. The two highest-power frames occurred 5.538 s and 5.561 s into the Sea Of Leaves segment.

The instrumental correction is the negative of the vocal residual. Within the tail, its median complex magnitude was 0.07187, compared with a median ideal projected correction of 0.00797. Correction RMS was 0.07901, or 46.7% of ideal RMS. The aggregate complex alignment cosine was −0.0366. Squared complex error worsened in 96.4% of tail bins and rose 25.27% in aggregate there, accounting for only **0.00377% of initial full-batch squared error**. Residual coefficient power was 41.1% of local tail mixture power but only 0.000247% of total batch mixture power there. Across the entire batch the residual carried 0.0821% of mixture coefficient power, and squared complex error increased 0.751% per stem. These are sums of squared STFT coefficients, distinct from waveform power and perceptual judgments.

## Waveform and replacement control

Instrumental waveform RMS gain versus Exp04 ranged from −0.049 to −0.027 dB. Vocal gain was +0.132 to +0.139 dB on the first three segments and +4.009 dB on the Blood To Bone segment, from −67.67 to −63.66 dBFS with a projected vocal at −41.36 dBFS. That segment's vocal squared complex error increased 15.79%, while its waveform SDR increased 0.015 dB. Across all segments, waveform SDR deltas ranged from −0.037 to +0.021 dB and waveform correction RMS ranged from −66.16 to −59.20 dBFS. Peak output was 0.97794. There were zero clipped samples, nonfinite outputs or gradients, and complex additivity violations. The full-batch gradient norm was 0.15523. These readings do not establish audibility. The four six-second stereo A/B exports use common, unmodified gain and were verified sample-exact after float-WAV decoding.

The offline candidate uses the same active set and +3 dB ceiling. For each stem and segment, define the weighted 99th percentile as the smallest ratio whose cumulative weight reaches 99% of the active weight, with `w = |X|²` for each coefficient. Compute `20 log10(Qw(|S| / |X|) / Qw(mask))` with the existing numerical floor and reject if any segment/stem exceeds +3 dB. The independent high-energy, additivity, clipping, and finite-value checks would remain. Identity, silent identity, and a quiet-bin doubling passed. A one-segment high-energy doubling and an amplification affecting 0.2% of bins but roughly 2% of the segment's mixture power both failed at +6.021 dB. The latter passed the pooled unweighted control. Scaling mixture and sources together left the candidate invariant in the tested range.

The candidate scored at most +0.207 dB for the replayed instrumentals, but returned **+29.559 dB** for the nearly suppressed Blood To Bone vocal. Pooling that result away would conceal a real segment-level regression in complex error. Per-segment weighting alone still compares against a near-zero baseline, so it also cannot distinguish audible damage from a very quiet change. This candidate is evidence about the metric, not a validated replacement. A bounded next step is matched listening and offline controls on quiet and cancellation-heavy segments before any change to the gate. [Candidate control results](candidate_controls.json) · [Audio exports](audio)

All 36 protected checkpoint hashes and the checked original Exp07 checkpoint and report hashes matched before and after replay. No original guard, configuration, model, report, or checkpoint was edited by this investigation.
