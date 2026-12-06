# Exp09 implementation preflight

1. Independently implement an approximately 12M-parameter stereo model with 62 contiguous bands and alternating RoPE axes. Keep transform and complex operations in FP32.
2. Test exact reconstruction, per-block gradients, seeded initialization and crops, complex mask bounds, checkpoint replay and the memory-saving path.
3. Audit training-artist WAV headers and targeted suspected duplicates with a bounded, read-only scan. Preserve the proposed external-final split and its reserved artists.
4. Calibrate losses, profile BF16 with and without activation checkpointing, overfit a fixed real four-second crop, and verify same-machine checkpoint resume. Stop after preflight and report eligibility and resource gates.
