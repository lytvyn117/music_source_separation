# Exp09 data preparation plan

- Audit ZIP central directory and all JSONs. Record expected WAV paths, lengths and ZIP CRCs. Compare normalized artist/title names with the full local MUSDB18 roster. Group aliases and WAV signatures.
- Select whole artist groups for validation and test. Keep their other songs out of training. Compare an internal 20/24 split with a 20-song validation split and external final panel. Estimate hours from archive member sizes calibrated on training-only sample formats.
- Stage one WAV at a time. Preserve stereo samples, gain and frame offsets. Sum float64 by source and cache two float32 references. Reject inconsistent sources unless a common-span policy is selected explicitly.
- Probe a few clean training songs. Record ZIP CRC checks, format, alignment, source and sum peaks, clipping, reconstruction residuals, and staging and loading timings. Keep validation and test audio closed.
