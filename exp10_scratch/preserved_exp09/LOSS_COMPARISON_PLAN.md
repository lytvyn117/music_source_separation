# Exp09 loss and data decision

Compare the implemented Exp09 L1 objective with the earlier MSE-centered objective using identical seeded training pools, crops and model initialization. Use a fixed artist-disjoint probe panel drawn exclusively from strict MoisesDB training recordings. Retain the published Exp08 weights in the MSE-centered arm. Report validation values for both objectives and compare vocal SDR and residual vocal projection under a common scoring protocol. Favor measured generalization and expose trade-offs. Stop both arms at 160 updates.

Recreate the 85/15 MUSDB18 roster from its seed-42 partition. Keep raw and processed sources read-only. Audit all 85 against the strict Moises pool, the development identities, and the known evaluation exclusion names. Use summed targets for MUSDB18 crop input to avoid AAC mix/stem inconsistency. Preserve the sealed Moises development and final material. Record which audio overlap comparisons can be made using permitted data.

Bind the recommended configuration and full-training entry point to the selected objective and training allowlist. Verify checkpoint replay and the bounded-cache path under the same deterministic BF16 batch-four setup. Stop for launch authorization.
