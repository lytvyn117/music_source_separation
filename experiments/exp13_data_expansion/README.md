# Exp13 dataset expansion feasibility

**NOT_READY**

The audit accounts for all 240 MoisesDB recordings. The 60 strict training songs contribute 3.61642 hours. Seven common-span candidates could add 0.49562 hours and two artist groups, but zero candidates are cleared for expansion under the active external-final protocol.

- [Dataset audit](DATASET_AUDIT.md) covers the roster, every exclusion class, candidate technical evidence, identity checks and terms.
- [Recording ledger](RECOVERABLE_RECORDINGS.csv) has one row per UUID. Filter `exp13_status` to `conditional_common_span` for the seven or `ineligible_current_exp13` for the other 137 non-protected exclusions. The 36 protected recordings carry separate development and reserve statuses. Empty measurement fields denote unavailable or inapplicable evidence.
- [Expansion decision](DATASET_EXPANSION_DECISION.md) quantifies the possible gain, records the unresolved clearance and recommends a follow-up experiment.
- [Conditional Exp13 design](EXP13_DESIGN.md) fixes the proposed matched endpoint, exposure checks, screening and resource estimates for a pilot if the roster is cleared.

Training and pilot implementation were gated on eligible additions. No training started, and the audit did not open sealed final-holdout audio.

