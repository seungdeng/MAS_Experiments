# Validation ? 2026-12-27

- `python -B test_offline.py`: **10 tests passed**.
- Frozen dataset checksum and exact subset sizes verified: ALFWorld 100, GAIA 50, HC 58, AG 126.
- 334 input traces; 333 valid gold steps. One pre-existing GAIA null step retained and excluded only from step-dependent metrics.
- Unified L1 has 12 items; original L0 prerequisites and English item wording retained.
- Fake-model checks: shared L0, Proposed gating vs all12, identical log text, SBS early stop, malformed responses/step ranges, no gold in instructions, UTF-8 head/tail fitting, no per-arm retry truncation, output-limit failure.
- Statistics checks: exact McNemar, Holm, bootstrap, sign-flip permutation, missing gold denominators, repeated traces counted as clusters.
- Temporary-file integration: four-arm execution, manifest/results persistence, successful resume without new fake calls, changed configuration rejected, missing result retained as failure in evaluation.
- Offline preview: all four conditions available; SBS worst-case 7,809 candidate calls for the complete dataset.
- Offline common-context plan at 131,072 / output 4,096 / instruction reserve 32,768: **62 of 334** prepared logs truncated. This is a conservative byte-budget calculation, not an actual tokenizer measurement.
- Original `260920_agent failure diagnosis` has no git diff. No original results or data were modified.
- No API key copied. No network or paid inference used in tests or previews.
- Real provider response compatibility, model output quality, and actual cost remain to be checked by the user's paid pilot.

SBS is a project-defined chronological candidate baseline, not a verified reproduction of a particular paper implementation. Trace-level statistical inference assumes independent traces; correlated source tasks need a validated coarser cluster mapping for stronger inference.
