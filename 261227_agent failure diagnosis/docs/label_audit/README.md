# Label audit - 334 frozen traces

Original source-label audit. No relabeling or null replacement. Flags describe evaluation availability and source inconsistencies only.

## Summary

{
  "input_n": 334,
  "valid_gold_steps": 333,
  "normalization_mismatch_n": 0,
  "priority_counts": {
    "STRUCTURAL_PASS": 315,
    "REVIEW": 6,
    "BLOCKED_REVIEW": 3,
    "EVIDENCE_NOTE": 10
  },
  "flag_counts": {
    "agent_speaker_mismatch_review": 6,
    "identical_source_conflicting_gold": 2,
    "source_step_out_of_range": 1,
    "target_module_tag_absent_review": 10
  },
  "identical_source_groups": [
    {
      "trace_ids": [
        "AEB-ALFWorld-Qwen3-8B_007_id_7___chat_b005_t00_e00-d3248f80",
        "AEB-ALFWorld-Qwen3-8B_008_id_8___chat_b005_t00_e00-d3248f80"
      ],
      "raw_json_semantically_identical": true,
      "conflicting_gold": true
    }
  ],
  "candidate_shared_task_groups_n": 95,
  "candidate_task_groups_total": 219,
  "semantic_adjudication_completed_n": 0,
  "remote_verified_cases_n": 6,
  "active_valid_gold_steps": 333,
  "local_corrections_applied": 0
}

## Flagged cases

| Trace | Priority | Flags | Source step | Normalized gold step |
|---|---|---|---:|---:|
| WW-AG-14 | REVIEW | agent_speaker_mismatch_review | 2 | 2 |
| WW-AG-15 | REVIEW | agent_speaker_mismatch_review | 6 | 6 |
| WW-AG-59 | REVIEW | agent_speaker_mismatch_review | 1 | 1 |
| WW-HC-20 | REVIEW | agent_speaker_mismatch_review | 3 | 3 |
| WW-HC-22 | REVIEW | agent_speaker_mismatch_review | 4 | 4 |
| WW-HC-49 | REVIEW | agent_speaker_mismatch_review | 12 | 12 |
| AEB-ALFWorld-Qwen3-8B_007_id_7___chat_b005_t00_e00-d3248f80 | BLOCKED_REVIEW | identical_source_conflicting_gold | 30 | 29 |
| AEB-ALFWorld-Qwen3-8B_008_id_8___chat_b005_t00_e00-d3248f80 | BLOCKED_REVIEW | identical_source_conflicting_gold | 3 | 2 |
| AEB-GAIA-GPT-4o_003_memory_b000_t00_e03-21a3a421 | BLOCKED_REVIEW | source_step_out_of_range | 3 | 2 |
| AEB-GAIA-Qwen3-8B_001_memory_b000_t00_e00-7743eba0 | EVIDENCE_NOTE | target_module_tag_absent_review | 2 | 1 |
| AEB-GAIA-Qwen3-8B_003_memory_b000_t00_e02-8d639e26 | EVIDENCE_NOTE | target_module_tag_absent_review | 2 | 1 |
| AEB-GAIA-Qwen3-8B_004_memory_b000_t00_e04-5e8c1dcf | EVIDENCE_NOTE | target_module_tag_absent_review | 1 | 0 |
| AEB-GAIA-Qwen3-8B_005_memory_b000_t00_e05-c9015705 | EVIDENCE_NOTE | target_module_tag_absent_review | 3 | 2 |
| AEB-GAIA-Qwen3-8B_007_memory_b000_t00_e07-f5b5d66a | EVIDENCE_NOTE | target_module_tag_absent_review | 2 | 1 |
| AEB-GAIA-Qwen3-8B_010_memory_b001_t00_e00-7743eba0 | EVIDENCE_NOTE | target_module_tag_absent_review | 1 | 0 |
| AEB-GAIA-Qwen3-8B_012_memory_b001_t00_e02-8d639e26 | EVIDENCE_NOTE | target_module_tag_absent_review | 2 | 1 |
| AEB-GAIA-Qwen3-8B_014_memory_b001_t00_e04-5e8c1dcf | EVIDENCE_NOTE | target_module_tag_absent_review | 4 | 3 |
| AEB-GAIA-Qwen3-8B_016_memory_b001_t00_e06-71f77595 | EVIDENCE_NOTE | target_module_tag_absent_review | 4 | 3 |
| AEB-GAIA-Qwen3-8B_017_memory_b001_t00_e07-f5b5d66a | EVIDENCE_NOTE | target_module_tag_absent_review | 2 | 1 |

## Interpretation

- Source step out of range: raw label points to an unavailable assistant step. Preserve its original numeric value (with index translation); flag availability separately.
- Identical source with conflicting gold: quarantine for adjudication. No rule here chooses which label is correct.
- Agent/speaker mismatch: not automatically an error; a causal author may differ from the message speaker. Review source definition and evidence.
- Module tag absence: an evidence/observability warning, not proof that the module label is wrong.
- Six flagged Who&When cases were matched to the pinned official GitHub files. This confirms source provenance, not label correctness.
- AEB comparison uses the local release. Its external Google Drive release was not byte-compared or replaced.
- Shared task groups are candidates. They are not automatically accepted as an independent-sample mapping.
- Per-trace McNemar/Cochran Q and current bootstrap assume independent traces; shared tasks and duplicate runs need clustered sensitivity analysis.
- Review all labels for semantic validity with independent reviewers; prioritize BLOCKED_REVIEW and REVIEW before paid experiments.
- Keep an official-label analysis and any adjudicated/sensitivity analysis separate. Never silently overwrite gold or exclude cases after inspecting method wins.
- manual_review_all.csv contains all 334 rows and blank adjudication fields. flagged_evidence.jsonl contains local review-only evidence; never send it as experiment input.
