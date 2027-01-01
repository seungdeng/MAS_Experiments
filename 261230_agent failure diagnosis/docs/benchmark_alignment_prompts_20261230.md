# 실제 데이터·기존 결과 검토 후 보강한 B·C 공통 지침

버전: 2026-12-30-benchmark-alignment-v2-data-reviewed. A에는 추가하지 않는다. 아래는 각 집합의 첫 로그에서 생성한 실제 해석 지침과 단계 대응표다. 정답·성능으로 예시를 선택하지 않았다.

## AEB / ALFWorld — AEB-ALFWorld-GPT-4o_001_alfworld_task_001

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Treat an early checklist ERROR, a later repetition, a step-limit termination and a runtime exception as candidates, not automatic root causes. Check whether each candidate actually changed the attempted solution or prevented a required task condition; a hypothetical alternative in a plan alone does not establish that effect. Use only visible records. Missing observations, omitted text or absent diagnostic items do not prove execution failure or success. Checklist reasons may introduce unsupported assumptions; verify their premises as well as their cited step. Keep the original Agent Name / Step Number / Reason for Mistake output format.

### Step alignment
Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. The following index maps positions only and contains no error labels.
- [step 0] = conversation entry 0; speaker: gpt-4o
- [step 1] = conversation entry 1; speaker: gpt-4o
- [step 2] = conversation entry 2; speaker: gpt-4o
- [step 3] = conversation entry 3; speaker: gpt-4o
- [step 4] = conversation entry 4; speaker: gpt-4o
- [step 5] = conversation entry 5; speaker: gpt-4o
- [step 6] = conversation entry 6; speaker: gpt-4o
- [step 7] = conversation entry 7; speaker: gpt-4o
- [step 8] = conversation entry 8; speaker: gpt-4o
- [step 9] = conversation entry 9; speaker: gpt-4o
- [step 10] = conversation entry 10; speaker: gpt-4o
- [step 11] = conversation entry 11; speaker: gpt-4o
- [step 12] = conversation entry 12; speaker: gpt-4o
- [step 13] = conversation entry 13; speaker: gpt-4o
- [step 14] = conversation entry 14; speaker: gpt-4o
- [step 15] = conversation entry 15; speaker: gpt-4o
- [step 16] = conversation entry 16; speaker: gpt-4o
- [step 17] = conversation entry 17; speaker: gpt-4o
- [step 18] = conversation entry 18; speaker: gpt-4o
- [step 19] = conversation entry 19; speaker: gpt-4o
- [step 20] = conversation entry 20; speaker: gpt-4o
- [step 21] = conversation entry 21; speaker: gpt-4o
- [step 22] = conversation entry 22; speaker: gpt-4o
- [step 23] = conversation entry 23; speaker: gpt-4o
- [step 24] = conversation entry 24; speaker: gpt-4o
- [step 25] = conversation entry 25; speaker: gpt-4o
- [step 26] = conversation entry 26; speaker: gpt-4o
- [step 27] = conversation entry 27; speaker: gpt-4o
- [step 28] = conversation entry 28; speaker: gpt-4o
- [step 29] = conversation entry 29; speaker: gpt-4o

### Benchmark interpretation: AgentErrorBench / ALFWorld
Each conversation entry is one single-agent reasoning-loop step. Memory, reflection, plan, action and its attached observation are parts of that entry, not separate agents or steps. Memory/reflection usually discusses earlier actions; its quoted Step numbers can differ from the actual conversation-entry index. Pair the current action with its own attached environment observation before judging its outcome. Use actual environment observations and admissible actions to check state, object identity, quantity, location, inventory and required transformations against the full task goal. Do not import unstated real-world prerequisites or infer a tool/environment fault solely from a checklist explanation. Inspect the exact action string, including its formatting, alongside the returned result. An unchanged state does not by itself identify the cause. Compare failed and successful attempts before labeling a repetition as failure to change strategy; a corrected retry or a state-dependent repeated action can recover successfully. Distinguish losing a required task condition from a later inventory check, reflection or repeated placement attempt that describes the consequence. A final entry without an observation does not establish that its action failed. In Agent Name use the single-agent name shown in the conversation; modules explain reasoning rather than name separate agents.


```

## AEB / GAIA — AEB-GAIA-GPT-4o_001_memory_b000_t00_e00-7743eba0

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Treat an early checklist ERROR, a later repetition, a step-limit termination and a runtime exception as candidates, not automatic root causes. Check whether each candidate actually changed the attempted solution or prevented a required task condition; a hypothetical alternative in a plan alone does not establish that effect. Use only visible records. Missing observations, omitted text or absent diagnostic items do not prove execution failure or success. Checklist reasons may introduce unsupported assumptions; verify their premises as well as their cited step. Keep the original Agent Name / Step Number / Reason for Mistake output format.

### Step alignment
Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. The following index maps positions only and contains no error labels.
- [step 0] = conversation entry 0; speaker: gpt-4o
- [step 1] = conversation entry 1; speaker: gpt-4o
- [step 2] = conversation entry 2; speaker: gpt-4o
- [step 3] = conversation entry 3; speaker: gpt-4o
- [step 4] = conversation entry 4; speaker: gpt-4o
- [step 5] = conversation entry 5; speaker: gpt-4o
- [step 6] = conversation entry 6; speaker: gpt-4o
- [step 7] = conversation entry 7; speaker: gpt-4o
- [step 8] = conversation entry 8; speaker: gpt-4o
- [step 9] = conversation entry 9; speaker: gpt-4o
- [step 10] = conversation entry 10; speaker: gpt-4o
- [step 11] = conversation entry 11; speaker: gpt-4o
- [step 12] = conversation entry 12; speaker: gpt-4o
- [step 13] = conversation entry 13; speaker: gpt-4o
- [step 14] = conversation entry 14; speaker: gpt-4o
- [step 15] = conversation entry 15; speaker: gpt-4o
- [step 16] = conversation entry 16; speaker: gpt-4o
- [step 17] = conversation entry 17; speaker: gpt-4o
- [step 18] = conversation entry 18; speaker: gpt-4o
- [step 19] = conversation entry 19; speaker: gpt-4o
- [step 20] = conversation entry 20; speaker: gpt-4o
- [step 21] = conversation entry 21; speaker: gpt-4o
- [step 22] = conversation entry 22; speaker: gpt-4o
- [step 23] = conversation entry 23; speaker: gpt-4o
- [step 24] = conversation entry 24; speaker: gpt-4o
- [step 25] = conversation entry 25; speaker: gpt-4o
- [step 26] = conversation entry 26; speaker: gpt-4o
- [step 27] = conversation entry 27; speaker: gpt-4o
- [step 28] = conversation entry 28; speaker: gpt-4o
- [step 29] = conversation entry 29; speaker: gpt-4o

### Benchmark interpretation: AgentErrorBench / GAIA
Each conversation entry is one single-agent reasoning-loop step; memory/reflection/plan/action and its attached observation share that step. Pair the current tool request with the result in its own observation, while treating the current reflection as an interpretation of earlier results. A message saying a tool executed is not proof that usable evidence was returned. Check for empty results, access-denied pages, raw or corrupted document bytes, and snippets that only partly answer the question. Distinguish a relevant source from an irrelevant search strategy, and check requested entities, dates, categories, units and computations using the visible evidence. Judge a proposed tool or interaction against the capabilities recorded in the task/log rather than assuming unavailable browsing, video or communication actions exist. Track where information is first omitted, misread or asserted without support; do not default to the final numerical answer or a later repetition of that claim. A failed retrieval followed by a productive alternative can be recovery. A later retry is not automatically the original consequential mistake. Do not invent missing source facts to make an answer appear verified. A missing observation alone does not prove a failed call. In Agent Name use the single-agent name shown in the conversation; modules are not separate agents or steps.


```

## WhoWhen / HC — WW-HC-1

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Treat an early checklist ERROR, a later repetition, a step-limit termination and a runtime exception as candidates, not automatic root causes. Check whether each candidate actually changed the attempted solution or prevented a required task condition; a hypothetical alternative in a plan alone does not establish that effect. Use only visible records. Missing observations, omitted text or absent diagnostic items do not prove execution failure or success. Checklist reasons may introduce unsupported assumptions; verify their premises as well as their cited step. Keep the original Agent Name / Step Number / Reason for Mistake output format.

### Step alignment
Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. The following index maps positions only and contains no error labels.
- [step 0] = conversation entry 0; speaker: human
- [step 1] = conversation entry 1; speaker: Orchestrator (thought)
- [step 2] = conversation entry 2; speaker: Orchestrator (thought)
- [step 3] = conversation entry 3; speaker: Orchestrator (-> WebSurfer)
- [step 4] = conversation entry 4; speaker: WebSurfer
- [step 5] = conversation entry 5; speaker: Orchestrator (thought)
- [step 6] = conversation entry 6; speaker: Orchestrator (-> WebSurfer)
- [step 7] = conversation entry 7; speaker: Orchestrator (thought)
- [step 8] = conversation entry 8; speaker: WebSurfer
- [step 9] = conversation entry 9; speaker: Orchestrator (thought)
- [step 10] = conversation entry 10; speaker: Orchestrator (-> WebSurfer)
- [step 11] = conversation entry 11; speaker: Orchestrator (thought)
- [step 12] = conversation entry 12; speaker: WebSurfer
- [step 13] = conversation entry 13; speaker: Orchestrator (thought)
- [step 14] = conversation entry 14; speaker: Orchestrator (-> WebSurfer)
- [step 15] = conversation entry 15; speaker: Orchestrator (thought)
- [step 16] = conversation entry 16; speaker: WebSurfer
- [step 17] = conversation entry 17; speaker: Orchestrator (thought)
- [step 18] = conversation entry 18; speaker: Orchestrator (-> WebSurfer)
- [step 19] = conversation entry 19; speaker: Orchestrator (thought)
- [step 20] = conversation entry 20; speaker: WebSurfer
- [step 21] = conversation entry 21; speaker: Orchestrator (thought)
- [step 22] = conversation entry 22; speaker: Orchestrator (-> WebSurfer)
- [step 23] = conversation entry 23; speaker: Orchestrator (thought)
- [step 24] = conversation entry 24; speaker: WebSurfer
- [step 25] = conversation entry 25; speaker: Orchestrator (thought)
- [step 26] = conversation entry 26; speaker: Orchestrator (-> WebSurfer)
- [step 27] = conversation entry 27; speaker: Orchestrator (thought)
- [step 28] = conversation entry 28; speaker: WebSurfer

### Benchmark interpretation: Who&When / Hand-Crafted
Each history entry is one step, including orchestrator thoughts, delegated instructions, browser/tool replies and ledger updates; these can be separate entries. An orchestrator ledger or progress claim is a summary to check against actual returned evidence, not ground truth. For browsing, compare the intended link/action with the actual destination URL, page title and visible OCR/content. A click can land on an irrelevant page even when the intended link sounds correct. For extracted lists, ranks, tables and calculations, verify the values used in the conclusion against the visible source material and task constraints, not only the internal consistency of the final answer. Separate an instruction from its execution and an originating mistake from a later ledger, repeated attempt or final report. Embedded warnings, stack traces, metadata, OCR lines and screenshot descriptions do not create new steps and are not by themselves evidence that the speaker caused the task failure. Do not assume every message has explicit cognitive modules; use the recorded reasoning and results.


```

## WhoWhen / AG — WW-AG-1

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Treat an early checklist ERROR, a later repetition, a step-limit termination and a runtime exception as candidates, not automatic root causes. Check whether each candidate actually changed the attempted solution or prevented a required task condition; a hypothetical alternative in a plan alone does not establish that effect. Use only visible records. Missing observations, omitted text or absent diagnostic items do not prove execution failure or success. Checklist reasons may introduce unsupported assumptions; verify their premises as well as their cited step. Keep the original Agent Name / Step Number / Reason for Mistake output format.

### Step alignment
Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. The following index maps positions only and contains no error labels.
- [step 0] = conversation entry 0; speaker: Excel_Expert
- [step 1] = conversation entry 1; speaker: Computer_terminal
- [step 2] = conversation entry 2; speaker: BusinessLogic_Expert
- [step 3] = conversation entry 3; speaker: Computer_terminal
- [step 4] = conversation entry 4; speaker: DataVerification_Expert
- [step 5] = conversation entry 5; speaker: DataVerification_Expert

### Benchmark interpretation: Who&When / Algorithm-Generated
Each history entry, including a terminal or tool reply, is one step; proposals, execution and returned results can be separate entries. These records use named expert messages rather than explicit memory/reflection/plan/action fields. A task description, manager suggestion, candidate answer or collected-data summary embedded inside a message remains an agent assertion unless supported by visible evidence. Verify whether an expert preserved all requested entity, time, place, comparison and filtering constraints before passing information to the next expert. Distinguish the first consequential unsupported contribution from later repetition or a verification message that merely endorses it. Do not assume missing module tags or a separate empty observation field means the conversation contains no usable reasoning or tool results. Choose responsibility from the visible conversation, not merely the name of the last verifier or tool speaker.


```
