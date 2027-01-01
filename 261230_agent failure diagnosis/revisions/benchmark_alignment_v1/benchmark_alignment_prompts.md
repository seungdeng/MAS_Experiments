# B·C 공통 벤치마크 alignment 지침 원문

A에는 이 추가 지침을 제공하지 않는다. 아래는 각 집합 첫 로그에서 생성한 실제 추가 지침이다. 단계 대응표는 로그별로 생성하며 진단 결과 블록은 별도로 이어 붙인다. 예시 선정에 정답·성능을 사용하지 않았다.

## AEB / ALFWorld — AEB-ALFWorld-GPT-4o_001_alfworld_task_001

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Keep the original Agent Name / Step Number / Reason for Mistake output format.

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
Each conversation entry is one single-agent reasoning-loop step. Memory, reflection, plan, action and its attached observation are parts of that entry, not separate steps or separate agents. Use actual environment observations to check action execution and state changes. A memory/reflection claim that an action failed can be wrong. Distinguish a malformed action, a tool/environment failure, and an agent decision about an object, location, prerequisite or task constraint. An unsuccessful action followed by successful recovery need not be the decisive failure; check its effect on reaching the task goal. Do not move the chosen step to a later reflection merely because that reflection mentions the earlier mistake. In Agent Name use the single-agent name shown in the conversation; modules help explain the mistake but are not additional agents or steps.


```

## AEB / GAIA — AEB-GAIA-GPT-4o_001_memory_b000_t00_e00-7743eba0

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Keep the original Agent Name / Step Number / Reason for Mistake output format.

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
Each conversation entry is one single-agent reasoning-loop step. Its memory/reflection/plan/action components and attached observation share that step. Check reasoning claims against available tool observations and task constraints, including retrieved evidence, computations and information extraction when present. Distinguish a tool request or unverified assertion from the evidence actually returned. Trace a wrong final conclusion to the first consequential mistaken inference or action supported by the record, rather than defaulting to the final-answer step or a later reflection. A failed retrieval can be recoverable; verify its actual consequences before treating it as the decisive error. In Agent Name use the single-agent name shown in the conversation; memory/reflection/plan/action are components, not separate agents or steps.


```

## WhoWhen / HC — WW-HC-1

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Keep the original Agent Name / Step Number / Reason for Mistake output format.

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

### Benchmark interpretation: Who&When
Each history entry is one step, including tool/terminal replies and orchestration messages. Treat agent proposals, tool execution and returned evidence as separate entries when recorded separately. Distinguish the agent that originated a mistaken decision from a tool or another agent that later executed or repeated it. An error report or a downstream wrong answer does not by itself establish the original responsible decision. Use the speaker names and entry positions shown in the conversation; the checklist is not a replacement for checking the conversation. Cognitive-module findings describe reasoning behavior only when visible; do not assume every agent message has explicit memory/reflection/plan/action modules.


```

## WhoWhen / AG — WW-AG-1

```text

### Checklist-assisted attribution: interpretation and alignment
Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. A detected local error is not automatically the decisive error responsible for the failed task. Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. Keep the original Agent Name / Step Number / Reason for Mistake output format.

### Step alignment
Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. The following index maps positions only and contains no error labels.
- [step 0] = conversation entry 0; speaker: Excel_Expert
- [step 1] = conversation entry 1; speaker: Computer_terminal
- [step 2] = conversation entry 2; speaker: BusinessLogic_Expert
- [step 3] = conversation entry 3; speaker: Computer_terminal
- [step 4] = conversation entry 4; speaker: DataVerification_Expert
- [step 5] = conversation entry 5; speaker: DataVerification_Expert

### Benchmark interpretation: Who&When
Each history entry is one step, including tool/terminal replies and orchestration messages. Treat agent proposals, tool execution and returned evidence as separate entries when recorded separately. Distinguish the agent that originated a mistaken decision from a tool or another agent that later executed or repeated it. An error report or a downstream wrong answer does not by itself establish the original responsible decision. Use the speaker names and entry positions shown in the conversation; the checklist is not a replacement for checking the conversation. Cognitive-module findings describe reasoning behavior only when visible; do not assume every agent message has explicit memory/reflection/plan/action modules.


```
