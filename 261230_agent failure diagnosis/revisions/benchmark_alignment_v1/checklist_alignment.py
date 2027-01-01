"""Benchmark-aware checklist extension only; original All-at-Once is untouched."""
import attribute
import all_at_once_original as original
import common as tr
VERSION='2026-12-30-benchmark-alignment-v1'


def validate_trace(trace):
    """Verify the diagnostic step positions match actual final conversation entries."""
    data=original.input_for_trace(trace)
    if len(data['history'])!=len(trace['steps']):raise ValueError('Checklist/conversation entry count mismatch')
    if data.get('question','')!=tr.clip_ht(trace.get('task_spec') or '',tr.TASK_CAP):raise ValueError('Checklist/conversation task alignment mismatch')
    key='role' if trace['benchmark']=='WhoWhen' and trace['subset']=='HC' else 'name'
    for index,(step,entry) in enumerate(zip(trace['steps'],data['history'])):
        if step['i']!=index:raise ValueError('Checklist steps must be contiguous and zero-based')
        expected=tr.clip_ht(step.get('content') or '',tr.STEP_CAP)
        if trace['benchmark']=='AEB' and step.get('obs'):expected+='\n  <obs> '+tr.clip_ht(step['obs'],tr.OBS_CAP)
        if entry.get('content','')!=expected:raise ValueError('Checklist/conversation content alignment mismatch')
        if entry.get(key,'Unknown Agent')!=(step.get('agent') or 'Unknown Agent'):
            raise ValueError('Checklist/conversation speaker alignment mismatch')
    return data,key


def alignment_instruction(trace):
    data,key=validate_trace(trace)
    mapping='\n'.join(f"- [step {i}] = conversation entry {i}; speaker: {entry.get(key,'Unknown Agent')}" for i,entry in enumerate(data['history']))
    common=(
        '### Checklist-assisted attribution: interpretation and alignment\n'
        'Use the checklist findings below as hypotheses to verify against the original conversation, not as an answer key. '
        'A detected local error is not automatically the decisive error responsible for the failed task. '
        'Connect a candidate to the task failure using the recorded sequence. Do not select a step merely because it is the earliest checklist ERROR. '
        'A NO_ERROR finding concerns only that diagnostic item; missing or not-assessable items do not establish absence of error. '
        'Locate the original mistaken statement, decision, or action rather than automatically choosing a later message that reports its consequence. '
        'Keep the original Agent Name / Step Number / Reason for Mistake output format.\n\n'
        '### Step alignment\n'
        'Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. '
        'Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. '
        'The following index maps positions only and contains no error labels.\n'+mapping+'\n\n')
    group=(trace['benchmark'],trace['subset'])
    if group in (('WhoWhen','HC'),('WhoWhen','AG')):
        detail=(
            '### Benchmark interpretation: Who&When\n'
            'Each history entry is one step, including tool/terminal replies and orchestration messages. '
            'Treat agent proposals, tool execution and returned evidence as separate entries when recorded separately. '
            'Distinguish the agent that originated a mistaken decision from a tool or another agent that later executed or repeated it. '
            'An error report or a downstream wrong answer does not by itself establish the original responsible decision. '
            'Use the speaker names and entry positions shown in the conversation; the checklist is not a replacement for checking the conversation. '
            'Cognitive-module findings describe reasoning behavior only when visible; do not assume every agent message has explicit memory/reflection/plan/action modules.\n')
    elif group==('AEB','ALFWorld'):
        detail=(
            '### Benchmark interpretation: AgentErrorBench / ALFWorld\n'
            'Each conversation entry is one single-agent reasoning-loop step. Memory, reflection, plan, action and its attached observation are parts of that entry, not separate steps or separate agents. '
            'Use actual environment observations to check action execution and state changes. A memory/reflection claim that an action failed can be wrong. '
            'Distinguish a malformed action, a tool/environment failure, and an agent decision about an object, location, prerequisite or task constraint. '
            'An unsuccessful action followed by successful recovery need not be the decisive failure; check its effect on reaching the task goal. '
            'Do not move the chosen step to a later reflection merely because that reflection mentions the earlier mistake. '
            'In Agent Name use the single-agent name shown in the conversation; modules help explain the mistake but are not additional agents or steps.\n')
    elif group==('AEB','GAIA'):
        detail=(
            '### Benchmark interpretation: AgentErrorBench / GAIA\n'
            'Each conversation entry is one single-agent reasoning-loop step. Its memory/reflection/plan/action components and attached observation share that step. '
            'Check reasoning claims against available tool observations and task constraints, including retrieved evidence, computations and information extraction when present. '
            'Distinguish a tool request or unverified assertion from the evidence actually returned. '
            'Trace a wrong final conclusion to the first consequential mistaken inference or action supported by the record, rather than defaulting to the final-answer step or a later reflection. '
            'A failed retrieval can be recoverable; verify its actual consequences before treating it as the decisive error. '
            'In Agent Name use the single-agent name shown in the conversation; memory/reflection/plan/action are components, not separate agents or steps.\n')
    else:raise ValueError('Unsupported benchmark/subset for checklist alignment')
    return common+detail


def build_extension(trace,diagnosis):
    guidance=alignment_instruction(trace)
    findings=attribute.checklist_block(diagnosis,view='applicable',layers=('L1','L2'),indet=False)
    if not findings:
        findings=('### Checklist findings\nNo assessable diagnostic findings were supplied. '
                  'Infer no error or absence of error from this empty set; evaluate the original conversation directly.')
    return guidance+'\n'+findings
