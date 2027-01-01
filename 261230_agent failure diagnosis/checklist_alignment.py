"""Benchmark-aware checklist extension only; original All-at-Once is untouched."""
import attribute
import all_at_once_original as original
import common as tr
VERSION='2026-12-30-benchmark-alignment-v2-data-reviewed'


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
        'Treat an early checklist ERROR, a later repetition, a step-limit termination and a runtime exception as candidates, not automatic root causes. '
        'Check whether each candidate actually changed the attempted solution or prevented a required task condition; a hypothetical alternative in a plan alone does not establish that effect. '
        'Use only visible records. Missing observations, omitted text or absent diagnostic items do not prove execution failure or success. '
        'Checklist reasons may introduce unsupported assumptions; verify their premises as well as their cited step. '
        'Keep the original Agent Name / Step Number / Reason for Mistake output format.\n\n'
        '### Step alignment\n'
        'Every checklist step index uses the same zero-based conversation-entry positions as the original prompt. '
        'Count history entries, not text lines, code lines, action numbers quoted inside messages, or diagnostic item identifiers. '
        'The following index maps positions only and contains no error labels.\n'+mapping+'\n\n')
    group=(trace['benchmark'],trace['subset'])
    if group==('WhoWhen','AG'):
        detail=(
            '### Benchmark interpretation: Who&When / Algorithm-Generated\n'
            'Each history entry, including a terminal or tool reply, is one step; proposals, execution and returned results can be separate entries. '
            'These records use named expert messages rather than explicit memory/reflection/plan/action fields. '
            'A task description, manager suggestion, candidate answer or collected-data summary embedded inside a message remains an agent assertion unless supported by visible evidence. '
            'Verify whether an expert preserved all requested entity, time, place, comparison and filtering constraints before passing information to the next expert. '
            'Distinguish the first consequential unsupported contribution from later repetition or a verification message that merely endorses it. '
            'Do not assume missing module tags or a separate empty observation field means the conversation contains no usable reasoning or tool results. '
            'Choose responsibility from the visible conversation, not merely the name of the last verifier or tool speaker.\n')
    elif group==('WhoWhen','HC'):
        detail=(
            '### Benchmark interpretation: Who&When / Hand-Crafted\n'
            'Each history entry is one step, including orchestrator thoughts, delegated instructions, browser/tool replies and ledger updates; these can be separate entries. '
            'An orchestrator ledger or progress claim is a summary to check against actual returned evidence, not ground truth. '
            'For browsing, compare the intended link/action with the actual destination URL, page title and visible OCR/content. A click can land on an irrelevant page even when the intended link sounds correct. '
            'For extracted lists, ranks, tables and calculations, verify the values used in the conclusion against the visible source material and task constraints, not only the internal consistency of the final answer. '
            'Separate an instruction from its execution and an originating mistake from a later ledger, repeated attempt or final report. '
            'Embedded warnings, stack traces, metadata, OCR lines and screenshot descriptions do not create new steps and are not by themselves evidence that the speaker caused the task failure. '
            'Do not assume every message has explicit cognitive modules; use the recorded reasoning and results.\n')
    elif group==('AEB','ALFWorld'):
        detail=(
            '### Benchmark interpretation: AgentErrorBench / ALFWorld\n'
            'Each conversation entry is one single-agent reasoning-loop step. Memory, reflection, plan, action and its attached observation are parts of that entry, not separate agents or steps. '
            'Memory/reflection usually discusses earlier actions; its quoted Step numbers can differ from the actual conversation-entry index. '
            'Pair the current action with its own attached environment observation before judging its outcome. '
            'Use actual environment observations and admissible actions to check state, object identity, quantity, location, inventory and required transformations against the full task goal. '
            'Do not import unstated real-world prerequisites or infer a tool/environment fault solely from a checklist explanation. '
            'Inspect the exact action string, including its formatting, alongside the returned result. An unchanged state does not by itself identify the cause. '
            'Compare failed and successful attempts before labeling a repetition as failure to change strategy; a corrected retry or a state-dependent repeated action can recover successfully. '
            'Distinguish losing a required task condition from a later inventory check, reflection or repeated placement attempt that describes the consequence. '
            'A final entry without an observation does not establish that its action failed. In Agent Name use the single-agent name shown in the conversation; modules explain reasoning rather than name separate agents.\n')
    elif group==('AEB','GAIA'):
        detail=(
            '### Benchmark interpretation: AgentErrorBench / GAIA\n'
            'Each conversation entry is one single-agent reasoning-loop step; memory/reflection/plan/action and its attached observation share that step. '
            'Pair the current tool request with the result in its own observation, while treating the current reflection as an interpretation of earlier results. '
            'A message saying a tool executed is not proof that usable evidence was returned. Check for empty results, access-denied pages, raw or corrupted document bytes, and snippets that only partly answer the question. '
            'Distinguish a relevant source from an irrelevant search strategy, and check requested entities, dates, categories, units and computations using the visible evidence. '
            'Judge a proposed tool or interaction against the capabilities recorded in the task/log rather than assuming unavailable browsing, video or communication actions exist. '
            'Track where information is first omitted, misread or asserted without support; do not default to the final numerical answer or a later repetition of that claim. '
            'A failed retrieval followed by a productive alternative can be recovery. A later retry is not automatically the original consequential mistake. '
            'Do not invent missing source facts to make an answer appear verified. A missing observation alone does not prove a failed call. '
            'In Agent Name use the single-agent name shown in the conversation; modules are not separate agents or steps.\n')
    else:raise ValueError('Unsupported benchmark/subset for checklist alignment')
    return common+detail


def build_extension(trace,diagnosis):
    guidance=alignment_instruction(trace)
    findings=attribute.checklist_block(diagnosis,view='applicable',layers=('L1','L2'),indet=False)
    if not findings:
        findings=('### Checklist findings\nNo assessable diagnostic findings were supplied. '
                  'Infer no error or absence of error from this empty set; evaluate the original conversation directly.')
    return guidance+'\n'+findings
