"""Initial Gemini prompt functions copied verbatim; only approved L1/L2 merge is adapted.
L0 prompt IDs/order remain original. The runner maps them to internal manuscript IDs.
"""
from checklist import EN as INTERNAL_EN, LEGACY_L0_IDS
ERROR, NO_ERROR, INDET = 'ERROR', 'NO_ERROR', 'INDETERMINATE'
L0 = ['L0-01', 'L0-02', 'L0-03', 'L0-04', 'L0-05', 'L0-06']
EN = {i: INTERNAL_EN[LEGACY_L0_IDS[i]] for i in L0}
EN.update({i: q for i, q in INTERNAL_EN.items() if i.startswith('L1-')})
SOURCE_COMMIT = '5857e6377c52179399630b5fb1f25257c00c86f3'

def instr_l0():
    qs = '\n'.join(f'- {i}: {EN[i]}' for i in L0)
    return ('[Instruction] L0 - Is each piece of information recorded in the log?\n'
            'For each item below, decide whether the execution log above RECORDS that information. '
            'This is not about whether the agent made an error; it is about whether the information exists in the log.\n'
            '- v=true: the log clearly contains it.\n'
            '- v=false: it is absent or insufficient.\n'
            'Base your verdict on fields and text that actually appear in the log, and state the evidence in "why" '
            'in one short sentence.\n\n'
            f'### Items\n{qs}\n\n'
            'Output format (include every item): '
            '{"items": {"L0-01": {"v": true|false, "why": "<=15 words"}, "L0-02": {...}, ...}}')

def instr_upper(layer, ids):
    qs = '\n'.join(f'- {i}: {EN[i]}' for i in ids)
    return (f'[Instruction] {layer} - Does each error occur?\n'
            'For each item below, decide whether the error occurs in the execution log above.\n'
            '- v=true: the error occurs. Set "step" to the FIRST step where it occurs, as the integer N of "[step N]" '
            'in the log (0-based).\n'
            '- v=false: the error does not occur.\n'
            '- v=null: the log does not contain enough information to decide.\n'
            'Answer true only when the evidence is clear, and state the evidence in "why" in one short sentence.\n\n'
            f'### Items\n{qs}\n\n'
            'Output format (include every item): '
            '{"items": {"' + ids[0] + '": {"v": true|false|null, "step": <int or null>, "why": "<=15 words"}, ...}}')

def checklist_block(ckl_row, view='applicable', layers=('L0', 'L1', 'L2'), indet=False):
    """ckl_judge 결과 행 → 프롬프트 블록. 각 줄은 '질문 -> 답' 형태.
    L0: yes(기록됨)/no(없음), null 은 생략.  L1/L2: ERROR at step N / no error found / (indet 옵션) not assessable."""
    out = []
    if 'L0' in layers:
        lines = []
        for iid, r in (ckl_row.get('l0') or {}).items():
            if r.get('v') is None:
                continue
            why = f' Evidence: {r["why"]}' if r.get('why') else ''
            lines.append(f'- {iid}: {EN[iid]} -> {"YES" if r["v"] else "NO"}.{why}')
        if lines:
            out.append('Log properties (what this log records):\n' + '\n'.join(lines))
    lines = []
    for layer in ('L1', 'L2'):
        if layer not in layers:
            continue
        for iid, r in (ckl_row.get(layer.lower()) or {}).items():
            if r['status'] == INDET:
                if indet:
                    need = (r.get('reason') or '').replace('dep:', 'missing ')
                    lines.append(f'- {iid}: {EN[iid]} -> not assessable ({need or "insufficient information"}).')
                continue
            if r['status'] == NO_ERROR and view == 'errors':
                continue
            if r['status'] == ERROR:
                res = 'ERROR' + (f' at step {r["step"]}' if r.get('step') is not None else '')
            else:
                res = 'no error found'
            why = f' Evidence: {r["why"]}' if r.get('why') else ''
            lines.append(f'- {iid}: {EN[iid]} -> {res}.{why}')
    if lines:
        out.append('Error findings:\n' + '\n'.join(lines))
    if not out:
        return ''
    return ('### Checklist findings (from a separate pass over this same log)\n'
            'Use these findings as leads and verify them against the log yourself; they may be wrong.\n\n'
            + '\n\n'.join(out))

def task_instruction(trace, extra=''):
    bm = trace['benchmark']
    if bm == 'WhoWhen':
        agents = sorted({s['agent'] for s in trace['steps'] if s.get('agent')})
        who = (f'This log is a conversation among multiple agents ({", ".join(agents)}).\n'
               'Identify (1) the step where the decisive error occurred and (2) the agent responsible for it.')
        fmt = '{"step": <int>, "agent": "<one of the agent names above>", "reason": "<=40 words"}'
    elif bm == 'AEB':
        who = ('This log is a single agent with a modular reasoning loop (memory, reflection, plan, action).\n'
               'Identify (1) the step where the decisive error occurred and (2) the module in which the error originated.')
        fmt = '{"step": <int>, "module": "memory|reflection|plan|action|system", "reason": "<=40 words"}'
    else:  # TRAIL: the log is a flattened OpenTelemetry span tree
        who = ('This log is a flattened OpenTelemetry span tree of an agent run (each "[step N]" is one span; ">" marks nesting depth).\n'
               'Identify the step (span) where the decisive error occurred.')
        fmt = '{"step": <int>, "reason": "<=40 words"}'
    return ('[Instruction] Failure attribution\n'
            'The agent run in the log above failed to accomplish its task. '
            'The decisive error is the earliest error that led to the failure.\n'
            + who + '\n'
            '"step" must be the integer N of the "[step N]" marker in the log (0-based).'
            + ('\n\n' + extra if extra else '')
            + f'\n\nOutput format: {fmt}')
