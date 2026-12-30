"""Initial Gemini 3.7 Flash input limits, copied verbatim from git 5857e6377c52179399630b5fb1f25257c00c86f3."""
STEP_CAP, OBS_CAP, TASK_CAP, TRACE_CAP = 6000, 2000, 6000, 300_000

def clip_ht(s, cap, head_ratio=0.7):
    s = s or ''
    if len(s) <= cap:
        return s
    h = int(cap * head_ratio)
    return s[:h] + f'\n...[{len(s) - cap} chars omitted]...\n' + s[-(cap - h):]

def render_step(s, step_cap=STEP_CAP, obs_cap=OBS_CAP):
    txt = f"[step {s['i']}] ({s.get('agent', '')}) " + clip_ht(s['content'], step_cap)
    if s.get('obs'):
        txt += '\n  <obs> ' + clip_ht(s['obs'], obs_cap)
    return txt

def render_log(trace, step_cap=STEP_CAP, obs_cap=OBS_CAP, task_cap=TASK_CAP, trace_cap=TRACE_CAP):
    """trace -> prompt log string. Step numbers are always 0-based (trace['steps'][k]['i'])."""
    head = []
    if trace.get('task_spec'):
        head.append(f"[TASK] {clip_ht(trace['task_spec'], task_cap)}")
    if trace.get('meta'):
        head.append('[META] ' + ', '.join(f'{k}={v}' for k, v in trace['meta'].items()))
    blocks = [render_step(s, step_cap, obs_cap) for s in trace['steps']]
    head_txt = '\n'.join(head)
    total = len(head_txt) + sum(len(b) + 1 for b in blocks)
    if total > trace_cap:  # keep the first 60% / last 40% of the budget as whole steps, omit the middle
        budget = trace_cap - len(head_txt)
        front, back, used = [], [], 0
        for b in blocks:
            if used + len(b) > budget * 0.6:
                break
            front.append(b); used += len(b) + 1
        used = 0
        for b in reversed(blocks[len(front):]):
            if used + len(b) > budget * 0.4:
                break
            back.append(b); used += len(b) + 1
        back.reverse()
        a, z = len(front), len(blocks) - len(back) - 1
        blocks = front + [f'...[steps {a}-{z} omitted: length limit]...'] + back
    return '\n'.join([head_txt] + blocks) if head_txt else '\n'.join(blocks)
