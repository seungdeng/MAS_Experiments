"""Four matched-log attribution conditions. No paid calls without --run."""
import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
import transport as tr
from checklist import L0, L1, EN

ROOT = Path(__file__).resolve().parent
ALLOWED = {('AEB', 'ALFWorld'): 100, ('AEB', 'GAIA'): 50,
           ('WhoWhen', 'HC'): 58, ('WhoWhen', 'AG'): 126}
METHODS = ('aao', 'sbs', 'proposed', 'all12')
PROTOCOL = '2026-12-27-v2-manuscript'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def counts(rows):
    from collections import Counter
    return dict(Counter((r['benchmark'], r['subset']) for r in rows))


def load_data():
    path = ROOT/'data/traces.jsonl'
    provenance = json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance['snapshot_sha256']:
        raise ValueError('Frozen dataset checksum mismatch')
    rows = tr.read_jsonl(str(path))
    if counts(rows) != ALLOWED or len({r['trace_id'] for r in rows}) != 334:
        raise ValueError('Expected exactly the frozen 334 allowed traces')
    for t in rows:
        if [s['i'] for s in t['steps']] != list(range(len(t['steps']))):
            raise ValueError(f'Non-contiguous steps: {t["trace_id"]}')
        g = t['gold'].get('step')
        if g is not None and (type(g) is not int or not 0 <= g < len(t['steps'])):
            raise ValueError(f'Invalid gold step: {t["trace_id"]}')
    return rows


def l0_instruction():
    return ('[Instruction] L0 observability. For every item decide whether the information is recorded. '
            'This is not an error verdict. true=clearly recorded, false=absent or insufficient, null=unable to judge. '
            'Evidence must come from the supplied log. why <=15 words.\n'
            + '\n'.join(f'{i}: {EN[i]}' for i in L0)
            + '\nOutput JSON: {"items": {"L0-01": {"v": true, "why": "evidence"}, ...}}')


def upper_instruction(ids):
    return ('[Instruction] L1 error assessment. For each listed item, v=true only for a clearly evidenced error, '
            'false for no error, null for insufficient evidence. Set step to the FIRST occurrence using [step N], '
            '0-based, or null if no error. why <=15 words. Do not infer missing evidence.\n'
            + '\n'.join(f'{i}: {EN[i]}' for i in ids)
            + '\nOutput JSON: {"items": {"<listed item ID>": {"v": true, "step": 0, "why": "evidence"}, ...}}')


def attribution_instruction(t, findings=None, candidate=None):
    agents = sorted({s.get('agent') for s in t['steps'] if s.get('agent')})
    text = ('[Instruction] Failure attribution. This run failed. The decisive error is the earliest error '
            'that led to the failure. Verify all conclusions against the supplied log. '
            'step must be the integer N in [step N] (0-based). reason <=40 words.\n')
    if t['benchmark'] == 'WhoWhen':
        text += 'Identify the responsible agent from: ' + ', '.join(agents) + '.\n'
        fields = '"agent": "<agent name>", '
    else:
        text += 'Identify the originating module: memory|reflection|plan|action|system.\n'
        fields = '"module": "<module>", '
    if findings is not None:
        text += ('Checklist findings from a separate pass; use as leads and verify, since they may be wrong.\n'
                 + json.dumps(findings, ensure_ascii=False) + '\n')
    if candidate is not None:
        text += (f'Inspect ONLY candidate [step {candidate}] using the full supplied log for context. '
                 'is_decisive=true iff this candidate is the earliest error that led to failure. '
                 'Do not select another step.\n')
        text += 'Output JSON: {"is_decisive": true, ' + fields + '"reason": "evidence"}'
    else:
        text += 'Output JSON: {"step": 0, ' + fields + '"reason": "evidence"}'
    return text



def sbs_instruction(t, candidate):
    text = ('[Instruction] SBS prefix evaluation. The supplied log contains only the history through '
            f'[step {candidate}]. Inspect ONLY candidate [step {candidate}] using this prefix. '
            'Set is_error=true if this latest action contains an error that can hinder solving the task; '
            'otherwise false. Do not use or assume future actions. Give reason <=40 words.\n')
    if t['benchmark'] == 'WhoWhen':
        text += 'Output JSON: {"is_error": false, "reason": "brief evidence"}'
    else:
        text += ('Also identify the error-originating module if is_error=true.\n'
                 'Output JSON: {"is_error": false, "module": "memory|reflection|plan|action|system", "reason": "brief evidence"}')
    return text


def sbs_prefix(t, candidate, log_info):
    raw = tr.render_log({**t, 'steps': t['steps'][:candidate+1]})
    budget = log_info['log_budget_bytes']
    prefix = tr.shorten_log(raw, budget)
    return prefix, {'candidate': candidate, 'log_sha256': digest(prefix),
                    'input_truncated': raw != prefix, 'original_chars': len(raw), 'prepared_chars': len(prefix)}


def parse_items(result, ids, errors, stage):
    items = result.get('items')
    if not isinstance(items, dict):
        errors[stage] = result.get('_error', 'missing items object'); items = {}
    out = {}
    for iid in ids:
        r = items.get(iid)
        if not isinstance(r, dict) or 'v' not in r or not (r.get('v') is None or type(r.get('v')) is bool):
            errors[f'{stage}:{iid}'] = 'missing or invalid item'; r = {}
        out[iid] = {'v': r.get('v'), 'why': str(r.get('why', ''))[:160]}
        if iid in L1:
            step = r.get('step')
            out[iid]['step'] = step if type(step) is int and r.get('v') is True else None
    return out


def upper_results(raw, present, gated, nsteps, errors):
    out = {}
    for iid, deps in L1.items():
        missing = [d for d in deps if d not in present]
        if gated and missing:
            out[iid] = {'status': 'INDETERMINATE', 'reason': 'dep:' + ','.join(missing), 'step': None, 'why': ''}
            continue
        r = raw.get(iid, {}); v, step = r.get('v'), r.get('step')
        if v is True and (type(step) is not int or not 0 <= step < nsteps):
            errors['L1:' + iid] = 'error verdict without valid step'; v = None
        out[iid] = {'status': 'ERROR' if v is True else 'NO_ERROR' if v is False else 'INDETERMINATE',
                    'reason': None if v is not None else 'llm', 'step': step if v is True else None,
                    'why': r.get('why', '')}
    return out


def findings_block(l0, l1):
    return {'L0': {i: {'question': EN[i], **r} for i, r in l0.items() if r['v'] is not None},
            'L1': {i: {'question': EN[i], **r} for i, r in l1.items() if r['status'] != 'INDETERMINATE'}}


def parse_pred(res, t, errors):
    if '_error' in res: errors['attribution'] = res['_error']
    s = res.get('step')
    if type(s) is not int or not 0 <= s < len(t['steps']):
        errors['attribution'] = errors.get('attribution', 'invalid or missing step'); s = None
    out = {'step': s, 'reason': str(res.get('reason', ''))[:2000]}
    if t['benchmark'] == 'WhoWhen':
        a = res.get('agent')
        if a not in {s.get('agent') for s in t['steps']}: errors['agent'] = 'missing or unknown agent'
        out['agent'] = a
    else:
        m = str(res.get('module', '')).lower(); m = {'planning': 'plan'}.get(m, m)
        if m not in ('memory', 'reflection', 'plan', 'action', 'system'): errors['module'] = 'missing or unknown module'
        out['module'] = m
    return out


class StrictLLM(tr.LLM):
    """Never trim an individual request: all arms see the same prepared log."""
    def __init__(self, args):
        super().__init__(args.model, args.temperature, args.max_tokens, args.reasoning, True, args.cache)
        if not self.ctx: raise tr.FatalAPIError('Model context metadata required')
        if args.max_tokens > self.max_out: raise tr.FatalAPIError(f'Output limit exceeds model maximum {self.max_out}')
        supported = set(tr.model_table()[self.model].get('supported_parameters', []))
        if args.api_seed is not None:
            if 'seed' not in supported: raise tr.FatalAPIError('Requested --api-seed unsupported; omit explicitly')
            self.params['seed'] = args.api_seed
        if args.require_temperature and 'temperature' not in self.params:
            raise tr.FatalAPIError('Temperature unsupported; omit --require-temperature to record this deviation')
        self.provider = {'require_parameters': True}
        if args.provider: self.provider.update({'only': [args.provider], 'allow_fallbacks': False})

    def _body(self, log, instruction):
        body = super()._body(log, instruction); body['provider'] = self.provider
        return body

    def ask(self, log, instruction, attempts=2):
        usage = {'calls': 0}; records = []
        for _ in range(attempts):
            try: body = self._body(log, instruction)
            except tr.InputTooLongError as exc: return {'_error': str(exc)}, usage, records
            response = self._post(body); usage['calls'] += 1
            u = response.get('usage') or {}; details = u.get('prompt_tokens_details') or {}
            tr.add_usage(usage, {'cost': u.get('cost'), 'prompt_tokens': u.get('prompt_tokens'),
                                'completion_tokens': u.get('completion_tokens'), 'cached_tokens': details.get('cached_tokens')})
            choice = (response.get('choices') or [{}])[0]; raw = (choice.get('message') or {}).get('content') or ''
            records.append({'response_id': response.get('id'), 'actual_model': response.get('model'),
                            'provider': response.get('provider'), 'finish_reason': choice.get('finish_reason'),
                            'raw_output': raw, 'usage': u, 'instruction_sha256': digest(instruction), 'log_sha256': digest(log)})
            if '_error' in response: return response, usage, records
            parsed = tr.extract_json(raw)
            if choice.get('finish_reason') == 'length':
                return {'_error': 'output truncated (finish_reason=length)'}, usage, records
            if isinstance(parsed, dict): return parsed, usage, records
        return {'_error': 'json_parse_failed'}, usage, records


def shared_log(t, context, max_tokens, instruction_reserve=32768):
    full = tr.render_log(t)
    fixed = len((tr.SYSTEM + '[Execution Log]\n').encode()) + 2048
    budget = context - fixed - max_tokens - instruction_reserve
    if budget < 128: raise ValueError('Context too small for fixed instruction/output reserve')
    log = tr.shorten_log(full, budget)
    return log, {'log_sha256': digest(log), 'input_truncated': log != full,
                 'original_chars': len(full), 'prepared_chars': len(log),
                 'original_bytes': len(full.encode()), 'prepared_bytes': len(log.encode()),
                 'log_budget_bytes': budget, 'instruction_reserve_bytes': instruction_reserve}


def execute(t, methods, llm, log, log_info):
    shared0 = None
    if set(methods) & {'proposed', 'all12'}:
        res, usage, audit = llm.ask(log, l0_instruction()); err = {}
        l0 = parse_items(res, L0, err, 'L0'); shared0 = (l0, usage, audit, err)
    rows = []
    for method in methods:
        errors, usage, audit = {}, {}, []
        row = {'trace_id': t['trace_id'], 'benchmark': t['benchmark'], 'subset': t['subset'],
               'method': method, 'model': llm.model, 'log': log_info}
        def call(instruction, stage):
            r, u, a = llm.ask(log, instruction); tr.add_usage(usage, u)
            audit.extend(dict(record, stage=stage) for record in a)
            return r
        if method in ('proposed', 'all12'):
            l0, u0, a0, e0 = shared0; errors.update(e0); tr.add_usage(usage, u0)
            audit.extend(dict(record, stage='L0_shared') for record in a0)
            present = {i for i, r in l0.items() if r['v'] is True}
            ids = [i for i, deps in L1.items() if method == 'all12' or set(deps) <= present]
            raw = parse_items(call(upper_instruction(ids), 'L1'), ids, errors, 'L1') if ids else {}
            l1 = upper_results(raw, present, method == 'proposed', len(t['steps']), errors)
            row.update({'l0': l0, 'l1': l1, 'asked': ids,
                        'diagnostic_coverage': sum(set(deps) <= present for deps in L1.values()) / 12,
                        'assessable_fraction': sum(r['status'] != 'INDETERMINATE' for r in l1.values()) / 12,
                        'shared_l0_cost': True, 'findings_layers': ['L0', 'L1']})
            result = call(attribution_instruction(t, findings_block(l0, l1)), 'attribution')
        elif method == 'aao': result = call(attribution_instruction(t), 'attribution')
        else:
            result = {'step': None}; prefix_records = []
            for step in t['steps']:
                prefix, prefix_info = sbs_prefix(t, step['i'], log_info)
                r, u, a = llm.ask(prefix, sbs_instruction(t, step['i']))
                tr.add_usage(usage, u)
                audit.extend(dict(record, stage=f'sbs:{step["i"]}') for record in a)
                prefix_records.append(prefix_info)
                if '_error' in r or type(r.get('is_error')) is not bool:
                    errors['sbs'] = r.get('_error', 'missing boolean is_error'); break
                if r['is_error']:
                    result = {**r, 'step': step['i']}
                    if t['benchmark'] == 'WhoWhen': result['agent'] = step.get('agent')
                    break
            row['sbs_prefixes'] = prefix_records
            row['sbs_truncated_calls'] = sum(p['input_truncated'] for p in prefix_records)
            if result.get('step') is None and not errors: row['abstained'] = True
        row['pred'] = parse_pred(result, t, errors)
        if row.get('abstained'):
            errors.pop('attribution', None); errors.pop('agent', None); errors.pop('module', None)
        row.update({'usage': usage, 'audit': audit})
        if errors: row['errors'] = errors
        rows.append(row)
    return rows


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))
            if p.name not in ('test_offline.py', 'evaluate.py')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=os.environ.get('DEFAULT_MODEL'))
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    ap.add_argument('--run-id', default='r1', help='distinct ID per repetition')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--require-temperature', action='store_true')
    ap.add_argument('--api-seed', type=int)
    ap.add_argument('--provider', help='optional pinned provider slug')
    ap.add_argument('--reasoning', choices=['minimal', 'low', 'medium', 'high', 'xhigh'])
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--cache', choices=['auto', 'on', 'off'], default='auto')
    ap.add_argument('--subset', action='append', choices=['AEB/ALFWorld', 'AEB/GAIA', 'WhoWhen/HC', 'WhoWhen/AG'])
    ap.add_argument('--sample', type=int)
    ap.add_argument('--selection-seed', type=int, default=20261227)
    ap.add_argument('--context-budget', type=int, help='optional same context budget across models')
    ap.add_argument('--instruction-reserve', type=int, default=32768)
    ap.add_argument('--run', action='store_true', help='PAID inference; default offline preview')
    args = ap.parse_args()
    if len(set(args.methods)) != len(args.methods): ap.error('duplicate methods')
    if args.max_tokens < 1 or not 0 <= args.temperature <= 2: ap.error('invalid temperature/output budget')
    if args.instruction_reserve < 32768: ap.error('instruction reserve must be at least 32768 bytes')
    if not args.run_id or tr.safe_name(args.run_id) != args.run_id: ap.error('invalid run ID')
    all_rows = load_data()
    rows = [t for t in all_rows if not args.subset or f'{t["benchmark"]}/{t["subset"]}' in args.subset]
    if args.sample is not None:
        if not 1 <= args.sample <= len(rows): ap.error('sample out of range')
        selected = set(random.Random(args.selection_seed).sample([t['trace_id'] for t in rows], args.sample))
        rows = [t for t in rows if t['trace_id'] in selected]
    print(json.dumps({'n': len(rows), 'groups': {str(k):v for k,v in counts(rows).items()},
                      'methods': args.methods, 'run_id': args.run_id}, ensure_ascii=False))
    if not args.run:
        print('OFFLINE PREVIEW: no network or inference. Use --run for paid calls.')
        for method in args.methods:
            print('\nMETHOD', method)
            print(upper_instruction(list(L1)) if method in ('proposed', 'all12') else
                  sbs_instruction(rows[0], 0) if method == 'sbs' else attribution_instruction(rows[0]))
        print('SBS worst-case calls:', sum(len(t['steps']) for t in rows))
        print('Valid gold steps:', sum(t['gold'].get('step') is not None for t in rows))
        if args.context_budget:
            prepared = [shared_log(t, args.context_budget, args.max_tokens, args.instruction_reserve)[1] for t in rows]
            print('Common-budget log plan:', json.dumps({'context': args.context_budget, 'truncated_n': sum(i['input_truncated'] for i in prepared), 'total_n': len(prepared)}))
        return
    if not args.model: ap.error('--model or DEFAULT_MODEL required')
    llm = StrictLLM(args); context = args.context_budget or llm.ctx
    if context > llm.ctx: ap.error('common context budget exceeds model context')
    prepared = [(t, *shared_log(t, context, args.max_tokens, args.instruction_reserve)) for t in rows]
    for t, log, info in prepared:
        fake0 = {i: {'v': True, 'why': chr(0x10ffff)*160} for i in L0}
        fake1 = {i: {'status': 'ERROR', 'reason': None, 'step': len(t['steps'])-1, 'why': chr(0x10ffff)*160} for i in L1}
        insts = [l0_instruction(), upper_instruction(list(L1)), attribution_instruction(t, findings_block(fake0, fake1)),
                 sbs_instruction(t, len(t['steps'])-1)]
        if max(len(s.encode()) for s in insts) > args.instruction_reserve:
            ap.error('instruction reserve too small; increase before running all arms')
    config = {**vars(args), 'context_used': context, 'protocol': PROTOCOL,
              'dataset_sha256': digest(all_rows), 'source_sha256': source_hashes(),
              'selected_ids': [t['trace_id'] for t in rows], 'sent_parameters': llm.params,
              'skipped_parameters': llm.skipped, 'provider_routing': llm.provider,
              'model_info': tr.model_table()[llm.model],
              'log_hashes': {t['trace_id']: info['log_sha256'] for t, _, info in prepared}}
    fingerprint = digest({k:v for k,v in config.items() if k not in ('model_info', 'run')})
    folder = ROOT/'results'/tr.safe_name(args.model)/args.run_id; manifest_path = folder/'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['fingerprint'] != fingerprint: ap.error('Settings/code/data changed. Use a NEW --run-id.')
    else:
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({'fingerprint': fingerprint, 'created_utc': datetime.now(timezone.utc).isoformat(),
                                             'config': config}, ensure_ascii=False, indent=2), encoding='utf-8')
    output = folder/'results.jsonl'
    latest = {(r['trace_id'], r['method']): r for r in tr.read_jsonl(str(output))} if output.exists() else {}
    pending = [(t, log, info) for t, log, info in prepared if not all((t['trace_id'], m) in latest and
               not latest[t['trace_id'],m].get('errors') for m in args.methods)]
    print(f'{len(pending)} traces pending; truncated logs: {sum(i[2]["input_truncated"] for i in prepared)}')
    with output.open('a', encoding='utf-8') as f:
        for number, (t, log, info) in enumerate(pending, 1):
            methods = list(args.methods); random.Random(digest([args.run_id, t['trace_id']])).shuffle(methods)
            for row in execute(t, methods, llm, log, info):
                row.update({'run_id': args.run_id, 'fingerprint': fingerprint})
                f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
            print(f'{number}/{len(pending)} {t["trace_id"]}', flush=True)
    print('Saved:', output)


if __name__ == '__main__':
    try: main()
    except (tr.FatalAPIError, ValueError) as exc: sys.exit(str(exc))
