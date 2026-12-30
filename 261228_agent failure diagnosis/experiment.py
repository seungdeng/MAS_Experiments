"""All-at-Once experiment; Step-by-Step requires explicit selection. No paid calls without --run."""
import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
import transport as tr
import step_by_step_original
import source_labels
import historical_prompts
import prompt_integrity
import legacy_limits
from checklist import L0, L1, EN

ROOT = Path(__file__).resolve().parent
ALLOWED = {('AEB', 'ALFWorld'): 100, ('AEB', 'GAIA'): 50,
           ('WhoWhen', 'HC'): 58, ('WhoWhen', 'AG'): 126}
from methods import *
PROTOCOL = '2026-12-28-v9-original-prompts-initial-input-limits'
DEFAULT_MODEL = 'google/gemini-3.7-flash'
INPUT_LIMITS = {'step_chars': 6000, 'observation_chars': 2000, 'task_chars': 6000, 'trace_chars': 300000, 'field_head_ratio': 0.7, 'whole_step_front_ratio': 0.6, 'whole_step_back_ratio': 0.4, 'omission_markers': 'identical to initial code; markers can exceed the character budget'}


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
    source_labels.validate(ROOT,rows,provenance)
    if counts(rows) != ALLOWED or len({r['trace_id'] for r in rows}) != 334:
        raise ValueError('Expected exactly the frozen 334 allowed traces')
    for t in rows:
        if [s['i'] for s in t['steps']] != list(range(len(t['steps']))):
            raise ValueError(f'Non-contiguous steps: {t["trace_id"]}')
        g = t['gold'].get('step')
        if g is not None and type(g) is not int:
            raise ValueError(f'Invalid gold step: {t["trace_id"]}')
    return rows


def l0_instruction():
    return historical_prompts.instr_l0()


def upper_instruction(ids):
    return historical_prompts.instr_upper('L1', ids)


def attribution_instruction(t, findings=None, candidate=None):
    if candidate is not None:
        raise ValueError('All-at-Once original prompt has no candidate extension')
    return historical_prompts.task_instruction(t, findings or '')



def parse_items(result, ids, errors, stage):
    items = result.get('items')
    if not isinstance(items, dict):
        errors[stage] = result.get('_error', 'missing items object'); items = {}
    out = {}
    for iid in ids:
        r = items.get(iid)
        if not isinstance(r, dict) or 'v' not in r or not (r.get('v') is None or type(r.get('v')) is bool):
            errors[f'{stage}:{iid}'] = 'missing or invalid item'; r = {}
        out[iid] = {'v': r.get('v'), 'why': r.get('why', '')}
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
    row={'l1':l1}
    if l0 is not None:
        row['l0']={old:l0[new] for old in historical_prompts.L0 for new in (historical_prompts.LEGACY_L0_IDS[old],) if new in l0}
        layers=('L0','L1')
    else:
        layers=('L1',)
    return historical_prompts.checklist_block(row,view='applicable',layers=layers,indet=False)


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


def output_limit(value):
    if value == 'max':
        return value
    try:
        limit = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('use max or a positive integer')
    if limit < 1:
        raise argparse.ArgumentTypeError('use max or a positive integer')
    return limit


class StrictLLM(tr.LLM):
    """Never trim an individual request: all arms see the same prepared log."""
    def __init__(self, args):
        super().__init__(args.model, args.temperature, args.max_tokens, args.reasoning, True, args.cache)
        if not self.ctx: raise tr.FatalAPIError('Model context metadata required')
        if args.max_tokens == 'max':
            info = tr.model_table().get(self.model) or {}
            maximum = (info.get('top_provider') or {}).get('max_completion_tokens')
            if type(maximum) is not int or maximum < 1:
                raise tr.FatalAPIError('Model maximum output metadata unavailable; specify --max-tokens explicitly')
            args.max_tokens = maximum
            self.max_tokens = maximum
        if args.max_tokens > self.max_out: raise tr.FatalAPIError(f'Output limit exceeds model maximum {self.max_out}')
        supported = set(tr.model_table()[self.model].get('supported_parameters', []))
        if args.api_seed is not None:
            if 'seed' not in supported: raise tr.FatalAPIError('Requested --api-seed unsupported; omit explicitly')
            self.params['seed'] = args.api_seed
        if args.require_temperature and 'temperature' not in self.params:
            raise tr.FatalAPIError('Temperature unsupported; omit --require-temperature to record this deviation')
        self.step_by_step_context = args.context_budget or self.ctx
        self.provider = {'require_parameters': True}
        if args.provider: self.provider.update({'only': [args.provider], 'allow_fallbacks': False})

    def _body(self, log, instruction):
        body = super()._body(log, instruction); body['provider'] = self.provider
        return body

    def ask_messages(self, messages):
        params={k:v for k,v in self.params.items() if k!='response_format'}
        context=getattr(self,'step_by_step_context',self.ctx)
        estimate=sum(len(m['content'].encode('utf-8')) for m in messages)+2048+self.max_tokens
        if estimate>context:
            return {'_error':'input_too_long: original Step-by-Step prompt preserved without trimming'}, {'calls':0}, []
        body={'model':self.model,'messages':messages,'max_tokens':self.max_tokens,'provider':self.provider,**params}
        response=self._post(body)
        usage={'calls':1};u=response.get('usage') or {}
        tr.add_usage(usage,{'cost':u.get('cost'),'prompt_tokens':u.get('prompt_tokens'),
                            'completion_tokens':u.get('completion_tokens')})
        choice=(response.get('choices') or [{}])[0];raw=(choice.get('message') or {}).get('content')
        audit=[{'response_id':response.get('id'),'actual_model':response.get('model'),'provider':response.get('provider'),
                'finish_reason':choice.get('finish_reason'),'raw_output':raw,'usage':u,
                'messages_sha256':digest(messages),'response_format_forced':False}]
        if '_error' in response:return response,usage,audit
        if not isinstance(raw,str):return {'_error':'missing text response'},usage,audit
        # Upstream returns stripped text even on length finish; do not silently change its parsing rules.
        return {'text':raw.strip()},usage,audit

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
    limited = legacy_limits.render_log(t)
    fixed = len((tr.SYSTEM + '[Execution Log]\n').encode()) + 2048
    budget = context - fixed - max_tokens - instruction_reserve
    if budget < 128: raise ValueError('Context too small for fixed instruction/output reserve')
    log = tr.shorten_log(limited, budget)
    return log, {'log_sha256': digest(log), 'input_truncated': log != full,
                 'original_chars': len(full), 'prepared_chars': len(log),
                 'legacy_limited_chars':len(limited),'legacy_input_truncated':limited!=full,
                 'legacy_net_chars_removed':max(0,len(full)-len(limited)),
                 'context_input_truncated':log!=limited,'input_limits':INPUT_LIMITS,
                 'original_bytes': len(full.encode()), 'prepared_bytes': len(log.encode()),
                 'log_budget_bytes': budget, 'instruction_reserve_bytes': instruction_reserve}


def diagnostic_pass(t,llm,log,condition,observability=None):
    errors={};usage={};audit=[]
    filtered=condition=='Proposed'
    l0=None;present=set()
    if filtered:
        if observability is None:
            result,usage0,audit0=llm.ask(log,l0_instruction());errors0={}
            if isinstance(result.get('items'),dict):
                result={**result,'items':{historical_prompts.LEGACY_L0_IDS.get(i,i):r for i,r in result['items'].items()}}
            l0=parse_items(result,L0,errors0,'L0')
            observability=(l0,usage0,audit0,errors0)
        l0,usage0,audit0,errors0=observability
        errors.update(errors0);tr.add_usage(usage,usage0)
        audit.extend(dict(r,stage='L0 observability') for r in audit0)
        present={i for i,r in l0.items() if r['v'] is True}
    else:
        # All 12 Diagnostic Items bypasses L0 entirely, including cached results.
        observability=None
    ids=[i for i,deps in L1.items() if not filtered or set(deps)<=present]
    raw={}
    if ids:
        result,upper_usage,upper_audit=llm.ask(log,upper_instruction(ids))
        tr.add_usage(usage,upper_usage);audit.extend(dict(r,stage='L1 error assessment') for r in upper_audit)
        raw=parse_items(result,ids,errors,'L1')
    l1=upper_results(raw,present,filtered,len(t['steps']),errors)
    detail={'l0':l0,'l1':l1,'asked':ids,
            'diagnostic_coverage':sum(set(deps)<=present for deps in L1.values())/12 if filtered else None,
            'assessable_fraction':sum(r['status']!='INDETERMINATE' for r in l1.values())/12,
            'shared_l0_cost':False,'findings_layers':['L0','L1'] if filtered else ['L1']}
    return detail,usage,audit,errors,observability


def prefix_trace(t,candidate):
    source=step_by_step_original.input_for_trace(t)
    field='role' if t['benchmark']=='WhoWhen' and t['subset']=='HC' else 'name'
    return {'benchmark':t['benchmark'],'subset':t['subset'],'trace_id':t['trace_id'],
            'task_spec':source.get('question',''),'meta':{},
            'steps':[{'i':i,'agent':entry.get(field,'Unknown Agent'),'content':entry.get('content','') or '','obs':''}
                     for i,entry in enumerate(source['history'][:candidate+1])]}


def execute(t,methods,llm,log,log_info,progress=None):
    entire_observability=None;entire_diagnostics={}
    prefix_observability={};prefix_diagnostics={};rows=[]
    for method in methods:
        backend,condition=SPECS[method]
        if progress:progress({'event':'method_start','method':method})
        errors={};usage={};audit=[]
        row={'trace_id':t['trace_id'],'benchmark':t['benchmark'],'subset':t['subset'],
             'method':method,'attribution_method':backend,'diagnostic_condition':condition,
             'model':llm.model,'log':log_info}
        if backend==ALL_AT_ONCE:
            findings=None
            if condition!='Baseline':
                if condition not in entire_diagnostics:
                    diagnostic=diagnostic_pass(t,llm,log,condition,entire_observability)
                    entire_observability=diagnostic[4];entire_diagnostics[condition]=diagnostic
                detail,diagnostic_usage,diagnostic_audit,diagnostic_errors,_=entire_diagnostics[condition]
                row.update(detail);row['checklist_scope']='entire supplied log'
                tr.add_usage(usage,diagnostic_usage);audit.extend(diagnostic_audit);errors.update(diagnostic_errors)
                findings=findings_block(detail['l0'],detail['l1'])
            result,attribution_usage,attribution_audit=llm.ask(log,attribution_instruction(t,findings))
            tr.add_usage(usage,attribution_usage)
            audit.extend(dict(r,stage='All-at-Once failure attribution') for r in attribution_audit)
        else:
            visited=[];diagnostic_usage={};diagnostic_audit=[];diagnostic_errors={}
            def findings_provider(candidate):
                if progress:progress({'event':'prefix_diagnosis','method':method,'candidate':candidate})
                key=(candidate,condition)
                if key not in prefix_diagnostics:
                    prefix=prefix_trace(t,candidate);prefix_log=tr.render_log(prefix)
                    diagnostic=diagnostic_pass(prefix,llm,prefix_log,condition,prefix_observability.get(candidate))
                    prefix_observability[candidate]=diagnostic[4];prefix_diagnostics[key]=diagnostic
                detail,u,a,e,_=prefix_diagnostics[key]
                visited.append({'candidate':candidate,**detail})
                tr.add_usage(diagnostic_usage,u)
                diagnostic_audit.extend(dict(r,prefix_candidate=candidate) for r in a)
                diagnostic_errors.update({f'prefix {candidate}: {k}':v for k,v in e.items()})
                return findings_block(detail['l0'],detail['l1'])
            result,detail=step_by_step_original.run(t,llm,None if condition=='Baseline' else findings_provider)
            errors.update(detail.pop('errors',{}));errors.update(diagnostic_errors)
            tr.add_usage(usage,detail.pop('usage'));tr.add_usage(usage,diagnostic_usage)
            audit.extend(detail.pop('audit'));audit.extend(diagnostic_audit);row.update(detail)
            if condition!='Baseline':
                row['checklist_scope']='history through each current candidate only'
                row['prefix_diagnostic_passes']=visited
                coverage=[r['diagnostic_coverage'] for r in visited if r['diagnostic_coverage'] is not None]
                row['prefix_diagnostic_coverage_mean']=sum(coverage)/len(coverage) if coverage else None
                row['prefix_assessable_fraction_mean']=sum(r['assessable_fraction'] for r in visited)/len(visited) if visited else None
        row['pred']=parse_pred(result,t,errors)
        if backend==STEP_BY_STEP and t['benchmark']=='AEB':
            errors.pop('module',None);row['pred']['module']=None
        if row.get('abstained'):
            errors.pop('attribution',None);errors.pop('agent',None);errors.pop('module',None)
        row.update({'usage':usage,'audit':audit})
        if errors:row['errors']=errors
        rows.append(row)
        if progress:progress({'event':'method_finished','method':method,'calls':usage.get('calls',0),'has_errors':bool(errors)})
    return rows


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))
            if p.name not in ('test_offline.py', 'evaluate.py')}


def main():
    prompt_integrity.verify(sys.modules[__name__])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=os.environ.get('DEFAULT_MODEL') or DEFAULT_MODEL, help='OpenRouter model ID (default: DEFAULT_MODEL or google/gemini-3.7-flash)')
    ap.add_argument('--methods',nargs='+',type=parse_method,default=[m for m in METHODS if SPECS[m][0]==ALL_AT_ONCE],metavar='FULL-METHOD-NAME',help='Full command names: '+', '.join(COMMAND_NAMES))
    ap.add_argument('--run-id', default='r1', help='distinct ID per repetition')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--require-temperature', action='store_true')
    ap.add_argument('--api-seed', type=int)
    ap.add_argument('--provider', help='optional pinned provider slug')
    ap.add_argument('--reasoning', choices=['minimal', 'low', 'medium', 'high', 'xhigh'])
    ap.add_argument('--max-tokens', type=output_limit, default='max', help='max (default): model maximum output from metadata; or a positive integer')
    ap.add_argument('--cache', choices=['auto', 'on', 'off'], default='auto')
    ap.add_argument('--subset', action='append', choices=['AEB/ALFWorld', 'AEB/GAIA', 'WhoWhen/HC', 'WhoWhen/AG'])
    ap.add_argument('--sample', type=int)
    ap.add_argument('--selection-seed', type=int, default=20261227)
    ap.add_argument('--context-budget', type=int, help='optional same context budget across models')
    ap.add_argument('--instruction-reserve', type=int, default=32768)
    ap.add_argument('--verbose',action='store_true',help='also print prefix diagnosis progress')
    ap.add_argument('--run', action='store_true', help='PAID inference; default offline preview')
    args = ap.parse_args()
    if len(set(args.methods)) != len(args.methods): ap.error('duplicate methods')
    if not 0 <= args.temperature <= 2: ap.error('invalid temperature/output budget')
    if args.instruction_reserve < 32768: ap.error('instruction reserve must be at least 32768 bytes')
    if not args.run_id or tr.safe_name(args.run_id) != args.run_id: ap.error('invalid run ID')
    all_rows = load_data()
    rows = [t for t in all_rows if not args.subset or f'{t["benchmark"]}/{t["subset"]}' in args.subset]
    if args.sample is not None:
        if not 1 <= args.sample <= len(rows): ap.error('sample out of range')
        selected = set(random.Random(args.selection_seed).sample([t['trace_id'] for t in rows], args.sample))
        rows = [t for t in rows if t['trace_id'] in selected]
    print(json.dumps({'model': args.model, 'n': len(rows), 'groups': {str(k):v for k,v in counts(rows).items()},
                      'methods': args.methods, 'run_id': args.run_id,'step_accuracy_denominator':len(rows),'out_of_range_original_gold_n':sum(type(t['gold'].get('step')) is int and not 0<=t['gold']['step']<len(t['steps']) for t in rows)}, ensure_ascii=False))
    if not args.run:
        print('OFFLINE PREVIEW: no network or inference. Use --run for paid calls.')
        for method in args.methods:
            print('\nMETHOD',method)
            backend,condition=SPECS[method]
            if backend==STEP_BY_STEP:
                messages=step_by_step_original.preview_messages(rows[0])
                if condition!='Baseline':
                    messages[1]['content']+='\n\n### Checklist findings (offline placeholder; evaluated separately on this prefix only)'
                print(json.dumps(messages,ensure_ascii=False,indent=2))
            elif condition!='Baseline':print(upper_instruction(list(L1)))
            else:print(attribution_instruction(rows[0]))
        if any(SPECS[m][0]==STEP_BY_STEP for m in args.methods):
            print('Step-by-Step maximum candidate checks per condition:',sum(len(t['steps']) for t in rows))
        print('Original gold preserved:',len(rows),'| In-range gold steps:',sum(type(t['gold'].get('step')) is int and 0<=t['gold']['step']<len(t['steps']) for t in rows))
        if args.context_budget and args.max_tokens == 'max':
            print('Output limit will be resolved from model metadata during --run; offline log budget is not calculated.')
        elif args.context_budget:
            prepared = [shared_log(t, args.context_budget, args.max_tokens, args.instruction_reserve)[1] for t in rows]
            print('Common-budget log plan:', json.dumps({'context': args.context_budget, 'truncated_n': sum(i['input_truncated'] for i in prepared), 'total_n': len(prepared)}))
        return
    if not args.model: ap.error('--model or DEFAULT_MODEL required')
    requested_max_tokens = args.max_tokens
    llm = StrictLLM(args); context = args.context_budget or llm.ctx
    print(f'Output limit per call: {args.max_tokens} tokens (requested: {requested_max_tokens})', flush=True)
    if context > llm.ctx: ap.error('common context budget exceeds model context')
    prepared = [(t, *shared_log(t, context, args.max_tokens, args.instruction_reserve)) for t in rows]
    for t, log, info in prepared:
        fake0 = {i: {'v': True, 'why': chr(0x10ffff)*160} for i in L0}
        fake1 = {i: {'status': 'ERROR', 'reason': None, 'step': len(t['steps'])-1, 'why': chr(0x10ffff)*160} for i in L1}
        insts = [l0_instruction(), upper_instruction(list(L1)), attribution_instruction(t, findings_block(fake0, fake1))]
        if max(len(s.encode()) for s in insts) > args.instruction_reserve:
            ap.error('instruction reserve too small; increase before running all arms')
    config = {**vars(args), 'prompt_source_commit':historical_prompts.SOURCE_COMMIT, 'requested_max_tokens': requested_max_tokens, 'input_limits':INPUT_LIMITS, 'context_used': context, 'protocol': PROTOCOL,
              'dataset_sha256': digest(all_rows), 'source_sha256': source_hashes(),
              'step_by_step_upstream': step_by_step_original.provenance(),
              'selected_ids': [t['trace_id'] for t in rows], 'sent_parameters': llm.params,
              'skipped_parameters': llm.skipped, 'provider_routing': llm.provider,
              'evaluation_policy':{'original_labels':'unchanged','out_of_range_original_step':'incorrect; included in denominator'},
              'model_info': tr.model_table()[llm.model],
              'log_hashes': {t['trace_id']: info['log_sha256'] for t, _, info in prepared}}
    fingerprint = digest({k:v for k,v in config.items() if k not in ('model_info', 'run', 'verbose')})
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
            methods = [m for m in args.methods if (t['trace_id'],m) not in latest or latest[t['trace_id'],m].get('errors')]; random.Random(digest([args.run_id, t['trace_id']])).shuffle(methods)
            def show_progress(event):
                if event['event']=='prefix_diagnosis' and not args.verbose:return
                extra=f" | candidate {event['candidate']}" if 'candidate' in event else f" | calls {event['calls']} | errors {event['has_errors']}" if 'calls' in event else ''
                print(f"[{number}/{len(pending)}] {t['trace_id']} | {event['method']} | {event['event']}{extra}",flush=True)
            for row in execute(t, methods, llm, log, info,show_progress):
                row.update({'run_id': args.run_id, 'fingerprint': fingerprint})
                f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
            print(f'{number}/{len(pending)} {t["trace_id"]}', flush=True)
    print('Saved:', output)


if __name__ == '__main__':
    try: main()
    except (tr.FatalAPIError, ValueError) as exc: sys.exit(str(exc))
