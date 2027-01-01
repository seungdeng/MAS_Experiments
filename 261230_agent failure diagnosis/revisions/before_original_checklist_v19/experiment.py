"""Original Gemini 3.7 execution with three conditions. Paid calls require --run."""
import argparse
import hashlib
import json
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import common as tr
import checklist as ck
import ckl_judge
import attribute
import source_labels
import evidence_judge
import all_at_once_original
import checklist_alignment
import response_parsing
from methods import *
ROOT=Path(__file__).resolve().parent
PROTOCOL='2026-12-31-v18-response-and-evidence-repair'
ALLOWED={('AEB','ALFWorld'):100,('AEB','GAIA'):50,('WhoWhen','HC'):58,('WhoWhen','AG'):126}


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def verify_original_code():
    ledger=json.loads((ROOT/'docs/original_code_hashes.json').read_text(encoding='utf-8'))
    for name,expected in ledger['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Original engine changed: '+name)
    return ledger


def load_data():
    provenance=json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
    p=ROOT/'data/traces.jsonl'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=provenance['snapshot_sha256']:
        raise ValueError('Frozen data checksum mismatch')
    rows=tr.read_jsonl(str(p));source_labels.validate(ROOT,rows,provenance)
    if dict(Counter((r['benchmark'],r['subset']) for r in rows))!=ALLOWED or len({r['trace_id'] for r in rows})!=334:
        raise ValueError('Only the fixed 334 traces are allowed')
    return rows


def source_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))
            if p.name not in ('evaluate.py','test_offline.py')}


def full_log(trace):
    head=[]
    if trace.get('task_spec'):head.append('[TASK] '+trace['task_spec'])
    if trace.get('meta'):head.append('[META] '+', '.join(f'{k}={v}' for k,v in trace['meta'].items()))
    blocks=[]
    for s in trace['steps']:
        text=f"[step {s['i']}] ({s.get('agent','')}) "+(s.get('content') or '')
        if s.get('obs'):text+='\n  <obs> '+s['obs']
        blocks.append(text)
    return '\n'.join(head+blocks)


def log_info(trace):
    original=full_log(trace);prepared=tr.render_log(trace)
    return {'log_sha256':digest(prepared),'input_truncated':prepared!=original,
            'original_chars':len(original),'prepared_chars':len(prepared),
            'original_bytes':len(original.encode()),'prepared_bytes':len(prepared.encode())}


class ObservedClient:
    """Record the original client requests without altering their bodies or parsed values."""
    def __init__(self,client):
        self.client=client;self.local=threading.local();original_post=client._post
        def observed_post(body):
            response=original_post(body)
            choice=(response.get('choices') or [{}])[0]
            record={'response_id':response.get('id'),'actual_model':response.get('model'),
                    'provider':response.get('provider'),'finish_reason':choice.get('finish_reason'),
                    'raw_output':(choice.get('message') or {}).get('content'),
                    'usage':response.get('usage') or {},'stage':getattr(self.local,'stage',''),
                    'request_body':body,'request_sha256':digest(body)}
            if not hasattr(self.local,'records'):self.local.records=[]
            self.local.records.append(record)
            return response
        client._post=observed_post
    def __getattr__(self,name):return getattr(self.client,name)
    def begin(self):self.local.records=[]
    def records(self):return list(getattr(self.local,'records',[]))
    def ask(self,log,instruction,*args,**kwargs):
        self.local.stage=instruction.split('\n',1)[0]
        before=len(getattr(self.local,'records',[]))
        result,usage=self.client.ask(log,instruction,*args,**kwargs)
        error=result.get('_error','')
        records=getattr(self.local,'records',[])[before:]
        if error=='json_parse_failed' or str(error).startswith('finish_reason=length'):
            if records:
                recovered=response_parsing.extract_items_json(records[-1].get('raw_output') or '')
                if recovered is not None:
                    result=recovered;records[-1]['complete_json_recovery']=response_parsing.VERSION
        return result,{**usage,'calls':len(getattr(self.local,'records',[]))-before}


def proposed_trace(llm,trace):
    return evidence_judge.proposed_trace(llm,trace,ckl_judge.judge_trace)


def all_items_trace(llm,trace):
    """Condition C: grounded L1/L2 batches; bypass L0/gating only."""
    adapter=evidence_judge.GroundedClient(llm,trace)
    row={'trace_id':trace['trace_id'],'benchmark':trace['benchmark'],'subset':trace['subset'],
         'model':llm.model,'l0':None,'asked':{}}
    log=tr.render_log(trace);usage={};errors={}
    for layer in ('L1','L2'):
        ids=list(ck.UPPER[layer]);row['asked'][layer]=ids
        result,u=adapter.ask(log,ckl_judge.instr_upper(layer,ids));tr.add_usage(usage,u)
        if '_error' in result:errors[layer]=result['_error']
        items=result.get('items') if isinstance(result.get('items'),dict) else {}
        # Full set disables dependency filtering in the original resolver; no L0 values are inferred or supplied.
        row[layer.lower()]=ck.resolve(layer,set(ck.L0),items)
    row['usage']=usage
    if errors:row['errors']=errors
    return adapter.annotate(row)


def completed(path):return tr.done_ids(str(path))


def phase(rows,path,fn,args,stamp):
    done=completed(path);pending=[t for t in rows if t['trace_id'] not in done]
    print(f'{stamp}: {len(rows)-len(pending)} complete; {len(pending)} pending',flush=True)
    if not pending:return
    path.parent.mkdir(parents=True,exist_ok=True)
    tr.run_jobs(pending,fn,str(path),args.workers)


def attribution_job(trace,method,llm,args,fingerprint,logs,diagnosis=None):
    llm.begin()
    opts={'view':'applicable','layers':('L1','L2'),'indet':False}
    if method!=ALL_AT_ONCE and diagnosis is None:raise ValueError('Checklist condition requires saved diagnosis')
    findings='' if method==ALL_AT_ONCE else checklist_alignment.build_extension(trace,diagnosis)
    row=all_at_once_original.run(llm,trace,findings=findings)
    row['method']=method
    row.update({'run_id':args.run_id,'fingerprint':fingerprint,'log':logs[trace['trace_id']],
                'attribution_method':ALL_AT_ONCE,'diagnostic_condition':SPECS[method][1],
                'audit':llm.records()})
    if diagnosis is not None:
        row['ckl_opts']={**opts,'layers':list(opts['layers'])}
        row['ckl_model']=diagnosis.get('model')
        row['alignment_version']=checklist_alignment.VERSION
        row['alignment_instruction']=checklist_alignment.alignment_instruction(trace)
        for key in ('l0','l1','l2','asked'):row[key]=diagnosis.get(key)
        # Preserve original attribution error/scoring semantics: diagnostic failures are recorded separately.
        if diagnosis.get('errors'):row['diagnostic_errors']=diagnosis['errors']
        usage={};tr.add_usage(usage,diagnosis.get('usage',{}));tr.add_usage(usage,row['usage']);row['usage']=usage
        row['audit']=(diagnosis.get('audit') or [])+row['audit']
        states=[r for layer in ('l1','l2') for r in (diagnosis.get(layer) or {}).values()]
        row['assessable_fraction']=sum(r['status']!=ck.INDET for r in states)/12
        if method==PROPOSED_ALL_AT_ONCE:
            present=ck.l0_present(diagnosis.get('l0'))
            row['diagnostic_coverage']=sum(len(ck.askable(layer,present)) for layer in ('L1','L2'))/12
        else:row['diagnostic_coverage']=None
        row['findings_layers']=['L1','L2']
        for key in ('evidence_version','raw_diagnostic_items','evidence_validation','evidence_rejected_ids','evidence_accepted_ids'):
            row[key]=diagnosis.get(key)
        checked=len(diagnosis.get('evidence_validation') or {})
        row['diagnostic_validation_acceptance_fraction']=len(diagnosis.get('evidence_accepted_ids') or [])/checked if checked else None
        supplied=sum(len(r.get('evidence') or []) for r in (diagnosis.get('raw_diagnostic_items') or {}).values() if isinstance(r,dict) and isinstance(r.get('evidence'),list))
        matched=sum(len(r.get('evidence') or []) for r in (diagnosis.get('evidence_validation') or {}).values())
        row['citation_match_fraction']=matched/supplied if supplied else None
    return row


def run_experiment(rows,llm,args,folder,fingerprint):
    from progressive import run_stage
    return run_stage(sys.modules[__name__],rows,llm,args,folder,fingerprint)


def main():
    from progressive import selection_order,DEFAULT_SEED,STAGES,check_stage,run_lock
    ledger=verify_original_code()
    ap=argparse.ArgumentParser(description=__doc__);tr.add_llm_args(ap)
    ap.add_argument('--run-id',default='repaired_alignment_r1')
    ap.add_argument('--stage',type=int,choices=STAGES,default=40,help='nested selection: 40 (default), 80, or 334; same run ID to expand')
    ap.add_argument('--selection-seed',type=int,default=DEFAULT_SEED)
    ap.add_argument('--run',action='store_true')
    args=ap.parse_args()
    if not args.run_id or tr.safe_name(args.run_id)!=args.run_id:ap.error('Invalid run ID')
    if args.workers<1:ap.error('workers must be positive')
    all_rows=load_data();rows=selection_order(all_rows,args.selection_seed);target=rows[:min(args.stage,len(rows))]
    for trace in rows:checklist_alignment.validate_trace(trace)
    print(json.dumps({'stage':args.stage,'n':len(target),'full_n':len(rows),'groups':{'/'.join(k):v for k,v in Counter((t['benchmark'],t['subset']) for t in target).items()},
        'methods':METHODS,'workers':args.workers,'evidence_version':evidence_judge.VERSION,'attribution_findings_layers':['L1','L2'],
        'diagnostic_batches':'original L0 -> L1 (3 items) -> L2 (9 items)','run_id':args.run_id},ensure_ascii=False))
    if not args.run:return
    args.model=args.model or tr.os.environ.get('DEFAULT_MODEL')
    if not args.model:ap.error('Set DEFAULT_MODEL or pass --model')
    folder=ROOT/'results'/tr.safe_name(args.model)/args.run_id
    check_stage(folder,args.stage)
    client=tr.make_llm(args);llm=ObservedClient(client);args.model=llm.model
    folder=ROOT/'results'/tr.safe_name(args.model)/args.run_id
    check_stage(folder,args.stage)
    fixed_args={k:v for k,v in vars(args).items() if k!='stage'}
    config={**fixed_args,'protocol':PROTOCOL,'methods':list(METHODS),'source_sha256':source_hashes(),
            'dataset_sha256':digest(all_rows),'selected_ids':[t['trace_id'] for t in rows],
            'selection_plan':{'algorithm':'seeded SHA256 sort within subset, round-robin groups','seed':args.selection_seed,'stages':list(STAGES)},
            'log_hashes':{t['trace_id']:log_info(t)['log_sha256'] for t in rows},
            'source_commit':ledger['source_commit'],'context_used':llm.ctx,'instruction_reserve':None,
            'sent_parameters':llm.params,'skipped_parameters':llm.skipped,'model_info':tr.model_table().get(llm.model),
            'attribution_input_layers':{ALL_AT_ONCE:[],PROPOSED_ALL_AT_ONCE:['L1','L2'],ALL_ITEMS_ALL_AT_ONCE:['L1','L2']},
            'evidence_policy':{'version':evidence_judge.VERSION,'validation':'ERROR requires exact visible step/source citations; NO_ERROR permits absent evidence; supplied citations are validated; not semantic proof','result_source_aliases':'observation/tool_response only when the exact quote exists in the same-step recorded result source',
                               'result_source_required_items':sorted(evidence_judge.RESULT_REQUIRED),
                               'comparison_required_items':sorted(evidence_judge.COMPARISON_REQUIRED),
                               'history_required_items':sorted(evidence_judge.HISTORY_REQUIRED)},
            'baseline_policy':{**all_at_once_original.provenance(),'function':'all_at_once','answer_condition':'blank task answer','prompt':'original AST and original two messages','scope':'same original system, log, task and output instructions for A/B/C; B/C append checklist findings only','data_adaptation':'existing field caps; AEB normalized step-to-history adapter; no entry dropping','request_changes':'all final attributions use OpenRouter without forced JSON; existing model parameters except response_format','checklist_extension':'shared benchmark alignment and validated entry index map + applicable L1/L2 findings; appended after entire original prompt; no L0; INDETERMINATE omitted'},
            'alignment_policy':{'version':checklist_alignment.VERSION,'scope':'B/C extension only; identical guidance by benchmark for both conditions','mapping':'validate each diagnostic index, speaker and clipped content against actual final history entry','baseline':'unchanged upstream system/user; no alignment extension','empty_findings':'retain benchmark guidance; explicitly state no assessable findings','interpretation':'A vs B/C compares checklist plus alignment; B vs C compares L0 selection under same alignment'},
            'response_parser_policy':{'version':response_parsing.VERSION,'final_answer':'last labeled answer outside thought blocks; no step renumbering','diagnostic_json':'last complete items object; never invent missing braces or values'},
            'diagnostic_error_policy':'record separately; scoring uses predicted step only',
            'evaluation_policy':{'original_labels':'unchanged','out_of_range_original_step':'incorrect; included in denominator'}}
    fingerprint=digest({k:v for k,v in config.items() if k not in ('model_info','run')})
    with run_lock(folder):
        manifest=folder/'manifest.json'
        if manifest.exists():
            previous=json.loads(manifest.read_text(encoding='utf-8'))
            if previous['fingerprint']!=fingerprint:ap.error('Code/settings/selection changed; use a new run ID')
        else:
            manifest.write_text(json.dumps({'fingerprint':fingerprint,'created_utc':datetime.now(timezone.utc).isoformat(),
                'initial_stage':args.stage,'config':config},ensure_ascii=False,indent=2),encoding='utf-8')
        return run_experiment(rows,llm,args,folder,fingerprint)


if __name__=='__main__':
    try:sys.exit(main() or 0)
    except (ValueError,tr.FatalAPIError) as error:sys.exit(str(error))
