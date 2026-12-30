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
from methods import *
ROOT=Path(__file__).resolve().parent
PROTOCOL='2026-12-30-v11-selected-findings-only'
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
        return result,{**usage,'calls':len(getattr(self.local,'records',[]))-before}


def all_items_trace(llm,trace):
    """Condition C: same original L1/L2 prompts and batches; bypass L0/gating only."""
    row={'trace_id':trace['trace_id'],'benchmark':trace['benchmark'],'subset':trace['subset'],
         'model':llm.model,'l0':None,'asked':{}}
    log=tr.render_log(trace);usage={};errors={}
    for layer in ('L1','L2'):
        ids=list(ck.UPPER[layer]);row['asked'][layer]=ids
        result,u=llm.ask(log,ckl_judge.instr_upper(layer,ids));tr.add_usage(usage,u)
        if '_error' in result:errors[layer]=result['_error']
        items=result.get('items') if isinstance(result.get('items'),dict) else {}
        # Full set disables dependency filtering in the original resolver; no L0 values are inferred or supplied.
        row[layer.lower()]=ck.resolve(layer,set(ck.L0),items)
    row['usage']=usage
    if errors:row['errors']=errors
    return row


def completed(path):return tr.done_ids(str(path))


def phase(rows,path,fn,args,stamp):
    done=completed(path);pending=[t for t in rows if t['trace_id'] not in done]
    print(f'{stamp}: {len(rows)-len(pending)} complete; {len(pending)} pending',flush=True)
    if not pending:return
    path.parent.mkdir(parents=True,exist_ok=True)
    tr.run_jobs(pending,fn,str(path),args.workers)


def run_experiment(rows,llm,args,folder,fingerprint):
    logs={t['trace_id']:log_info(t) for t in rows}
    def attribution_job(trace,method,diagnosis=None):
        llm.begin()
        original_method='aao' if method==ALL_AT_ONCE else 'ckl'
        opts={'view':'applicable','layers':('L1','L2'),'indet':False}
        row=attribute.attribute_trace(llm,trace,original_method,diagnosis,opts,label=method)
        row.update({'run_id':args.run_id,'fingerprint':fingerprint,'log':logs[trace['trace_id']],
                    'attribution_method':ALL_AT_ONCE,'diagnostic_condition':SPECS[method][1],
                    'audit':llm.records()})
        if diagnosis is not None:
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
        return row
    phase(rows,folder/'baseline.jsonl',lambda t:attribution_job(t,ALL_AT_ONCE),args,ALL_AT_ONCE)
    for method,stem,judge in ((PROPOSED_ALL_AT_ONCE,'proposed',ckl_judge.judge_trace),
                              (ALL_ITEMS_ALL_AT_ONCE,'all_items',all_items_trace)):
        diagnosis_path=folder/(stem+'_diagnostics.jsonl')
        final_path=folder/(stem+'.jsonl')
        final_done=completed(final_path)
        required=[t for t in rows if t['trace_id'] not in final_done]
        def diagnosis_job(trace):
            llm.begin();row=judge(llm,trace)
            row.update({'run_id':args.run_id,'fingerprint':fingerprint,'audit':llm.records()})
            return row
        phase(required,diagnosis_path,diagnosis_job,args,method+' diagnosis')
        diagnosis={r['trace_id']:r for r in tr.latest(tr.read_jsonl(str(diagnosis_path)))} if diagnosis_path.exists() else {}
        phase(rows,final_path,lambda t:attribution_job(t,method,diagnosis[t['trace_id']]),args,method)
    # Aggregate saved attribution rows for evaluation. This does not invoke models or change predictions.
    final=[]
    for stem in ('baseline','proposed','all_items'):
        path=folder/(stem+'.jsonl')
        if path.exists():final.extend(tr.latest(tr.read_jsonl(str(path))))
    temporary=folder/'results.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in final),encoding='utf-8')
    temporary.replace(folder/'results.jsonl')
    print('Saved:',folder/'results.jsonl')


def main():
    ledger=verify_original_code()
    ap=argparse.ArgumentParser(description=__doc__);tr.add_llm_args(ap)
    ap.add_argument('--run-id',default='l1_l2_only_r1');ap.add_argument('--run',action='store_true')
    args=ap.parse_args()
    if not args.run_id or tr.safe_name(args.run_id)!=args.run_id:ap.error('Invalid run ID')
    if args.workers<1:ap.error('workers must be positive')
    rows=load_data();print(json.dumps({'n':len(rows),'methods':METHODS,'workers':args.workers,
        'attribution_findings_layers':['L1','L2'],'diagnostic_batches':'original L0 -> L1 (3 items) -> L2 (9 items)','run_id':args.run_id},ensure_ascii=False))
    if not args.run:return
    client=tr.make_llm(args);llm=ObservedClient(client)
    args.model=llm.model
    config={**vars(args),'protocol':PROTOCOL,'methods':list(METHODS),'source_sha256':source_hashes(),
            'dataset_sha256':digest(rows),'selected_ids':[t['trace_id'] for t in rows],
            'log_hashes':{t['trace_id']:log_info(t)['log_sha256'] for t in rows},
            'source_commit':ledger['source_commit'],'context_used':llm.ctx,'instruction_reserve':None,
            'sent_parameters':llm.params,'skipped_parameters':llm.skipped,
            'model_info':tr.model_table().get(llm.model),
            'attribution_input_layers':{ALL_AT_ONCE:[],PROPOSED_ALL_AT_ONCE:['L1','L2'],ALL_ITEMS_ALL_AT_ONCE:['L1','L2']},
            'diagnostic_error_policy':'record separately; scoring uses predicted step only',
            'evaluation_policy':{'original_labels':'unchanged','out_of_range_original_step':'incorrect; included in denominator'}}
    fingerprint=digest({k:v for k,v in config.items() if k not in ('model_info','run')})
    folder=ROOT/'results'/tr.safe_name(llm.model)/args.run_id;manifest=folder/'manifest.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding='utf-8'))
        if previous['fingerprint']!=fingerprint:ap.error('Code/settings changed; use a new run ID')
    else:
        folder.mkdir(parents=True,exist_ok=True)
        manifest.write_text(json.dumps({'fingerprint':fingerprint,'created_utc':datetime.now(timezone.utc).isoformat(),'config':config},ensure_ascii=False,indent=2),encoding='utf-8')
    run_experiment(rows,llm,args,folder,fingerprint)


if __name__=='__main__':
    try:main()
    except (ValueError,tr.FatalAPIError) as error:sys.exit(str(error))
