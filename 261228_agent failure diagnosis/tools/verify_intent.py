"""Read-only by default. Exercise all six paths with simulated responses; never call OpenRouter."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as ex
import evaluate as evaluation
from methods import *


class SimulatedModel:
    model='SIMULATED-IMPLEMENTATION-CHECK-NOT-AN-EXPERIMENT'
    def __init__(self,trace):self.trace=trace;self.messages=[];self.requests=[]
    def ask(self,log,instruction):
        self.requests.append((log,instruction))
        if instruction.startswith('[Instruction] L0'):
            result={'items':{i:{'v':i!='L0-04','why':'SIMULATED PREVIEW'} for i in ex.L0}}
        elif instruction.startswith('[Instruction] L1'):
            ids=re.findall(r'^- (L1-\d+):',instruction,re.M)
            result={'items':{i:{'v':False,'step':None,'why':'SIMULATED PREVIEW'} for i in ids}}
        else:
            result={'step':1,'agent':self.trace['steps'][1]['agent'],'module':'plan','reason':'SIMULATED PREVIEW'}
        return result,{'calls':1,'cost':0},[]
    def ask_messages(self,messages):
        self.messages.append(messages)
        yes='The most recent step (1)' in messages[1]['content']
        return {'text':'1. Yes.\n2. Reason: SIMULATED PREVIEW' if yes else '1. No.\n2. Reason: SIMULATED PREVIEW'},{'calls':1,'cost':0},[]


def inspect():
    data_path=ROOT/'data/traces.jsonl';before=hashlib.sha256(data_path.read_bytes()).hexdigest()
    traces=ex.load_data();selected=[]
    for group in [('WhoWhen','AG'),('WhoWhen','HC'),('AEB','ALFWorld'),('AEB','GAIA')]:
        selected.append(next(t for t in traces if (t['benchmark'],t['subset'])==group and len(t['steps'])>1))
    samples=[];prompt_sections=[]
    for index,t in enumerate(selected):
        model=SimulatedModel(t);log=ex.shared_log(t,2000000,65536)[0]
        rows=ex.execute(t,METHODS,model,log,{'log_sha256':ex.digest(log),'input_truncated':False})
        by={r['method']:r for r in rows}
        assert set(by)==set(METHODS)
        assert all(not r.get('errors') for r in rows)
        assert len(by[PROPOSED_ALL_AT_ONCE]['asked'])<len(by[ALL_ITEMS_ALL_AT_ONCE]['asked'])==12
        assert by[ALL_ITEMS_ALL_AT_ONCE]['l0'] is None
        assert by[ALL_ITEMS_ALL_AT_ONCE]['findings_layers']==['L1']
        assert all(not any(key in r for key in ('gold','ground_truth')) for r in rows)
        # No future step is provided to a prefix diagnosis.
        for candidate in (0,1):
            prefix=ex.prefix_trace(t,candidate)
            assert len(prefix['steps'])==candidate+1
            assert prefix['meta']=={} and 'gold' not in prefix
        assert 'Checklist findings' not in model.messages[0][1]['content']
        assert 'Checklist findings' in model.messages[2][1]['content']
        for candidate in (0,1):
            left=by[PROPOSED_STEP_BY_STEP]['prefix_diagnostic_passes'][candidate]
            right=by[ALL_ITEMS_STEP_BY_STEP]['prefix_diagnostic_passes'][candidate]
            assert right['l0'] is None and right['findings_layers']==['L1']
            assert len(left['asked'])<len(right['asked'])==12
        samples.append({'trace_id':t['trace_id'],'benchmark':t['benchmark'],'subset':t['subset'],
                        'conditions':[{'method':r['method'],'diagnostic_scope':r.get('checklist_scope','none'),
                                       'simulated_call_count':r['usage']['calls'],'schema_errors':bool(r.get('errors'))} for r in rows]})
        if index==0:
            prompt_sections.append('# Actual instruction templates with SIMULATED findings\n\nNo real model output or accuracy is represented here. Original gold is not provided to the prompts.\n')
            for n,(request_log,instruction) in enumerate(model.requests,1):
                prompt_sections.append(f'## JSON diagnostic/attribution instruction {n}\n\nLog: {len(request_log)} characters, SHA-256 {ex.digest(request_log)}.\n\n```text\n{instruction}\n```\n')
            for n,messages in enumerate(model.messages,1):
                prompt_sections.append(f'## Step-by-Step request {n}\n\n```json\n'+json.dumps(messages,ensure_ascii=False,indent=2)+'\n```\n')
    baseline_step_gold=traces[0]['gold']['step']
    invalid=next(t for t in traces if not 0<=t['gold']['step']<len(t['steps']))
    assert evaluation.score(invalid,{'method':ALL_AT_ONCE,'pred':{'step':0,'module':'plan'}})==0
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==before
    report={'kind':'OFFLINE IMPLEMENTATION CHECK; SIMULATED RESPONSES ONLY','network_calls':0,'paid_inference_calls':0,
            'input_limits':ex.INPUT_LIMITS,'original_gold_preserved_n':len(traces),'input_n':len(traces),'stage_accuracy_denominator':len(traces),
            'out_of_range_original_gold_count':1,'out_of_range_original_gold_policy':'incorrect; included',
            'conditions':list(METHODS),'checked_subset_counts':{str(k):v for k,v in ex.counts(traces).items()},
            'runtime_cases':samples,'dataset_sha256':before,'source_sha256':ex.source_hashes(),
            'unverified':['Live provider compatibility, output quality and actual cost: paid pilot needed.',
                          'Shared source-task / duplicate-trace dependence: task-cluster inference not yet implemented.',
                          'Cross-model comparison requires identical budgets and prepared log hashes.']}
    return report,'\n'.join(prompt_sections)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--write',action='store_true',help='write review artifacts in docs/')
    args=ap.parse_args();report,prompts=inspect()
    if args.write:
        (ROOT/'docs/implementation_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT/'docs/prompt_preview.md').write_text(prompts,encoding='utf-8')
    print(json.dumps({'result':'PASS','network_calls':0,'paid_calls':0,'input_n':report['input_n'],
                      'original_gold_preserved_n':report['original_gold_preserved_n'],'method_n':len(METHODS),
                      'representative_trace_checks':len(report['runtime_cases']),'step_accuracy_denominator':report['stage_accuracy_denominator']},ensure_ascii=False))


if __name__=='__main__':main()
