"""Execute the pinned upstream function unchanged; adapt only I/O and transport.
See vendor/whowhen/LICENSE (MIT, Copyright 2025 Ming Yin).
"""
import ast
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def provenance():
    folder=ROOT/'vendor/whowhen'
    meta=json.loads((folder/'SOURCE.json').read_text(encoding='utf-8'))
    if hashlib.sha256((folder/'utils.py').read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('Pinned Who&When source checksum mismatch')
    if hashlib.sha256((ROOT/'data/whowhen_step_by_step_inputs.jsonl').read_bytes()).hexdigest()!=meta['input_snapshot_sha256']:
        raise ValueError('Who&When raw input checksum mismatch')
    return meta


@lru_cache(maxsize=1)
def raw_inputs():
    provenance()
    rows=[json.loads(s) for s in (ROOT/'data/whowhen_step_by_step_inputs.jsonl').read_text(encoding='utf-8').split(chr(10)) if s]
    return {r['trace_id']:r for r in rows}


def input_for_trace(t):
    if t['benchmark']=='WhoWhen':
        data=raw_inputs()[t['trace_id']]
        if len(data['history'])!=len(t['steps']):raise ValueError('Raw/normalized step count mismatch')
        return data
    # AEB is outside upstream's native data schema: keep each normalized step as one history entry.
    # Include its observation in content; never add a module question or attribution gold.
    history=[]
    for s in t['steps']:
        content=s.get('content') or ''
        if s.get('obs'):content+='\n  <obs> '+s['obs']
        history.append({'name':s.get('agent') or 'Unknown Agent','content':content})
    return {'question':t.get('task_spec',''),'history':history,'ground_truth':''}


@lru_cache(maxsize=1)
def upstream_function_code():
    provenance()
    path=ROOT/'vendor/whowhen/utils.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='step_by_step')
    # Compile the original AST, including exact prompt literals, original format checks and stopping rules.
    # External SDK imports and unrelated CLI/functions are not executed.
    future=ast.parse('from __future__ import annotations').body[0]
    module=ast.fix_missing_locations(ast.Module(body=[future,function],type_ignores=[]))
    return compile(module,str(path),'exec')


def invoke(t, callback, model="transport", max_tokens=1024):
    output=[]
    data=input_for_trace(t)
    if data.get('ground_truth')!='':raise ValueError('Only without-ground-truth condition allowed')
    namespace={'os':os,'tqdm':lambda values:values,
               '_get_sorted_json_files':lambda directory:['trace.json'],
               '_load_json_data':lambda path:data,
               '_make_api_call':callback,
               'print':lambda *args,**kwargs:output.append(' '.join(str(a) for a in args))}
    exec(upstream_function_code(),namespace)
    namespace['step_by_step'](None,'snapshot',t.get('subset')=='HC' and t['benchmark']=='WhoWhen',model,max_tokens)
    return '\n'.join(output)


def preview_messages(t, candidate=0):
    selected=[];count=0
    def callback(client,model,messages,max_tokens):
        nonlocal count
        current=count;count+=1
        if current==candidate:
            selected.extend(messages)
            return '1. Yes.\n2. Reason: offline preview'
        return '1. No.\n2. Reason: offline preview'
    invoke(t,callback)
    if not selected:raise ValueError('Preview candidate out of range')
    return selected


def run(t,llm,findings_provider=None):
    usage={};audit=[];calls=[];errors={}
    def callback(client,model,messages,max_tokens):
        candidate=len(calls)
        if findings_provider is not None:
            findings=findings_provider(candidate)
            messages=[dict(message) for message in messages]
            messages[1]['content']+=('\n\n### Checklist findings from a separate pass over this same prefix\n'
                                     'Use these findings as leads and verify; they may be wrong.\n'
                                     +(findings if isinstance(findings,str) else json.dumps(findings,ensure_ascii=False)))
        result,u,records=llm.ask_messages(messages)
        for key,value in u.items():
            if isinstance(value,(int,float)):usage[key]=usage.get(key,0)+value
        audit.extend(dict(r,stage=f'Step-by-Step:{candidate}') for r in records)
        calls.append({'candidate':candidate,'messages_sha256':hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                      'input_truncated':False})
        if '_error' in result:
            errors['Step-by-Step']=result['_error'];return None
        return result['text'].strip()
    output=invoke(t,callback,llm.model,getattr(llm,"max_tokens",4096))
    matched=re.search(r'(?m)^Step Number: (\d+)\s*$',output)
    pred={'step':None,'reason':''}
    if matched:
        pred['step']=int(matched.group(1))
        agent=re.search(r'(?m)^Agent Name: (.*)$',output)
        pred['agent']=agent.group(1) if agent else None
        reason=re.search(r'Reason provided by LLM: ([\s\S]*?)(?:\n={50}|\Z)',output)
        pred['reason']=reason.group(1).strip() if reason else ''
    detail={'usage':usage,'audit':audit,'step_by_step_prefixes':calls,'step_by_step_truncated_calls':0,
            'upstream_output':output,'prediction_capabilities':['step','agent'],
            'step_by_step_process':'unmodified upstream step_by_step' if findings_provider is None else 'upstream step_by_step with explicit prefix-only checklist extension','answer_condition':'without_ground_truth'}
    if errors:detail['errors']=errors
    elif pred['step'] is None:detail['abstained']=True
    return pred,detail
