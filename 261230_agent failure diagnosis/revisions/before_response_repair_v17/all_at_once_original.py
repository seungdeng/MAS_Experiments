"""Pinned Who&When All-at-Once: original AST/prompt, adapted data and HTTP only.
MIT source and provenance: vendor/whowhen/. Never supplies attribution gold.
"""
import ast
import copy
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
import common as tr
ROOT=Path(__file__).resolve().parent


def provenance():
    folder=ROOT/'vendor/whowhen'
    meta=json.loads((folder/'SOURCE.json').read_text(encoding='utf-8'))
    for path,expected in ((folder/'utils.py',meta['sha256']),(ROOT/meta['input_snapshot_path'],meta['input_snapshot_sha256'])):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Who&When source/input checksum mismatch: '+str(path))
    return meta


@lru_cache(maxsize=1)
def raw_inputs():
    meta=provenance()
    rows=tr.read_jsonl(str(ROOT/meta['input_snapshot_path']))
    if len(rows)!=184 or any(r.get('ground_truth')!='' or set(r)!={'trace_id','question','history','ground_truth'} for r in rows):
        raise ValueError('Only the frozen 184 label-free Who&When inputs are allowed')
    return {r['trace_id']:r for r in rows}


def input_info(original,prepared,handcrafted=False):
    key='role' if handcrafted else 'name'
    def serialize(data):
        return (data.get('question') or '')+'\n'+'\n'.join(str(x.get(key,'Unknown Agent'))+': '+str(x.get('content','')) for x in data['history'])
    raw=serialize(original);clipped=serialize(prepared)
    return {'log_sha256':hashlib.sha256(clipped.encode()).hexdigest(),'input_truncated':raw!=clipped,
            'original_chars':len(raw),'prepared_chars':len(clipped),'original_bytes':len(raw.encode()),
            'prepared_bytes':len(clipped.encode()),'rendering':'upstream question and role/name: content; implicit zero-based entry numbers'}


def adapt_trace(t):
    """AEB schema adapter; one normalized step remains one conversation entry."""
    history=[]
    for step in t['steps']:
        content=tr.clip_ht(step.get('content') or '',tr.STEP_CAP)
        if step.get('obs'):content+='\n  <obs> '+tr.clip_ht(step['obs'],tr.OBS_CAP)
        history.append({'name':step.get('agent') or 'Unknown Agent','content':content})
    prepared={'question':tr.clip_ht(t.get('task_spec') or '',tr.TASK_CAP),'history':history,'ground_truth':''}
    raw={'question':t.get('task_spec') or '', 'history':[{'name':x.get('agent') or 'Unknown Agent','content':(x.get('content') or '')+('\n  <obs> '+x['obs'] if x.get('obs') else '')} for x in t['steps']]}
    prepared['_input_info']=input_info(raw,prepared)
    return prepared


def input_for_trace(t):
    if t['benchmark']!='WhoWhen':return adapt_trace(t)
    original=raw_inputs()[t['trace_id']]
    data=copy.deepcopy(original)
    if len(data['history'])!=len(t['steps']):raise ValueError('Raw/normalized step count mismatch')
    data['question']=tr.clip_ht(data.get('question') or '',tr.TASK_CAP)
    for entry in data['history']:entry['content']=tr.clip_ht(entry.get('content') or '',tr.STEP_CAP)
    data['_input_info']=input_info(original,data,t.get('subset')=='HC')
    return data


@lru_cache(maxsize=1)
def upstream_code():
    provenance()
    path=ROOT/'vendor/whowhen/utils.py';tree=ast.parse(path.read_text(encoding='utf-8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='all_at_once')
    module=ast.Module(body=[ast.parse('from __future__ import annotations').body[0],function],type_ignores=[])
    return compile(ast.fix_missing_locations(module),str(path),'exec')


def invoke(t,callback):
    data=input_for_trace(t)
    if data.get('ground_truth')!='':raise ValueError('Task answer must be blank; attribution labels are never inputs')
    if [s['i'] for s in t['steps']]!=list(range(len(t['steps']))):raise ValueError('Original prompt requires contiguous zero-based steps')
    # The original prompt uses implicit entry numbers. Dropping entries would silently renumber them.
    if len(data['question'])+sum(len(str(x.get('content','')))+len(str(x.get('role',x.get('name',''))))+3 for x in data['history'])>tr.TRACE_CAP:
        raise ValueError('input_too_long: original entry numbering cannot be preserved by dropping whole steps')
    namespace={'os':os,'tqdm':lambda x:x,'_get_sorted_json_files':lambda path:['trace.json'],
               '_load_json_data':lambda path:data,'_make_api_call':callback,'print':lambda *a,**k:None}
    exec(upstream_code(),namespace)
    namespace['all_at_once'](None,'snapshot',t['benchmark']=='WhoWhen' and t.get('subset')=='HC','transport',1024)
    return data.get('_input_info')


def extend_messages(original_messages,findings=''):
    """Keep the entire upstream prompt as an exact prefix; append findings only."""
    messages=copy.deepcopy(original_messages)
    if findings:messages[1]['content']+='\n\n'+findings
    return messages


def preview_messages(t,findings=''):
    captured=[]
    def capture(client,model,messages,max_tokens):captured.extend(messages);return 'offline preview'
    invoke(t,capture)
    if not captured:raise ValueError('Original function produced no prompt')
    return extend_messages(captured,findings)


def parse_prediction(text):
    # Parse the original labels after generation; do not change the prompt to force JSON.
    lines={}
    for label in ('Agent Name','Step Number','Reason for Mistake'):
        match=re.search(r'(?im)^\s*(?:[-*]\s*)?(?:\*\*)?'+label+r'(?:\*\*)?\s*:\s*(?:\*\*)?(.*)$',text or '')
        lines[label]=match.group(1).strip() if match else None
    number=re.fullmatch(r'\(?\s*(\d+)\s*\)?[.\s]*',lines['Step Number'] or '')
    reason=re.search(r'(?ims)^\s*(?:\*\*)?Reason for Mistake(?:\*\*)?\s*:\s*(.*)\Z',text or '')
    return {'step':int(number.group(1)) if number else None,'agent':lines['Agent Name'],'module':None,
            'reason':reason.group(1).strip() if reason else ''}


def run(llm,t,findings=''):
    usage={};raw=None;error=None;messages=None;finish=None;info=None
    def callback(client,model,original_messages,max_tokens):
        nonlocal raw,error,messages,finish
        messages=extend_messages(original_messages,findings)
        estimated=int(sum(len(m['content']) for m in messages)/2.5)+500
        output=llm.max_tokens if isinstance(llm.max_tokens,int) else max(1024,min(llm.max_out,llm.ctx-estimated)) if llm.ctx else llm.max_out
        if llm.ctx and estimated+output>llm.ctx:
            error='input_too_long: original messages exceed estimated context budget';return None
        body={'model':llm.model,'messages':messages,'max_tokens':output}
        body.update({k:v for k,v in llm.params.items() if k!='response_format'})
        if hasattr(llm,'local'):llm.local.stage='Who&When original All-at-Once'
        response=llm._post(body)
        if '_error' in response:error=response['_error'];return None
        u=response.get('usage') or {};det=u.get('prompt_tokens_details') or {}
        tr.add_usage(usage,{'prompt_tokens':u.get('prompt_tokens'),'completion_tokens':u.get('completion_tokens'),
                            'cached_tokens':det.get('cached_tokens'),'cache_write_tokens':det.get('cache_write_tokens'),'cost':u.get('cost'),'calls':1})
        choice=(response.get('choices') or [{}])[0];finish=choice.get('finish_reason')
        raw=(choice.get('message') or {}).get('content') or ''
        return raw.strip()
    try:info=invoke(t,callback)
    except ValueError as exc:error=str(exc)
    pred=parse_prediction(raw)
    if not error and pred['step'] is None:error='original_all_at_once_step_parse_failed'+(' (finish_reason=length)' if finish=='length' else '')
    row={'trace_id':t['trace_id'],'benchmark':t['benchmark'],'subset':t['subset'],'model':llm.model,
         'usage':usage,'pred':pred,'raw_attribution_output':raw,'prediction_capabilities':['step','agent'],
         'attribution_prompt':('pinned upstream all_at_once AST + checklist findings extension' if findings else 'pinned upstream all_at_once AST')+'; without task answer; capped data fields',
         'checklist_extension':findings,
         'answer_condition':'without_ground_truth','finish_reason':finish,
         'baseline_input_adapter':'WhoWhen native question/history' if t['benchmark']=='WhoWhen' else 'AEB normalized steps as history entries'}
    if info:row['baseline_input_log']=info;row['attribution_input_log']=info
    if messages:
        row['baseline_messages_sha256']=hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        row['attribution_messages_sha256']=row['baseline_messages_sha256']
    if error:row['errors']={'attribute':error}
    return row
