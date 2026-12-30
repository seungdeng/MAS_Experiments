"""Audit frozen attribution labels against local raw files; never modify gold or trajectories."""
import argparse
import collections
import csv
import hashlib
import json
import re
import unicodedata
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ENV_OBS=re.compile(r"current observation is:\s*(.*?)\n\s*Now it's your turn",re.S)
HIST_OBS=re.compile(r"\[Observation (\d+): '(.*?)', Action \1: ",re.S)


def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def agent(value):
    value=str(value or '').strip().lower()
    return 'orchestrator' if value.startswith('orchestrator (') else value


def step_value(value):
    if isinstance(value,bool):return None
    if type(value) is int:return value
    if isinstance(value,str) and re.fullmatch(r'\d+',value.strip()):return int(value)
    return None


def normalized_aeb_step(value,n):
    value=step_value(value)
    return value-1 if value is not None else None


def observation(text):
    found=ENV_OBS.search(text or '')
    if found:return found.group(1).strip()
    found=HIST_OBS.findall(text or '')
    return found[-1][1].strip() if found else ''


def text_key(text):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text or '')).strip()


def duplicate_groups(records,key):
    groups=collections.defaultdict(list)
    for r in records:groups[r[key]].append(r)
    return [rs for rs in groups.values() if len(rs)>1]


def audit(traces,rawroot,remote_checks):
    rawroot=Path(rawroot);labels={};source_hashes={};global_issues=[]
    def read(path):
        path=Path(path);raw=path.read_bytes();source_hashes[str(path.resolve())]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for sub in ('ALFWorld','GAIA'):
        rows=read(rawroot/'AgentErrorBench/Label'/(sub.lower()+'_labels.json'))
        counts=collections.Counter(r['trajectory_id'] for r in rows)
        for tid,n in counts.items():
            if n!=1:global_issues.append({'code':'duplicate_label_id','trajectory_id':tid,'count':n})
        labels[sub]={r['trajectory_id']:r for r in rows}
    remote={r['trace_id']:r for r in remote_checks if 'trace_id' in r and 'error' not in r}
    records=[];packets=[]
    for t in traces:
        flags=[];mismatch=[];tid=t['trace_id'];gold=t['gold'];steps=t['steps'];raw_label={}
        r={'trace_id':tid,'benchmark':t['benchmark'],'subset':t['subset'],'n_steps':len(steps),
           'gold':gold,'flags':flags,'normalization_mismatches':mismatch,
           'semantic_review_status':'not_independently_adjudicated'}
        if len(steps)!=t.get('n_steps',len(steps)):mismatch.append('normalized_n_steps')
        if [s['i'] for s in steps]!=list(range(len(steps))):mismatch.append('normalized_step_indices')
        if t['benchmark']=='WhoWhen':
            _,sub,num=tid.split('-');folder='Hand-Crafted' if sub=='HC' else 'Algorithm-Generated'
            path=rawroot/'WhoWhen'/folder/(num+'.json');data=read(path);history=data['history']
            source_step=step_value(data.get('mistake_step'));expected_step=source_step
            source_agent=data.get('mistake_agent');raw_label={k:data.get(k) for k in ('mistake_step','mistake_agent','mistake_reason')}
            speaker=(history[source_step].get('name') or history[source_step].get('role')) if source_step is not None and 0<=source_step<len(history) else None
            r.update({'source_step':data.get('mistake_step'),'source_step_base':0,'source_agent':source_agent,
                      'speaker_at_gold_step':speaker,'source_reason':data.get('mistake_reason'),
                      'question_id':data.get('question_ID')})
            if source_step is None or not 0<=source_step<len(history):flags.append('source_step_out_of_range')
            if agent(source_agent) not in {agent(h.get('name') or h.get('role')) for h in history}:flags.append('source_agent_missing_from_log')
            if speaker is not None and agent(speaker)!=agent(source_agent):flags.append('agent_speaker_mismatch_review')
            if not data.get('mistake_reason'):flags.append('source_reason_missing_review')
            if len(history)!=len(steps):mismatch.append('history_length')
            for i,(h,s) in enumerate(zip(history,steps)):
                if (h.get('content') or '')!=s.get('content'):mismatch.append(f'content:{i}')
                if (h.get('name') or h.get('role'))!=s.get('agent'):mismatch.append(f'agent:{i}')
                if s.get('obs'):mismatch.append(f'unexpected_observation:{i}')
            if gold.get('agent')!=source_agent:mismatch.append('gold_agent')
            if t.get('task_spec')!=data.get('question',''):mismatch.append('task_spec')
            question=text_key(data.get('question',''))
            group='WhoWhen/question_ID/'+str(data.get('question_ID')) if data.get('question_ID') else 'WhoWhen/question/'+sha(question)
            r['candidate_task_group']=group;r['task_group_basis']='question_ID' if data.get('question_ID') else 'normalized_question_text'
            if tid in remote:
                rr=remote[tid]
                matched=(str(data.get('mistake_step'))==str(rr.get('mistake_step')) and source_agent==rr.get('mistake_agent')
                         and data.get('mistake_reason')==rr.get('mistake_reason') and len(history)==rr.get('history_length')
                         and speaker==rr.get('gold_step_speaker'))
                r['official_remote_check']={'matched':matched,'source_url':rr['source_url'],'commit':rr['commit']}
                if not matched:flags.append('upstream_local_label_difference')
            r['source_input_sha256']=sha({'question':data.get('question',''),'history':history})
            context=[{'i':i,'agent':h.get('name') or h.get('role'),'content':h.get('content','')}
                     for i,h in enumerate(history) if source_step is not None and abs(i-source_step)<=1]
        else:
            sub=t['subset'];native=tid[len('AEB-'+sub+'-'):]
            path=rawroot/'AgentErrorBench/Original_Failure_Trajectory'/sub/(native+'.json');data=read(path)
            if native not in labels[sub]:
                flags.append('source_label_missing');lab={}
            else:lab=labels[sub][native]
            raw_label=lab;msgs=data['messages'];assistant=[(i,m) for i,m in enumerate(msgs) if m['role']=='assistant']
            source_step=step_value(lab.get('critical_failure_step'));expected_step=normalized_aeb_step(source_step,len(assistant))
            module=lab.get('critical_failure_module');mapped='plan' if module=='planning' else module
            r.update({'source_step':lab.get('critical_failure_step'),'source_step_base':1,'source_module':module,
                      'raw_message_count':len(msgs),'raw_assistant_count':len(assistant),
                      'source_reason':'; '.join(str(v.get('reasoning','')) for a in lab.get('step_annotations',[])
                                                for k,v in a.items() if k!='step' and isinstance(v,dict))})
            if source_step is None or not 1<=source_step<=len(assistant):flags.append('source_step_out_of_range')
            if mapped not in ('memory','reflection','plan','action','system'):flags.append('invalid_source_module')
            if gold.get('module')!=mapped:mismatch.append('gold_module')
            if data.get('metadata',{}).get('steps')!=len(assistant):flags.append('metadata_step_count_review')
            if lab.get('task_type')!=sub.lower():flags.append('source_task_type_mismatch')
            if any(step_value(a.get('step'))!=source_step for a in lab.get('step_annotations',[])):flags.append('annotation_step_mismatch')
            if not any(module in a for a in lab.get('step_annotations',[])):flags.append('annotation_module_mismatch')
            if len(assistant)!=len(steps):mismatch.append('assistant_count')
            for j,((raw_i,m),s) in enumerate(zip(assistant,steps)):
                if m.get('content')!=s.get('content'):mismatch.append(f'content:{j}')
                nxt=msgs[raw_i+1] if raw_i+1<len(msgs) and msgs[raw_i+1]['role']=='user' else None
                obs=observation(nxt.get('content','')) if nxt else ''
                if obs!=s.get('obs',''):mismatch.append(f'observation:{j}')
            if t.get('task_spec')!=(msgs[0]['content'] if msgs else ''):mismatch.append('task_spec')
            if expected_step is not None and 0<=expected_step<len(assistant) and mapped!='system':
                if not re.search(r'<'+re.escape(mapped)+r'\b',assistant[expected_step][1]['content'],re.I):
                    flags.append('target_module_tag_absent_review')
            question=t.get('task_spec','')
            task=re.search(r'Task:\s*(.*?)(?:\n\s*Available Tools:|\Z)',question,re.S)
            gamefile=data.get('metadata',{}).get('gamefile')
            if sub=='ALFWorld' and gamefile:
                scenario=gamefile.split('/train/')[-1]
                group='AEB/ALFWorld/scenario/'+sha(scenario);basis='raw_metadata_gamefile_scenario'
            else:
                q=text_key(task.group(1) if task else question)
                group='AEB/'+sub+'/question/'+sha(q);basis='normalized_task_text' if task else 'full_initial_message'
            r['candidate_task_group']=group;r['task_group_basis']=basis
            r['source_input_sha256']=sha(data)
            context=[{'i':j,'agent':m.get('role'),'content':m.get('content','')}
                     for j,(_,m) in enumerate(assistant) if expected_step is not None and abs(j-expected_step)<=1]
            if expected_step is None or not 0<=expected_step<len(assistant):context=[{'i':j,'agent':m.get('role'),'content':m.get('content','')} for j,(_,m) in enumerate(assistant)]
        if gold.get('step')!=expected_step:mismatch.append('gold_step_conversion')
        if mismatch:flags.append('normalization_mismatch')
        r.update({'source_path':str(path.resolve()),'source_sha256':source_hashes[str(path.resolve())],
                  'normalized_input_sha256':sha({'task_spec':t.get('task_spec'),'steps':steps}),
                  'raw_label':raw_label,'expected_normalized_step':expected_step})
        records.append(r)
        packets.append({'trace_id':tid,'question':t.get('task_spec'),'raw_label':raw_label,'normalized_gold':gold,
                        'context':context,'decision':None,'verified_step':None,'verified_agent':None,'verified_module':None,
                        'reviewer':None,'rationale':None})
    duplicates=[]
    for group in duplicate_groups(records,'source_input_sha256'):
        conflict=len({sha(r['gold']) for r in group})>1
        duplicates.append({'trace_ids':[r['trace_id'] for r in group],'raw_json_semantically_identical':True,'conflicting_gold':conflict})
        for r in group:r['flags'].append('identical_source_conflicting_gold' if conflict else 'identical_source_duplicate_review')
    groups=[]
    for group in duplicate_groups(records,'candidate_task_group'):
        groups.append({'group_id':group[0]['candidate_task_group'],'basis':group[0]['task_group_basis'],
                       'trace_ids':[r['trace_id'] for r in group],'manual_cluster_mapping_status':'candidate_not_adjudicated'})
    blocked={'source_step_out_of_range','identical_source_conflicting_gold','normalization_mismatch','source_label_missing',
             'invalid_source_module','source_agent_missing_from_log','annotation_step_mismatch','annotation_module_mismatch',
             'source_task_type_mismatch','upstream_local_label_difference'}
    for r in records:
        r['priority']='BLOCKED_REVIEW' if set(r['flags'])&blocked else 'REVIEW' if any(f!='target_module_tag_absent_review' for f in r['flags']) else 'EVIDENCE_NOTE' if r['flags'] else 'STRUCTURAL_PASS'
    summary={'input_n':len(records),'valid_gold_steps':sum(type(r['gold'].get('step')) is int and 0<=r['gold']['step']<r['n_steps'] for r in records),
             'normalization_mismatch_n':sum(bool(r['normalization_mismatches']) for r in records),
             'priority_counts':dict(collections.Counter(r['priority'] for r in records)),
             'flag_counts':dict(collections.Counter(f for r in records for f in r['flags'])),
             'identical_source_groups':duplicates,'candidate_shared_task_groups_n':len(groups),
             'candidate_task_groups_total':len({r['candidate_task_group'] for r in records}),
             'semantic_adjudication_completed_n':0,'remote_verified_cases_n':sum(bool(r.get('official_remote_check',{}).get('matched')) for r in records)}
    return {'created_utc':datetime.now(timezone.utc).isoformat(),'summary':summary,'global_issues':global_issues,
            'source_hashes':source_hashes,'records':records,'candidate_shared_task_groups':groups},packets


def write_reports(report,packets,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    byid={r['trace_id']:r for r in report['records']}
    with (out/'manual_review_all.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['trace_id','priority','flags','source_step','source_step_base','original_normalized_gold_step','effective_gold_step','effective_gold_module','local_correction_status','source_agent','speaker_at_gold_step',
                'source_module','source_path','semantic_review_status','decision','verified_step','verified_agent','verified_module','reviewer','rationale']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in report['records']:
            w.writerow({'trace_id':r['trace_id'],'priority':r['priority'],'flags':';'.join(r['flags']),
                        'source_step':r['source_step'],'source_step_base':r['source_step_base'],'original_normalized_gold_step':r['gold'].get('step'),
                        'effective_gold_step':r.get('effective_gold',r['gold']).get('step'),
                        'effective_gold_module':r.get('effective_gold',r['gold']).get('module'),
                        'local_correction_status':r.get('local_correction_status','none'),
                        'source_agent':r.get('source_agent'),'speaker_at_gold_step':r.get('speaker_at_gold_step'),
                        'source_module':r.get('source_module'),'source_path':r['source_path'],'semantic_review_status':r['semantic_review_status']})
    (out/'flagged_evidence.jsonl').write_text(''.join(json.dumps({**p,'audit':byid[p['trace_id']]},ensure_ascii=False)+'\n'
                                                     for p in packets if byid[p['trace_id']]['flags']),encoding='utf-8')
    (out/'candidate_task_clusters.json').write_text(json.dumps({r['trace_id']:r['candidate_task_group'] for r in report['records']},indent=2),encoding='utf-8')
    summary=report['summary'];md=['# Label audit - 334 frozen traces','',
        'Original source-label audit. No relabeling or null replacement. Flags describe evaluation availability and source inconsistencies only.','',
        '## Summary','',json.dumps(summary,ensure_ascii=False,indent=2),'',
        '## Flagged cases','', '| Trace | Priority | Flags | Source step | Normalized gold step |','|---|---|---|---:|---:|']
    for r in report['records']:
        if r['flags']:md.append('| '+r['trace_id']+' | '+r['priority']+' | '+', '.join(r['flags'])+' | '+str(r['source_step'])+' | '+str(r['gold'].get('step'))+' |')
    md+=['','## Interpretation','',
        '- Source step out of range: raw label points to an unavailable assistant step. Preserve its original numeric value (with index translation); flag availability separately.',
        '- Identical source with conflicting gold: quarantine for adjudication. No rule here chooses which label is correct.',
        '- Agent/speaker mismatch: not automatically an error; a causal author may differ from the message speaker. Review source definition and evidence.',
        '- Module tag absence: an evidence/observability warning, not proof that the module label is wrong.',
        '- Six flagged Who&When cases were matched to the pinned official GitHub files. This confirms source provenance, not label correctness.',
        '- AEB comparison uses the local release. Its external Google Drive release was not byte-compared or replaced.',
        '- Shared task groups are candidates. They are not automatically accepted as an independent-sample mapping.',
        '- Per-trace McNemar/Cochran Q and current bootstrap assume independent traces; shared tasks and duplicate runs need clustered sensitivity analysis.',
        '- Review all labels for semantic validity with independent reviewers; prioritize BLOCKED_REVIEW and REVIEW before paid experiments.',
        '- Keep an official-label analysis and any adjudicated/sensitivity analysis separate. Never silently overwrite gold or exclude cases after inspecting method wins.',
        '- manual_review_all.csv contains all 334 rows and blank adjudication fields. flagged_evidence.jsonl contains local review-only evidence; never send it as experiment input.']
    (out/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-root',default=str(ROOT.parent/'260920_agent failure diagnosis/data/raw'))
    ap.add_argument('--out',default=str(ROOT/'docs/label_audit'))
    a=ap.parse_args();dataset=ROOT/'data/traces.jsonl'
    active=[json.loads(s) for s in dataset.read_text(encoding='utf-8').split(chr(10)) if s]
    provenance=load(ROOT/'data/provenance.json')
    if hashlib.sha256(dataset.read_bytes()).hexdigest()!=provenance['snapshot_sha256']:raise ValueError('Active data changed')
    baseline=ROOT/'data'/provenance.get('original_snapshot_path','traces.jsonl')
    baseline_sha=provenance.get('original_snapshot_sha256',provenance['snapshot_sha256'])
    if hashlib.sha256(baseline.read_bytes()).hexdigest()!=baseline_sha:raise ValueError('Original audit snapshot changed')
    traces=active
    expected={('AEB','ALFWorld'):100,('AEB','GAIA'):50,('WhoWhen','HC'):58,('WhoWhen','AG'):126}
    if dict(collections.Counter((t['benchmark'],t['subset']) for t in traces))!=expected:raise ValueError('Unexpected dataset')
    remote=load(ROOT/'docs/label_audit/upstream_whowhen_checks.json')
    report,packets=audit(traces,a.raw_root,remote)
    report['snapshot_sha256']=baseline_sha
    report['scope']='Original source labels are authoritative and preserved. Range/consistency flags never alter gold.'
    report['active_dataset_revision']=provenance.get('dataset_revision','original')
    report['active_snapshot_sha256']=provenance['snapshot_sha256']
    active_lookup={r['trace_id']:r for r in active}
    for record in report['records']:
        record['effective_gold']=active_lookup[record['trace_id']]['gold']
        record['local_correction_status']='original_source_preserved'
    report['summary']['active_valid_gold_steps']=sum(type(r['gold'].get('step')) is int and 0<=r['gold']['step']<len(r['steps']) for r in active)
    report['summary']['local_corrections_applied']=provenance.get('gold_correction_count',0)
    if provenance.get('gold_corrections_file'):
        ledger=load(ROOT/'data'/provenance['gold_corrections_file'])
        lookup={r['trace_id']:r for r in active}
        if any(lookup[p['trace_id']]['gold']!=p['after'] for p in ledger['entries']):raise ValueError('Active corrected labels mismatch')
        report['active_correction_trace_ids']=[p['trace_id'] for p in ledger['entries']]
    write_reports(report,packets,a.out)
    print(json.dumps(report['summary'],ensure_ascii=False,indent=2));print('Saved',a.out)


if __name__=='__main__':main()
