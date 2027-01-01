"""Offline repair: reparse final answers; separately replay diagnostic validation.
No model calls. Source run is immutable; restored diagnostics never alter old final scores.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as ex
import evaluate
import evidence_judge as evidence
import response_parsing as parsing
import progressive


def file_hash(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def replay_diagnosis(trace,row,full_set):
    replay=copy.deepcopy(row);raw=copy.deepcopy(row.get('raw_diagnostic_items') or {});recovered=[]
    for layer in ('L1','L2'):
        ids=(row.get('asked') or {}).get(layer,[])
        if not ids:continue
        audits=[a for a in row.get('audit',[]) if a.get('stage','').startswith('[Instruction] '+layer+' ')]
        if layer in (row.get('errors') or {}) and audits:
            result=parsing.extract_items_json(audits[-1].get('raw_output') or '')
            if result is not None:
                for iid in ids:raw[iid]=result['items'].get(iid)
                recovered.append(layer)
    adapter=evidence.GroundedClient(None,trace)
    corpus=evidence.visible_sources(trace,ex.tr.render_log(trace));adapter.raw=raw
    present=set(ex.ck.L0) if full_set else ex.ck.l0_present(row.get('l0'))
    for layer in ('L1','L2'):
        values={}
        for iid in (row.get('asked') or {}).get(layer,[]):
            record=raw.get(iid);validation=evidence.validate_item(iid,record,corpus,len(trace['steps']))
            adapter.validation[iid]=validation
            values[iid]={**record,'v':None,'step':None} if validation['status']=='rejected' else record
        replay[layer.lower()]=ex.ck.resolve(layer,present,values)
    replay=adapter.annotate(replay)
    replay['validation_replay_only']=True;replay['source_evidence_version']=row.get('evidence_version')
    replay['recovered_complete_json_layers']=recovered
    replay['not_consumed_by_saved_final_response']=True
    return replay


def repair(source,out=None,bootstrap=5000):
    source=Path(source).resolve()
    if not source.is_dir():raise ValueError('Source run folder not found: '+str(source))
    destination=Path(out).resolve() if out else source/'postprocessing_response_v2'
    if destination==source or source.is_relative_to(destination):raise ValueError('Output must not replace the source run')
    watched={p.name:file_hash(p) for p in source.iterdir() if p.is_file() and p.name!='.run.lock'}
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'));cfg=manifest['config']
    traces=ex.load_data();by_id={t['trace_id']:t for t in traces}
    if cfg['dataset_sha256']!=ex.digest(traces):raise ValueError('Source dataset mismatch')
    latest=ex.tr.latest(ex.tr.read_jsonl(str(source/'results.jsonl')),key=lambda r:(r['trace_id'],r['method']))
    for row in latest:
        if row.get('fingerprint')!=manifest['fingerprint'] or row['run_id']!=cfg['run_id'] or row['model']!=cfg['model']:raise ValueError('Source identity mismatch')
        if row['trace_id'] not in cfg['selected_ids'] or row['log']['log_sha256']!=cfg['log_hashes'][row['trace_id']]:raise ValueError('Source log mismatch')
    progress=json.loads((source/'progress.json').read_text(encoding='utf-8'))
    stage=progress['stage'];ids=set(cfg['selected_ids'][:stage]);present={(r['trace_id'],r['method']) for r in latest}
    if any((tid,m) not in present for tid in ids for m in cfg['methods']):raise ValueError('Source stage is incomplete')
    reparsed=[parsing.reparse_row(r) for r in latest if r['trace_id'] in ids]
    selected=[t for t in traces if t['trace_id'] in ids]
    report=evaluate.report(selected,reparsed,bootstrap)
    report['input_manifests']=[cfg]
    report['evaluation_selection']={'stage':stage,'n':len(ids),'planned_full_n':len(cfg['selected_ids']),'exploratory':stage<334}
    report['response_postprocessing']={'version':parsing.VERSION,'source':str(source),'source_fingerprint':manifest['fingerprint'],
                                     'step_changes_n':sum(r['postprocessing']['step_changed'] for r in reparsed if 'postprocessing' in r),
                                     'source_results_unchanged':True,'diagnostic_revalidation_applied_to_scores':False}
    diagnosis_replays=[];diagnostic_summary={}
    for filename,full_set,method in (('proposed_diagnostics.jsonl',False,ex.PROPOSED_ALL_AT_ONCE),('all_items_diagnostics.jsonl',True,ex.ALL_ITEMS_ALL_AT_ONCE)):
        path=source/filename
        if not path.exists():continue
        old=ex.tr.latest(ex.tr.read_jsonl(str(path)));counter={'traces':0,'old_empty_findings':0,'new_empty_findings':0,'old_assessable_items':0,'new_assessable_items':0,'new_error_items':0,'new_no_error_items':0,'complete_json_layers_recovered':0}
        for row in old:
            if row['trace_id'] not in ids:continue
            if row.get('fingerprint')!=manifest['fingerprint']:raise ValueError('Diagnostic fingerprint mismatch')
            replay=replay_diagnosis(by_id[row['trace_id']],row,full_set);replay['method']=method;diagnosis_replays.append(replay)
            states=lambda r:[v['status'] for layer in ('l1','l2') for v in (r.get(layer) or {}).values()]
            before=states(row);after=states(replay);counter['traces']+=1
            counter['old_empty_findings']+=all(s==ex.ck.INDET for s in before);counter['new_empty_findings']+=all(s==ex.ck.INDET for s in after)
            counter['old_assessable_items']+=sum(s!=ex.ck.INDET for s in before);counter['new_assessable_items']+=sum(s!=ex.ck.INDET for s in after)
            counter['new_error_items']+=after.count(ex.ck.ERROR);counter['new_no_error_items']+=after.count(ex.ck.NO_ERROR)
            counter['complete_json_layers_recovered']+=len(replay['recovered_complete_json_layers'])
        diagnostic_summary[method]=counter
    if any(file_hash(source/name)!=expected for name,expected in watched.items()):raise ValueError('Source files changed during analysis; retry after run stops')
    destination.mkdir(parents=True,exist_ok=True)
    def dump(name,value):
        (destination/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (destination/'results_reparsed.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reparsed),encoding='utf-8')
    (destination/'diagnostics_revalidated_only.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in diagnosis_replays),encoding='utf-8')
    dump(f'report_stage_{stage}_reparsed.json',report)
    dump('diagnostic_revalidation_summary.json',{'policy':evidence.VERSION,'counts':diagnostic_summary,'not_a_new_inference_result':True,'requires_new_attribution_calls_to_test_restored_findings':True})
    dump('postprocessing_manifest.json',{'source':str(source),'source_fingerprint':manifest['fingerprint'],'source_files_sha256':watched,
         'parser_version':parsing.VERSION,'parser_sha256':file_hash(ROOT/'response_parsing.py'),'evidence_version':evidence.VERSION,
         'evidence_sha256':file_hash(ROOT/'evidence_judge.py'),'paid_calls':0,'source_results_unchanged':True})
    if any(file_hash(source/name)!=expected for name,expected in watched.items()):raise ValueError('Source files changed during output; do not use this snapshot')
    return destination,report,diagnostic_summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',required=True);ap.add_argument('--out');ap.add_argument('--bootstrap',type=int,default=5000)
    args=ap.parse_args()
    try:folder,report,diagnostics=repair(args.source,args.out,args.bootstrap)
    except (ValueError,OSError) as error:ap.exit(2,str(error)+'\n')
    print(json.dumps({'saved':str(folder),'step_accuracy':[r for r in report['per_run'] if r['scope']=='ALL'],'diagnostic_revalidation':diagnostics,'paid_calls':0},ensure_ascii=False))
