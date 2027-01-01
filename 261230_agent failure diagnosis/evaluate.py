"""Offline accuracy, paired tests, repeat stability, trace-clustered bootstrap."""
import argparse
import itertools
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path
import experiment as ex
import response_parsing
import transport as tr

from methods import CONTRASTS,OMNIBUS_FAMILIES,SPECS,STEP_BY_STEP,contrast_name



def mcnemar(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.



def cochran_q_abc(matrix):
    """Cochran Q for exactly three matched binary conditions; chi-square(df=2) tail."""
    if not matrix:return None
    if any(len(row)!=3 or any(v not in (0,1) for v in row) for row in matrix):
        raise ValueError('Expected matched binary A/B/C outcomes')
    cols=[sum(row[j] for row in matrix) for j in range(3)]
    row_totals=[sum(row) for row in matrix];total=sum(cols)
    denominator=3*total-sum(v*v for v in row_totals)
    informative=sum(0<v<3 for v in row_totals)
    q=2*(3*sum(v*v for v in cols)-total*total)/denominator if denominator else 0.
    return {'statistic':q,'df':2,'p':math.exp(-q/2),'n':len(matrix),'informative_rows':informative,
            'approximation':'chi-square; not a pooled repeated-run test',
            'approximation_warning':informative<8}


def holm(ps):
    out=[0.]*len(ps); current=0.
    for rank,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        current=max(current,min(1.,(len(ps)-rank)*ps[i])); out[i]=current
    return out


def interval(values, iterations=5000, seed=20261227):
    if not values: return None
    rng=random.Random(seed); n=len(values)
    means=sorted(sum(rng.choices(values,k=n))/n for _ in range(iterations))
    return [means[int(.025*(iterations-1))],means[int(.975*(iterations-1))]]


def permutation_p(values, iterations=10000, seed=20261227):
    if not values: return None
    observed=abs(sum(values)); rng=random.Random(seed); active=[v for v in values if v]
    if not active: return 1.
    if len(active)<=16:
        sums=[abs(sum(v*s for v,s in zip(active,signs))) for signs in itertools.product((-1,1),repeat=len(active))]
        return sum(v>=observed-1e-12 for v in sums)/len(sums)
    extreme=sum(abs(sum(v*rng.choice((-1,1)) for v in active))>=observed-1e-12 for _ in range(iterations))
    return (extreme+1)/(iterations+1)


def norm_agent(a):
    a=str(a or '').strip().lower()
    return 'orchestrator' if a.startswith('orchestrator (') else a


def score(t,r,metric='step'):
    g=t['gold']
    if metric=='step':
        gold=g.get('step')
        if type(gold) is not int:return None
        if not 0<=gold<len(t['steps']):return 0
        prediction=(r.get('pred') or {}).get('step') if r else None
        return int(type(prediction) is int and prediction==gold)
    if t['benchmark']=='AEB' and r and SPECS.get(r.get('method'),(None,None))[0]==STEP_BY_STEP and metric in ('who','joint'): return None
    if metric!='who' and type(g.get('step')) is not int:return None
    if metric!='who' and not 0<=g['step']<len(t['steps']):return 0
    if not r or r.get('errors'): return 0
    p=r.get('pred') or {}
    if metric.startswith('within'):
        return int(type(p.get('step')) is int and abs(p['step']-g['step'])<=int(metric[6:]))
    step=type(p.get('step')) is int and p['step']==g['step']
    who=(norm_agent(p.get('agent'))==norm_agent(g['agent'])) if t['benchmark']=='WhoWhen' else p.get('module')==g['module']
    return int(step if metric=='step' else who if metric=='who' else step and who)


def report(traces, rows, iterations=5000):
    gold={t['trace_id']:t for t in traces}; groups=defaultdict(dict)
    for r in rows:
        if r['trace_id'] in gold: groups[r['model'],r['run_id'],r['method']][r['trace_id']]=r
    summaries=[]; pairs=[]; repeats=[]; clustered=[]; omnibus=[]
    scopes={'ALL':traces}
    for t in traces: scopes.setdefault(t['benchmark']+'/'+t['subset'],[]).append(t)
    for (model,run,method),preds in sorted(groups.items()):
        for scope,ts in scopes.items():
            entry={'model':model,'run_id':run,'method':method,'scope':scope,'n':len(ts),
                   'out_of_range_original_gold_n':sum(type(t['gold'].get('step')) is int and not 0<=t['gold']['step']<len(t['steps']) for t in ts),
                   'present':sum(t['trace_id'] in preds and not preds[t['trace_id']].get('missing_result') for t in ts),
                   'api_or_schema_errors':sum(bool(preds.get(t['trace_id'],{}).get('errors')) for t in ts),
                   'log_truncated_n':sum(bool(preds.get(t['trace_id'],{}).get('log',{}).get('input_truncated')) for t in ts)}
            for metric in ('step',):
                vals=[score(t,preds.get(t['trace_id']),metric) for t in ts]
                vals=[v for v in vals if v is not None]
                entry[metric]=st.mean(vals) if vals else None
                entry[metric+'_n']=len(vals)
            entry['attribution_method'],entry['diagnostic_condition']=SPECS.get(method,('Unknown','Unknown'))
            prefix_coverage=[preds[t['trace_id']]['prefix_diagnostic_coverage_mean'] for t in ts if t['trace_id'] in preds and preds[t['trace_id']].get('prefix_diagnostic_coverage_mean') is not None]
            entry['prefix_diagnostic_coverage_mean']=st.mean(prefix_coverage) if prefix_coverage else None
            entry['cost_usd']=sum(preds.get(t['trace_id'],{}).get('usage',{}).get('cost',0) for t in ts)
            entry['diagnostic_error_traces']=sum(bool(preds.get(t['trace_id'],{}).get('diagnostic_errors')) for t in ts)
            entry['calls']=sum(preds.get(t['trace_id'],{}).get('usage',{}).get('calls',0) for t in ts)
            covers=[preds[t['trace_id']]['assessable_fraction'] for t in ts if t['trace_id'] in preds and 'assessable_fraction' in preds[t['trace_id']]]
            entry['assessable_fraction']=st.mean(covers) if covers else None
            structural=[preds[t['trace_id']]['diagnostic_coverage'] for t in ts if t['trace_id'] in preds and preds[t['trace_id']].get('diagnostic_coverage') is not None]
            entry['diagnostic_coverage']=st.mean(structural) if structural else None
            entry['diagnostic_coverage_n']=len(structural)
            entry['step_by_step_truncated_calls']=sum(preds.get(t['trace_id'],{}).get('step_by_step_truncated_calls',0) for t in ts)
            summaries.append(entry)
    valid_scopes={scope:[t for t in ts if score(t,None) is not None] for scope,ts in scopes.items()}
    for model,run in sorted({(k[0],k[1]) for k in groups}):
        for backend,methods in OMNIBUS_FAMILIES.items():
            if not all((model,run,m) in groups for m in methods):continue
            for scope,ts in valid_scopes.items():
                if not ts:continue
                result=cochran_q_abc([[score(t,groups[model,run,m].get(t['trace_id'])) for m in methods] for t in ts])
                omnibus.append({'model':model,'run_id':run,'scope':scope,'attribution_method':backend,'methods':list(methods),**result})
    for r,p in zip(omnibus,holm([r['p'] for r in omnibus])):r['p_holm']=p
    for model,run in sorted({(k[0],k[1]) for k in groups}):
        for lhs,base in CONTRASTS:
            a=groups.get((model,run,lhs)); b=groups.get((model,run,base))
            if a is None or b is None: continue
            for scope,ts in valid_scopes.items():
                if not ts: continue
                ids=[t['trace_id'] for t in ts]
                diffs=[score(gold[i],a.get(i))-score(gold[i],b.get(i)) for i in ids]
                wins=sum(v==1 for v in diffs); losses=sum(v==-1 for v in diffs)
                pairs.append({'model':model,'run_id':run,'scope':scope,'contrast':contrast_name(lhs,base),
                              'n':len(ids),'delta':st.mean(diffs),'ci95':interval(diffs,iterations),
                              'wins':wins,'losses':losses,'p':mcnemar(wins,losses)})
    for r,p in zip(pairs,holm([r['p'] for r in pairs])): r['p_holm']=p
    for model,method in sorted({(k[0],k[2]) for k in groups}):
        runs=sorted(k[1] for k in groups if k[0]==model and k[2]==method)
        for scope,ts in scopes.items():
            entries=[r for r in summaries if r['model']==model and r['method']==method and r['scope']==scope]
            vals=[r['step'] for r in entries if r['step'] is not None]; agreement=[]
            for ra,rb in itertools.combinations(runs,2):
                for t in ts:
                    a=groups[model,ra,method].get(t['trace_id']); b=groups[model,rb,method].get(t['trace_id'])
                    if a and b and not a.get('errors') and not b.get('errors'):
                        pa=a.get('pred',{}); pb=b.get('pred',{})
                        if type(pa.get('step')) is int and type(pb.get('step')) is int:
                            agreement.append(pa['step']==pb['step'])
            repeats.append({'model':model,'method':method,'scope':scope,'runs':runs,'accuracy_mean':st.mean(vals) if vals else None,
                            'accuracy_sd':st.stdev(vals) if len(vals)>1 else None,
                            'step_prediction_agreement':st.mean(agreement) if agreement else None,
                            'agreement_pairs_n':len(agreement)})
    for model in sorted({k[0] for k in groups}):
        for lhs,base in CONTRASTS:
            runs=sorted({k[1] for k in groups if k[0]==model and k[2]==lhs} &
                        {k[1] for k in groups if k[0]==model and k[2]==base})
            if not runs: continue
            for scope,ts in valid_scopes.items():
                if not ts: continue
                diffs=[st.mean(score(t,groups[model,r,lhs].get(t['trace_id']))-
                               score(t,groups[model,r,base].get(t['trace_id'])) for r in runs) for t in ts]
                clustered.append({'model':model,'scope':scope,'contrast':contrast_name(lhs,base),'run_ids':runs,
                                  'n_trace_clusters':len(ts),'delta':st.mean(diffs),'ci95':interval(diffs,iterations),
                                  'p':permutation_p(diffs,iterations*2)})
    for r,p in zip(clustered,holm([r['p'] for r in clustered])):r['p_holm']=p
    return {'evaluation_policy':{'original_gold':'unchanged','metric':'exact Step Accuracy only','non_step_errors':'recorded; do not invalidate a correct step','out_of_range_original_step':'count as incorrect for step accuracy','genuinely_missing_gold':'excluded from step-dependent metrics','input_n':len(traces),'step_denominator_n':len(valid_scopes['ALL'])},'omnibus_per_run':omnibus,'per_run':summaries,'paired_per_run':pairs,'repeat_stability':repeats,'paired_across_runs':clustered,
            'notes':['Missing, invalid, or incorrect step predictions count incorrect. Agent/module/diagnostic errors do not invalidate a correct step.',
                     'Only exact Step Accuracy is scored. Out-of-range source labels count incorrect; genuinely missing gold excluded. Original labels are unchanged.',
                     'Separate Holm families: all per-run pairwise tests; all across-run pairwise tests; all per-run three-condition omnibus tests within each attribution method.',
                     'Across-run intervals resample traces with all repeats together; conditional on tested models/runs.',
                     'Trace independence assumed; source-task correlation requires a validated coarser cluster mapping.',
                     'Diagnostic coverage uses L0 prerequisite eligibility (Phase 1); assessable_fraction uses actual L1 verdicts (Phase 2). Neither is diagnostic accuracy.',
                     'Shared L0 usage is charged in each checklist arm; do not sum arms as actual invoice.',
                     'No population-level generalization to arbitrary models from a few fixed model choices.']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',nargs='+',required=True,help='run folders with manifest.json/results.jsonl')
    ap.add_argument('--out',help='default: first run folder/report_stage_N.json')
    ap.add_argument('--stage',type=int,choices=(40,80,334),help='default: current stage; can review an earlier nested subset')
    ap.add_argument('--bootstrap',type=int,default=5000)
    ap.add_argument('--saved-predictions',action='store_true',help='reproduce stored predictions instead of reparsing raw final responses')
    a=ap.parse_args()
    if a.bootstrap<100:ap.error('at least 100 bootstrap samples required')
    traces=ex.load_data();gold_ids={t['trace_id'] for t in traces}
    rows=[];configs=[];selected=None;seen=set();stage_used=None
    for path in a.inputs:
        folder=Path(path);manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        cfg=manifest['config'];planned=cfg['selected_ids'];planned_set=set(planned)
        if cfg['dataset_sha256']!=ex.digest(traces):ap.error('dataset mismatch')
        if len(planned)!=len(planned_set) or not planned_set<=gold_ids:ap.error('invalid selected trace IDs')
        if cfg.get('selection_plan'):
            progress_path=folder/'progress.json'
            progress=json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
            this_stage=a.stage or progress.get('stage') or manifest.get('initial_stage',40)
            ids=set(planned[:min(this_stage,len(planned))])
        else:
            if a.stage is not None:ap.error('--stage requires a progressive run')
            this_stage=334;ids=planned_set
        if stage_used is not None and this_stage!=stage_used:ap.error('different stages; specify --stage for a shared completed subset')
        stage_used=this_stage
        if selected is not None and ids!=selected:ap.error('all inputs must select identical traces')
        selected=ids;configs.append(cfg)
        loaded=tr.latest(tr.read_jsonl(str(folder/'results.jsonl')),key=lambda r:(r['trace_id'],r['method'])) if (folder/'results.jsonl').exists() else []
        for r in loaded:
            if r['fingerprint']!=manifest['fingerprint'] or r['trace_id'] not in planned_set:ap.error('result/manifest mismatch')
            if r['method'] not in cfg['methods'] or r['model']!=cfg['model'] or r['run_id']!=cfg['run_id']:ap.error('result identity mismatch')
            if r['log']['log_sha256']!=cfg['log_hashes'][r['trace_id']]:ap.error('log hash mismatch')
        chosen=[r for r in loaded if r['trace_id'] in ids]
        if not a.saved_predictions:chosen=[response_parsing.reparse_row(r) for r in chosen]
        present={(r['trace_id'],r['method']) for r in chosen}
        if cfg.get('selection_plan'):
            common=sum(all((tid,m) in present for m in cfg['methods']) for tid in ids)
            if common!=len(ids):ap.error(f'Stage {this_stage} incomplete: {common}/{len(ids)} matched traces; resume the same stage/run. Live scores are in progress.json')
        for r in chosen:
            key=(r['model'],r['run_id'],r['method'],r['trace_id'])
            if key in seen:ap.error('duplicate model/run/method/trace across inputs')
            seen.add(key);rows.append(r)
        for tid in ids:
            for method in cfg['methods']:
                if (tid,method) not in present:
                    key=(cfg['model'],cfg['run_id'],method,tid)
                    if key in seen:ap.error('duplicate model/run inputs')
                    seen.add(key);rows.append({'trace_id':tid,'model':cfg['model'],'run_id':cfg['run_id'],'method':method,'missing_result':True,'errors':{'missing':'no result row'},'pred':{}})
    keys=('protocol','source_sha256','temperature','reasoning','max_tokens','context_used','instruction_reserve')
    for cfg in configs[1:]:
        if any(cfg[k]!=configs[0][k] for k in keys):ap.error('mixed protocol/temperature/budget; evaluate separately')
        if cfg['log_hashes']!=configs[0]['log_hashes']:ap.error('different prepared logs')
    output=report([t for t in traces if t['trace_id'] in selected],rows,a.bootstrap)
    output['input_manifests']=configs
    output['response_postprocessing']={'mode':'stored predictions' if a.saved_predictions else response_parsing.VERSION,'step_changes_n':sum(bool(r.get('postprocessing',{}).get('step_changed')) for r in rows),'source_results_unchanged':True,'diagnostic_revalidation_applied_to_scores':False}
    output['evaluation_selection']={'stage':stage_used,'n':len(selected),'planned_full_n':len(configs[0]['selected_ids']),
                                    'exploratory':stage_used<334,'selected_ids':sorted(selected)}
    p=Path(a.out) if a.out else Path(a.inputs[0])/f'report_stage_{stage_used}.json'
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'stage':stage_used,'n':len(selected),'exploratory':stage_used<334}))
    for r in output['repeat_stability']:
        if r['scope']=='ALL':print(json.dumps(r,ensure_ascii=False))
    for r in output['paired_across_runs']:
        if r['scope']=='ALL':print(json.dumps(r,ensure_ascii=False))
    print('Saved',p)


if __name__=='__main__':main()
