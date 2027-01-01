"""Reproduce descriptive review of six existing runs; no inference or label edits."""
import collections
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as e
SOURCE_RUNS=(
    '261228_agent failure diagnosis_original_3.7_flash/results/deepseek_deepseek-v4.1-flash-1214/r1/results.jsonl',
    '261228_agent failure diagnosis_original_3.7_flash/results/openai_gpt-6-luna/r1/results.jsonl',
    '261228_agent failure diagnosis_original_3.7_flash/results/openai_gpt-oss-20b/l1_l2_only_r1/results.jsonl',
    '261230_agent failure diagnosis/results/google_gemini-2.5-flash-lite/evidence_r1/results.jsonl',
    '261230_agent failure diagnosis/results/google_gemini-2.5-flash-lite/r1/results.jsonl',
    '261230_agent failure diagnosis/results/google_gemma-4-31b-it/r1/results.jsonl')


def review():
    traces={t['trace_id']:t for t in e.load_data()};structure=collections.defaultdict(collections.Counter)
    for t in traces.values():
        c=structure[t['benchmark']+'/'+t['subset']];c['traces']+=1;c['entries']+=len(t['steps'])
        for s in t['steps']:
            text=s.get('content') or '';obs=s.get('obs') or ''
            c['empty_observation_field']+=not bool(obs)
            c['all_four_explicit_module_tags']+=all('<'+tag+'>' in text.lower() for tag in ('memory','reflection','plan','action'))
            c['nothing_happens_observation']+=obs.startswith('Nothing happens.')
            c['access_denied_observation']+='access denied' in obs.lower()
            c['pdf_bytes_observation']+='%PDF-' in obs
            c['empty_list_result_observation']+='Result: []' in obs
            c['orchestrator_entries']+='orchestrator' in (s.get('agent') or '').lower()
            c['page_ocr_entries']+='Automatic OCR' in text
    runs=[]
    for relative in SOURCE_RUNS:
        path=ROOT.parent/relative;latest={};invalid=0;digest=hashlib.sha256();size=path.stat().st_size
        with path.open('rb') as f:
            remaining=size
            while remaining:
                line=f.readline(remaining);remaining-=len(line)
                if not line:break
                digest.update(line)
                if not line.strip():continue
                try:row=json.loads(line)
                except json.JSONDecodeError:invalid+=1;continue
                latest[row['trace_id'],row['method']]={k:row.get(k) for k in ('pred','l1','l2','errors')}
        cohort=[tid for tid in traces if all((tid,m) in latest for m in e.METHODS)]
        counts=collections.defaultdict(collections.Counter);errors=collections.Counter()
        for tid in cohort:
            t=traces[tid];rows=[latest[tid,m] for m in e.METHODS];c=counts[t['benchmark']+'/'+t['subset']];c['n']+=1
            correct=[]
            for name,row in zip(('A','B','C'),rows):
                value=(row['pred'] or {}).get('step')
                good=type(value) is int and 0<=value<len(t['steps']) and value==t['gold']['step'];correct.append(good)
                c[name+'_step_correct']+=good;c[name+'_final_error_rows']+=bool(row['errors'])
                for error in (row['errors'] or {}).values():errors[str(error)]+=1
            c['A_correct_B_wrong']+=correct[0] and not correct[1]
            c['B_correct_A_wrong']+=correct[1] and not correct[0]
            predicted=(rows[1]['pred'] or {}).get('step')
            diag=[v for layer in ('l1','l2') for v in (rows[1][layer] or {}).values() if v.get('status')=='ERROR']
            c['B_wrong_step_matches_a_diagnostic_error']+=not correct[1] and any(v.get('step')==predicted for v in diag)
        manifest=path.parent/'manifest.json';protocol=None
        if manifest.exists():protocol=json.loads(manifest.read_text(encoding='utf-8'))['config'].get('protocol')
        runs.append({'path':relative,'bytes_reviewed':size,'reviewed_bytes_sha256':digest.hexdigest(),'protocol':protocol,
                     'invalid_json_lines':invalid,'matched_traces':len(cohort),'groups':{k:dict(v) for k,v in counts.items()},'final_error_messages':dict(errors)})
    return {'date':'2026-12-30','purpose':'descriptive development review; not new performance validation',
            'source_runs_n':len(runs),'unique_dataset_traces':len(traces),'trace_run_pairs':sum(r['matched_traces'] for r in runs),
            'structure_counts_are_literal_markers_not_human_error_labels':True,'structure':{k:dict(v) for k,v in structure.items()},
            'runs':runs,'limitations':['Runs use different model and prompt protocols; do not pool as one experiment.',
                                      'Same traces recur across runs; trace-run pairs are not independent examples.',
                                      'Diagnostic-step matching is an association, not proof of causal anchoring.',
                                      'Exact step accuracy does not establish correctness of the generated rationale.',
                                      'Previously reviewed benchmark results are development evidence, not an untouched held-out evaluation.'],
            'paid_calls':0}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    result=review();Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'runs':result['source_runs_n'],'unique_traces':result['unique_dataset_traces'],'trace_run_pairs':result['trace_run_pairs'],'paid_calls':0}))
