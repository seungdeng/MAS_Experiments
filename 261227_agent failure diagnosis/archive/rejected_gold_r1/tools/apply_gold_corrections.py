"""Apply reviewed local gold corrections; preserve original data and raw source labels."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]


def corrected_rows(original,ledger):
    rows=copy.deepcopy(original);lookup={r['trace_id']:r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate trace IDs')
    for patch in ledger['entries']:
        row=lookup[patch['trace_id']]
        if row['gold']!=patch['before']:raise ValueError('Original label differs from correction precondition')
        row['gold']=copy.deepcopy(patch['after'])
        step=row['gold']['step']
        if type(step) is not int or not 0<=step<len(row['steps']):raise ValueError('Corrected step out of range')
    for old,new in zip(original,rows):
        if {k:v for k,v in old.items() if k!='gold'}!={k:v for k,v in new.items() if k!='gold'}:
            raise ValueError('Correction changed experiment input fields')
    return rows


def apply():
    data=ROOT/'data';active=data/'traces.jsonl';provenance_path=data/'provenance.json'
    provenance=json.loads(provenance_path.read_text(encoding='utf-8'))
    ledger_path=data/'gold_corrections.v1.json';ledger=json.loads(ledger_path.read_text(encoding='utf-8'))
    baseline=data/'revisions/original/traces.jsonl'
    if not baseline.exists():
        if hashlib.sha256(active.read_bytes()).hexdigest()!=provenance['snapshot_sha256']:raise ValueError('Frozen source changed')
        baseline.parent.mkdir(parents=True,exist_ok=True)
        baseline.write_bytes(active.read_bytes())
        (baseline.parent/'provenance.json').write_bytes(provenance_path.read_bytes())
    original_hash=hashlib.sha256(baseline.read_bytes()).hexdigest()
    expected_original=provenance.get('original_snapshot_sha256',provenance['snapshot_sha256'])
    if original_hash!=expected_original:raise ValueError('Original snapshot changed')
    original=read_rows(baseline);rows=corrected_rows(original,ledger)
    if active.exists() and read_rows(active) not in (original,rows):raise ValueError('Unrelated active data changes')
    # Validate every source before writing active data.
    corrected_labels={}
    for sub,info in ledger['source_label_files'].items():
        path=Path(info['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:raise ValueError('Raw source label file changed')
        labels=json.loads(path.read_text(encoding='utf-8'));lookup={r['trajectory_id']:i for i,r in enumerate(labels)}
        for patch in ledger['entries']:
            if patch['subset']!=sub:continue
            before=patch['source_label_before'];i=lookup[before['trajectory_id']]
            if labels[i]!=before:raise ValueError('Source label precondition failed')
            labels[i]=copy.deepcopy(patch['source_label_after'])
        corrected_labels[sub]=labels
    output=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode('utf-8')
    (data/'labels_corrected').mkdir(exist_ok=True)
    for sub,labels in corrected_labels.items():
        (data/'labels_corrected'/(sub.lower()+'_labels.json')).write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    active.write_bytes(output)
    provenance.update({'original_snapshot_path':'revisions/original/traces.jsonl','original_snapshot_sha256':original_hash,
                       'snapshot_sha256':hashlib.sha256(output).hexdigest(),'dataset_revision':ledger['revision'],
                       'gold_corrections_file':'gold_corrections.v1.json','gold_corrections_sha256':hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
                       'gold_correction_count':len(ledger['entries']),
                       'note':'Input fields unchanged; two local evidence-backed gold corrections. Original snapshot/raw labels preserved.'})
    provenance_path.write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    print('Applied',len(ledger['entries']),'gold corrections;',len(rows),'inputs;',sum(type(r['gold'].get('step')) is int for r in rows),'valid gold steps')


if __name__=='__main__':apply()
