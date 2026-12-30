"""Original source gold is authoritative. Never clamp, infer, or relabel answers."""
import hashlib
import json
from pathlib import Path


def normalized_gold(record):
    label=record['source_label']
    if record['benchmark']=='WhoWhen':
        value=label.get('mistake_step')
        return {'agent':label.get('mistake_agent'),'step':int(value) if value is not None else None,
                'module':None,'type':label.get('mistake_type')}
    value=label.get('critical_failure_step');module=label.get('critical_failure_module');kind=None
    items=label.get('step_annotations') or []
    if items:
        values=[v for k,v in items[0].items() if k!='step']
        if values and isinstance(values[0],dict):kind=values[0].get('failure_type')
    return {'agent':None,'step':value-1 if value is not None else None,
            'module':'plan' if module=='planning' else module,'type':kind}


def assert_original_gold(rows,source_records):
    sources={r['trace_id']:r for r in source_records}
    if len(sources)!=len(source_records) or set(sources)!={t['trace_id'] for t in rows}:
        raise ValueError('Original-label snapshot identity mismatch')
    for t in rows:
        if t['gold']!=normalized_gold(sources[t['trace_id']]):
            raise ValueError('Original gold altered: '+t['trace_id'])


def validate(root,rows,provenance):
    path=Path(root)/'data'/provenance['source_gold_file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=provenance['source_gold_sha256']:
        raise ValueError('Original-label snapshot checksum mismatch')
    with path.open(encoding='utf-8') as f:source_records=[json.loads(s) for s in f if s.strip()]
    assert_original_gold(rows,source_records)
