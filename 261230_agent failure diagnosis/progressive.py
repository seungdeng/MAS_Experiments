"""Nested stratified model search; no prompt or original inference-engine changes."""
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
GROUPS=(('AEB','ALFWorld'),('AEB','GAIA'),('WhoWhen','HC'),('WhoWhen','AG'))
STAGES=(40,80,334)
DEFAULT_SEED=20261230


def selection_order(rows,seed=DEFAULT_SEED):
    groups={key:[] for key in GROUPS}
    for row in rows:
        key=(row['benchmark'],row['subset'])
        if key not in groups:raise ValueError('Unexpected benchmark/subset')
        groups[key].append(row)
    for key,values in groups.items():
        values.sort(key=lambda r:hashlib.sha256(f"{seed}|{key[0]}|{key[1]}|{r['trace_id']}".encode()).hexdigest())
    ordered=[];index=0
    while any(index<len(values) for values in groups.values()):
        for key in GROUPS:
            if index<len(groups[key]):ordered.append(groups[key][index])
        index+=1
    return ordered


@contextmanager
def run_lock(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    stream=(folder/'.run.lock').open('a+b')
    if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
    stream.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        stream.close();raise ValueError('This model/run ID is already running')
    try:yield
    finally:
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
        stream.close()


def check_stage(folder,stage):
    path=Path(folder)/'progress.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8')).get('stage',0)
        if stage<previous:
            raise ValueError(f'Run already expanded to stage {previous}; use evaluate.py --stage {stage} to review the smaller subset')


def step_correct(trace,row):
    gold=trace['gold'].get('step');pred=(row.get('pred') or {}).get('step')
    return int(type(gold) is int and 0<=gold<len(trace['steps']) and type(pred) is int and pred==gold)


def run_stage(ex,rows,llm,args,folder,fingerprint):
    # The CLI owns run_lock. Unit checks call this in isolated temporary directories.
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    stage=getattr(args,'stage',40);check_stage(folder,stage)
    target=rows[:min(stage,len(rows))];planned={t['trace_id'] for t in rows}
    methods=tuple(ex.METHODS)
    final_files={methods[0]:'baseline.jsonl',methods[1]:'proposed.jsonl',methods[2]:'all_items.jsonl'}
    diag_files={methods[1]:'proposed_diagnostics.jsonl',methods[2]:'all_items_diagnostics.jsonl'}
    final={};diagnostics={};io=threading.RLock();stop=threading.Event()
    logs={t['trace_id']:ex.log_info(t) for t in rows}
    def load(name,method,is_diagnosis=False):
        path=folder/name
        if not path.exists():return
        for row in ex.tr.read_jsonl(str(path)):
            if row['trace_id'] not in planned or row.get('fingerprint')!=fingerprint or row.get('run_id')!=args.run_id or row.get('model')!=llm.model:
                raise ValueError('Saved checkpoint identity/settings mismatch: '+name)
            if not is_diagnosis and (row.get('method')!=method or row.get('log',{}).get('log_sha256')!=logs[row['trace_id']]['log_sha256']):
                raise ValueError('Saved checkpoint method/log mismatch: '+name)
            (diagnostics if is_diagnosis else final)[row['trace_id'],method]=row
    for method,name in final_files.items():load(name,method)
    for method,name in diag_files.items():load(name,method,True)
    def atomic_json(path,value):
        temp=path.with_name(path.name+'.tmp')
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
    def append(path,row):
        with path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
    def summary():
        common=[t for t in target if all((t['trace_id'],m) in final for m in methods)]
        def scores(ts):
            return {m:{'correct':sum(step_correct(t,final[t['trace_id'],m]) for t in ts),'n':len(ts),
                       'accuracy':sum(step_correct(t,final[t['trace_id'],m]) for t in ts)/len(ts) if ts else None} for m in methods}
        return {'updated_utc':datetime.now(timezone.utc).isoformat(),'stage':stage,'target_n':len(target),
                'selected_ids':[t['trace_id'] for t in target],
                'common_completed_n':len(common),'stage_complete':len(common)==len(target),
                'all_methods_without_final_errors_n':sum(all(not final[t['trace_id'],m].get('errors') for m in methods) for t in common),
                'present_by_method':{m:sum((t['trace_id'],m) in final for t in target) for m in methods},
                'step_accuracy_common_completed':scores(common),
                'by_subset':{'/'.join(key):scores([t for t in common if (t['benchmark'],t['subset'])==key]) for key in GROUPS},
                'exploratory':stage<334,'planned_full_n':len(rows)}
    def publish(show=False):
        value=summary();atomic_json(folder/'progress.json',value)
        if value['stage_complete']:atomic_json(folder/f'stage_{stage}_summary.json',value)
        if show:
            parts=[]
            for method,score in value['step_accuracy_common_completed'].items():
                parts.append(f"{method}: {score['correct']}/{score['n']}"+(f" ({100*score['accuracy']:.2f}%)" if score['n'] else ''))
            print(f"[{value['common_completed_n']}/{len(target)} matched traces] "+' | '.join(parts),flush=True)
        return value
    # Rebuild the aggregate from condition checkpoints after any interrupted append.
    with io:
        aggregate=folder/'results.jsonl.tmp'
        with aggregate.open('w',encoding='utf-8') as stream:
            for trace in rows:
                for method in methods:
                    row=final.get((trace['trace_id'],method))
                    if row:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        aggregate.replace(folder/'results.jsonl')
        publish(True)
    pending=[t for t in target if any((t['trace_id'],m) not in final or final[t['trace_id'],m].get('errors') for m in methods)]
    print(f'Stage {stage}: {len(pending)} traces need new/failed calls; valid saved methods are reused.',flush=True)
    def worker(trace):
        tid=trace['trace_id']
        for method in methods:
            if stop.is_set():return
            with io:
                saved=final.get((tid,method))
                if saved is not None and not saved.get('errors'):continue
                print(f'[{tid}] {method} started',flush=True)
            diagnosis=None
            if method!=methods[0]:
                with io:diagnosis=diagnostics.get((tid,method))
                if diagnosis is None or diagnosis.get('errors'):
                    llm.begin()
                    judge=ex.proposed_trace if method==methods[1] else ex.all_items_trace
                    diagnosis=judge(llm,trace)
                    diagnosis.update({'run_id':args.run_id,'fingerprint':fingerprint,'audit':llm.records()})
                    with io:
                        append(folder/diag_files[method],diagnosis);diagnostics[tid,method]=diagnosis
                if stop.is_set():return
            row=ex.attribution_job(trace,method,llm,args,fingerprint,logs,diagnosis)
            with io:
                append(folder/final_files[method],row);final[tid,method]=row
                append(folder/'results.jsonl',row)
                print(f'[{tid}] {method} saved'+(' (final error recorded)' if row.get('errors') else ''),flush=True)
        with io:publish(True)
    interrupted=False
    executor=ThreadPoolExecutor(max_workers=args.workers)
    futures=[]
    try:
        futures=[executor.submit(worker,t) for t in pending]
        for future in as_completed(futures):future.result()
    except KeyboardInterrupt:
        interrupted=True;stop.set()
        for future in futures:future.cancel()
        print('Stopping: queued traces cancelled; saving current requests before exit. Resume with the same stage/run ID.',flush=True)
    except BaseException:
        stop.set()
        for future in futures:future.cancel()
        raise
    finally:
        executor.shutdown(wait=True,cancel_futures=True)
        with io:publish(True)
    print('Saved:',folder/'results.jsonl',flush=True)
    return 130 if interrupted else 0
