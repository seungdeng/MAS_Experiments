"""Resume the unchanged original experiment with bounded invalid-API-JSON retries.
Only the HTTP completion-response JSON decoding failure is retried.
Prompts, request bodies, original engine files and run fingerprints stay unchanged.
"""
import hashlib
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as ex


def attach_retry(client,folder,sleeper=time.sleep):
    original_post=client._post
    folder=Path(folder)
    lock=threading.Lock()
    enabled=False
    implementation_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    attempts=getattr(client,'max_retries',5)+1
    if attempts<1:raise ValueError('Invalid API retry limit')
    def event(data):
        folder.mkdir(parents=True,exist_ok=True)
        record={'time_utc':datetime.now(timezone.utc).isoformat(),
                'implementation_sha256':implementation_hash,**data}
        with (folder/'response_retry_events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    def safe_event(data):
        # A failed diagnostic log must not trigger another billable request or discard a valid response.
        try:event(data)
        except OSError as error:print(f'[response retry log] {error}',file=sys.stderr,flush=True)
    def post(body):
        nonlocal enabled
        with lock:
            if not enabled:
                safe_event({'event':'recovery_enabled','model':client.model,
                            'max_attempts':attempts,'scope':'invalid HTTP completion-response JSON only',
                            'original_engine_unchanged':True})
                enabled=True
        request_hash=ex.digest(body)
        for index in range(attempts):
            try:
                response=original_post(body)
            except json.JSONDecodeError as error:
                final=index+1==attempts
                with lock:
                    safe_event({'event':'invalid_api_response_json','model':client.model,
                                'request_sha256':request_hash,'attempt':index+1,'max_attempts':attempts,
                                'message':str(error),'response_chars':len(error.doc),
                                'response_whitespace_only':not error.doc.strip(),'exhausted':final})
                print(f'[API response JSON] attempt {index+1}/{attempts}: {error}',file=sys.stderr,flush=True)
                if final:
                    return {'_error':f'invalid_api_response_json after {attempts} attempts: {error}'}
                sleeper(min(2**index,30))
                continue
            if index:
                with lock:safe_event({'event':'response_recovered','model':client.model,
                                      'request_sha256':request_hash,'attempt':index+1})
            return response
    client._post=post
    return client


def main():
    original_make=ex.tr.make_llm
    def make(args):
        client=original_make(args)
        folder=ex.ROOT/'results'/ex.tr.safe_name(client.model)/args.run_id
        print('API JSON recovery enabled; original experiment settings and saved results retained.',flush=True)
        return attach_retry(client,folder)
    ex.tr.make_llm=make
    return ex.main()


if __name__=='__main__':
    try:sys.exit(main() or 0)
    except (ValueError,ex.tr.FatalAPIError) as error:sys.exit(str(error))
