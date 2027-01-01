"""No network: malformed HTTP response recovery and existing-run resume."""
import argparse
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run_with_response_retry as recovery
ex=recovery.ex
import sys
sys.path.insert(0,str(ex.ROOT))
from test_offline import FakeClient,fixture,adapted_test_input

class Tests(unittest.TestCase):
    def setUp(self):
        helper=patch.object(ex.all_at_once_original,'input_for_trace',side_effect=adapted_test_input)
        helper.start();self.addCleanup(helper.stop)
    def test_same_request_recovers(self):
        class Client:
            model='fake/model';max_retries=2
            def __init__(self):self.bodies=[]
            def _post(self,body):
                self.bodies.append(copy.deepcopy(body))
                if len(self.bodies)<3:raise json.JSONDecodeError('Expecting value','\n'*34+' '*153,187)
                return {'choices':[],'usage':{'cost':0}}
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stderr(io.StringIO()):
            client=Client();recovery.attach_retry(client,temp,sleeper=lambda _:None)
            body={'model':'fake/model','messages':[{'role':'user','content':'UNCHANGED'}],'max_tokens':65536}
            result=client._post(body)
            self.assertEqual(result,{'choices':[],'usage':{'cost':0}})
            self.assertEqual(client.bodies,[body,body,body])
            records=ex.tr.read_jsonl(str(Path(temp)/'response_retry_events.jsonl'))
            self.assertEqual([r['event'] for r in records],['recovery_enabled','invalid_api_response_json','invalid_api_response_json','response_recovered'])
    def test_retry_exhaustion_is_recorded_error(self):
        class Client:
            model='fake/model';max_retries=1
            def __init__(self):self.calls=0
            def _post(self,body):self.calls+=1;raise json.JSONDecodeError('Expecting value','',0)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stderr(io.StringIO()):
            client=Client();recovery.attach_retry(client,temp,sleeper=lambda _:None)
            result=client._post({'model':'fake/model'})
            self.assertEqual(client.calls,2);self.assertIn('invalid_api_response_json',result['_error'])
    def test_unrelated_errors_are_not_retried(self):
        class Client:
            model='fake/model';max_retries=5
            def _post(self,body):raise ex.tr.FatalAPIError('fake authentication error')
        with tempfile.TemporaryDirectory() as temp:
            client=Client();recovery.attach_retry(client,temp,sleeper=lambda _:None)
            with self.assertRaises(ex.tr.FatalAPIError):client._post({})
    def test_original_files_and_existing_manifest_resume(self):
        ledger=ex.verify_original_code();hashes=ex.source_hashes()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            root=Path(temp);client=FakeClient();client.max_retries=1
            with patch.object(ex,'ROOT',root),patch.object(ex,'verify_original_code',return_value=ledger),patch.object(ex,'load_data',return_value=[fixture()]),patch.object(ex,'source_hashes',return_value=hashes),patch.object(ex.tr,'make_llm',return_value=client),patch.object(ex.tr,'model_table',return_value={'fake/model':{}}):
                argv=['experiment.py','--run-id','r2','--run']
                with patch('sys.argv',argv):ex.main()
                folder=root/'results/fake_model/r2'
                manifest=(folder/'manifest.json').read_bytes()
                final=(folder/'results.jsonl').read_bytes()
                count=len(client.requests)
                # A completed phase remains skipped with the recovery wrapper installed.
                recovery.attach_retry(client,folder,sleeper=lambda _:None)
                with patch('sys.argv',argv):ex.main()
                self.assertEqual(len(client.requests),count)
                self.assertEqual((folder/'manifest.json').read_bytes(),manifest)
                self.assertEqual((folder/'results.jsonl').read_bytes(),final)

if __name__=='__main__':unittest.main()
