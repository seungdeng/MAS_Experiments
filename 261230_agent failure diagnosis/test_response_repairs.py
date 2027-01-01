"""Real-output and synthetic regressions; no network or attribution-label rewriting."""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import experiment as e
import all_at_once_original as n
import response_parsing as parser
import evidence_judge as evidence
from test_offline import FakeClient,fixture,adapted_test_input
sys.path.insert(0,str(e.ROOT/'tools'))
import reprocess_saved_run as repair

class Tests(unittest.TestCase):
    def test_original_and_checklist_final_request_bodies_are_unchanged(self):
        import importlib.util
        path=e.ROOT/'revisions/before_response_repair_v17/all_at_once_original.py'
        spec=importlib.util.spec_from_file_location('before_response_repair',path)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);old.ROOT=e.ROOT
        rows=e.load_data()
        for group in e.ALLOWED:
            trace=next(t for t in rows if (t['benchmark'],t['subset'])==group)
            for extension in ('','FIXED_CHECKLIST_EXTENSION'):
                before=FakeClient();after=FakeClient()
                old.run(before,trace,extension);n.run(after,trace,extension)
                self.assertEqual(before.requests,after.requests)
    def test_three_real_failed_outputs_use_final_explicit_step(self):
        path=e.ROOT/'tests/fixtures/final_response_regressions.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            case=json.loads(line)
            self.assertEqual(parser.parse_prediction(case['raw'])['step'],case['expected_final_explicit_step'])
    def test_nested_thoughts_and_last_answer(self):
        text='<plan>Agent Name: draft\nStep Number: 99\n<plan>draft</plan>Reason for Mistake: draft</plan>\n<answer>Agent Name: A\nStep Number: 0\nReason for Mistake: actual answer</answer>'
        result=parser.parse_prediction(text)
        self.assertEqual(result['step'],0);self.assertEqual(result['agent'],'A')
        self.assertNotIn('draft',result['reason'])
    def test_never_use_unclosed_thought_or_earlier_draft(self):
        self.assertIsNone(parser.parse_prediction('<plan>Agent Name: A\nStep Number: 0\nReason for Mistake: draft')['step'])
        text='Agent Name: draft\nStep Number: 0\nReason for Mistake: draft\nAgent Name: final\nStep Number: unknown\nReason for Mistake: unavailable'
        self.assertIsNone(parser.parse_prediction(text)['step'])
    def test_bold_format_and_no_step_reindexing(self):
        result=parser.parse_prediction('**Agent Name:** A\n**Step Number:** **10**\n**Reason for Mistake:** reason')
        self.assertEqual(result['step'],10)
        self.assertEqual(result['agent'],'A')
    def test_complete_json_recovery_never_synthesizes_missing_braces(self):
        complete='{"items":{"L0-01":{"v":true}}}'
        self.assertEqual(parser.extract_items_json(complete+'\n} ] garbage'),json.loads(complete))
        self.assertIsNone(parser.extract_items_json(complete[:-1]))
        self.assertIsNone(parser.extract_items_json('<plan>'+complete+'</plan>'))
        last='{"items":{"L0-01":{"v":false}}}'
        self.assertEqual(parser.extract_items_json(complete+'\n'+last),json.loads(last))
    def test_false_optional_quotes_true_required_null_unknown(self):
        corpus={}
        for record in ({'v':False},{'v':False,'step':None,'why':None,'evidence':[]}):
            self.assertEqual(evidence.validate_item('L2-A2',record,corpus,1)['status'],'accepted')
        self.assertEqual(evidence.validate_item('L2-A2',{'v':True,'step':0,'evidence':[]},corpus,1)['status'],'rejected')
        self.assertEqual(evidence.validate_item('L2-A2',{'v':None,'evidence':[]},corpus,1)['status'],'not_assessable')
        bad={'v':False,'evidence':[{'step':0,'source':'observation','quote':'invented'}]}
        self.assertEqual(evidence.validate_item('L2-A2',bad,corpus,1)['status'],'rejected')
    def test_result_source_alias_requires_exact_same_step_result(self):
        t=fixture();t['steps'][1].update(agent='Computer_terminal',content='NameError: missing function')
        corpus=evidence.visible_sources(t,e.tr.render_log(t))
        record={'v':True,'step':1,'evidence':[{'step':1,'source':'observation','quote':'NameError: missing function'}]}
        decision=evidence.validate_item('L1-03',record,corpus,3)
        self.assertEqual(decision['status'],'accepted');self.assertEqual(decision['evidence'][0]['source'],'tool_response')
        record['evidence'][0]['step']=0
        self.assertEqual(evidence.validate_item('L1-03',record,corpus,3)['status'],'rejected')
        record['evidence'][0]['step']=1;t['steps'][1]['agent']='A'
        corpus=evidence.visible_sources(t,e.tr.render_log(t))
        self.assertEqual(evidence.validate_item('L1-03',record,corpus,3)['status'],'rejected')
    def test_observed_client_recovers_complete_json_without_changing_requests(self):
        class Trailing(FakeClient):
            def _post(self,body):
                response=super()._post(body)
                response['choices'][0]['message']['content']+='\n} {"junk":1}'
                return response
        client=Trailing();observed=e.ObservedClient(client);observed.begin()
        result,usage=observed.ask(e.tr.render_log(fixture()),e.ckl_judge.instr_l0())
        self.assertIn('items',result);self.assertEqual(len(client.requests),2)
        self.assertEqual(client.requests[0],client.requests[1])
        self.assertEqual(usage['calls'],2)
        self.assertEqual(observed.records()[-1]['complete_json_recovery'],parser.VERSION)
    def test_revalidation_is_counterfactual_not_new_final_inference(self):
        t=fixture();old=evidence.proposed_trace(FakeClient(),t,e.ckl_judge.judge_trace)
        for iid in old['raw_diagnostic_items']:old['raw_diagnostic_items'][iid].update(v=False,evidence=[])
        for layer in ('l1','l2'):
            for v in old[layer].values():v.update(status=e.ck.INDET,reason='evidence:missing_evidence')
        before=copy.deepcopy(old);updated=repair.replay_diagnosis(t,old,False)
        self.assertEqual(old,before)
        self.assertTrue(all(v['status']==e.ck.NO_ERROR for layer in ('l1','l2') for v in updated[layer].values()))
        self.assertTrue(updated['not_consumed_by_saved_final_response'])
    def test_offline_repair_preserves_source_and_never_rescores_counterfactual_diagnosis(self):
        t=fixture();client=FakeClient();observed=e.ObservedClient(client)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            folder=Path(temp)/'run';args=argparse.Namespace(run_id='r1',stage=40,workers=1)
            with patch.object(n,'input_for_trace',side_effect=adapted_test_input):e.run_experiment([t],observed,args,folder,'fp')
            config={'model':client.model,'run_id':'r1','methods':list(e.METHODS),'selected_ids':[t['trace_id']],
                    'dataset_sha256':e.digest([t]),'log_hashes':{t['trace_id']:e.log_info(t)['log_sha256']}}
            (folder/'manifest.json').write_text(json.dumps({'fingerprint':'fp','config':config}),encoding='utf-8')
            before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
            calls=len(client.requests)
            with patch.object(e,'load_data',return_value=[t]):destination,report,diagnostics=repair.repair(folder,bootstrap=100)
            self.assertEqual(calls,len(client.requests))
            self.assertEqual(before,{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in before})
            self.assertFalse(report['response_postprocessing']['diagnostic_revalidation_applied_to_scores'])
            self.assertTrue((destination/'results_reparsed.jsonl').exists())
            summary=[r for r in report['per_run'] if r['scope']=='ALL']
            self.assertTrue(all(r['step']==1 for r in summary))

if __name__=='__main__':unittest.main()
