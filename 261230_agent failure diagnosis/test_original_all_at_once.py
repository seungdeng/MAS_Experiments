"""Offline tests of the unchanged upstream All-at-Once prompt and baseline scope."""
import ast
import copy
import unittest
from unittest.mock import patch
import all_at_once_original as n
import experiment as e
from test_offline import FakeClient,fixture,adapted_test_input

class Tests(unittest.TestCase):
    def test_official_function_exact_messages(self):
        rows=e.load_data()
        for subset in ('HC','AG'):
            t=next(t for t in rows if t['benchmark']=='WhoWhen' and t['subset']==subset)
            data=n.input_for_trace(t);captured=[]
            tree=ast.parse((n.ROOT/'vendor/whowhen/utils.py').read_text(encoding='utf-8'))
            fn=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='all_at_once')
            namespace={'os':n.os,'tqdm':lambda x:x,'_get_sorted_json_files':lambda path:['1.json'],
                '_load_json_data':lambda path:data,'print':lambda *a,**k:None,
                '_make_api_call':lambda client,model,messages,max_tokens:captured.extend(messages) or 'offline'}
            fn.returns=None
            for arg in fn.args.args:arg.annotation=None
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'reference','exec'),namespace)
            namespace['all_at_once'](None,'.',subset=='HC','fake',1024)
            self.assertEqual(n.preview_messages(t),captured)
            self.assertEqual(captured[0]['content'],'You are a helpful assistant skilled in analyzing conversations.')
            self.assertNotIn('[Execution Log]',captured[1]['content'])
            self.assertIn('The Answer for the problem is: \n',captured[1]['content'])
    def test_original_text_transport_and_posthoc_parsing(self):
        t=fixture();client=FakeClient();observed=e.ObservedClient(client);observed.begin()
        with patch.object(n,'input_for_trace',side_effect=adapted_test_input):
            expected=n.preview_messages(t);row=n.run(observed,t)
        self.assertEqual(len(client.requests),1)
        self.assertEqual(client.requests[0]['messages'],expected)
        self.assertNotIn('response_format',client.requests[0])
        self.assertEqual(row['pred']['step'],1)
        self.assertIn('Step Number: 1',row['raw_attribution_output'])
        self.assertEqual(len(observed.records()),1)
    def test_labels_never_change_messages(self):
        t=next(t for t in e.load_data() if t['benchmark']=='WhoWhen')
        before=n.preview_messages(t);changed=copy.deepcopy(t);changed['gold']={'step':999,'agent':'FAKE_GOLD'}
        self.assertEqual(before,n.preview_messages(changed))
        self.assertNotIn('FAKE_GOLD',before[1]['content'])
    def test_aeb_adapter_preserves_order_and_observation_cap(self):
        t=fixture();t.update(benchmark='AEB',subset='ALFWorld');t['steps'][0]['obs']='O'*3000
        data=n.input_for_trace(t)
        self.assertEqual(len(data['history']),3)
        self.assertEqual(data['history'][0]['content'],'x\n  <obs> '+e.tr.clip_ht('O'*3000,2000))
        self.assertTrue(data['_input_info']['input_truncated'])
        self.assertEqual(data['ground_truth'],'')
    def test_full_snapshot_prompts_and_zero_based_steps(self):
        n.provenance()
        for t in e.load_data():
            messages=n.preview_messages(t)
            self.assertEqual(len(messages),2)
            self.assertIsInstance(messages[1]['content'],str)
        t=fixture();t['steps'][1]['i']=9
        with patch.object(n,'input_for_trace',side_effect=adapted_test_input):
            with self.assertRaises(ValueError):n.preview_messages(t)
    def test_unparseable_steps_remain_missing(self):
        for text in ('','Step Number: unknown','Step Number: 1 or 2','Step Number: true','Step Number: -1'):
            self.assertIsNone(n.parse_prediction(text)['step'])
        self.assertEqual(n.parse_prediction('Agent Name: A\n Step Number: (2)\n Reason for Mistake: text')['step'],2)

class SharedAttributionTests(unittest.TestCase):
    def test_same_original_prefix_and_only_findings_differ(self):
        import argparse
        t=fixture();clients=[FakeClient() for _ in range(3)]
        diagnoses=[None,e.proposed_trace(FakeClient(),t),e.all_items_trace(FakeClient(),t)]
        with patch.object(n,'input_for_trace',side_effect=adapted_test_input):
            original=n.preview_messages(t);rows=[]
            for method,client,diagnosis in zip(e.METHODS,clients,diagnoses):
                llm=e.ObservedClient(client)
                rows.append(e.attribution_job(t,method,llm,argparse.Namespace(run_id='test'),'fp',{t['trace_id']:e.log_info(t)},diagnosis))
        requests=[c.requests[0] for c in clients]
        self.assertTrue(all(len(c.requests)==1 for c in clients))
        self.assertEqual(requests[0]['messages'],original)
        self.assertEqual(requests[0]['messages'][0],requests[1]['messages'][0])
        self.assertEqual(requests[1]['messages'],requests[2]['messages'])
        for request,row in zip(requests,rows):
            self.assertTrue(request['messages'][1]['content'].startswith(original[1]['content']))
            self.assertEqual(request['messages'][1]['content'],original[1]['content']+('\n\n'+row['checklist_extension'] if row['checklist_extension'] else ''))
            self.assertNotIn('response_format',request)
            self.assertNotIn('L0-',request['messages'][1]['content'])
            self.assertEqual(row['pred']['step'],1)
        self.assertEqual(rows[0]['attribution_input_log'],rows[1]['attribution_input_log'])
        self.assertEqual(rows[1]['attribution_input_log'],rows[2]['attribution_input_log'])
    def test_empty_raw_findings_does_not_mutate_original_renderer(self):
        t=fixture();diagnosis={'l1':{i:{'status':e.ck.INDET} for i in e.ck.L1},'l2':{i:{'status':e.ck.INDET} for i in e.ck.L2}}
        findings=e.attribute.checklist_block(diagnosis,view='applicable',layers=('L1','L2'),indet=False)
        self.assertEqual(findings,'')
        with patch.object(n,'input_for_trace',side_effect=adapted_test_input):
            self.assertEqual(n.preview_messages(t),n.preview_messages(t,findings))

if __name__=='__main__':unittest.main()
