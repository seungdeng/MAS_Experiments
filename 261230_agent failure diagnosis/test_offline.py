"""Original engine integration checks; local fake responses only."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import experiment as e
import evaluate as ev

class FakeClient(e.tr.LLM):
    def __init__(self,fail_diagnosis=False):
        self.model='fake/model';self.params={'temperature':0.0,'response_format':{'type':'json_object'}}
        self.max_tokens='max';self.max_out=65536;self.ctx=1048576;self.use_cache=True
        self.skipped=[];self.requests=[];self.fail_diagnosis=fail_diagnosis
    def _post(self,body):
        self.requests.append(body)
        content=body['messages'][1]['content']
        instruction=content if isinstance(content,str) else content[1]['text']
        if isinstance(body['messages'][1]['content'],str):
            return {'choices':[{'message':{'content':'Agent Name: A\n Step Number: 1\n Reason for Mistake: evidence'},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':10,'cost':0}}
        if instruction.startswith('[Instruction] L0'):
            result={'items':{i:{'v':True,'why':'recorded'} for i in e.ck.L0}}
        elif instruction.startswith('[Instruction] L1') or instruction.startswith('[Instruction] L2'):
            if self.fail_diagnosis:return {'_error':'simulated diagnosis failure'}
            layer='L1' if instruction.startswith('[Instruction] L1') else 'L2'
            result={'items':{i:{'v':False,'step':None,'why':'no error','evidence':[{'step':0,'source':'agent_message','quote':'x'}]} for i in e.ck.UPPER[layer]}}
        else:result={'step':1,'agent':'A','module':'plan','reason':'evidence'}
        return {'id':'offline','model':self.model,'provider':'offline','choices':[{'message':{'content':json.dumps(result)},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':10,'completion_tokens':10,'cost':0}}

def fixture(tid='T'):
    return {'trace_id':tid,'benchmark':'WhoWhen','subset':'HC','task_spec':'goal',
            'steps':[{'i':i,'agent':'A','content':'x','obs':''} for i in range(3)],
            'gold':{'step':1,'agent':'A','module':None}}

def adapted_test_input(t):
    data=e.all_at_once_original.adapt_trace(t)
    for entry in data['history']:entry['role']=entry['name']
    return data

class Tests(unittest.TestCase):
    def setUp(self):
        helper=patch.object(e.all_at_once_original,'input_for_trace',side_effect=adapted_test_input)
        helper.start();self.addCleanup(helper.stop)
    def test_original_files_and_data(self):
        e.verify_original_code();self.assertEqual(len(e.load_data()),334)
    def test_original_defaults(self):
        ap=argparse.ArgumentParser();e.tr.add_llm_args(ap);args=ap.parse_args([])
        self.assertEqual((args.workers,args.temperature,args.max_tokens,args.cache,args.reasoning),(4,0.0,'max','auto',None))
    def test_proposed_calls_original_three_layers(self):
        t=fixture();client=FakeClient();observed=e.ObservedClient(client);observed.begin()
        actual=e.proposed_trace(observed,t)
        reference_client=FakeClient();reference=e.ckl_judge.judge_trace(reference_client,t)
        self.assertEqual(client.requests,reference_client.requests)
        for key in ('l0','l1','l2','asked'):self.assertEqual(actual[key],reference[key])
        self.assertEqual(len(client.requests),3)
        self.assertEqual(actual['asked'],{'L1':list(e.ck.L1),'L2':list(e.ck.L2)})
        opts={'view':'applicable','layers':('L1','L2'),'indet':False}
        original=e.attribute.attribute_trace(reference_client,t,'ckl',reference,opts,label=e.PROPOSED_ALL_AT_ONCE)
        current=e.attribute.attribute_trace(observed,t,'ckl',actual,opts,label=e.PROPOSED_ALL_AT_ONCE)
        self.assertEqual(current['pred'],original['pred']);self.assertEqual(client.requests[-1],reference_client.requests[-1])
        self.assertNotIn('provider',client.requests[-1])
    def test_all_items_has_no_l0_and_keeps_two_batches(self):
        client=FakeClient();observed=e.ObservedClient(client);observed.begin();t=fixture()
        row=e.all_items_trace(observed,t)
        self.assertIsNone(row['l0']);self.assertEqual(len(client.requests),2)
        for layer,request in zip(('L1','L2'),client.requests):
            text=request['messages'][1]['content'][1]['text']
            self.assertEqual(text,e.ckl_judge.instr_upper(layer,list(e.ck.UPPER[layer])) )
        prompt=e.attribute.build_instruction(t,'ckl',row,{'view':'applicable','layers':('L1','L2'),'indet':False})
        self.assertNotIn('Log properties',prompt);self.assertNotIn('L0-',prompt)
    def test_selected_findings_only_keeps_l0_gating(self):
        class Partial(FakeClient):
            def _post(self,body):
                response=super()._post(body)
                content=body['messages'][1]['content']
                instruction=content if isinstance(content,str) else content[1]['text']
                if instruction.startswith('[Instruction] L0'):
                    result=json.loads(response['choices'][0]['message']['content'])
                    result['items']['L0-03']['v']=False
                    response['choices'][0]['message']['content']=json.dumps(result)
                return response
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            folder=Path(temp);t=fixture();client=Partial();observed=e.ObservedClient(client)
            e.run_experiment([t],observed,argparse.Namespace(run_id='new',workers=4),folder,'fp')
            rows={r['method']:r for r in e.tr.read_jsonl(str(folder/'results.jsonl'))}
            proposed=rows[e.PROPOSED_ALL_AT_ONCE];full=rows[e.ALL_ITEMS_ALL_AT_ONCE]
            self.assertFalse(proposed['l0']['L0-03']['v'])
            self.assertEqual(proposed['asked'],{'L1':['L1-01'],'L2':[]})
            self.assertEqual(full['asked'],{'L1':list(e.ck.L1),'L2':list(e.ck.L2)})
            for method in (e.PROPOSED_ALL_AT_ONCE,e.ALL_ITEMS_ALL_AT_ONCE):
                row=rows[method]
                self.assertEqual(row['findings_layers'],['L1','L2'])
                self.assertEqual(row['ckl_opts']['layers'],['L1','L2'])
                final=row['audit'][-1]
                actual=final['request_body']['messages'][1]['content']
                findings=e.checklist_findings(row)
                expected=e.all_at_once_original.preview_messages(t,findings)
                self.assertEqual(final['request_body']['messages'],expected)
                self.assertNotIn('response_format',final['request_body'])
                self.assertNotIn('Log properties',actual);self.assertNotIn('L0-',actual)
                self.assertNotIn('### Step alignment',actual)
                self.assertNotIn('### Required evidence grounding',actual)
            baseline=rows[e.ALL_AT_ONCE]
            actual=baseline['audit'][-1]['request_body']
            self.assertEqual(actual['messages'],e.all_at_once_original.preview_messages(t))
            self.assertNotIn('response_format',actual)

    def test_step_accuracy_ignores_unrelated_errors(self):
        t=fixture()
        for errors in ({'agent':'unknown'},{'module':'unknown'},{'L0':'parse failure'}):
            self.assertEqual(ev.score(t,{'pred':{'step':1},'errors':errors}),1)
        for value in (None,True,'1',999):self.assertEqual(ev.score(t,{'pred':{'step':value}}),0)
        t['gold']['step']=99
        self.assertEqual(ev.score(t,{'pred':{'step':99}}),0)

    def test_resume_and_separate_diagnostic_errors(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(temp);args=argparse.Namespace(run_id='r1',workers=4)
            client=FakeClient(fail_diagnosis=True);observed=e.ObservedClient(client)
            e.run_experiment([fixture('T1'),fixture('T2')],observed,args,folder,'fp')
            rows=e.tr.read_jsonl(str(folder/'results.jsonl'))
            self.assertEqual(len(rows),6)
            for row in rows:
                self.assertNotIn('errors',row)
                self.assertEqual(ev.score(fixture(row['trace_id']),row),1)
                if row['method']!=e.ALL_AT_ONCE:self.assertTrue(row['diagnostic_errors'])
            count=len(client.requests)
            e.run_experiment([fixture('T1'),fixture('T2')],observed,args,folder,'fp')
            self.assertEqual(len(client.requests),count)
    def test_cli_manifest_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            folder=Path(temp);traces=[fixture()];client=FakeClient()
            ledger=e.verify_original_code();hashes=e.source_hashes()
            with patch.object(e,'ROOT',folder),patch.object(e,'verify_original_code',return_value=ledger),patch.object(e,'load_data',return_value=traces),patch.object(e,'source_hashes',return_value=hashes),patch.object(e.tr,'make_llm',return_value=client),patch.object(e.tr,'model_table',return_value={'fake/model':{}}):
                with patch('sys.argv',['experiment.py','--run-id','r1','--run']):e.main()
                run=folder/'results/fake_model/r1';report=folder/'report.json'
                with patch('sys.argv',['evaluate.py','--inputs',str(run),'--bootstrap','100','--out',str(report)]):ev.main()
                result=json.loads(report.read_text(encoding='utf-8'))
                summary=[r for r in result['per_run'] if r['scope']=='ALL']
                self.assertEqual(len(summary),3);self.assertTrue(all(r['step']==1 for r in summary))
                self.assertEqual(len([r for r in result['paired_per_run'] if r['scope']=='ALL']),3)
                self.assertEqual(len(result['omnibus_per_run']),2) # ALL plus HC scope

if __name__=='__main__':unittest.main()
