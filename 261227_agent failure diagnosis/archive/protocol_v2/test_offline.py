"""Protocol tests with fake responses; no network/key/paid inference."""
import unittest
import json
import tempfile
import io
import contextlib
from pathlib import Path
from unittest.mock import patch
import experiment as ex
import evaluate as ev
from checklist import L0,L1


class Fake:
    model='fake/model'
    def __init__(self):self.calls=[]
    def ask(self,log,instruction):
        self.calls.append((log,instruction))
        if instruction.startswith('[Instruction] L0'):
            result={'items':{i:{'v':False,'why':'not recorded'} for i in L0}}
        elif instruction.startswith('[Instruction] L1'):
            result={'items':{i:{'v':None,'why':'insufficient evidence'} for i in L1}}
        elif instruction.startswith('[Instruction] SBS'):
            result={'is_error':'[step 1] using' in instruction,'agent':'A','module':'plan','reason':'evidence'}
        else:result={'step':1,'agent':'A','module':'plan','reason':'evidence'}
        return result,{'calls':1,'cost':.01},[{'response_id':'fake'}]


class Tests(unittest.TestCase):
    def setUp(self):
        self.t={'trace_id':'T','benchmark':'WhoWhen','subset':'HC','steps':[{'i':i,'agent':'A','content':'x'*100} for i in range(3)],
                'gold':{'step':1,'agent':'A','module':None}}
    def test_frozen_dataset(self):
        data=ex.load_data();self.assertEqual(len(data),334);self.assertEqual(ex.counts(data),ex.ALLOWED)
        self.assertEqual(len(L0),6);self.assertEqual(len(L1),12)
        self.assertTrue(all(i.startswith('L1-') for i in L1))
    def test_matched_log_gating_and_all12(self):
        fake=Fake();rows=ex.execute(self.t,ex.METHODS,fake,'IDENTICAL LOG',{'log_sha256':'h','log_budget_bytes':100000})
        by={r['method']:r for r in rows}
        self.assertEqual(by['proposed']['asked'],[]);self.assertEqual(len(by['all12']['asked']),12)
        self.assertEqual(sum(i.startswith('[Instruction] L0') for _,i in fake.calls),1)
        self.assertTrue(all(log=='IDENTICAL LOG' for log,i in fake.calls if not i.startswith('[Instruction] SBS')))
        for log,i in fake.calls:
            if i.startswith('[Instruction] SBS'):
                self.assertNotIn('[step 2]',log)
                if '[step 0] using' in i:self.assertNotIn('[step 1]',log)
        self.assertEqual(by['proposed']['diagnostic_coverage'],0)
        self.assertEqual(by['all12']['diagnostic_coverage'],0)
        self.assertEqual(by['sbs']['pred']['step'],1);self.assertEqual(by['sbs']['usage']['calls'],2)
        self.assertTrue(all(not r.get('errors') for r in rows))
    def test_manuscript_ids_and_phase1_coverage(self):
        self.assertEqual(list(L1),[f'L1-{i:02d}' for i in range(1,13)])
        self.assertEqual(L1['L1-01'],['L0-03','L0-06'])
        self.assertEqual(L1['L1-10'],['L0-01','L0-02','L0-03'])
        class Present(Fake):
            def ask(self,log,instruction):
                result,usage,audit=super().ask(log,instruction)
                if instruction.startswith('[Instruction] L0'):
                    result={'items':{i:{'v':True,'why':'recorded'} for i in L0}}
                return result,usage,audit
        rows=ex.execute(self.t,('proposed','all12'),Present(),'log',{'log_sha256':'h','log_budget_bytes':100000})
        for row in rows:
            self.assertEqual(row['diagnostic_coverage'],1)
            self.assertEqual(row['assessable_fraction'],0)
    def test_required_ablation_contrasts(self):
        rows=[{'trace_id':'T','model':'m','run_id':'r1','method':m,'pred':{'step':1,'agent':'A'}} for m in ex.METHODS]
        out=ev.report([self.t],rows,100)
        self.assertEqual({r['contrast'] for r in out['paired_per_run']},{a+'-'+b for a,b in ev.CONTRASTS})
        self.assertIn('all12-aao',{r['contrast'] for r in out['paired_across_runs']})
    def test_gold_never_in_prompt(self):
        a=ex.attribution_instruction(self.t);changed={**self.t,'gold':{'step':9999,'agent':'SECRET'}}
        self.assertEqual(a,ex.attribution_instruction(changed))
    def test_common_fit(self):
        log,info=ex.shared_log(self.t,40000,4096);self.assertFalse(info['input_truncated'])
        long={**self.t,'steps':[{'i':0,'agent':'A','content':'?'*100000}]}
        log,info=ex.shared_log(long,40000,4096)
        self.assertTrue(info['input_truncated']);self.assertLessEqual(len(log.encode()),info['log_budget_bytes'])
        self.assertIn('omitted',log)
    def test_bad_schema_and_range(self):
        errors={};ex.parse_items({'items':{}},L1,errors,'L1');self.assertEqual(len(errors),12)
        errors={};ex.parse_pred({'step':True,'agent':'A'},self.t,errors);self.assertIn('attribution',errors)
        errors={};ex.upper_results({i:{'v':True,'step':999} for i in L1},set(L0),False,3,errors)
        self.assertEqual(len(errors),12)
    def test_repeats_not_independent(self):
        rows=[{'trace_id':'T','model':'m','run_id':r,'method':m,'pred':{'step':1 if m=='proposed' else 0,'agent':'A'}}
              for r in ('r1','r2','r3') for m in ('proposed','aao')]
        output=ev.report([self.t],rows,100);pooled=output['paired_across_runs'][0]
        self.assertEqual(pooled['n_trace_clusters'],1);self.assertEqual(pooled['delta'],1)
        self.assertEqual(ev.score(self.t,None),0)
    def test_missing_gold_excluded_from_step_only(self):
        t={**self.t,'gold':{'step':None,'agent':'A','module':None}}
        r={'trace_id':'T','model':'m','run_id':'r1','method':'aao','pred':{'step':0,'agent':'A'}}
        out=ev.report([t],[r],100)['per_run'][0]
        self.assertEqual(out['step_n'],0);self.assertIsNone(out['step'])
        self.assertEqual(out['who_n'],1);self.assertEqual(out['who'],1)
    def test_cli_resume_and_evaluation(self):
        class Client(Fake):
            ctx=131072
            params={'temperature':0.0}
            skipped=[]
            provider={'require_parameters':True}
            def __init__(self,args):super().__init__();self.model=args.model
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);argv=['experiment.py','--model','fake/model','--run-id','r1','--run']
            clients=[]
            def factory(args):
                client=Client(args);clients.append(client);return client
            with patch.object(ex,'ROOT',root),patch.object(ex,'load_data',return_value=[self.t]),patch.object(ex,'StrictLLM',side_effect=factory),patch.object(ex.tr,'model_table',return_value={'fake/model':{}}),contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',argv):ex.main()
                folder=root/'results/fake_model/r1'
                saved=ex.tr.read_jsonl(str(folder/'results.jsonl'))
                self.assertEqual(len(saved),4)
                self.assertEqual(len({r['log']['log_sha256'] for r in saved}),1)
                with patch('sys.argv',argv):ex.main()
                self.assertEqual(clients[-1].calls,[])
                with patch('sys.argv',argv+['--temperature','0.5']),contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):ex.main()
                # Drop one result row: preserve configured denominator as a missing failure.
                remaining=[r for r in saved if r['method']!='aao']
                (folder/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in remaining),encoding='utf-8')
                out=root/'report.json'
                with patch('sys.argv',['evaluate.py','--inputs',str(folder),'--out',str(out),'--bootstrap','100']):ev.main()
                report=json.loads(out.read_text(encoding='utf-8'))
                base=next(r for r in report['per_run'] if r['scope']=='ALL' and r['method']=='aao')
                self.assertEqual(base['n'],1);self.assertEqual(base['present'],0);self.assertEqual(base['step'],0)
                paired=next(r for r in report['paired_across_runs'] if r['scope']=='ALL' and r['contrast']=='proposed-aao')
                self.assertEqual(paired['n_trace_clusters'],1)

    def test_statistics(self):
        self.assertEqual(ev.mcnemar(0,0),1);self.assertAlmostEqual(ev.mcnemar(5,0),.0625)
        self.assertEqual(ev.holm([.01,.04,.03]),[.03,.06,.06])
        self.assertEqual(ev.interval([1,1],100),[1,1]);self.assertEqual(ev.permutation_p([1,1]),.5)
    def test_strict_transport_never_retrims(self):
        llm=object.__new__(ex.StrictLLM)
        llm.ctx=100000;llm.max_tokens=4096;llm.max_out=4096;llm.params={};llm.model='fake'
        llm.use_cache=False;llm.provider={'require_parameters':True}
        with patch.object(llm,'_post',return_value={'_error':'input_too_long: provider'}) as post:
            result,usage,audit=llm.ask('same log','instruction')
            self.assertIn('_error',result);self.assertEqual(post.call_count,1)
            self.assertEqual(post.call_args.args[0]['messages'][1]['content'][0]['text'],'[Execution Log]\nsame log')
        with patch.object(llm,'_post',return_value={'choices':[{'finish_reason':'length','message':{'content':'{"step":1}'}}]}):
            result,_,_=llm.ask('log','instruction');self.assertIn('_error',result)


if __name__=='__main__':unittest.main()
