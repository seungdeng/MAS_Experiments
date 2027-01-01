"""Offline checks for fixed nested selection, reuse and interrupted stages."""
import argparse
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as e
import evaluate as ev
import progressive as pg
from test_offline import FakeClient,fixture,adapted_test_input

class Tests(unittest.TestCase):
    def setUp(self):
        helper=patch.object(e.all_at_once_original,'input_for_trace',side_effect=adapted_test_input)
        helper.start();self.addCleanup(helper.stop)
    def test_frozen_nested_sample(self):
        rows=e.load_data();ordered=pg.selection_order(rows)
        self.assertEqual(len(ordered),334)
        for size,per_group in ((40,10),(80,20)):
            selected=ordered[:size]
            for group in pg.GROUPS:self.assertEqual(sum((t['benchmark'],t['subset'])==group for t in selected),per_group)
        ids=lambda values:[t['trace_id'] for t in values]
        self.assertEqual(ids(ordered),ids(pg.selection_order(list(reversed(rows)))))
        changed=copy.deepcopy(rows)
        for t in changed:t['gold']={'step':99999}
        self.assertEqual(ids(ordered),ids(pg.selection_order(changed)))
        self.assertEqual(set(ids(ordered)),set(ids(rows)))
    def test_cli_expand_and_evaluate(self):
        traces=[]
        for bm,subset in pg.GROUPS:
            for i in range(21):
                t=fixture(f'{bm}-{subset}-{i}');t.update(benchmark=bm,subset=subset);traces.append(t)
        client=FakeClient();ledger=e.verify_original_code();hashes=e.source_hashes()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            root=Path(temp)
            with patch.object(e,'ROOT',root),patch.object(e,'verify_original_code',return_value=ledger),patch.object(e,'load_data',return_value=traces),patch.object(e,'source_hashes',return_value=hashes),patch.object(e.tr,'make_llm',return_value=client),patch.object(e.tr,'model_table',return_value={'fake/model':{}}):
                argv=['experiment.py','--model','fake/model','--run-id','r1','--run']
                def run(stage):
                    with patch('sys.argv',argv+['--stage',str(stage)]):return e.main()
                run(40);folder=root/'results/fake_model/r1'
                first=e.tr.read_jsonl(str(folder/'results.jsonl'));manifest=(folder/'manifest.json').read_bytes()
                self.assertEqual(len(first),120);self.assertEqual(len(client.requests),320)
                with patch('sys.argv',['evaluate.py','--inputs',str(folder),'--bootstrap','100']):ev.main()
                small=json.loads((folder/'report_stage_40.json').read_text(encoding='utf-8'))
                self.assertEqual(small['evaluation_policy']['step_denominator_n'],40)
                self.assertTrue(small['evaluation_selection']['exploratory'])
                run(80)
                self.assertEqual(len(client.requests),640)
                self.assertEqual((folder/'manifest.json').read_bytes(),manifest)
                latest={(r['trace_id'],r['method']):r for r in e.tr.read_jsonl(str(folder/'results.jsonl'))}
                for row in first:self.assertEqual(latest[row['trace_id'],row['method']],row)
                run(80);self.assertEqual(len(client.requests),640)
                with patch('sys.argv',['evaluate.py','--inputs',str(folder),'--stage','40','--bootstrap','100']):ev.main()
                self.assertEqual(json.loads((folder/'report_stage_40.json').read_text(encoding='utf-8'))['evaluation_policy']['step_denominator_n'],40)
                run(334);self.assertEqual(len(client.requests),672)
                self.assertEqual((folder/'manifest.json').read_bytes(),manifest)
                with patch('sys.argv',['evaluate.py','--inputs',str(folder),'--bootstrap','100']):ev.main()
                full=json.loads((folder/'report_stage_334.json').read_text(encoding='utf-8'))
                self.assertEqual(full['evaluation_policy']['step_denominator_n'],84)
                self.assertFalse(full['evaluation_selection']['exploratory'])
                with self.assertRaises(ValueError):run(40)
                for changed in (['--temperature','0.5'],['--selection-seed','7']):
                    with patch('sys.argv',argv+['--stage','334']+changed):
                        with self.assertRaises(SystemExit):e.main()
                self.assertEqual(len(client.requests),672)
                self.assertEqual((folder/'manifest.json').read_bytes(),manifest)
    def test_interrupt_reuses_saved_method(self):
        class Interrupted(FakeClient):
            once=True
            def _post(self,body):
                content=body['messages'][1]['content']
                text=content if isinstance(content,str) else content[1]['text']
                if self.once and text.startswith('[Instruction] L0'):
                    self.once=False;raise KeyboardInterrupt()
                return super()._post(body)
        client=Interrupted();observed=e.ObservedClient(client)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            folder=Path(temp);args=argparse.Namespace(stage=40,run_id='r1',workers=1)
            self.assertEqual(e.run_experiment([fixture()],observed,args,folder,'fp'),130)
            baseline=(folder/'baseline.jsonl').read_bytes()
            self.assertEqual(len(client.requests),1)
            progress=json.loads((folder/'progress.json').read_text(encoding='utf-8'))
            self.assertEqual(progress['common_completed_n'],0)
            e.run_experiment([fixture()],observed,args,folder,'fp')
            self.assertEqual((folder/'baseline.jsonl').read_bytes(),baseline)
            self.assertEqual(len(client.requests),8)
            self.assertEqual(len(e.tr.read_jsonl(str(folder/'results.jsonl'))),3)
    def test_partial_condition_reuses_diagnosis(self):
        client=FakeClient();observed=e.ObservedClient(client)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            folder=Path(temp);args=argparse.Namespace(stage=40,run_id='r1',workers=1)
            e.run_experiment([fixture()],observed,args,folder,'fp')
            count=len(client.requests);diagnosis=(folder/'all_items_diagnostics.jsonl').read_bytes()
            (folder/'all_items.jsonl').write_text('',encoding='utf-8')
            e.run_experiment([fixture()],observed,args,folder,'fp')
            self.assertEqual(len(client.requests),count+1)
            self.assertEqual((folder/'all_items_diagnostics.jsonl').read_bytes(),diagnosis)
            self.assertEqual(len(e.tr.read_jsonl(str(folder/'results.jsonl'))),3)
    def test_incomplete_evaluation_and_aggregate_recovery(self):
        client=FakeClient();ledger=e.verify_original_code();hashes=e.source_hashes()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            root=Path(temp)
            with patch.object(e,'ROOT',root),patch.object(e,'verify_original_code',return_value=ledger),patch.object(e,'load_data',return_value=[fixture()]),patch.object(e,'source_hashes',return_value=hashes),patch.object(e.tr,'make_llm',return_value=client),patch.object(e.tr,'model_table',return_value={'fake/model':{}}):
                argv=['experiment.py','--model','fake/model','--run-id','r1','--run']
                with patch('sys.argv',argv):e.main()
                folder=root/'results/fake_model/r1';count=len(client.requests)
                rows=e.tr.read_jsonl(str(folder/'results.jsonl'))
                (folder/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows if r['method']!=e.ALL_ITEMS_ALL_AT_ONCE),encoding='utf-8')
                with patch('sys.argv',['evaluate.py','--inputs',str(folder),'--bootstrap','100']):
                    with self.assertRaises(SystemExit):ev.main()
                with patch('sys.argv',argv):e.main()
                self.assertEqual(len(client.requests),count)
                self.assertEqual(len(e.tr.read_jsonl(str(folder/'results.jsonl'))),3)

    def test_run_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            with pg.run_lock(temp):
                with self.assertRaises(ValueError):
                    with pg.run_lock(temp):pass
            with pg.run_lock(temp):pass

if __name__=='__main__':unittest.main()
