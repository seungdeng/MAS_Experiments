"""Original answers must remain unchanged, including contradictory/out-of-range labels."""
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as ex
import source_labels
import evaluate as ev
import apply_gold_corrections as disabled


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=ex.load_data();cls.lookup={r['trace_id']:r for r in cls.rows}
        with (ROOT/'data/source_gold.jsonl').open(encoding='utf-8') as f:cls.sources=[json.loads(s) for s in f if s.strip()]
    def test_all_original_labels(self):
        self.assertEqual(len(self.rows),334)
        source_labels.assert_original_gold(self.rows,self.sources)
    def test_original_invalid_step_preserved(self):
        t=self.lookup['AEB-GAIA-GPT-4o_003_memory_b000_t00_e03-21a3a421']
        self.assertEqual(t['gold'],{'agent':None,'step':2,'module':'plan','type':'inefficient_plan'})
        self.assertEqual(len(t['steps']),1)
        self.assertEqual(ev.score(t,{'pred':{'step':0,'module':'plan'}}),0)
        self.assertEqual(ev.score(t,{'pred':{'step':0,'module':'plan'}},'within3'),0)
    def test_original_conflicting_labels_preserved(self):
        x=self.lookup['AEB-ALFWorld-Qwen3-8B_007_id_7___chat_b005_t00_e00-d3248f80']
        y=self.lookup['AEB-ALFWorld-Qwen3-8B_008_id_8___chat_b005_t00_e00-d3248f80']
        self.assertEqual(x['gold']['step'],29);self.assertEqual(x['gold']['module'],'system')
        self.assertEqual(y['gold']['step'],2);self.assertEqual(y['gold']['module'],'reflection')
    def test_relabeling_rejected(self):
        altered=copy.deepcopy(self.rows);altered[0]['gold']['step']=123456
        with self.assertRaises(ValueError):source_labels.assert_original_gold(altered,self.sources)
        with self.assertRaises(RuntimeError):disabled.apply()
    def test_inputs_unchanged(self):
        original=ex.tr.read_jsonl(str(ROOT/'data/revisions/original/traces.jsonl'))
        self.assertTrue(all(ex.tr.render_log(a)==ex.tr.render_log(b) for a,b in zip(original,self.rows)))
    def test_original_native_files(self):
        p=json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
        for path,expected in p['source_label_files_sha256'].items():
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),expected)
        for sub in ('gaia','alfworld'):
            raw=ROOT.parent/'260920_agent failure diagnosis/data/raw/AgentErrorBench/Label'/(sub+'_labels.json')
            self.assertEqual(raw.read_bytes(),(ROOT/'data/labels_original'/raw.name).read_bytes())


if __name__=='__main__':unittest.main()
