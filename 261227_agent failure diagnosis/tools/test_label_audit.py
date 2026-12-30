"""Read-only tests of the label audit against synthetic and real frozen cases."""
import copy
import json
import unittest
from pathlib import Path
import audit_labels as a


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        provenance=a.load(a.ROOT/'data/provenance.json')
        path=a.ROOT/'data/traces.jsonl'
        with path.open(encoding='utf-8') as f:cls.traces=[json.loads(s) for s in f if s.strip()]
        before=copy.deepcopy(cls.traces)
        remote=a.load(a.ROOT/'docs/label_audit/upstream_whowhen_checks.json')
        cls.report,cls.packets=a.audit(cls.traces,a.ROOT.parent/'260920_agent failure diagnosis/data/raw',remote)
        assert cls.traces==before,'Audit modified frozen labels'
    def test_step_conversion(self):
        self.assertEqual(a.normalized_aeb_step(1,30),0)
        self.assertEqual(a.normalized_aeb_step(30,30),29)
        self.assertEqual(a.normalized_aeb_step(3,1),2)
        self.assertIsNone(a.normalized_aeb_step(True,30))
    def test_all_sources_match_normalization(self):
        s=self.report['summary']
        self.assertEqual(s['input_n'],334);self.assertEqual(s['valid_gold_steps'],333)
        self.assertEqual(s['normalization_mismatch_n'],0)
        self.assertEqual(self.report['global_issues'],[])
    def test_flagged_source_conditions(self):
        counts=self.report['summary']['flag_counts']
        self.assertEqual(counts['source_step_out_of_range'],1)
        self.assertEqual(counts['agent_speaker_mismatch_review'],6)
        self.assertEqual(counts['target_module_tag_absent_review'],10)
        self.assertEqual(counts['identical_source_conflicting_gold'],2)
        self.assertEqual(self.report['summary']['remote_verified_cases_n'],6)
    def test_no_automatic_adjudication(self):
        self.assertEqual(self.report['summary']['semantic_adjudication_completed_n'],0)
        self.assertTrue(all(p['decision'] is None and p['verified_step'] is None for p in self.packets))
        self.assertEqual(self.report['summary']['priority_counts']['BLOCKED_REVIEW'],3)
    def test_identical_source_conflicting_labels(self):
        groups=self.report['summary']['identical_source_groups']
        self.assertEqual(len(groups),1);self.assertTrue(groups[0]['conflicting_gold'])
        self.assertEqual(len(groups[0]['trace_ids']),2)
        rows={r['trace_id']:r for r in self.report['records']}
        x,y=[rows[i] for i in groups[0]['trace_ids']]
        self.assertEqual(x['source_input_sha256'],y['source_input_sha256'])
        self.assertNotEqual(x['gold'],y['gold'])
        self.assertEqual(x['source_sha256'],y['source_sha256'])
    def test_unicode_jsonl_boundaries(self):
        line=json.dumps({'text':'a'+chr(0x2028)+'b'},ensure_ascii=False)
        self.assertEqual(json.loads(line.split(chr(10))[0])['text'],'a'+chr(0x2028)+'b')


if __name__=='__main__':unittest.main()
