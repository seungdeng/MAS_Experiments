"""Verify gold-r1 corrections, preserved source labels, and unchanged model inputs."""
import copy
import hashlib
import json
import unittest
from pathlib import Path
from apply_gold_corrections import ROOT,read_rows,corrected_rows


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provenance=json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
        cls.ledger=json.loads((ROOT/'data/gold_corrections.v1.json').read_text(encoding='utf-8'))
        cls.original=read_rows(ROOT/'data'/cls.provenance['original_snapshot_path'])
        cls.active=read_rows(ROOT/'data/traces.jsonl')
    def test_exactly_two_label_changes(self):
        changes=[(a,b) for a,b in zip(self.original,self.active) if a!=b]
        self.assertEqual(len(changes),2)
        for a,b in changes:self.assertEqual({k:v for k,v in a.items() if k!='gold'},{k:v for k,v in b.items() if k!='gold'})
        self.assertEqual(len(self.active),334)
    def test_replay_without_mutation(self):
        before=copy.deepcopy(self.original)
        self.assertEqual(corrected_rows(self.original,self.ledger),self.active)
        self.assertEqual(before,self.original)
    def test_all_active_steps_valid(self):
        self.assertEqual(sum(r['gold']['step'] is None for r in self.original),1)
        self.assertTrue(all(type(r['gold']['step']) is int and 0<=r['gold']['step']<len(r['steps']) for r in self.active))
    def test_source_files_unchanged(self):
        for info in self.ledger['source_label_files'].values():
            self.assertEqual(hashlib.sha256(Path(info['path']).read_bytes()).hexdigest(),info['sha256'])
        p=ROOT/'data'/self.provenance['original_snapshot_path']
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),self.provenance['original_snapshot_sha256'])
    def test_duplicate_labels_consistent(self):
        lookup={r['trace_id']:r for r in self.active}
        patch=self.ledger['entries'][1]
        self.assertEqual(lookup[patch['trace_id']]['gold'],lookup[patch['reference_trace_id']]['gold'])
        self.assertEqual(lookup[patch['trace_id']]['steps'],lookup[patch['reference_trace_id']]['steps'])
    def test_corrected_native_labels(self):
        for patch in self.ledger['entries']:
            filename=patch['subset'].lower()+'_labels.json'
            rows=json.loads((ROOT/'data/labels_corrected'/filename).read_text(encoding='utf-8'))
            native=next(r for r in rows if r['trajectory_id']==patch['source_label_after']['trajectory_id'])
            self.assertEqual(native,patch['source_label_after'])
            self.assertEqual(native['critical_failure_step']-1,patch['after']['step'])


if __name__=='__main__':unittest.main()
