"""No-network checks of benchmark alignment without attribution labels."""
import copy
import unittest
import experiment as e
import checklist_alignment as a
import all_at_once_original as n

class Tests(unittest.TestCase):
    def rows(self):return e.load_data()
    def empty(self):
        return {'l1':{i:{'status':e.ck.INDET} for i in e.ck.L1},'l2':{i:{'status':e.ck.INDET} for i in e.ck.L2}}
    def test_all_334_task_speaker_content_and_entry_positions(self):
        for trace in self.rows():
            data,key=a.validate_trace(trace)
            self.assertEqual(len(trace['steps']),len(data['history']))
            text=a.alignment_instruction(trace)
            for i,entry in enumerate(data['history']):self.assertIn(f'[step {i}] = conversation entry {i}; speaker: '+entry[key],text)
    def test_guidance_follows_benchmark_structure(self):
        for group in e.ALLOWED:
            trace=next(t for t in self.rows() if (t['benchmark'],t['subset'])==group)
            text=a.alignment_instruction(trace)
            self.assertIn('Agent Name / Step Number / Reason for Mistake',text)
            if group[0]=='WhoWhen':self.assertIn('separate entries',text)
            else:self.assertIn('one single-agent reasoning-loop step',text)
            if group[1]=='ALFWorld':self.assertIn('actual environment observations',text)
            if group[1]=='GAIA':self.assertIn('units and computations',text)
    def test_missing_findings_keep_guidance_without_fabricating_diagnosis(self):
        trace=self.rows()[0];text=a.build_extension(trace,self.empty())
        self.assertIn('No assessable diagnostic findings were supplied',text)
        self.assertIn('### Step alignment',text)
        self.assertNotIn('-> ERROR',text)
        self.assertNotIn('L0-',text)
    def test_gold_does_not_change_extension_and_original_is_untouched(self):
        trace=self.rows()[0];changed=copy.deepcopy(trace);changed['gold']={'step':999,'agent':'HIDDEN_GOLD'}
        before=n.preview_messages(trace);ext=a.build_extension(trace,self.empty())
        self.assertEqual(ext,a.build_extension(changed,self.empty()))
        extended=n.preview_messages(trace,ext)
        self.assertEqual(extended[0],before[0])
        self.assertEqual(extended[1]['content'],before[1]['content']+'\n\n'+ext)
        self.assertNotIn('HIDDEN_GOLD',ext)
    def test_record_observed_failure_modes_are_explicit(self):
        expected={'AG':('embedded inside a message','first consequential unsupported contribution'),
                  'HC':('actual destination URL','ledger or progress claim','ranks, tables'),
                  'ALFWorld':('current action with its own attached environment observation','corrected retry','unstated real-world prerequisites'),
                  'GAIA':('raw or corrupted document bytes','productive alternative','capabilities recorded')}
        for subset,terms in expected.items():
            trace=next(t for t in self.rows() if t['subset']==subset)
            text=a.alignment_instruction(trace)
            for term in terms:self.assertIn(term,text)
            self.assertNotIn(trace['trace_id'],text)
    def test_native_alignment_drift_is_rejected(self):
        original=next(t for t in self.rows() if t['benchmark']=='WhoWhen')
        for field,value in (('content','ALTERED CONTENT'),('agent','ALTERED SPEAKER'),('i',99)):
            trace=copy.deepcopy(original);trace['steps'][0][field]=value
            with self.assertRaises(ValueError):a.validate_trace(trace)
        trace=copy.deepcopy(original);trace['task_spec']='ALTERED TASK'
        with self.assertRaises(ValueError):a.validate_trace(trace)

if __name__=='__main__':unittest.main()
