"""Offline checks of visible citations, equal treatment and immutable templates."""
import copy
import unittest
import experiment as e
import evidence_judge as g
from test_offline import FakeClient, fixture

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=fixture()
        self.t['steps'][0].update(content='<action>go kitchen</action>',obs='Nothing happens.')
        self.t['steps'][1].update(content='<memory>failed earlier</memory><action>go microwave</action>',obs='You arrive at microwave 1.')
        self.c=g.visible_sources(self.t,e.tr.render_log(self.t))
    def verdict(self,iid,step,citations):
        return g.validate_item(iid,{'v':True,'step':step,'why':'failure','evidence':citations},self.c,3)
    def cite(self,step,source,quote):return {'step':step,'source':source,'quote':quote}
    def test_wrong_step_source_and_fabrication(self):
        for citation in (self.cite(0,'observation','You arrive'),self.cite(1,'memory','You arrive'),self.cite(1,'observation','invented')):
            self.assertEqual(self.verdict('L2-A2',1,[citation])['status'],'rejected')
    def test_execution_requires_aligned_result(self):
        claim=self.cite(1,'action','go microwave')
        prior=self.cite(0,'observation','Nothing happens.')
        self.assertIn('execution_result_not_aligned_with_error_step',self.verdict('L1-03',1,[claim,prior])['reasons'])
        self.assertIn('actual_result_source_required',self.verdict('L1-03',1,[claim])['reasons'])
        # Literal validation deliberately cannot determine whether an actual quote supports the claim.
        current=self.cite(1,'observation','You arrive at microwave 1.')
        self.assertEqual(self.verdict('L1-03',1,[claim,current])['status'],'accepted')
    def test_comparison_and_history(self):
        claim=self.cite(1,'memory','failed earlier')
        self.assertEqual(self.verdict('L2-M1',1,[claim])['status'],'rejected')
        other=self.cite(1,'action','go microwave')
        self.assertIn('earlier_reference_required',self.verdict('L2-M1',1,[claim,other])['reasons'])
        prior=self.cite(0,'observation','Nothing happens.')
        self.assertEqual(self.verdict('L2-M1',1,[claim,prior])['status'],'accepted')
    def test_clipped_content_not_available(self):
        t=fixture();t['steps'][0]['content']='H'*4500+'SECRET_MIDDLE'+'T'*4500
        c=g.visible_sources(t,e.tr.render_log(t))
        r={'v':False,'evidence':[self.cite(0,'agent_message','SECRET_MIDDLE')]}
        self.assertEqual(g.validate_item('L2-A2',r,c,3)['status'],'rejected')
        # A block excluded by whole-log clipping is unavailable as well.
        c=g.visible_sources(self.t,e.tr.render_step(self.t['steps'][1]))
        self.assertNotIn((0,'observation'),c)
    def test_equal_upper_calls_l0_unchanged_no_gold_input(self):
        t=fixture();b=FakeClient();c=FakeClient();old=FakeClient()
        br=e.proposed_trace(b,t);cr=e.all_items_trace(c,t)
        e.ckl_judge.judge_trace(old,t)
        self.assertEqual(len(b.requests),3);self.assertEqual(len(c.requests),2)
        self.assertEqual(b.requests[0],old.requests[0])
        self.assertEqual(b.requests[1:],c.requests)
        self.assertEqual(len(br['evidence_accepted_ids']),12)
        changed=copy.deepcopy(t);changed['gold']={'step':999,'agent':'wrong','module':'wrong'}
        other=FakeClient();e.proposed_trace(other,changed)
        self.assertEqual(b.requests,other.requests)
        self.assertIsNone(cr['l0'])
    def test_invalid_quotes_omit_verdict_but_preserve_raw(self):
        class Fabricated(FakeClient):
            def ask(self,log,instruction,*args,**kwargs):
                result,usage=super().ask(log,instruction,*args,**kwargs)
                if not instruction.startswith('[Instruction] L0'):
                    for v in result.get('items',{}).values():
                        v.update(v=True,step=1,why='UNSUPPORTED_FINDING',evidence=[{'step':1,'source':'agent_message','quote':'fabricated text'}])
                return result,usage
        t=fixture();row=e.proposed_trace(Fabricated(),t)
        self.assertEqual(len(row['evidence_rejected_ids']),12)
        self.assertTrue(all(v['status']==e.ck.INDET for layer in ('l1','l2') for v in row[layer].values()))
        self.assertTrue(all(v['v'] is True for v in row['raw_diagnostic_items'].values()))
        prompt=e.attribute.build_instruction(t,'ckl',row,{'view':'applicable','layers':('L1','L2'),'indet':False})
        self.assertNotIn('UNSUPPORTED_FINDING',prompt)
        self.assertNotIn('L0-',prompt)
    def test_false_retained_and_null_stays_unknown(self):
        self.assertEqual(g.validate_item('L2-A2',{'v':False},self.c,3)['status'],'accepted')
        self.assertEqual(g.validate_item('L2-A2',{'v':None},self.c,3)['status'],'not_assessable')

if __name__=='__main__':unittest.main()
