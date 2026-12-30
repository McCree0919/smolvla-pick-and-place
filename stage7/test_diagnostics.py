"""Synthetic motion diagnostics and decomposition only."""
import unittest
import numpy as np
from stage7.diagnostics import timeout,LABELS,categorize,summarize

class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.u=np.zeros((280,7))
        self.u[:,6]=-1
        self.s=np.zeros((281,8))
        self.s[:,6:]=[.02,-.02]
    def test_stages(self):
        def check(k):self.assertEqual(timeout(self.s,self.u),LABELS[k])
        check(0)
        self.u[10:20,6]=1
        check(1)
        self.s[16:,2]=.07
        check(2)
        self.s[18:20,1]=.2
        check(3)
        self.s[20,1]=.2
        check(4)
        self.assertEqual(timeout(self.s,self.u,.040),LABELS[2])
        # The open command starts from state 20. State 21 cannot change this.
        self.s[21:,1]=.0
        check(4)
        self.s[17,6:]=0
        check(2)
    def test_no_stitching(self):
        self.u[0:10,6]=1
        self.s[6:,2]=.06
        self.u[12:28,6]=1
        self.s[12:,1]=.25
        self.assertEqual(timeout(self.s,self.u),LABELS[2])
        self.u[:,6]=1
        self.assertEqual(timeout(self.s,self.u),LABELS[3])
        with self.assertRaises(ValueError):timeout(self.s[:40],self.u[:39])
    def test_decision(self):
        arms={k:dict(decision=None,events=[],success=False) for k in ('script','full','direct','grasp')}
        self.assertEqual(categorize(arms),'no_choice')
        for a in arms.values():a['decision']={'goal':[.1,.2,.4]}
        self.assertEqual(categorize(arms),'same_goal_no_carry')
        arms['full']['events']=[['carry',45]]
        self.assertEqual(categorize(arms),'same_goal_carry')
        arms['full']['decision']['goal'][0]=0
        with self.assertRaises(ValueError):categorize(arms)
        arms['grasp']['decision']['goal'][0]=0
        self.assertEqual(categorize(arms),'different_goal')
    def test_controls(self):
        from stage7.control import ARMS
        records=[]
        for i in range(32):
            flags={a:bool(i&(1<<j)) for j,a in enumerate(ARMS)}
            flags['full']=i%3==0
            records.append(dict(task=0,init=i//4,**flags,path='different_goal',
                       failure={a:LABELS[0] for a in ARMS if not flags[a]}))
        d=summarize(records,ARMS)
        self.assertEqual(d['comparisons']['full_minus_fixed']['starts'],8)
        self.assertEqual(d['comparisons']['full_minus_fixed']['net'],-5)
        self.assertEqual(d['full_vs_script_by_goal']['same_goal_carry']['n'],0)
        self.assertEqual(d['timeout_counts']['full'][LABELS[0]],21)
if __name__=='__main__':unittest.main()
