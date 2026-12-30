"""Development-only unit tests. No models or trial files are needed."""
import unittest
from unittest.mock import patch
import numpy as np
from stage6c.dynamics import plan, Carry, Place, FIXED, N, ABOVE
from stage6c.fit import labels, report
from stage6c.consistent import postwarm
from stage6c.experiment import study
from stage6c import bank,decision,statistics_c
from stage6b import evaluate,audit
from sim import multi_client

class TestCarry(unittest.TestCase):
    def test_binding_is_reversible(self):
        orig=(multi_client.Libero,evaluate.LOCK,audit.SPEC,audit.read_logs)
        with study() as ops:
            self.assertIs(multi_client.Libero,bank.Libero)
            self.assertIs(evaluate.Decisions,decision.Decisions)
            self.assertIs(audit.read_logs,statistics_c.read_logs)
            self.assertEqual(audit.LOCK,decision.LOCK)
            self.assertEqual(evaluate.reference('final').parent.parent,decision.RUN)
            self.assertIs(ops[0],evaluate.main)
        self.assertEqual((multi_client.Libero,evaluate.LOCK,audit.SPEC,audit.read_logs),orig)

    def test_forecasts_affect_choice(self):
        p=np.zeros((8,N,2,16),np.float32)
        self.assertEqual(plan(p)[0],FIXED)
        p[:,1,:,15]=1
        self.assertEqual(plan(p)[0],1)
        p[:,2,:,15]=1
        p[:,1,:,5]=.5
        self.assertEqual(plan(p)[0],FIXED)
        p[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):plan(p)

    def test_modes_not_observed(self):
        p=np.random.default_rng(375).normal(size=(8,N,2,16))
        self.assertEqual(plan(p)[0],plan(p[:,:,::-1])[0])
        model=Carry.__new__(Carry)
        model.prior=np.zeros((N,2,16))
        with patch.object(model,'predict',return_value=p):
            decisions,_,_=model.choices(0,None,None)
        self.assertEqual(decisions['prior'],FIXED)
        self.assertEqual(decisions['grasp'],decisions['wam'])
        self.assertEqual(Place.__new__(Place).choose('fixed',1,None,None),0)

    def test_lost_and_placed(self):
        v=dict(position=ABOVE.tolist(),state=[0.,.25,.30,3.1,0,0,.021,-.021],
               contact=True,grasp=True,delta=[0,0,.1],success=False)
        b=dict(high=v,transit=v,end=v)
        y=labels(b)
        self.assertEqual(y.shape,(16,))
        np.testing.assert_allclose(y[5:8],0)
        np.testing.assert_equal(y[14:],[1,1])
        b['transit']=dict(v,contact=False)
        b['end']=dict(v,success=True,contact=False)
        np.testing.assert_equal(labels(b)[14:],[1,0])

    def test_report_shape(self):
        # Synthetic model has zero prediction everywhere.
        weights={}
        for i,d in enumerate([3,3,3,32]):
            weights['w'+str(i)]=np.zeros((8,3,d))
            weights['b'+str(i)]=np.zeros((8,1,d))
        weights['prior']=np.zeros((6,2,16))
        y=np.zeros((4,6,2,16))
        y[...,6]=.1
        out=report(weights,np.zeros((4,6,3)),y)
        self.assertEqual(out['outcomes'],48)
        self.assertAlmostEqual(out['model']['transport_mm'],7.,places=5)
        self.assertEqual(out['selected']['attempts'],8)
        self.assertEqual(out['option_counts'][2],4)

    def test_invalid_warmup(self):
        x=np.zeros(110);x[13:59:7]=1.
        self.assertEqual(postwarm(x,x,False),0)
        with self.assertRaises(ValueError):postwarm(x,x,True)
        y=x.copy();y[10]=.15
        with self.assertRaises(ValueError):postwarm(x,y,False)

if __name__=='__main__':unittest.main()
