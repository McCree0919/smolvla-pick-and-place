"""Inputs, causal action replay, counterfactual outputs and guards."""
import unittest
from pathlib import Path
import numpy as np

from stage6.world import features,forward,score,select,N,OUTPUTS
from stage6.decision import matches
from stage6.fit import targets

class TestWorld(unittest.TestCase):
    def test_finite_features(self):
        h=np.zeros((10,8),np.float32)
        goal=np.array([.04,-.1,.11],np.float32)
        a=features(4,goal,h)
        h[:6]=100
        np.testing.assert_array_equal(a,features(4,goal,h))
        self.assertEqual(len(np.unique(a,axis=0)),N)
        self.assertEqual(a.dtype,np.float32)
        with self.assertRaises(ValueError):features(4,goal,h[:3])
        h[-1]=np.nan
        with self.assertRaises(ValueError):features(4,goal,h)

    def test_joint_heads(self):
        x=np.ones((N,13),np.float32)
        w={}
        for j,(n,m) in enumerate([(13,12),(12,11),(11,10),(10,len(OUTPUTS)*2)]):
            w['w'+str(j)]=np.zeros((8,n,m),np.float32)
            w['b'+str(j)]=np.zeros((8,1,m),np.float32)
        w['b3'][:,:,len(OUTPUTS):]=1.
        y=forward(w,x)
        self.assertEqual(y.shape,(8,N,2,len(OUTPUTS)))
        self.assertTrue((y[:,:,1]==1).all() and (y[:,:,0]==0).all())
        np.testing.assert_array_equal(score(y),score(y[:,:,::-1]))
        self.assertEqual(select(score(y)),1)
        y[:,3,0,15]=1
        self.assertEqual(select(score(y)),3)
        with self.assertRaises(ValueError):select(np.full(N,np.nan))

    def test_retention_is_observed(self):
        phase=dict(state=[0.]*8,t=5,delta=[0.,0.,.10],lift=.10,contact=False)
        b=dict(phases=dict(close=phase,end=phase,probe1=phase))
        self.assertEqual(targets(b,np.zeros(3))[-1],0)
        phase['contact']=True
        self.assertEqual(targets(b,np.zeros(3))[-1],1)
        phase['lift']=0.
        self.assertEqual(targets(b,np.zeros(3))[-1],0)

    def test_cached_output_normalization(self):
        from stage6.evaluate import prime
        from types import SimpleNamespace
        policy=SimpleNamespace(plans={})
        d=dict(query_steps=[0],query_rgb=np.zeros((1,2,256,256,3),np.uint8),
               state=np.zeros((1,8),np.float32),raw_plans=np.zeros((1,50,7),np.float32))
        d['raw_plans'][:,:,6]=1.
        prime(policy,d,0,5,42)
        key=next(iter(policy.plans))
        policy.plans[key][:,6]=.4
        prime(policy,d,0,5,42)
        policy.plans[key][2,6]=-.1
        with self.assertRaises(ValueError):prime(policy,d,0,5,42)

    def test_replay_rejects_action_and_boundary_drift(self):
        plan=np.zeros((1,50,7),np.float32);plan[:,:,6]=-1.
        d=dict(state=np.zeros((21,8),np.float32),target=np.zeros(3),requested=plan[0,:20].copy(),
               raw_plans=plan,query_steps=[0],blocks=[20],plans=plan,horizons=[20],retry_steps=np.array([]))
        self.assertEqual(matches(d,1),[])
        d['blocks']=[19,20]
        self.assertIsNone(matches(d,1))
        d['blocks']=[20]
        d['requested'][10,2]+=.00001
        self.assertIsNone(matches(d,1))

if __name__=='__main__':unittest.main()
