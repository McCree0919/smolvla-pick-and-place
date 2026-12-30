"""Contract tests for action selection, feedback boundaries and baseline parity."""
import unittest
import numpy as np
from stage4.control import Delay
from stage6.options import Controller
from stage7.scenes import Actuator,disturbance
from stage7.world import inputs,rank,forward
from stage7.control import Choose,ARMS,predict
from stage7.options import N
from stage7.fit import label

class Fake:
    prior=np.zeros((1,N,4,7),np.float32)
    def predict(self,target,visual,history):
        result=np.zeros((8,N,4,7),np.float32)
        result[:,2,:,3:5]=1
        result[:,2,:,2]=-.4
        return result

def setup():
    state=np.array([.02,-.10,.16,3.14,0,0,.039,-.039],np.float32)
    hist=[state.copy() for _ in range(21)]
    target=np.array([.04,-.105,.09],np.float32)
    vision=np.zeros(8,np.float32);vision[:2]=.008,.004
    return hist,target,vision

def run(ctrl,hist,closed_step):
    commands=[np.array([0,0,0,0,0,0,-1],np.float32) for _ in range(20)]
    groups=[]
    def issue(a):
        n=min(len(a),50-(len(commands)-before))
        for u in a[:n]:
            commands.append(u.copy())
            s=hist[-1].copy()
            s[:3]+=u[:3]*.013
            if u[6]>0 and len(commands)>closed_step:s[6:]=.021,-.021
            elif u[6]<0:s[6:]=.039,-.039
            hist.append(s)
        groups.append(len(commands))
        return len(commands)-before==50
    plan=np.zeros((50,7),np.float32);plan[:,6]=1.
    for j in range(4):
        before=len(commands)
        ctrl.execute(plan,hist,commands,0,issue)
        if not 1<=len(commands)-before<=50:raise ValueError('bad step count')
    return np.array(commands),groups,ctrl.events

class Controls(unittest.TestCase):
    def test_fixed_parity(self):
        for delay in (0,34,48,140):
            a,t,v=setup()
            b=[s.copy() for s in a]
            one=run(Controller(t,lambda *_:2),a,delay)
            two=run(Choose('fixed',None,t,v),b,delay)
            np.testing.assert_array_equal(one[0],two[0])
            self.assertEqual(one[1:],two[1:])
    def test_transfer(self):
        a,t,v=setup()
        ctrl=Choose('full',Fake(),t,v)
        cmd,groups,events=run(ctrl,a,30)
        self.assertIn('carry',dict(events))
        self.assertEqual(ctrl.decision['index'],2)
        self.assertLessEqual(np.max(abs(cmd)),1.)
        self.assertTrue(np.any(cmd[groups[0]+45:,6]<0))
    def test_forecast_selection(self):
        h,t,v=setup()
        by={k:predict(k,Fake(),t,v,h)[2] for k in ARMS}
        self.assertEqual([by[k]['index'] for k in ARMS],[0,1,1,0,2,0,5,2])
        self.assertIsNone(by['grasp']['offset'])
        self.assertEqual(by['full']['goal'],by['grasp']['goal'])
        self.assertNotEqual(by['full']['offset'],by['script']['offset'])
    def test_inputs(self):
        h,t,v=setup()
        v[:2]=0
        data=inputs(t,v,h)
        np.testing.assert_array_equal(data[0],data[1])
        with self.assertRaises(ValueError):inputs(t,v,h[:3])
        with self.assertRaises(ValueError):rank(np.full((2,N,4,7),np.nan))
    def test_legacy_delay(self):
        for delay in (0,14):
            new,old=Actuator(delay),Delay(bool(delay))
            for t in range(0,51,3):
                a=np.zeros((3,7),np.float32);a[:,6]=1 if t>10 else -1
                np.testing.assert_array_equal(new.apply(a,t),old.apply(a,t))
    def test_shifts(self):
        samples=[disturbance(970721,task,i,'random') for task in range(10) for i in range(64,80)]
        self.assertTrue(all(np.hypot(x,y)<=.032 and 0<=z<=18 for x,y,z in samples))
        self.assertEqual(len(samples),len(set(samples)))
        self.assertEqual(disturbance(970721,1,4,'clean'),(0.,0.,0))
        self.assertEqual(disturbance(970721,1,4,'delay'),(0.,0.,14))
if __name__=='__main__':unittest.main()
