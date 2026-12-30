"""End-to-end on synthetic observations only. No GPU, robot or test bank needed."""
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from stage7 import trial
from stage7.audit import check_case, consistent
from stage7.test_control import Fake
from stage7.archive import store,unpack,paths
from stage7.execute import compute,scene
from stage7.control import ARMS
from stage7.scenes import language
from stage4.common import ROOT,read,digest

class Sim:
    def __init__(self):
        self.count=0
    def reset(self,i,t):
        self.count+=1
        self.t=t
        self.n=0
        self.state=np.array([.045,-.1,.15,3.14,0,0,.039,-.039],np.float32)
        return self.observe()
    def observe(self):
        return dict(task=language('clean',self.t),state=self.state.copy(),
                    image=np.full((256,256,3),self.n%256,np.uint8),image2=np.full((256,256,3),90,np.uint8))
    def chunk(self,a,images=False):
        history=[]
        for v in a:
            self.state[:3]+=.013*v[:3]
            self.state[6:]=[.021,-.021] if v[-1]>0 else [.039,-.039]
            history.append(self.state.copy())
            self.n+=1
            if self.n==127:break
        end=self.n==127
        reward=[0.]*(len(history)-1)+[float(end)]
        return [(self.observe(),reward[-1],end,dict(state_history=history,is_success=end,step=self.n,reward_history=reward))]
class Policy:
    def query(self,o,s):
        a=np.zeros((50,7),np.float32)
        a[:,6]=1 if s%10000>=62 else -1
        return a

def goal(image,t):return np.array([.04,-.105,.09],np.float32)

class Replay(unittest.TestCase):
    def setUp(self):
        self.vision=np.zeros(8,np.float32);self.vision[:2]=.008,.004
        p=patch.object(trial,'measure',return_value=self.vision)
        p.start();self.addCleanup(p.stop)
        self.key=scene('delay',3,48,42,True)
    def test_every_arm(self):
        data={}
        for arm in ARMS:
            actual,trace=trial.play(arm,self.key,Fake(),goal,env=Sim(),policy=Policy())
            trial.verify(trace,self.key)
            reproduced,_=trial.play(arm,self.key,Fake(),goal,donor=trace)
            self.assertEqual(actual,reproduced)
            data[arm]=trace
        with self.assertRaises(trial.Mismatch):
            trial.play('direct',self.key,Fake(),goal,donor=data['fixed'])
        for f in ('requested','action','ends','queries'):
            tampered={k:v.copy() for k,v in data['fixed'].items()}
            tampered[f][0]+=1
            with self.assertRaises(trial.Mismatch):
                trial.play('fixed',self.key,Fake(),goal,donor=tampered)
    def test_publication(self):
        with TemporaryDirectory(dir=ROOT/'runs/stage7') as d:
            env=Sim()
            args=(Path(d),self.key,ARMS,env,Policy(),Fake(),goal,'test',None)
            compute(*args)
            n=env.count
            compute(*args)
            self.assertEqual(n,env.count)
            marker,path=paths(Path(d),3,48,42)
            r=read(marker)
            self.assertEqual(r['trace_sha256'],digest(path))
            trajectories=unpack(path)
            self.assertEqual(len(trajectories),n)
            for arm in ARMS:
                rec=dict(r['arms'][arm])
                data=trajectories[rec.pop('owner')]
                trial.verify(data,self.key)
                self.assertEqual(rec,trial.play(arm,self.key,Fake(),goal,donor=data)[0])
                for rgb,k in zip(data['rgb'],data['queries']):
                    self.assertTrue((rgb[0]==k).all())
                    self.assertTrue((rgb[1]==90).all())
            report=check_case(Path(d),self.key,ARMS,Fake(),goal,'test',r['initial_hash'],{})
            self.assertEqual(len(report[0]),len(ARMS))
            self.assertEqual(report[1],n)
            # Loss of just the completion marker may only recreate the exact same bytes.
            previous=marker.read_bytes()
            previous_trace=digest(path)
            marker.unlink()
            compute(*args)
            self.assertEqual(previous,marker.read_bytes())
            self.assertEqual(previous_trace,digest(path))
            trajectories['fixed']['rgb'][0,0,0,0,0]^=1
            with self.assertRaises(ValueError):consistent(trajectories)
            with path.open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):compute(*args)

if __name__=='__main__':unittest.main()
