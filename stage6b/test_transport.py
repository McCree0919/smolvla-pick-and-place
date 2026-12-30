"""Synthetic tests independent of the live test set."""
import unittest
from types import SimpleNamespace
import numpy as np
from stage5.control import repeat
from stage6b.paths import near,place,PATHS
from stage6b.dynamics import encode,rank,N
from stage6b.controller import Transport

def context():
    h=[np.array([.03,.15,.31,3.15,0.,0.,.027,-.027],np.float32) for _ in range(91)]
    commands=list(repeat([0,.2,-.1],1,90))
    plan=repeat([0,.2,-.1],1,50)
    return h,commands,plan

class TestPlacement(unittest.TestCase):
    def test_opportunity(self):
        h,c,_=context()
        self.assertTrue(near(h,c))
        h[-1][0]=.40
        self.assertFalse(near(h,c))
        h,c,_=context()
        c[-4][6]=-1.
        self.assertFalse(near(h,c))
        h,c,_=context()
        h[-1][6]=.04;h[-1][7]=-.04
        self.assertFalse(near(h,c))

    def test_paths(self):
        for j in range(1,len(PATHS)):
            h,c,_=context()
            def issue(actions):
                n=min(140-len(c),len(actions))
                self.assertTrue(0<n<=8)
                self.assertTrue((np.abs(actions)<=1).all())
                for a in actions[:n]:
                    c.append(a);s=h[-1].copy();s[:3]+=.013*a[:3]
                    h.append(s)
                return len(c)==140
            place(j,h,issue)
            self.assertTrue(90<len(c)<=140)
            self.assertEqual(len(h),len(c)+1)
            h,c,_=context()
            h[-1][6]=h[-1][7]=.001
            place(j,h,issue)
            self.assertEqual(len(c),90)

    def test_one_decision(self):
        h,c,p=context()
        controller=Transport(None,None,SimpleNamespace(choose=lambda *_:0),3,'wam')
        controller.used=True
        def issue(a):
            c.extend(a)
            for _ in a:h.append(h[-1])
            return False
        controller.execute(p,h,c,0,issue)
        self.assertEqual(controller.motion,0)
        controller.placement=None
        controller.execute(p,h,c,0,issue)

    def test_encoding(self):
        h,c,p=context()
        v=encode(0,h,p)
        self.assertEqual(np.unique(v,axis=0).shape[0],N)
        h[2]*=2
        np.testing.assert_array_equal(v,encode(0,h,p))
        p[0,0]=.77
        self.assertFalse(np.array_equal(v,encode(0,h,p)))
        out=np.zeros((8,N,12))
        self.assertEqual(rank(out)[0],0)
        out[:,3,11]=1.
        self.assertEqual(rank(out)[0],3)
        out[0,1,11]=np.nan
        with self.assertRaises(ValueError):rank(out)

if __name__=='__main__':unittest.main()
