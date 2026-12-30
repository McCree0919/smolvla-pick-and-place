"""Synthetic NumPy tests. No native simulator imports or file writes."""
import unittest
import numpy as np
from stage6c import draw


def raw(x):
    s=np.zeros(110,dtype="<f8")
    s[8:10]=[.020833,-.020833]
    poses=s[10:59].reshape(7,7)
    poses[:,3]=1
    poses[:,0]=x
    return s


class TestDraw(unittest.TestCase):
    def setUp(self):
        self.spec=draw.protocol(1234,2)
        self.refs=np.stack([raw(i) for i in range(50)])

    def test_seed_schedule(self):
        seeds=[draw.seed_for(self.spec,t,i) for t in draw.TASKS for i in range(64)]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertTrue(all(0<=s<2**32 for s in seeds))
        self.assertRaises(ValueError,draw.protocol,1234,0)

    def test_rejections_and_repeatability(self):
        def run():
            bad=raw(99)
            bad[14]=2
            copy=raw(101)
            copy[1]=.2
            copy[13:17]*=-1
            inputs=iter([(None,False),(raw(np.nan),False),(bad,False),
                         (raw(112),True),(raw(11),False),(raw(101),False),
                         (copy,False),(raw(102),False)])
            log=[]
            states=draw.collect(self.spec,4,self.refs,lambda s:next(inputs),log.append)
            return states,log
        states,log=run()
        np.testing.assert_array_equal(states,np.stack([raw(101),raw(102)]))
        self.assertEqual([r["rejected"] for r in log if r["rejected"]],list(draw.REASONS))
        self.assertEqual([r["index"] for r in log if r["rejected"] is None],[0,1])
        self.assertEqual(log,run()[1])

    def test_bounded_and_schema_errors_fatal(self):
        rejected=[]
        with self.assertRaises(RuntimeError):
            draw.collect(self.spec,0,self.refs,lambda s:(None,False),rejected.append)
        self.assertEqual(len(rejected),self.spec["max_attempts"])
        self.assertRaises(ValueError,draw.state_error,raw(1).astype(np.float32))
        moved=raw(1)
        moved[-1]=1
        self.assertRaises(ValueError,draw.state_error,moved)


if __name__ == "__main__":
    unittest.main()
