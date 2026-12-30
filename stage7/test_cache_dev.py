"""Lossless causal replay of SmolVLA query outputs in development only."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from stage7.cache_dev import Recording,Replay,Prefix,EndPrefix,encoded,sha,row

class Scheduler(unittest.TestCase):
    def setUp(self):
        self.obs=dict(task='known',state=np.arange(8,dtype=np.float32),
                      image=np.zeros((256,256,3),np.uint8),image2=np.zeros((256,256,3),np.uint8))
        class Example:
            def query(self,obs,t):
                return np.random.default_rng(t).standard_normal((50,7)).astype(np.float32)
        self.rec=Recording(Example())
        self.actions=self.rec.query(self.obs,18)
    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'test.json'
            data=self.rec.rows
            doc=dict(rows=data,sha256=sha(encoded(data)))
            dest.write_bytes(encoded(doc))
            c=Replay(row(dest))
            np.testing.assert_array_equal(self.actions,c.query(self.obs,18))
            c.done()
            doc['rows'][0]['plan'][0][1]+=1
            dest.write_bytes(encoded(doc))
            with self.assertRaises(ValueError):row(dest)
    def test_drift(self):
        for key in self.obs:
            other=dict(self.obs)
            other[key]=other[key]+('!' if key=='task' else 1)
            with self.assertRaises(ValueError):Replay(self.rec.rows).query(other,18)
        with self.assertRaises(ValueError):Replay(self.rec.rows).query(self.obs,19)
        with self.assertRaises(ValueError):Replay(self.rec.rows).done()
    def test_no_fork(self):
        with self.assertRaises(EndPrefix):Prefix(None).save()

if __name__=='__main__':unittest.main()
