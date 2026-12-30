"""Check the action prefix and denominator used for closed-loop diagnostics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np

from stage4.common import digest
from stage4.forecast_check import measure


class TestClosedLoop(unittest.TestCase):
    def make(self,stress=False,changed=False,tamper=False):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        config={"tasks":[7],"starts":[48],"seeds":[42],"stress":stress}
        (root/"setup.json").write_text(json.dumps(config))
        states=np.zeros((24,8))
        states[:,0]=np.arange(24)*.01
        states[10,6]=.008  # half-aperture 4mm
        states[20,6]=.020
        commands=np.zeros((23,7))
        commands[:,6]=-1
        commands[3:10,6]=1     # exactly 7 closes ending at state 10
        plans=np.zeros((3,50,7))
        plans[0,:10]=commands[:10]
        plans[1,:10]=commands[10:20]
        forecasts=np.zeros((3,4,6))
        forecasts[:2,1,0]=[.101,.197]
        forecasts[:2,1,3]=[.004,.012]
        forecasts[:2,1,4]=[.6,.1]
        if changed:
            commands[3:10,6]=-1
        np.savez(root/"t.npz",action=commands,state=states,forecasts=forecasts,plans=plans,
                 query_steps=np.arange(0,23,10),horizons=[10,10,10])
        row=dict(arm="adaptive",retries=0,seed=42,init=48,task=7,queries=3,trace="t.npz",
                 trace_sha256="bad" if tamper else digest(root/"t.npz"))
        (root/"rollouts.jsonl").write_text(json.dumps(row)+"\n")
        return root

    def test_gap_label_and_endpoint(self):
        m=measure(self.make())
        self.assertEqual((m['n'],m['short_terminal_windows'],m['changed_by_fault']),(2,1,0))
        self.assertEqual((m['empty_tp'],m['empty_tn']),(1,1))
        self.assertAlmostEqual(m['position_mm'],2.)
        self.assertAlmostEqual(m['persistence_mm'],100.)
        self.assertAlmostEqual(m['gap_mae_mm'],1.)

    def test_exclude_only_changed_action_prefix(self):
        m=measure(self.make(stress=True,changed=True))
        self.assertEqual((m['n'],m['short_terminal_windows'],m['changed_by_fault']),(1,1,1))
        self.assertAlmostEqual(m['position_mm'],3.)

    def test_reject_unexpected_override(self):
        with self.assertRaisesRegex(ValueError,"override"):
            measure(self.make(changed=True))

    def test_reject_unverified_input(self):
        with self.assertRaisesRegex(ValueError,"checksum"):
            measure(self.make(tamper=True))

