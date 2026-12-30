"""In-memory CPU fixtures for Stage 5. No policy, simulator or saved runs required."""
import unittest

import numpy as np

from stage5 import verify


class Predictor:
    def control(self, history, desired):
        return np.array([1., 0., 0.])


def fixture(arm, lengths, blocks, events, retries=()):
    q, total = len(lengths), sum(lengths)
    raw = np.zeros((q, 50, 7), np.float32)
    raw[..., 6] = 1
    commands = np.zeros((total, 7), np.float32)
    commands[:, 6] = 1
    row = dict(task=2, arm=arm, steps=total, queries=q, retries=len(retries),
               retry_steps=list(retries), risk_checks=len(events), events=events, stress=False,
               first_delayed=None, model_ms=[0.] * q, feedback_with_sim_ms=[1.] * q, target_ms=.01)
    data = dict(raw_plans=raw, state=np.zeros((total+1, 8), np.float32), plans=raw.copy(),
                query_steps=np.cumsum([0] + lengths[:-1]), horizons=np.asarray(lengths),
                forecasts=np.zeros((q, 4, 6), np.float32), blocks=np.asarray(blocks),
                initial1=np.full((256, 256, 3), 7, np.uint8), target=np.zeros(3, np.float32),
                requested=commands, retry_steps=np.asarray(retries, np.int64))
    return row, data


def fill_plans(data):
    data["plans"][:] = data["raw_plans"]
    for i, (t, n) in enumerate(zip(data["query_steps"], data["horizons"])):
        data["plans"][i, :n] = data["requested"][t:t+n]


def guided():
    row, d = fixture("guided", [20, 6], [20, 23, 26], [["align", 20], ["close", 23]])
    d["raw_plans"][0, :, 6] = -1
    d["requested"][:23, 6] = -1
    d["requested"][20:23, 0] = .65
    fill_plans(d)
    return row, d


class TestReplay(unittest.TestCase):
    def replay(self, row, data, goal=(0., 0., 0.)):
        def predict(image, task):
            self.assertIn(row["arm"], ("guided", "servo"))
            self.assertTrue(np.all(image == 7))
            self.assertEqual(task, 2)
            return np.asarray(goal, np.float32)

        verify.check_row(row, False)
        return verify.replay(row, data, predict, Predictor())

    def test_guided_recomputes_visual_target_and_requests(self):
        row, data = guided()
        first, blocks, vision = self.replay(row, data)
        self.assertTrue(vision)
        self.assertEqual(blocks, 3)
        np.testing.assert_array_equal(first, data["raw_plans"][0])
        data["target"][0] = .04
        with self.assertRaisesRegex(ValueError, "target"):
            self.replay(row, data)

    def test_guided_rejects_tampering(self):
        changes = [
            ("blocks", 1, 22, "feedback block"), ("horizons", 0, 19, "horizon"),
            ("query_steps", 1, 19, "query start"), ("requested", (20, 0), .3, "requests"),
            ("plans", (1, 49, 0), .1, "plan mismatch"),
            ("raw_plans", (0, 1, 0), .1, "plan mismatch"),
            ("raw_plans", (1, 1, 6), .5, "invalid raw plans"),
            ("forecasts", (0, 0, 0), .1, "forecasts"),
        ]
        for name, index, value, message in changes:
            with self.subTest(name=name, index=index):
                row, data = guided()
                data[name][index] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.replay(row, data)

    def test_terminal_mid_wait_and_event_checks(self):
        row, d = fixture("hold", [9], [4, 7, 9], [["wait", 4]])
        d["state"][:, 6:] = [.039, -.039]
        self.assertEqual(self.replay(row, d)[1:], (3, False))
        row["events"] = [["wait", 5]]
        with self.assertRaisesRegex(ValueError, "events differ"):
            self.replay(row, d)
        row["risk_checks"] = 0
        with self.assertRaisesRegex(ValueError, "event metadata"):
            self.replay(row, d)

    def test_timeout_in_last_policy_chunk(self):
        # Change gripper direction at the first query to induce a 10-step
        # horizon, then use 20-step chunks up to the truncated final query.
        row, d = fixture("heuristic", [10] + [20] * 13 + [10],
                         [*range(10, 271, 20), 280], [])
        d["raw_plans"][:, :, 6] = -1
        d["raw_plans"][0, 15, 6] = 1
        d["requested"][:, 6] = -1
        fill_plans(d)
        self.assertEqual(self.replay(row, d)[1:], (15, False))
        row["steps"] = 281
        with self.assertRaisesRegex(ValueError, "bounds"):
            self.replay(row, d)

    def test_servo_truncates_at_fifty_and_requeries(self):
        row, d = fixture("servo", [20, 50, 2], [20, *range(23, 69, 3), 70, 72],
                         [["align", 20], ["close", 47]])
        d["target"][2] = .085
        d["state"][:, 6:] = [.039, -.039]
        d["raw_plans"][0, :, 6] = -1
        d["requested"][:47, 6] = -1
        d["requested"][20:47, 2] = .92
        d["requested"][47:70, 2] = .13
        fill_plans(d)
        self.assertEqual(self.replay(row, d, (0., 0., .085))[1:], (19, True))
        d["blocks"][-2] = 71
        with self.assertRaisesRegex(ValueError, "block mismatch"):
            self.replay(row, d, (0., 0., .085))

    def test_retry_reestimated_at_each_feedback_boundary(self):
        row, d = fixture("heuristic", [20, 18], [20, 23, 26, 29, 32, 35, 38], [], [20])
        d["requested"][20:, 6] = -1
        fill_plans(d)
        self.assertEqual(self.replay(row, d)[1:], (7, False))
        row["retry_steps"] = [21]
        with self.assertRaisesRegex(ValueError, "retries differ"):
            self.replay(row, d)
        row["retry_steps"] = [20]
        d["state"][29, 0] = -.085
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            self.replay(row, d)

    def test_pairing_checks_entire_first_plan(self):
        scenes, plans = {}, {}
        row = dict(task=2, init=18, seed=42, initial_hash="scene1")
        raw = np.zeros((50, 7), np.float32)
        verify.check_pair(scenes, plans, row, raw)
        other = raw.copy()
        other[-1, 5] = .1
        with self.assertRaisesRegex(ValueError, "first raw plan"):
            verify.check_pair(scenes, plans, row, other)
        verify.check_pair(scenes, plans, dict(row, seed=137), other)
        with self.assertRaisesRegex(ValueError, "initial"):
            verify.check_pair(scenes, plans, dict(row, initial_hash="scene2"), raw)

    def test_protocol_and_pilot_modes(self):
        plan = dict(tasks=[2], starts=[18], seeds=[42, 137], arms=sorted(verify.ARMS))
        protocol = dict(plan, splits=["final", "stress"])
        files = dict.fromkeys(verify.REQUIRED | {verify.PROTOCOL}, "a"*64)
        setup = dict(plan, files=files, formal=False, stress=False)
        verify.check_design(setup, "final", protocol)
        verify.check_design(dict(setup, arms=["guided"]), "final", None)
        with self.assertRaisesRegex(ValueError, "four registered"):
            verify.check_design(dict(setup, arms=["guided"]), "final", protocol)
        with self.assertRaisesRegex(ValueError, "registered starts"):
            verify.check_design(dict(setup, starts=[19]), "final", protocol)
        with self.assertRaisesRegex(ValueError, "stress flag"):
            verify.check_design(setup, "stress", protocol)
        del files["runs/stage5/target.npz"]
        with self.assertRaisesRegex(ValueError, "source or model hashes"):
            verify.check_design(setup, "final", protocol)


if __name__ == "__main__":
    unittest.main()
