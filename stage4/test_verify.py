"""CPU-only tests for decision replay, with tiny synthetic NPZ traces."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stage4.verify import decision_check


def trace(steps, queries, horizons, retries=()):
    """A policy that requests a closed gripper with no arm motion."""
    plans = np.zeros((len(queries), 50, 7), np.float32)
    plans[:, :, 6] = 1
    requested = np.zeros((steps, 7), np.float32)
    requested[:, 6] = 1
    return dict(query_steps=np.asarray(queries, np.int64),
                horizons=np.asarray(horizons, np.int64),
                retry_steps=np.asarray(retries, np.int64),
                state=np.zeros((steps + 1, 8), np.float32),
                forecasts=np.zeros((len(queries), 4, 6), np.float32),
                plans=plans, requested=requested)


def retreat_trace(stop=35):
    # Start the retreat at t=10, reach home after six feedback blocks, then
    # resume the policy at t=28. Construct commands independently of retreat().
    complete = stop > 28
    queries = [0, 10, 28] if complete else [0, 10]
    horizons = [10, 18, 10] if complete else [10, stop - 10]
    d = trace(stop, queries, horizons, retries=[10])
    d["forecasts"][1, 0, 4] = .5
    d["state"][10:28, 0] = .085
    d["state"][10:28, 2] = -.085
    d["requested"][10:28, 6] = -1
    d["requested"][10:28, 2] = .72
    d["requested"][19:28, 0] = -.72
    # Under the delayed actuator the executed controls and requests differ.
    d["action"] = d["requested"].copy()
    d["action"][:14, 6] = -1
    return d


class TestDecisionReplay(unittest.TestCase):
    def replay(self, data, arm="full", success=True):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(trace="case.npz", arm=arm, success=success, steps=len(data["requested"]),
                       retries=len(data["retry_steps"]))
            np.savez(folder / row["trace"], **data)
            return decision_check(folder, [row])[arm]

    def test_terminal_policy_prefix_and_timeout(self):
        early = trace(17, [0, 10], [10, 10])
        self.assertEqual(self.replay(early, "fixed10")["queries"], 2)
        timeout = trace(280, range(0, 280, 30), [30] * 10)
        self.assertEqual(self.replay(timeout, "fixed30", success=False)["queries"], 10)
        timeout["requested"][-1, 0] = .25
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            self.replay(timeout, "fixed30", success=False)

    def test_retry_feedback_and_delayed_actuator(self):
        counts = self.replay(retreat_trace())
        self.assertEqual(counts["retries"], 1)
        self.assertEqual(counts["success_after_retry"], 1)
        self.assertEqual(counts["queries"], 3)
        self.assertEqual(counts["horizons"], {"10": 2})

    def test_terminal_mid_retreat_block(self):
        data = retreat_trace(stop=15)
        self.assertEqual(self.replay(data)["queries"], 2)
        data["horizons"][1] = 6
        with self.assertRaisesRegex(ValueError, "Retreat duration"):
            self.replay(data)

    def test_retreat_exhausts_ten_blocks_without_reaching_home(self):
        data = trace(44, [0, 10, 40], [10, 30, 10], retries=[10])
        data["forecasts"][1, 0, 4] = .5
        data["state"][10:, 0] = .085
        data["requested"][10:40, 6] = -1
        data["requested"][19:40, 0] = -.72
        self.assertEqual(self.replay(data)["queries"], 3)
        data["horizons"][1] = 31
        with self.assertRaisesRegex(ValueError, "Retreat duration"):
            self.replay(data)

    def test_retreat_command_and_state_tampering(self):
        for field, index, channel in [("requested", 10, 0), ("requested", 20, 6),
                                      ("state", 19, 0), ("state", 0, 2)]:
            with self.subTest(field=field, index=index, channel=channel):
                data = retreat_trace()
                data[field][index, channel] = -.085 if field == "state" else .125
                with self.assertRaisesRegex(ValueError, "Retreat command mismatch"):
                    self.replay(data)

    def test_non_retry_commands_before_and_after_retreat(self):
        for t in [0, 9, 28, 34]:
            with self.subTest(step=t):
                data = retreat_trace()
                data["requested"][t, 3] = -.2
                with self.assertRaisesRegex(ValueError, "plan mismatch"):
                    self.replay(data)

    def test_query_intervals_in_retry_episode(self):
        for index, value, message in [(0, 1, "Invalid query timeline"),
                                      (1, 9, "Policy query interval"),
                                      (2, 27, "Retreat duration"),
                                      (2, 29, "Retreat duration")]:
            with self.subTest(index=index, value=value):
                data = retreat_trace()
                data["query_steps"][index] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.replay(data)

    def test_deferred_events_count_one_episode(self):
        data = trace(37, [0, 10, 20, 30], [10] * 4)
        for i in (1, 3):
            data["plans"][i, :10, 6] = -1
            data["requested"][10*i:10*i+10, 6] = -1
            data["forecasts"][i, 0, 4] = .5
            data["forecasts"][i, 1, 3] = .02
            data["forecasts"][i, 2, 2] = -.06
        counts = self.replay(data, "guarded")
        self.assertEqual(counts["deferred"], 2)
        self.assertEqual(counts["deferred_episodes"], 1)
        self.assertEqual(counts["success_when_deferred"], 1)


if __name__ == "__main__":
    unittest.main()
