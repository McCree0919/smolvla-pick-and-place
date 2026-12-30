"""Synthetic-only post-audit checks. Never access real archives or simulator files."""
from copy import deepcopy
import io
import unittest
from unittest.mock import patch

import numpy as np

from stage7.control import predict
from stage7c import diagnostics as d


class Predictor:
    def __init__(self, index):
        self.index = index
        self.prior = np.zeros((1, 9, 4, 7), np.float32)

    def predict(self, target, visual, prefix):
        # The synthetic decision sees exactly the first 21 observations.
        if len(prefix) != 21 or prefix[20, 0] != 0.:
            raise AssertionError("Read a wrong or post-decision state")
        y = np.zeros((8, 9, 4, 7), np.float32)
        y[:, self.index, :, 3] = 1.
        y[:, self.index, :, 2] = -.5
        return y


def synthetic():
    states = np.zeros((281, 8), np.float32)
    states[21:, 0] = .5
    goal = np.array([.04, -.10, .07], np.float32)
    visual = np.zeros(8, np.float32)
    visual[1] = .005
    model = Predictor(2)
    arms, arrays = {}, {}
    for j, arm in enumerate(d.ARMS):
        _, _, decision = predict(arm, model, goal, visual, states[:21])
        owner = "fixed" if arm == "transport" else arm
        arms[arm] = dict(decision=decision, target=goal.tolist(), visual=visual.tolist(),
                         owner=owner, success=arm == "full", steps=280,
                         events=[["carry", 55]] if arm == "full" else [], retries=[])
        if owner == arm:
            actions = np.zeros((280, 7), np.float32)
            actions[:, 0] = j / 10
            actions[:, 6] = -1.
            reward = np.zeros(280, np.float32)
            reward[-1] = float(arm == "full")
            arrays[arm + "_state"] = states
            arrays[arm + "_action"] = actions
            arrays[arm + "_queries"] = np.array([0, 20], np.int32)
            arrays[arm + "_reward"] = reward
    return arms, arrays


def record(arms, arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    # Each independent archive read gets its own pointer.
    load = np.load
    def fake(path, **kwargs):
        if path != "memory":
            raise AssertionError("Unexpected file")
        return load(io.BytesIO(stream.getvalue()), **kwargs)
    with patch.object(np, "load", fake):
        return d.extract(("clean", 0, 1, 42), {"arms": arms}, "memory", Predictor(2), Predictor(1))


class DescriptiveTests(unittest.TestCase):
    def test_decision_boundary_and_realized_outcomes(self):
        arms, data = synthetic()
        row, timeouts = record(arms, data)
        self.assertEqual(row["raw_stratum"], "different_goal")
        self.assertEqual(row["raw_recommendation"]["index"], 1)
        self.assertEqual(row["choices"]["full"]["index"], 2)
        self.assertEqual(set(row["raw_recommendation"]), {"index", "goal", "offset", "at"})
        self.assertEqual(len(timeouts), 7)
        self.assertEqual(next(x["owner"] for x in timeouts if x["arm"] == "transport"), "fixed")
        self.assertEqual(set(timeouts[0]), set(d.CSV_FIELDS))
        summary = d.summarize([row])
        d.encoded(summary)
        rec = summary["uncalibrated_recommendation"]
        self.assertEqual(rec["index_transitions"], [dict(suggested=1, executed_choice=2, n=1)])
        self.assertEqual(set(rec["observed_arms_by_stratum"]["different_goal"]["successes"]), set(d.ARMS))
        self.assertEqual(summary["comparisons"]["full_minus_direct"]["wins"], 1)
        self.assertEqual(set(summary["full_vs_control"]), set(d.ARMS) - {"full"})
        self.assertEqual(summary["choices"]["full"]["carry_issued"], 1)

    def test_timing_and_decision_corruption(self):
        arms, data = synthetic()
        data["full_queries"] = np.array([0, 21])
        with self.assertRaisesRegex(ValueError, "query"):
            record(arms, data)
        arms, data = synthetic()
        arms["full"]["decision"]["scores"][0] = .04
        with self.assertRaisesRegex(ValueError, "replay"):
            record(arms, data)
        arms, data = synthetic()
        data["full_action"] = data["fixed_action"]
        with self.assertRaisesRegex(ValueError, "Equal applied"):
            record(arms, data)

    def test_same_position_with_different_index_or_offset(self):
        arms, data = synthetic()
        row, _ = record(arms, data)
        changed = deepcopy(row)
        raw = changed["raw_recommendation"]
        raw["goal"] = changed["choices"]["full"]["goal"]
        self.assertEqual(d.classify(changed), "same_goal_same_offset")
        raw["offset"][1] = .01
        self.assertEqual(d.classify(changed), "same_goal_different_offset")
        raw["at"] = 21
        with self.assertRaisesRegex(ValueError, "times"):
            d.classify(changed)

    def test_absent_decision_and_shared_owner(self):
        arms, data = synthetic()
        for a in arms.values():
            a.update(owner="fixed", decision=None, success=False, events=[])
        row, lost = record(arms, data)
        self.assertEqual(row["raw_stratum"], "no_decision")
        self.assertEqual(len(lost), len(d.ARMS))
        totals = d.summarize([row])
        self.assertEqual(totals["uncalibrated_recommendation"]["decisions"], 0)
        self.assertEqual(totals["full_vs_control"]["script"]["different_applied"]["n"], 0)
        self.assertEqual(totals["timeout_counts"]["prior"], {"no_applied_close": 1})

    def test_mismatched_model_weights(self):
        class Stored:
            def __init__(self, weight):
                self.w = {"test": np.array([weight], np.float32)}
        m = Stored(10.)
        m.w["weight"] = np.array(.2)
        with patch.object(d, "World", return_value=m), patch.object(d, "RawWorld", return_value=Stored(11.)):
            with self.assertRaisesRegex(ValueError, "base model"):
                d._models()


if __name__ == "__main__":
    unittest.main()
