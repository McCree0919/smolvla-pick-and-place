"""CPU-only checks for the follow-up intervention and its registered comparisons."""
import unittest
from unittest.mock import patch

import numpy as np

from stage4 import control, guard
from stage4.common import ROOT, read


class TestGuard(unittest.TestCase):
    def setUp(self):
        # Exactly five opening commands, 17 mm predicted gap and a 50 mm drop.
        self.state = np.array([0., 0., .05, 3.14, 0., 0., .005, -.005])
        self.actions = np.ones((50, 7))
        self.actions[:5, 6] = -1
        self.forecast = np.zeros((4, 6))
        self.forecast[:, 2] = self.state[2]
        self.forecast[:, 3] = .010
        self.forecast[1, 3] = .017
        self.forecast[2, 2] = 0.
        self.forecast[0, 4] = .50  # full requests recovery

    def choose(self, arm, closed=8, elapsed=185, retries=0, prior_gap=None):
        return guard.choose(arm, self.state, self.actions, self.forecast, closed, elapsed, retries, prior_gap)

    def test_veto_at_all_three_inclusive_thresholds(self):
        self.assertTrue(guard.forecasts_local_regrasp(self.state, self.actions, self.forecast))
        self.assertEqual(self.choose("full"), (10, True))
        self.assertEqual(self.choose("guarded"), (10, False))
        self.assertEqual(self.choose("recovery"), (10, True))

    def test_each_condition_is_required_at_its_own_horizon(self):
        # Other predictions and later commands must not compensate for a missed threshold.
        self.actions[10:, 6] = -1
        self.forecast[3, 2:4] = [-.1, .04]
        for field, idx, value in (
            ("actions", (4, 6), 1.),
            ("actions", (4, 6), 0.),
            ("forecast", (1, 3), np.nextafter(.017, 0.)),
            ("forecast", (2, 2), 1e-6),
        ):
            array = getattr(self, field)
            previous = array[idx]
            with self.subTest(field=field, idx=idx, value=value):
                array[idx] = value
                self.assertFalse(guard.forecasts_local_regrasp(self.state, self.actions, self.forecast))
                self.assertEqual(self.choose("guarded"), (10, True))
                array[idx] = previous

    def test_openings_can_be_nonconsecutive_and_include_tenth_command(self):
        self.actions[:10, 6] = [1, -1] * 5
        self.assertEqual(self.choose("guarded"), (10, False))
        self.actions[9, 6] = 1
        self.actions[10, 6] = -1
        self.assertEqual(self.choose("guarded"), (10, True))

    def test_no_new_retry_or_shortening_without_full_recovery(self):
        with patch.object(guard, "forecasts_local_regrasp", side_effect=AssertionError("no reset to veto")):
            for options in ({"closed": 7}, {"elapsed": 186}, {"retries": 1}):
                with self.subTest(**options):
                    self.assertEqual(self.choose("guarded", **options), (10, False))
            self.state[6:] = [.012, -.012]
            self.actions[:, 6] = 1
            self.forecast[:, 2:5] = [.05, .012, .0]
            self.assertEqual(self.choose("guarded"), (30, False))

    def test_prior_gap_evidence_reaches_full_before_guard(self):
        self.forecast[0, 4] = .0
        self.assertEqual(self.choose("full"), (10, False))
        self.assertEqual(self.choose("full", prior_gap=.02), (10, True))
        self.assertEqual(self.choose("guarded", prior_gap=.02), (10, False))
        self.actions[:, 6] = 1
        self.assertEqual(self.choose("guarded", prior_gap=.02), (10, True))

    def test_original_arms_unchanged_and_inputs_unmodified(self):
        self.assertNotIn("guarded", control.ARMS)
        self.assertNotIn("guarded", control.MODEL_ARMS)
        for array in (self.actions, self.forecast, self.state):
            array.flags.writeable = False
        self.choose("guarded")
        with patch.object(guard, "forecasts_local_regrasp", side_effect=AssertionError("unexpected veto")):
            for arm in control.ARMS:
                forecast = self.forecast if arm in control.MODEL_ARMS else None
                for counts in ((8, 185, 0, None), (12, 70, 1, .025), (0, 190, 0, .01)):
                    args = arm, self.state, self.actions, forecast, *counts
                    with self.subTest(arm=arm, counts=counts):
                        self.assertEqual(guard.choose(*args), control.decide(*args))


class TestHoldout(unittest.TestCase):
    def test_disjoint_paired_design(self):
        old = read(ROOT / "stage4/protocol.json")
        new = guard.plan()
        self.assertEqual(new["tasks"], old["tasks"])
        self.assertEqual(new["seeds"], old["seeds"])
        self.assertEqual(new["reference"], "full")
        self.assertEqual(new["primary"], "guarded")
        self.assertCountEqual(new["arms"], ["fixed10", "full", "guarded", "adaptive", "heuristic"])
        self.assertNotIn("guarded", old["arms"])
        self.assertEqual(set(new["variants"]), {"final", "stress"})
        # This checks disjoint IDs within the stage-four studies only.
        used = {0, 1, 2, 3, 4, 5, 6, 8}
        used.update(i for variant in old["variants"].values() for i in variant["starts"])
        for variant, spec in new["variants"].items():
            self.assertIs(spec["stress"], variant == "stress")
            starts = spec["starts"]
            self.assertEqual(len(starts), 2)
            self.assertEqual(len(set(starts)), 2)
            self.assertTrue(all(0 <= i < 50 for i in starts))
            self.assertTrue(used.isdisjoint(starts))
            used.update(starts)

    def test_plan_rejects_reused_and_duplicate_ids(self):
        previous = read(ROOT / "stage4/protocol.json")
        for conflicting in (previous["variants"]["final"]["starts"][0],
                            previous["variants"]["stress"]["starts"][0], 20, 21):
            candidate = {"variants": {"final": {"starts": [20, 21]}, "stress": {"starts": [22, conflicting]}}}
            with self.subTest(conflicting=conflicting), patch.object(guard, "read", side_effect=[candidate, previous]):
                with self.assertRaises((AssertionError, ValueError)):
                    guard.plan()


if __name__ == "__main__":
    unittest.main()
