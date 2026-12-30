"""In-memory regressions for motion options. No checkpoints, traces or simulator."""
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from stage5.control import Control
    from stage6.options import Controller, N, align


def pose(gap=.04):
    return np.array([.1, -.1, .2, 3.14, 0, 0, gap, -gap], np.float32)


def proposal(close=6):
    plan = np.zeros((50, 7), np.float32)
    plan[:, 6] = -1
    plan[close:, 6] = 1
    return plan


class Feed:
    """Replay causal observations. Enforce 50 per query and 280 per trial."""
    def __init__(self, start=40, gaps=(), initially=.04, closed=0, limit=280):
        self.start = start
        self.limit = min(start + 50, limit)
        self.history = [pose(initially) for _ in range(start + 1)]
        past = np.zeros((start, 7), np.float32)
        past[:, 6] = -1
        past[start - closed:, 6] = 1
        self.commands = list(past)
        self.gaps = iter(gaps)
        self.blocks = []
        self.events = []

    def now(self):
        return len(self.commands)

    def issue(self, actions):
        n = min(len(actions), self.limit - self.now())
        if n <= 0:
            raise AssertionError("continued after terminal signal")
        self.commands.extend(actions[:n])
        self.history.extend(pose(next(self.gaps, .02)) for _ in range(n))
        self.blocks.append(self.now())
        return self.now() == self.limit

    def array(self):
        return np.array(self.commands[self.start:])


@unittest.skipIf(np is None, "Motion options require NumPy")
class MotionOptions(unittest.TestCase):
    def test_zero_matches_proportional_across_controller_branches(self):
        goal = pose()[:3]
        for close, params in [
            (6, {}), (6, dict(gaps=[.04] * 20)), (6, dict(gaps=[.001] * 50)),
            (6, dict(start=10)), (20, {}), (6, dict(limit=47)),
            (6, dict(initially=.001, closed=8)), (6, dict(start=266)),
        ]:
            with self.subTest(close=close, params=params):
                old, new = Feed(**params), Feed(**params)
                servo = Control("servo", goal.copy(), None)
                zero = Controller(goal.copy(), lambda target, history: 0)
                original = servo.execute(proposal(close), old.history, old.commands, 0, old.issue)
                replay = zero.execute(proposal(close), new.history, new.commands, 0, new.issue)
                self.assertEqual((original, servo.used, servo.events, old.blocks),
                                 (replay, zero.used, zero.events, new.blocks))
                np.testing.assert_array_equal(old.array(), new.array())

    def test_retry_priority_then_choose_once(self):
        queries = []
        ctrl = Controller(pose()[:3], lambda target, h: queries.append(len(h) - 1) or 1)
        first = Feed(initially=.001, closed=8)
        self.assertTrue(ctrl.execute(proposal(), first.history, first.commands, 0, first.issue))
        self.assertEqual(queries, [])
        for t in (60, 90):
            feed = Feed(start=t)
            ctrl.execute(proposal(), feed.history, feed.commands, 1, feed.issue)
        self.assertEqual(queries, [60])
        self.assertEqual(ctrl.option, 1)

    def run_option(self, option, gaps, goal=None, start=40):
        feed = Feed(start=start, gaps=gaps)
        target = pose()[:3] if goal is None else goal.copy()
        original = target.copy()
        align(option, target, feed.history, feed.issue, feed.events, feed.now)
        np.testing.assert_array_equal(original, target)
        return feed

    def test_guard_uses_observed_prelift_gap_only(self):
        # 3 approach + 3 close + 6 settling. The half-gap changes on the
        # final observation before lift. No delay or success flag is supplied.
        prior = [.04] * 3 + [.025] * 8
        normal = self.run_option(1, prior + [.033])
        exposed = self.run_option(0, prior + [.035])
        guarded = self.run_option(1, prior + [.035] + [.030] * 7)
        self.assertNotIn(["settle", 52], normal.events)
        self.assertIn(["settle", 52], guarded.events)
        np.testing.assert_array_equal(normal.array(), exposed.array())
        np.testing.assert_array_equal(exposed.array()[:12], guarded.array()[:12])
        np.testing.assert_array_equal(guarded.array()[12:19, :6], 0.)
        np.testing.assert_array_equal(guarded.array()[19:], exposed.array()[12:])
        self.assertTrue(np.all(guarded.array()[12:, 6] == 1))
        self.assertTrue(np.all(guarded.array()[19:, 2] == np.float32(.55)))

    def test_lost_contact_suppresses_lift(self):
        feed = self.run_option(1, [.04] * 3 + [.025] * 8 + [.036] + [.001] * 7)
        self.assertEqual(feed.blocks[-1], 59)
        self.assertTrue(np.all(feed.array()[12:, 2] == 0))

    def test_all_options_respect_issue_stop_and_bounds(self):
        for option in range(N):
            for t in (40, 235, 263, 279):
                with self.subTest(option=option, start=t):
                    feed = self.run_option(option, [.04] * 50, np.array([2., -2., 1.]), start=t)
                    actions = feed.array()
                    self.assertEqual(len(actions), min(50, 280 - t))
                    self.assertEqual(actions.dtype, np.float32)
                    self.assertTrue(np.isfinite(actions).all())
                    self.assertLessEqual(np.abs(actions[:, :3]).max(), np.float32(.92))
                    self.assertTrue(np.all(actions[:, 3:6] == 0))
                    self.assertTrue(np.all(np.abs(actions[:, 6]) == 1))


if __name__ == "__main__":
    unittest.main()
