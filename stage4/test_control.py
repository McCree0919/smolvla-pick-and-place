"""CPU-only unit tests of control rules and action-conditioned dynamics."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from stage4 import control as c
from stage4 import world


def state(aperture=.005):
    return np.array([.01, -.15, .13, 3.14, 0, 0, aperture, -aperture], dtype=np.float32)


def forecast(s):
    # An uneventful forecast, without empty-grasp evidence.
    f = np.zeros((4, 6), np.float32)
    f[:, :3] = s[:3]
    f[:, 3] = .010
    return f


class TestController(unittest.TestCase):
    def setUp(self):
        self.s = state()
        self.actions = np.zeros((50, 7), np.float32)
        self.actions[:, 6] = 1
        self.f = forecast(self.s)

    def test_delay_across_chunks_once(self):
        requested = self.actions.copy()
        requested[:8, 6] = -1
        requested[24:29, 6] = -1
        requested[:, 1] = np.linspace(-1, 1, len(requested))
        original = requested.copy()
        delay = c.Delay(True)
        # First close at t=8. The 14-step interval [8,22) spans four calls.
        starts = [0, 5, 10, 15, 20, 25, 35, 50]
        result = np.concatenate([
            delay.apply(requested[i:j], i) for i, j in zip(starts, starts[1:])
        ])
        expected = original.copy()
        expected[8:22, 6] = -1
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(requested, original)
        self.assertEqual(delay.first, 8)
        np.testing.assert_array_equal(c.Delay(False).apply(requested, 0), original)

    def test_retry_budget_and_cutoffs(self):
        self.f[0, 4] = .5
        for arm in ("heuristic", "recovery", "full"):
            for retries, elapsed, closed, aperture, expected in (
                (0, 185, 8, .005, True),
                (1, 150, 15, .005, False),
                (0, 186, 8, .005, False),
                (0, 185, 7, .005, False),
                (0, 100, 8, .007, False),
            ):
                with self.subTest(arm=arm, retries=retries, elapsed=elapsed, closed=closed, aperture=aperture):
                    result = c.decide(arm, state(aperture), self.actions, self.f, closed, elapsed, retries)
                    self.assertEqual(result[1], expected)

    def test_forecast_gates_recovery(self):
        def decide(arm, f):
            return c.decide(arm, self.s, self.actions, f, closed_steps=10, elapsed=80, retries=0)

        self.assertEqual(decide("fixed10", None), (10, False))
        self.assertEqual(decide("fixed30", None), (30, False))
        self.assertEqual(decide("heuristic", None), (10, True))
        for arm in ("full", "recovery"):
            self.assertFalse(decide(arm, self.f)[1])
            for index, probability in ((0, .29), (1, .36)):
                risk = self.f.copy()
                risk[index, 4] = probability
                self.assertTrue(decide(arm, risk)[1])
            near_shut = self.f.copy()
            near_shut[0, 3] = .004
            self.assertTrue(decide(arm, near_shut)[1])
            near_shut[0, 2] = self.s[2] - .02
            self.assertFalse(decide(arm, near_shut)[1])
        self.f[3, 4] = .8
        self.f[0, 3] = .004
        self.assertEqual(decide("adaptive", self.f), (10, False))
        self.assertEqual(decide("recovery", self.f), (10, True))
        self.assertEqual(decide("full", self.f), (10, True))

    def test_only_stable_transport_can_extend_execution(self):
        for aperture, closed, first, expected in (
            (.005, 10, 1, 10),
            (.038, 10, 1, 10),
            (.010, 10, -1, 10),
            (.010, 5, 1, 10),
            (.010, 6, 1, 30),
        ):
            s = state(aperture)
            f = forecast(s)
            f[:, 3] = aperture
            self.actions[0, 6] = first
            for arm in ("adaptive", "full"):
                with self.subTest(arm=arm, aperture=aperture, closed=closed, first=first):
                    n, _ = c.decide(arm, s, self.actions, f, closed, 80, 0)
                    self.assertEqual(n, expected)

    def test_event_response(self):
        self.s = state(.010)
        self.assertEqual(c.H, world.HS)
        self.assertEqual(c.horizon(self.s, self.actions, self.f), 30)
        for index, (event, expected) in enumerate(zip((5, 10, 20, 30), (10, 10, 10, 20), strict=True)):
            for cause in ("gap", "empty", "descent"):
                f = self.f.copy()
                if cause == "gap":
                    f[index, 3] = c.gap(self.s) + .009
                elif cause == "empty":
                    f[index, 4] = .4
                else:
                    f[index, 2] -= .05
                    f[index, 5] = .95
                with self.subTest(event_step=event, cause=cause):
                    self.assertEqual(c.horizon(self.s, self.actions, f), expected)
        self.f[[1, 3], 4] = .5
        self.assertEqual(c.horizon(self.s, self.actions, self.f), 10)

    def test_drift_and_heuristic_switch(self):
        self.s = state(.010)
        self.f[-1, 5] = 1.2
        self.assertEqual(c.horizon(self.s, self.actions, self.f), 20)
        self.f[-1, 5] = 0
        self.f[-1, 0] += .2
        self.assertEqual(c.horizon(self.s, self.actions, self.f), 20)
        self.assertEqual(c.decide("heuristic", self.s, self.actions, None, 0, 10, 0), (20, False))
        self.actions[19, 6] = -1
        self.assertEqual(c.decide("heuristic", self.s, self.actions, None, 0, 10, 0), (10, False))

    def test_bounds_and_invalid_inputs(self):
        self.actions[0] = [-2, 3, -.25, .1, 0, 1, -.01]
        self.actions[1:3, 6] = [0, .01]
        result = c.bounded(self.actions)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[0], [-1, 1, -.25, .1, 0, 1, -1])
        np.testing.assert_array_equal(result[1:3, 6], [1, 1])
        self.assertEqual(self.actions[0, 0], -2)
        for invalid in (self.actions[:49], *(np.full((50, 7), x) for x in (np.nan, np.inf, -np.inf))):
            with self.assertRaises(ValueError):
                c.bounded(invalid)
        for invalid in (self.f[:3], np.full((4, 6), np.inf)):
            with self.assertRaises(ValueError):
                c.decide("full", self.s, self.actions, invalid, 0, 10, 0)

    def test_retreat_lift_then_return(self):
        home = self.s.copy()
        home[:3] += [.2, -.03, .1]
        before = home.copy()
        for index in range(4):
            commands = c.retreat(self.s, home, index)
            self.assertEqual(commands.shape, (3, 7))
            self.assertEqual(commands.dtype, np.float32)
            expected = [0, 0, .72] if index < 3 else [.72, -.03 / .085, .72]
            np.testing.assert_allclose(commands[:, :3], np.tile(expected, (3, 1)), atol=1e-6)
            np.testing.assert_array_equal(commands[:, 3:6], 0)
            np.testing.assert_array_equal(commands[:, 6], -1)
        np.testing.assert_array_equal(home, before)
        home[2] = self.s[2] - .04
        for index in range(3):
            lift = c.retreat(self.s, home, index)
            np.testing.assert_array_equal(lift[:, :2], 0)
            self.assertTrue(np.all(lift[:, 2] >= 0))


class TestDynamics(unittest.TestCase):
    @torch.inference_mode()
    def test_empty_label_uses_only_prior_commands_and_resets_on_boundary(self):
        length = world.K + 4
        n = 2 * length
        inputs = {
            "episode": torch.arange(2, device="cpu").repeat_interleave(length),
            "task": torch.zeros(n, device="cpu", dtype=torch.long),
            "state": torch.tensor(state(), device="cpu").repeat(n, 1),
            "action": torch.ones(n, 7, device="cpu"),
            "rgb": torch.zeros(n, 1536, device="cpu"),
        }
        # Seven closes, then open at t=7. State[7] precedes that open command.
        inputs["action"][7, 6] = -1
        inputs["state"][16, 6:] = torch.tensor([.01, -.01], device="cpu")
        # pack allocates helpers on CUDA in the training source. Keep its math
        # intact while redirecting only those two tensor constructors to CPU.
        def on_cpu(factory):
            def create(*args, **kwargs):
                kwargs["device"] = "cpu"
                return factory(*args, **kwargs)
            return create

        with torch.random.fork_rng(devices=[]):
            model = world.Dynamics().cpu()
        with (patch.object(torch, "arange", on_cpu(torch.arange)),
              patch.object(torch, "ones", on_cpu(torch.ones))):
            packed = world.pack(model, inputs)
        empty = packed["empty"].tolist()
        self.assertEqual(empty[:8], [0] * 7 + [1])
        self.assertEqual(empty[8:17], [0] * 7 + [1, 0])
        self.assertEqual(empty[length:length + 8], [0] * 7 + [1])
        self.assertEqual(packed["ids"].tolist(), [0, 1, 2, 3, length, length + 1, length + 2, length + 3])

    @torch.inference_mode()
    def test_causality_for_each_horizon(self):
        # The CPU RNG is scoped to this test, without initializing a CUDA context.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1729)
            model = world.Dynamics().cpu().eval()
            h = torch.tensor(world.HS, device="cpu")
            n = len(h)
            z = torch.randn(n, world.Z, device="cpu")
            s = torch.tensor(state(), device="cpu").expand(n, -1)
            task = torch.eye(10, device="cpu")[:n]
            actions = torch.rand(n, world.K, 7, device="cpu") - .5
            after = actions.clone()
            before = actions.clone()
            for i, horizon in enumerate(world.HS):
                after[i, horizon:] = 1
                before[i, horizon - 1] = -1
            reference = model(z, s, task, actions, h)
            changed_tail = model(z, s, task, after, h)
            changed_last_visible = model(z, s, task, before, h)
            for name, expected, observed in zip(("latent", "pose", "logit"), reference, changed_tail, strict=True):
                with self.subTest(output=name):
                    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            # A model ignoring all controls would also pass the tail test.
            for i, horizon in enumerate(world.HS):
                with self.subTest(last_visible_step=horizon):
                    self.assertFalse(torch.equal(reference[0][i], changed_last_visible[0][i]))


if __name__ == "__main__":
    unittest.main()
