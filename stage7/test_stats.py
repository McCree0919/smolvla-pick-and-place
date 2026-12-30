"""Synthetic-only checks, no experiment data or policies."""
from itertools import product
import json
import math
import unittest

import numpy as np

from stage5.stats import task_interval
from stage7.stats import contrast


def brute_tail(deltas):
    # Enumerate actual joint arm swaps, including ties and outcome cancellations.
    observed = sum(deltas)
    count = sum(sum(s * d for s, d in zip(signs, deltas)) >= observed
                for signs in product((-1, 1), repeat=len(deltas)))
    return count / (2 ** len(deltas))


class ContrastTests(unittest.TestCase):
    def test_within_start_cancellation_and_even_odd(self):
        a = np.zeros((10, 3, 2, 2), bool)
        b = a.copy()
        a[0, 0] = True                 # +4 at one physical start
        b[0, 1, 0, :] = True          # -2
        a[1, 1, 1, 1] = True          # +1
        a[2, 2, 0, 0] = True          # +1 and -1 within the same start
        b[2, 2, 1, 1] = True
        a[3, 0, 1, 0] = b[3, 0, 1, 0] = True
        r = contrast(a, b)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertEqual((r["n"], r["success"], r["base_success"]), (120, 7, 4))
        self.assertEqual((r["wins"], r["losses"], r["net"]), (6, 3, 3))
        self.assertEqual(r["seed_net"], [1, 2])
        self.assertEqual(r["condition_net"], [2, 1])
        self.assertEqual(r["block_net"], [4, -1])
        self.assertEqual(r["task_net"], [2, 1] + [0]*8)
        self.assertEqual(r["pp"], 2.5)
        self.assertEqual(r["ci95_pp"], task_interval(r["task_net"], 120))
        self.assertEqual(r["p_greater"], brute_tail([4, -2, 1, 0]))
        self.assertEqual(r["p_task"], brute_tail([2, 1]))
        swap = contrast(b, a)
        self.assertEqual(swap["p_greater"], brute_tail([-4, 2, -1, 0]))
        self.assertEqual(swap["p_task"], 1.)

    def test_ties_and_mixed_equal_sums(self):
        a = np.ones((10, 2, 2, 1), bool)
        r = contrast(a, a.copy())
        self.assertEqual(r["ci95_pp"], [0., 0.])
        self.assertEqual((r["p_greater"], r["p_task"]), (1., 1.))
        b = a.copy()
        a[4, 0, 0, 0] = b[4, 1, 1, 0] = False
        r = contrast(a, b)
        self.assertEqual((r["p_greater"], r["p_task"]), (.75, 1.))
        self.assertEqual(r["condition_net"], [0])

    def test_identical_replicates_count_one_cluster(self):
        for k in (1, 2):
            a = np.ones((10, 3, 2, k), bool)
            b = np.zeros_like(a)
            r = contrast(a, b)
            self.assertEqual((r["p_greater"], r["p_task"]), (2.**-30, 2.**-10))
            self.assertEqual(r["ci95_pp"], [100., 100.])
            self.assertEqual(r["seed_net"], [30*k]*2)
            self.assertEqual(r["block_net"], [40*k, 20*k])
            self.assertEqual(contrast(b, a)["ci95_pp"], [-100., -100.])

    def test_enumerated_weighted_signs(self):
        for values in ((3, -2, 1, 4, -3, 0, 1, -2), (-4, -2, -1, 3, 1),
                       (-4, 3, 1), (0,), (1, 1, 1), (-1, -1)):
            delta = np.zeros((10, 2, 2, 2), dtype=np.int8)
            for i, v in enumerate(values):
                delta[i//2, i%2].flat[:abs(v)] = np.sign(v)
            r = contrast(delta > 0, delta < 0)
            self.assertEqual(r["p_greater"], brute_tail(values))
            self.assertEqual(r["p_task"], brute_tail(r["task_net"]))
            self.assertEqual(r["ci95_pp"], task_interval(r["task_net"], delta.size))

    def test_large_integer_counts(self):
        a = np.ones((10, 40, 2, 2), bool)
        b = np.zeros_like(a)
        a[:, :18] = False
        b[:, :18] = True
        expected = sum(math.comb(400, k) for k in range(181)) / 2**400
        r = contrast(a, b)
        self.assertEqual(r["p_greater"], expected)
        self.assertEqual(r["p_task"], 2.**-10)

    def test_invalid_input(self):
        a = np.ones((10, 3, 2, 1), bool)
        for bad in [a.astype(int), a.astype(float)*np.nan, a.astype(object),
                    np.ma.masked_array(a, mask=True), a[0], a[:9], a[:, :0],
                    a[:, :, :1], a.tolist(), np.repeat(a, 3, axis=3)]:
            with self.assertRaises(ValueError):
                contrast(bad, bad)
        for other in (a[:, :2], np.repeat(a, 2, axis=3)):
            with self.assertRaises(ValueError):
                contrast(a, other)


if __name__ == "__main__":
    unittest.main()
