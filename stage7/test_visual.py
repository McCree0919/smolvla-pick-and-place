"""CPU-only detector checks. The optional benchmark uses train RGB exclusively."""
import json
import sys
import unittest

import cv2
import numpy as np

from stage5.target import Target, episodes
from stage7.visual import FIELDS, RADIUS, measure


def _project_delta(center, delta):
    # Forward-project a displaced point at the *demonstrated grasp height*.
    # This is an approximate reference for a moving image patch, independent
    # of the estimator's inverse projection from patch center and reference x.
    x, y, z = center
    def pixel(x, y):
        a, b = .848765, .528771
        u, v = .896577 - x, .65 - z
        return (128. / np.tan(np.pi/8.)) * np.array([-y, -b*u+a*v]) / (a*u + b*v)
    return pixel(x + delta[0], y + delta[1]) - pixel(x, y)


def _translate(image, du, dv):
    return cv2.warpAffine(image, np.float32([[1, 0, du], [0, 1, dv]]), (256, 256),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def benchmark():
    """Report change in estimated position against artificial translations."""
    model = Target()
    rng = np.random.default_rng(4177)
    rows = []
    ids = set()
    for task in range(10):
        for image, _, episode in episodes(task, "train"):
            if episode not in model.train_ids or episode in ids:
                raise ValueError("unexpected or repeated training episode")
            ids.add(episode)
            base = model(image, task)
            pos = base[:2] + measure(image, task, base)[:2]
            for _ in range(12):
                theta = rng.uniform(0., 2.*np.pi)
                delta = .032*np.sqrt(rng.uniform())*np.array([np.sin(theta), np.cos(theta)])
                moved = _translate(image, *_project_delta(model.center[task], delta))
                goal = model(moved, task)
                m = measure(moved, task, goal)
                old_err = goal[:2] - base[:2] - delta
                new_err = goal[:2] + m[:2] - pos - delta
                rows.append([np.linalg.norm(old_err)*1000., np.linalg.norm(new_err)*1000., m[-1]])
    if ids != model.train_ids:
        raise ValueError("missing training episodes")
    old, new, accepted = np.asarray(rows).T
    def errors(x):
        return dict(mean=float(x.mean()), median=float(np.median(x)),
                    p95=float(np.quantile(x, .95)), maximum=float(x.max()))
    return dict(train_images=len(ids), synthetic_translations=len(old),
                accepted=int(accepted.sum()), stage5_change_error_mm=errors(old),
                corrected_change_error_mm=errors(new))


class TestVisual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = Target()
        cls.im = next(episodes(2, "train"))[0]

    def test_contract_and_rejection(self):
        for task in range(10):
            blank = np.full((256, 256, 3), 125, np.uint8)
            out = measure(blank, task, self.target(blank, task))
            self.assertEqual(out.shape, (8,))
            self.assertEqual(len(set(FIELDS)), len(out))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertEqual(out[-1], 0.)
            np.testing.assert_array_equal(out[:2], [0., 0.])
        for task in (-1, 10, 2.1, True):
            with self.assertRaises(ValueError):
                measure(self.im, task, np.zeros(3))
        for bad in (self.im[..., 0], self.im.astype(np.float32)):
            with self.assertRaises(ValueError):
                measure(bad, 2, np.zeros(3))
        for bad in (np.zeros(2), [0, 0, np.nan]):
            with self.assertRaises(ValueError):
                measure(self.im, 2, bad)

    def test_large_and_subpixel_displacements(self):
        im, task = self.im, 2
        g0 = self.target(im, task)
        p0 = g0[:2] + measure(im, task, g0)[:2]
        for delta in ([.010, .028], [-.021, -.023], [.0018, -.0014]):
            pixels = _project_delta(self.target.center[task], delta)
            shifted = _translate(im, *pixels)
            goal = self.target(shifted, task)
            m = measure(shifted, task, goal)
            self.assertEqual(m[-1], 1.)
            np.testing.assert_allclose(goal[:2]+m[:2]-p0, delta, atol=.0016)
            np.testing.assert_array_equal(m, measure(shifted, task, goal))

    def test_scale_and_conflicting_matches(self):
        task = 2
        x, y, w, h = self.target.boxes[task]
        for scale in (.88, 1.12):
            matrix = cv2.getRotationMatrix2D((x-.5, y-.5), 0., scale)
            im = cv2.warpAffine(self.im, matrix, (256, 256))
            out = measure(im, task, self.target(im, task))
            self.assertEqual(out[-1], 1.)
            self.assertAlmostEqual(out[5], scale-1., places=5)
        im = np.full_like(self.im, 130)
        for off in (-12, 12):
            im[y-h:y+h, x-w+off:x+w+off] = self.im[y-h:y+h, x-w:x+w]
        for scene in (im, _translate(self.im, RADIUS, 0)):
            out = measure(scene, task, self.target(scene, task))
            self.assertGreater(out[2], .9)
            self.assertEqual(out[-1], 0.)
            np.testing.assert_array_equal(out[:2], [0., 0.])


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        print(json.dumps(benchmark(), indent=2))
    else:
        unittest.main()
