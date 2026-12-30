"""CPU-only checks for the first-camera EEF target estimator."""
import hashlib
import json
import unittest

import numpy as np

from stage5.target import MODEL, Target, centers, episodes, evaluate, locate, patch


class TargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Target()

    def test_prediction_contract_and_train_only_centers(self):
        observed = set()
        labels = []
        for task in range(10):
            episode_labels = []
            for image, truth, idx in episodes(task, "train"):
                estimate = self.model(image, task)
                self.assertEqual(estimate.dtype, np.float32)
                self.assertEqual(estimate.shape, (3,))
                self.assertTrue(np.isfinite(estimate).all())
                self.assertLessEqual(np.abs(estimate - self.model.center[task]).max(), .012001)
                self.assertAlmostEqual(float(estimate[2]), float(self.model.center[task, 2]), places=6)
                observed.add(idx)
                episode_labels.append(truth)
            labels.append(episode_labels)
        self.assertEqual(observed, self.model.train_ids)
        np.testing.assert_allclose(np.mean(labels, axis=1), self.model.prior)
        np.testing.assert_allclose(centers(np.asarray(labels)), self.model.center)

    def test_sensor_failure_uses_task_prior(self):
        blank = np.zeros((256,256,3), np.uint8)
        for task in range(10):
            np.testing.assert_allclose(self.model(blank, task), self.model.center[task], atol=1e-7)
        with self.assertRaises(ValueError):
            self.model(blank, -1)
        with self.assertRaises(ValueError):
            self.model(blank.astype(np.float32), 0)

    def test_pixel_translation_and_metric_sign(self):
        image = next(episodes(2, "train"))[0]
        shifted = np.roll(image, (1, 2), axis=(0, 1))
        def point(rgb):
            return locate(patch(rgb, self.model.boxes[2]), self.model.templates[2])
        np.testing.assert_allclose(point(shifted) - point(image), [2, 1], atol=.03)
        delta = self.model(shifted, 2) - self.model(image, 2)
        self.assertGreater(delta[0], 0)
        self.assertLess(delta[1], 0)
        self.assertEqual(delta[2], 0)

    def test_report_matches_frozen_parameters(self):
        saved = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(saved["model_sha256"], hashlib.sha256(MODEL.read_bytes()).hexdigest())
        self.assertFalse(self.model.train_ids.intersection(saved["val_episodes"]))
        computed = evaluate()
        self.assertEqual(computed["val_episodes"], saved["val_episodes"])
        for method, group in computed["overall"].items():
            for key, value in group.items():
                np.testing.assert_allclose(value, saved["overall"][method][key], atol=.01)


if __name__ == "__main__":
    unittest.main()
