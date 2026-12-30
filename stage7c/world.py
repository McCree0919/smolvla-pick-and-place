"""Shrink noisy action estimates toward action means; retain conditional vertical offsets."""
import numpy as np

from stage4.common import ROOT
from stage7.world import World as RawWorld, forward, inputs

BASE = ROOT / "runs/stage7c"


def calibrate(y, prior, x, weight):
    if not 0 <= weight <= 1 or not np.isfinite(y).all():
        raise ValueError("Invalid mixture or forecasts")
    # All channels except the vertical relative position are regularized.
    # Height of the grasped centre below the hand is strongly object dependent.
    z = (1 - weight) * prior + weight * y
    z[..., 2] = y[..., 2]
    # Same Cartesian candidate under a zero image shift must have one forecast.
    # The centre of the corrected menu is the canonical representative.
    if np.array_equal(x[0], x[1]):
        z[:, 0] = z[:, 1]
    return z.astype(np.float32, copy=False)


class World(RawWorld):
    def __init__(self, path=BASE / "model.npz"):
        super().__init__(path)
        self.weight = float(self.w["weight"])
        if not 0 < self.weight <= 1:
            raise ValueError("Expected a conditional predictor")

    def predict(self, target, visual, history):
        x = inputs(target, visual, history)
        return calibrate(forward(self.w, x), self.prior, x, self.weight)
