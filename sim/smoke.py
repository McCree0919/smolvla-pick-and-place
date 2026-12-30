"""Check actual simulator observations and optional demonstration replay."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from client import Libero, ROOT


def check_reset(env):
    obs = env.reset(init=0)
    assert obs["task"] == "pick up the butter and place it in the basket"
    assert obs["state"].shape == (8,) and np.isfinite(obs["state"]).all()
    for k in ("image", "image2"):
        assert obs[k].shape == (256, 256, 3) and obs[k].dtype == np.uint8 and obs[k].std() > 1
    Image.fromarray(np.hstack([obs["image"], obs["image2"]])).save(ROOT / "cache/reset.png")
    motion = [0, 0, 0, 0, 0, 0, 1]
    rows = env.chunk([motion] * 10)
    assert len(rows) == 10
    end, reward, done, info = rows[-1]
    assert not done and not reward and info["step"] == 10
    assert abs(end["state"][6]) < abs(obs["state"][6])
    _, _, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
    assert not done and info["step"] == 11
    print("Reset 0, two RGB cameras, 8-D state, 7-D actions, +1 closes gripper. OK")


def replay(env):
    # A simulator integration check. This deliberately replays training actions
    # at hand-picked, similar layouts. It does not measure policy performance.
    with np.load(ROOT.parent / "data/train.npz") as data:
        actions = data["action"][data["episode_index"] == 1012]
    if not len(actions):
        raise ValueError("Missing episode 1012 in data/train.npz")
    env.reset(init=31)
    for i in range(0, len(actions), 10):
        rows = env.chunk(actions[i:i+10])
        _, reward, done, info = rows[-1]
        if done:
            break
    print("Positive control only. Training demo 1012 at init 31", info, "reward", reward)
    assert done and info["is_success"] and not info["truncated"]


def timeout(env):
    env.reset(init=1)
    neutral = [0, 0, 0, 0, 0, 0, -1]
    for _ in range(28):
        _, _, done, info = env.chunk([neutral] * 10)[-1]
    print("Negative control. Stationary gripper", info)
    assert done and info["truncated"] and not info["is_success"] and info["step"] == 280


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Replay a training example after dataset preparation")
    parser.add_argument("--timeout", action="store_true", help="Check full 280-step timeout")
    args = parser.parse_args()
    with Libero() as simulator:
        check_reset(simulator)
        if args.demo:
            replay(simulator)
        if args.timeout:
            timeout(simulator)
