"""Check LIBERO-Object camera/state hashes across all tasks and both transport modes."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from multi_client import Libero, TASKS


def fingerprint(obs):
    digest = hashlib.sha256()
    for key in ("image", "image2", "state"):
        digest.update(obs[key].tobytes())
    return digest.hexdigest()


def replay(env, commands, sparse, width=15):
    start = time.perf_counter()
    steps = 0
    result = []
    for offset in range(0, len(commands), width):
        actions = commands[offset:offset + width]
        rows = env.chunk(actions, sparse=sparse)
        obs, reward, done, info = rows[-1]
        n = info["step"] - steps
        assert 0 < n <= len(actions) and (done or n == len(actions))
        assert len(rows) == (1 if sparse else n)
        steps = info["step"]
        if sparse:
            states = np.asarray(info.pop("state_history"), dtype=np.float32)
            rewards = np.asarray(info.pop("reward_history"), dtype=np.float64)
        else:
            states = np.stack([row[0]["state"] for row in rows])
            rewards = np.array([row[1] for row in rows], dtype=np.float64)
        assert states.shape == (n, 8) and rewards.shape == (n,)
        assert np.array_equal(states[-1], obs["state"]) and rewards[-1] == reward
        result.append((fingerprint(obs), states.tobytes(), rewards.tobytes(), done, info))
        if done:
            break
    return result, time.perf_counter() - start


def verify(env, task, init, commands, seed):
    # Start with soft reset on a freshly constructed env after a task change.
    soft = env.reset(init, task=task, seed=seed)
    assert soft["task"] == TASKS[task]
    first = fingerprint(soft)
    hard = env.reset(init, hard=True)
    assert fingerprint(hard) == first, f"First soft reset mismatch on task {task}"
    dense, dense_time = replay(env, commands, False)
    tick = time.perf_counter()
    repeat = env.reset(init)
    soft_time = time.perf_counter() - tick
    assert fingerprint(repeat) == first, f"Repeat reset mismatch on task {task}"
    sparse, sparse_time = replay(env, commands, True)
    assert dense == sparse, f"Sparse output differs from dense on task {task}"
    assert len(dense) > 0
    last = dense[-1][-1]
    print(f"{task} {init} {first} {dense[-1][0]} {soft_time:.4f} {dense_time:.4f} "
          f"{sparse_time:.4f} {last['step']} {last['is_success']} {soft['task']}", flush=True)
    return last


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Also check early success on training replay")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(len(TASKS))))
    args = parser.parse_args()
    rng = np.random.default_rng(2026)
    actions = rng.uniform(-0.3, 0.3, (15, 7))
    actions[:, 6] = 1.0
    print("task init reset_sha256 last_sha256 soft_reset_s dense_s sparse_s steps success instruction")
    with Libero() as env:
        for task_id in args.tasks:
            info = verify(env, task_id, 0, actions, seed=1000 + task_id)
            assert info["step"] == len(actions) and not info["truncated"]
        if args.demo:
            with np.load(Path(__file__).resolve().parents[1] / "data/train.npz") as data:
                demo = data["action"][data["episode_index"] == 1012]
            info = verify(env, 6, 31, demo, seed=1000)
            assert info["step"] < len(demo) and info["is_success"]
    print("All checks passed.")
