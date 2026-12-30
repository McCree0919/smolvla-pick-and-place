"""Replay the first four training trajectories per task on fixed starts 0..3."""
from pathlib import Path
import time

import numpy as np

from multi_client import Libero, TASKS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/stage4/replay"
SEED = 123


def write_episode(env, task, init, actions, path):
    first = env.reset(init, task=task, seed=SEED)
    limit = min(280, len(actions))
    cameras = [np.empty((limit + 1, 256, 256, 3), np.uint8) for _ in range(2)]
    state = np.empty((limit + 1, 8), np.float32)
    reward = np.empty(limit, np.float32)
    done = np.empty(limit, np.bool_)
    cameras[0][0], cameras[1][0], state[0] = first["image"], first["image2"], first["state"]
    t = 0
    info = None
    while t < limit:
        for obs, r, stop, info in env.chunk(actions[t:min(t + 16, limit)]):
            reward[t], done[t] = r, stop
            t += 1
            assert info["step"] == t
            cameras[0][t], cameras[1][t], state[t] = obs["image"], obs["image2"], obs["state"]
        if done[t - 1]:
            break
    if t == 0 or info is None:
        raise RuntimeError(f"No frames for {task=} {init=}")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, camera1=cameras[0][:t+1], camera2=cameras[1][:t+1],
                 state=state[:t+1], action=actions[:t], reward=reward[:t], done=done[:t],
                 success=bool(info["is_success"]), task=task, init=init, seed=SEED)
    temp.replace(path)


def main():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    positives = total = steps = 0
    with Libero(task=0, seed=SEED) as env:
        for task, instruction in enumerate(TASKS):
            with np.load(ROOT / f"data/multi/t{task}_train.npz") as data:
                assert data["instruction"].item() == instruction
                starts = np.flatnonzero(data["frame_index"] == 0)
                episodes = data["episode_index"]
                commands = data["action"].astype(np.float32, copy=False)
            assert len(starts) >= 4
            for init, offset in enumerate(starts[:4]):
                end = starts[init+1] if init+1 < len(starts) else len(commands)
                episode = int(episodes[offset])
                assert np.all(episodes[offset:end] == episode)
                path = OUT / f"t{task}_{init}.npz"
                actions = commands[offset:end]
                if not path.is_file():
                    write_episode(env, task, init, actions, path)
                with np.load(path) as archive:
                    assert int(archive["task"]) == task and int(archive["init"]) == init
                    assert int(archive["seed"]) == SEED
                    n = len(archive["action"])
                    assert n > 0 and np.array_equal(archive["action"], actions[:n])
                    assert archive["state"].shape == (n+1, 8)
                    success = bool(archive["success"])
                steps += n
                total += 1
                positives += int(success)
                print(f"{total}/40 {path.name} episode={episode} steps={n} success={success}"
                      f" positives={positives} negatives={total-positives}"
                      f" elapsed={time.perf_counter()-start:.2f}s", flush=True)
    print(f"episodes={total} positives={positives} negatives={total-positives} "
          f"transitions={steps} elapsed={time.perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
