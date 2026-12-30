"""Training-only perturbation simulations, kept separate from all evaluation sets.

For each task run training demonstrations 5, 6, and 7 on fixed starts 4, 5, and 6.
Change one translation channel over ten pre-grasp commands, preserve all executed
actions and retain observed successes even in the directory named "misses".
"""
import argparse
import time

import numpy as np

from replay_multi import ROOT, SEED, TASKS, Libero, write_episode

OUT = ROOT / "runs/stage4/misses"
PERTURB = ((0, 0.5), (0, -0.5), (1, 0.5))


def perturb(actions, index):
    commands = np.array(actions, dtype=np.float32, copy=True)
    gripper = commands[:, 6]
    close = 1 + int(np.flatnonzero((gripper[:-1] < 0) & (gripper[1:] > 0))[0])
    if close < 16:
        raise ValueError("Not enough commands before the first grasp")
    axis, delta = PERTURB[index]
    # Inclusive offsets [-16, -7] from the first closed-gripper command.
    portion = slice(close - 16, close - 6)
    commands[portion, axis] = np.clip(commands[portion, axis] + delta, -1, 1)
    return commands, close


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, nargs="+", choices=range(len(TASKS)),
                        default=list(range(len(TASKS))), help="Subset of tasks for a short batch")
    parser.add_argument("--check", action="store_true", help="Also check hard/soft and dense/sparse parity")
    args = parser.parse_args()
    tasks = args.tasks
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    steps = successes = total = 0
    print("Training-only perturbed replay on fixed starts 4..6. All outcomes retained.", flush=True)
    with Libero(task=0, seed=SEED) as env:
        for task in tasks:
            instruction = TASKS[task]
            with np.load(ROOT / f"data/multi/t{task}_train.npz") as data:
                assert data["instruction"].item() == instruction
                offsets = np.flatnonzero(data["frame_index"] == 0)
                episodes = data["episode_index"]
                actions = data["action"]
            if args.check:
                from check_multi import verify
                verify(env, task, 0, actions[:15], seed=SEED)
            for i, (axis, delta) in enumerate(PERTURB):
                init = 4+i
                a, b = offsets[init:init+2]
                episode = int(episodes[a])
                assert np.all(episodes[a:b] == episode)
                commands, close = perturb(actions[a:b], i)
                path = OUT / f"t{task}_{i}.npz"
                if not path.exists():
                    write_episode(env, task, init, commands, path)
                with np.load(path) as archive:
                    assert int(archive["task"]) == task and int(archive["init"]) == init
                    assert int(archive["seed"]) == SEED
                    n = len(archive["action"])
                    assert n > 0 and np.array_equal(archive["action"], commands[:n])
                    assert archive["state"].shape == (n+1, 8)
                    success = bool(archive["success"])
                total += 1
                steps += n
                successes += int(success)
                print(f"{total}/{3 * len(tasks)} {path.name} episode={episode} init={init} close={close} "
                      f"steps={n} axis={axis} delta={delta} success={success} positives={successes} "
                      f"negatives={total-successes} elapsed={time.perf_counter()-start:.2f}s", flush=True)
    print(f"episodes={total} positives={successes} negatives={total-successes} "
          f"transitions={steps} elapsed={time.perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
