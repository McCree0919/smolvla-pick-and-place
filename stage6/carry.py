"""Optional post-transport candidate derived from historical Stage 5 servo traces.

The contact predictor and its causal inputs are independent of this heuristic.
If tested, keep it separate from the primary model comparison and report its
effects explicitly. The trigger can be audited with python -m stage6.carry.
"""
from pathlib import Path
import json

import numpy as np


# Rounded historical median EEF position at successful termination.
CENTER_XY = np.array([0., .25], dtype=np.float32)
WINDOW = 40


def stalled(history, commands, window=WINDOW):
    """Check only state[:t+1] and requested commands[:t] at a policy query."""
    if len(history) != len(commands) + 1:
        raise ValueError("State and requested command history are not aligned")
    if len(commands) < window:
        return False
    states = np.asarray(history[-(window + 1):])
    z = states[:, 2]
    half_gap = .5 * (states[:, 6] - states[:, 7])
    return bool(np.all((half_gap > .007) & (half_gap < .034))
                and np.min(z) > .20 and np.ptp(z) < .012
                and np.max(np.linalg.norm(states[:, :2] - CENTER_XY, axis=1)) < .10
                and np.mean(np.asarray(commands[-window:])[:, 2]) < -.22)


def recover(history, issue):
    """One 30-step maximum closed-grip maneuver. Call once per detected stall.

    The caller enforces the existing action budget. issue appends observed states
    to history and returns True upon termination or reaching the chunk limit.
    Stop if the hold is lost. Hand release and further descent back to the policy.
    """
    z0 = history[-1][2]
    clearance = min(.34, float(z0) + .075)
    for phase, repeats in (("lift", 4), ("center", 3), ("lower", 3)):
        for _ in range(repeats):
            s = history[-1]
            if not .007 < (s[6] - s[7]) * .5 < .034:
                return
            error = np.zeros(3, dtype=np.float32)
            if phase == "lift":
                if s[2] >= clearance - .010:
                    break
            else:
                error[:2] = CENTER_XY - s[:2]
                if phase == "center" and np.linalg.norm(error[:2]) < .012:
                    break
                if phase == "lower" and np.linalg.norm(error[:2]) > .025:
                    return
            error[2] = (.215 if phase == "lower" else clearance) - s[2]
            actions = np.zeros((3, 7), dtype=np.float32)
            actions[:, :3] = np.clip(error / .055, -.6, .6)
            actions[:, 6] = 1.
            if issue(actions):
                return
        if phase == "lift" and history[-1][2] < z0 + .025:
            return


def audit():
    """Count historical triggers. No simulator is loaded and no actions are run."""
    root = Path(__file__).resolve().parents[1]
    points = []
    sensitivity = {n: [] for n in (20, 30, 40, 50)}
    episodes = 0
    for split in ("final", "stress"):
        folder = root / "runs/stage5/confirm" / split
        for row in map(json.loads, (folder / "rollouts.jsonl").read_text(encoding="utf8").splitlines()):
            if row["arm"] != "servo":
                continue
            episodes += 1
            with np.load(folder / row["trace"], allow_pickle=False) as trace:
                states, commands, times = trace["state"], trace["requested"], trace["query_steps"]
            if row["success"]:
                points.append(states[-1, :3])
            for n, hits in sensitivity.items():
                for t in times:
                    if stalled(states[:t+1], commands[:t], n):
                        hits.append({**{k: row[k] for k in ("task", "init", "seed", "success")},
                                     "split": split, "step": int(t)})
                        break
    return dict(episodes=episodes, median_success_pose=np.median(points, axis=0).tolist(),
                first_stall_by_window=sensitivity)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
