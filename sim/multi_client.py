"""Multi-task LIBERO-Object subprocess bridge. Requires only NumPy in the policy process."""
import os
from pathlib import Path
import subprocess

import numpy as np

if __package__:
    from .client import Libero as BaseLibero
else:
    from client import Libero as BaseLibero

ROOT = Path(__file__).resolve().parent
OBJECTS = (
    "alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
    "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice",
)
TASKS = tuple(f"pick up the {name} and place it in the basket" for name in OBJECTS)


def _task_id(task):
    i = int(task)
    if not 0 <= i < len(TASKS):
        raise ValueError(f"LIBERO-Object task {i} is out of range")
    return i


class Libero(BaseLibero):
    """One live scene per worker. Change tasks at episode boundaries with reset()."""

    def __init__(self, task=6, seed=1000):
        self.task, self.seed = _task_id(task), int(seed)
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PYTHONFAULTHANDLER"] = "1"
        self.process = subprocess.Popen(
            [str(ROOT / ".venv/Scripts/python.exe"), "-B", "-u", str(ROOT / "multi_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT, env=env,
        )

    def reset(self, init=0, task=None, seed=None, *, hard=False):
        """Restore a fixed start. Set hard=True for reference comparisons."""
        if task is not None:
            self.task = _task_id(task)
        if seed is not None:
            self.seed = int(seed)
        obs = self._request("reset", init=int(init), hard=bool(hard))[0][0]
        if obs["task"] != TASKS[self.task]:
            raise RuntimeError(f"Wrong task returned by LIBERO: {obs['task']!r}")
        return obs

    def chunk(self, actions, sparse=False):
        """Execute until the chunk ends or the episode stops. Sparse returns [last_row].

        info["step"] is the cumulative episode step, including the last executed action.
        Subtract the previous step to obtain the count executed in a sparse call.
        """
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError("Expected a finite [N,7] action array")
        if not len(actions):
            return []
        return self._request("chunk", actions=actions.tolist(), sparse=bool(sparse))
