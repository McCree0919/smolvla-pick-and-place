"""LIBERO-Object subprocess bridge with optional camera-free training branches.

The default mode never exposes object labels or snapshots. Use training=True
and headless=True for collecting many branches from recorded prefix actions.
Lengths, rewards and states follow sim.multi_client's sparse interface.
"""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from sim.multi_client import Libero as Base, ROOT, _task_id, TASKS


class Libero(Base):
    def __init__(self, task=6, seed=1000, *, training=False, headless=False):
        self.task, self.seed = _task_id(task), int(seed)
        self.training, self.headless = bool(training), bool(headless)
        if headless and not training:
            raise ValueError("Headless workers are for training from recorded prefixes only")
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PYTHONFAULTHANDLER"] = "1"
        worker = Path(__file__).with_name("fast_sim_worker.py").resolve()
        argv = [str(ROOT / ".venv/Scripts/python.exe"), "-B", "-u", str(worker)]
        if training:
            argv.append("--training")
        if headless:
            argv.append("--headless")
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        cwd=ROOT, env=env)

    def _call(self, cmd, **kwargs):
        p = self.process
        request = dict(cmd=cmd, task=self.task, seed=self.seed, **kwargs)
        p.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise ChildProcessError(f"Worker closed its output pipe, exit code {p.poll()}")
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])
        if "result" in data:
            return data["result"]
        obs = dict(state=np.asarray(data.pop("state"), dtype=np.float32), task=data.pop("task"))
        if data.pop("images"):
            img = np.frombuffer(p.stdout.read(2*256*256*3), np.uint8).reshape(2,256,256,3).copy()
            obs.update(image=img[0], image2=img[1])
        return obs, data.pop("reward"), data.pop("done"), data

    def reset(self, init=0, task=None, seed=None, *, hard=False, images=None):
        if task is not None:
            self.task = _task_id(task)
        if seed is not None:
            self.seed = int(seed)
        render = not self.headless if images is None else bool(images)
        if render and self.headless:
            raise ValueError("Cannot render in headless training")
        obs = self._call("reset", init=int(init), hard=bool(hard), images=render)[0]
        if obs["task"] != TASKS[self.task]:
            raise RuntimeError("Unexpected LIBERO task")
        return obs

    def chunk(self, actions, sparse=True, *, images=None):
        actions = np.asarray(actions, np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError("Expected finite [N,7] actions")
        if not len(actions):
            return []
        render = not self.headless if images is None else bool(images)
        if render and self.headless:
            raise ValueError("Cannot render in headless training")
        if sparse:
            return [self._call("chunk", actions=actions.tolist(), images=render)]
        rows = []
        for a in actions:
            rows.append(self._call("chunk", actions=[a.tolist()], images=render))
            if rows[-1][2]:
                break
        return rows

    def observe(self):
        """Return state and camera frames of the latest sample, without advancing."""
        return self._call("observe", images=not self.headless)[0]

    def _require_training(self):
        if not self.training:
            raise RuntimeError("Branching and object labels require training=True")

    def labels(self):
        """Training labels only. Positions and displacements are in meters."""
        self._require_training()
        return self._call("labels")

    def save(self):
        """Store one branching point within this episode, replacing any prior point."""
        self._require_training()
        return self._call("save")

    def restore(self):
        """Return the saved observation after restoring the same branching point."""
        self._require_training()
        return self._call("restore")[0]

