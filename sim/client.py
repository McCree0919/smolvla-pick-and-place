"""Local subprocess bridge between the policy and a pinned Windows LIBERO environment."""
from pathlib import Path
import json
import subprocess
import os

import numpy as np

ROOT = Path(__file__).resolve().parent


class Libero:
    """Single hard-reset episode stream. Arrays follow LeRobot LIBERO conventions."""

    def __init__(self, task=6, seed=1000):
        self.task, self.seed = int(task), int(seed)
        env = dict(os.environ)
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONPYCACHEPREFIX', 'VIRTUAL_ENV'):
            env.pop(key, None)
        self.process = subprocess.Popen(
            [str(ROOT/'.venv/Scripts/python.exe'), '-u', str(ROOT/'worker.py')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT, env=env,
        )

    def _request(self, cmd, **args):
        p = self.process
        msg = {'cmd':cmd, 'task':self.task, 'seed': self.seed, **args}
        p.stdin.write(json.dumps(msg, allow_nan=False).encode() + b'\n')
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise ChildProcessError(f'Worker closed its output pipe, exit code {p.poll()}')
        meta = json.loads(line)
        if isinstance(meta,dict):
            raise RuntimeError(meta['error'])
        results = []
        size = 2*256*256*3
        for info in meta:
            img = np.frombuffer(p.stdout.read(size), dtype=np.uint8).reshape(2,256,256,3).copy()
            obs = {'image':img[0], 'image2':img[1], 'state':np.array(info.pop('state'), dtype=np.float32),
                   'task': info.pop('task')}
            results.append((obs, info.pop('reward'), info.pop('done'), info))
        return results

    def reset(self, init=0):
        return self._request('reset',init=int(init))[0][0]

    def chunk(self, actions):
        actions = np.asarray(actions,dtype=np.float32)
        if actions.ndim!=2 or actions.shape[1]!=7 or not np.isfinite(actions).all():
            raise ValueError('Expected a finite [N,7] array')
        return self._request('chunk',actions=actions.tolist())

    def step(self, action):
        return self.chunk([action])[0]

    def close(self):
        p = self.process
        if p.poll() is None:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=5)
        p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
