"""Native Windows LIBERO-Object simulator. JSON requests and RGB replies on private pipes."""
from pathlib import Path
import json
import os
import sys
import traceback
ROOT = Path(__file__).resolve().parent
os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'cache')
os.environ['NUMBA_CACHE_DIR'] = str(ROOT/'cache'/'numba')
os.environ['MPLCONFIGDIR'] = str(ROOT/'cache'/'mpl')
os.environ['MUJOCO_GL'] = 'glfw'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

if __name__=='__main__':
    binary_stdout = sys.stdout.buffer
    kept_stdout = sys.stdout
    sys.stdout = sys.stderr

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.errors import RandomizationError


class Scene:
    def __init__(self, task, seed):
        suite = benchmark.get_benchmark_dict()['libero_object']()
        selected = suite.get_task(task)
        self.instruction = selected.language
        self.seed = seed
        self.starts = suite.get_task_init_states(task)
        path = Path(get_libero_path('bddl_files')) / selected.problem_folder / selected.bddl_file
        self.env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256,
                                       camera_widths=256, control_freq=20, hard_reset=True)
        self.finished = True

    def reset(self, init):
        if not 0 <= init < len(self.starts):
            raise ValueError(f'Initial state {init} outside range')
        self.env.seed(self.seed)
        # hf-libero 0.1.6 swallows all exceptions in its wrapper reset.
        # Retry only randomized placement failures, with a finite bound.
        for attempt in range(10):
            try:
                self.env.env.reset()
                break
            except RandomizationError:
                if attempt == 9:
                    raise
        raw = self.env.set_init_state(self.starts[init])
        for _ in range(10):
            raw, *_ = self.env.step([0.,0.,0.,0.,0.,0.,-1.])
        for robot in self.env.robots:
            robot.controller.use_delta = True
        self.steps = 0
        self.finished = False
        return self._pack(raw,0,False)

    def _pack(self, raw, reward, success):
        q = np.asarray(raw['robot0_eef_quat'],dtype=np.float32)
        w = np.clip(q[3], -1.,1.)
        sine = np.sqrt(max(1-w*w,0.))
        angle = q[:3] * (2*np.arccos(w)/sine if sine>1e-10 else 0.)
        state = np.concatenate([raw['robot0_eef_pos'], angle, raw['robot0_gripper_qpos']]).astype(np.float32)
        frame = np.stack([raw[k][::-1,::-1] for k in ['agentview_image','robot0_eye_in_hand_image']])
        if frame.dtype!=np.uint8 or frame.shape !=(2,256,256,3) or state.shape!=(8,):
            raise ValueError('LIBERO observation shape mismatch')
        meta = dict(state=state.tolist(),task=self.instruction, step=self.steps, reward=float(reward),
                    done=self.finished, is_success=bool(success), truncated=bool(self.steps>=280 and not success))
        return meta, frame.tobytes()

    def chunk(self, actions):
        if self.finished:
            raise RuntimeError('Call reset before stepping a new episode')
        frames = []
        for a in np.asarray(actions,dtype=np.float32):
            if a.shape!=(7,) or not np.all(np.isfinite(a)):
                raise ValueError('Expected 7 finite action values')
            raw, reward, done, _ = self.env.step(a)
            self.steps += 1
            success = self.env.check_success()
            self.finished = bool(done or success or self.steps>=280)
            frames.append(self._pack(raw,reward,success))
            if self.finished:
                break
        return frames


def serve():
    out = binary_stdout
    # Library printouts must not corrupt the RGB transport.
    sys.stdout = sys.stderr
    scene = None
    try:
        for line in sys.stdin.buffer:
            req = json.loads(line)
            if req['cmd']=='close':
                break
            if scene is None:
                scene = Scene(req['task'], req['seed'])
            rows = [scene.reset(req['init'])] if req['cmd']=='reset' else scene.chunk(req['actions'])
            out.write(json.dumps([m for m,_ in rows],allow_nan=False).encode()+b'\n')
            for _, raw in rows:
                out.write(raw)
            out.flush()
    except Exception:
        out.write(json.dumps(dict(error=traceback.format_exc())).encode()+b'\n')
        out.flush()
        raise
    finally:
        if scene is not None:
            scene.env.close()


if __name__=='__main__':
    serve()

