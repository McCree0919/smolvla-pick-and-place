"""Native MuJoCo worker for optional camera-free training and deferred RGB evaluation."""
import gc
import json
from pathlib import Path
import sys
import traceback

if __name__ == "__main__":
    kept_stdout = sys.stdout
    sys.stdout = sys.stderr

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))
import worker  # configure native libraries before importing MuJoCo
import multi_worker as multi
from libero.libero.envs.env_wrapper import ControlEnv
import numpy as np
import mujoco

STATE = mujoco.mjtState.mjSTATE_INTEGRATION


class Scene(multi.Scene):
    def __init__(self, task, seed, training, headless):
        self.headless, self.training = headless, training
        if not headless:
            super().__init__(task, seed)
        else:
            suite = worker.benchmark.get_benchmark_dict()["libero_object"]()
            selected = suite.get_task(task)
            self.instruction = selected.language
            self.seed = seed
            self.starts = suite.get_task_init_states(task)
            path = Path(worker.get_libero_path("bddl_files")) / selected.problem_folder / selected.bddl_file
            self.env = ControlEnv(bddl_file_name=str(path), camera_heights=256, camera_widths=256,
                                  control_freq=20, hard_reset=True, use_camera_obs=False,
                                  has_offscreen_renderer=False)
            self.finished = True

    def _pack(self, raw, reward, success):
        pixels = b""
        if not self.headless:
            _, pixels = super()._pack(raw, reward, success)
        return multi._history_state(raw), pixels

    def reset(self, init, hard=False):
        self.snapshot = self.cached_labels = None
        self.state, self.pixels = super().reset(init, hard)
        self.reward, self.success = 0., False
        if self.training:
            self.target = self.instruction.split("pick up the ")[1].split(" and place")[0].replace(" ", "_") + "_1"
            if self.target not in self.env.obj_of_interest:
                raise RuntimeError(f"Unexpected task target {self.target}")
            self.target_id = self.env.env.obj_body_id[self.target]
            self.initial = self.xyz()
        self.history = {}

    def xyz(self):
        return self.env.sim.data.body_xpos[self.target_id].copy()

    def labels(self):
        if not self.training:
            raise RuntimeError("Training labels disabled")
        if self.cached_labels is None:
            xyz = self.xyz()
            delta = xyz - self.initial
            env = self.env.env
            obj = env.objects_dict[self.target]
            geom = self.env.robots[0].gripper.important_geoms
            left, right = [bool(env.check_contact(geom[k + "_fingerpad"], obj.contact_geoms))
                           for k in ("left", "right")]
            self.cached_labels = dict(object=self.target, xyz=xyz.tolist(), delta=delta.tolist(),
                                      lift=float(delta[2]), grasp=left and right, contact=left or right)
        return self.cached_labels

    def observe(self, images):
        if images and self.headless:
            raise RuntimeError("Cameras disabled")
        if images and not self.pixels:
            raw = {}
            self.cameras.finish(self.env.sim, raw)
            self.pixels = np.stack([raw[k + "_image"][::-1,::-1] for k in
                                    ("agentview","robot0_eye_in_hand")]).tobytes()
        return dict(task=self.instruction, step=self.steps, state=self.state, images=images,
                    done=self.finished, reward=self.reward, is_success=self.success,
                    truncated=bool(self.steps>=280 and not self.success), **self.history), (
                    self.pixels if images else b"")

    def chunk(self, actions):
        if self.finished:
            raise RuntimeError("Reset or restore before stepping")
        actions = np.asarray(actions, np.float32)
        if (actions.ndim != 2 or actions.shape[1] != 7 or not len(actions)
                or not np.isfinite(actions).all()):
            raise ValueError("Expected nonempty finite [N,7] actions")
        sim = self.env.sim
        if not self.headless:
            if self.cameras is None:
                self.cameras = multi.DeferredCameras(sim)
            self.cameras.begin(sim)
        self.cached_labels, self.pixels = None, b""
        states, rewards = [], []
        try:
            for action in actions:
                raw, reward, done, _ = self.env.step(action)
                self.state = multi._history_state(raw)
                self.reward = float(reward)
                states.append(self.state)
                rewards.append(self.reward)
                self.steps += 1
                self.success = bool(self.env.check_success())
                self.finished = bool(done or self.success or self.steps >= 280)
                if self.finished:
                    break
        finally:
            if not self.headless:
                del sim.render
        self.history = dict(state_history=states, reward_history=rewards)

    def save(self):
        if not self.training or self.finished:
            raise RuntimeError("Training snapshot requires a live training episode")
        sim, env = self.env.sim, self.env.env
        model, data = sim.model._model, sim.data._data
        robot = self.env.robots[0]
        c = robot.controller
        if c.interpolator_pos is not None or c.interpolator_ori is not None:
            raise RuntimeError("Snapshot requires LIBERO's fixed OSC controller")
        x = np.empty(mujoco.mj_stateSize(model, STATE))
        mujoco.mj_getState(model, data, x, STATE)
        # Camera observations are sampled near the beginning of the control step.
        # Preserve them separately from the end-of-step integrator state.
        if not self.headless:
            self.observe(True)
        clocks = [(ob, ob._time_since_last_sample, ob._sampled, ob._current_delay)
                  for ob in env._observables.values()]
        self.snapshot = (x, robot.gripper.current_action.copy(), c.goal_ori.copy(),
                         c.goal_pos.copy(), c.new_update, env.timestep, env.cur_time, clocks,
                         self.state, self.pixels, self.steps, self.reward, self.labels())
        return self.steps

    def restore(self):
        if not self.training or self.snapshot is None:
            raise RuntimeError("No training snapshot in this episode")
        sim, env = self.env.sim, self.env.env
        robot = self.env.robots[0]
        c = robot.controller
        (x, grip, ori, pos, new_update, env.timestep, env.cur_time, clocks,
         self.state, self.pixels, self.steps, self.reward, self.cached_labels) = self.snapshot
        # The native loop begins with sim.forward(). No extra solver pass here.
        mujoco.mj_setState(sim.model._model, sim.data._data, x, STATE)
        robot.gripper.current_action = grip.copy()
        c.goal_ori, c.goal_pos, c.new_update = ori.copy(), pos.copy(), new_update
        for ob, t, sampled, delay in clocks:
            ob._time_since_last_sample, ob._sampled, ob._current_delay = t, sampled, delay
        env.done = self.finished = self.success = False
        self.history = {}


def serve(out):
    training, headless = "--training" in sys.argv, "--headless" in sys.argv
    scene = task = None
    try:
        for line in sys.stdin.buffer:
            req = json.loads(line)
            cmd, images = req["cmd"], req.get("images", not headless)
            if cmd == "close":
                break
            if cmd == "reset":
                if task != req["task"]:
                    if scene is not None:
                        scene.env.close()
                        scene = None
                        gc.collect()
                    task = req["task"]
                    scene = Scene(task, req["seed"], training, headless)
                scene.seed = req["seed"]
                scene.reset(req["init"], req["hard"])
            elif scene is None or task != req["task"]:
                raise RuntimeError("Reset the task first")
            elif cmd == "chunk":
                scene.chunk(req["actions"])
            elif cmd == "restore":
                scene.restore()
            elif cmd not in ("observe", "labels", "save"):
                raise ValueError("Unknown command")
            if cmd in ("save","labels"):
                val = scene.save() if cmd == "save" else scene.labels()
                meta, pixels = dict(result=val), b""
            else:
                meta, pixels = scene.observe(images)
            out.write(json.dumps(meta, allow_nan=False).encode() + b"\n")
            out.write(pixels)
            out.flush()
    except Exception:
        out.write(json.dumps(dict(error=traceback.format_exc())).encode()+b"\n")
        out.flush()
        raise
    finally:
        if scene is not None:
            scene.env.close()


if __name__ == "__main__":
    serve(kept_stdout.buffer)

