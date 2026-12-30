"""Reuse one native LIBERO scene for repeated starts and rebuild on task changes."""
import gc
import json
import sys
import traceback

if __name__ == "__main__":
    kept_stdout = sys.stdout
    sys.stdout = sys.stderr

import worker  # Sets up GLFW, LIBERO paths, and the numerical libraries before MuJoCo.
import mujoco
import numpy as np


class DeferredCameras:
    """Capture geometry at robosuite's camera sample time, draw only the final pair.

    This leaves the physics, camera sampling schedule, and success checks unchanged.
    A terminal step may occur anywhere in the chunk, so keep the most recent scene
    for each camera until the simulator reports whether the episode has ended.
    """

    def __init__(self, sim):
        ctx = sim._render_context_offscreen
        self.scenes = {
            camera: mujoco.MjvScene(ctx.model._model, maxgeom=1000)
            for camera in ("agentview", "robot0_eye_in_hand")
        }
        self.seen = set()
        self.empty = np.empty((0, 0, 3), dtype=np.uint8)

    def begin(self, sim):
        ctx = sim._render_context_offscreen
        self.seen.clear()

        def capture(*, camera_name, width, height, depth):
            if width != 256 or height != 256 or depth:
                raise ValueError("Unexpected camera configuration")
            ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            ctx.cam.fixedcamid = ctx.model.camera_name2id(camera_name)
            mujoco.mjv_updateScene(
                ctx.model._model, ctx.data._data, ctx.vopt, ctx.pert, ctx.cam,
                mujoco.mjtCatBit.mjCAT_ALL, self.scenes[camera_name],
            )
            self.seen.add(camera_name)
            return self.empty

        # Instance-local override, active only during this one chunk.
        sim.render = capture

    def finish(self, sim, raw):
        if self.seen != self.scenes.keys():
            raise RuntimeError("Missing a camera sample in the chunk")
        ctx = sim._render_context_offscreen
        viewport = mujoco.MjrRect(0, 0, 256, 256)
        for name, scene in self.scenes.items():
            mujoco.mjr_render(viewport, scene, ctx.con)
            raw[name + "_image"] = ctx.read_pixels(256, 256)


def _history_state(raw):
    # Match worker.Scene._pack's dtype, quaternion convention and near-zero branch.
    q = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
    w = np.clip(q[3], -1., 1.)
    sine = np.sqrt(max(1 - w*w, 0.))
    angle = q[:3] * (2*np.arccos(w)/sine if sine > 1e-10 else 0.)
    return np.concatenate([raw["robot0_eef_pos"], angle, raw["robot0_gripper_qpos"]]).astype(np.float32).tolist()


class Scene(worker.Scene):
    cameras = None

    def reset(self, init, hard=False):
        self.env.env.hard_reset = bool(hard)
        if hard:
            self.cameras = None
        # robosuite 1.4 resets joint positions but keeps PandaGripper's action
        # integrator when reusing the model. Restore its construction value.
        for robot in self.env.robots:
            robot.gripper.current_action = np.zeros(robot.gripper.dof)
        return super().reset(init)

    def chunk(self, actions, sparse=False):
        if not sparse:
            return super().chunk(actions)
        if self.finished:
            raise RuntimeError("Call reset before stepping a new episode")
        actions = np.asarray(actions, dtype=np.float32)
        if (actions.ndim != 2 or not len(actions) or actions.shape[1] != 7
                or not np.isfinite(actions).all()):
            raise ValueError("Expected a nonempty finite [N,7] action array")
        sim = self.env.sim
        if self.cameras is None:
            self.cameras = DeferredCameras(sim)
        state_history, reward_history = [], []
        self.cameras.begin(sim)
        try:
            for action in actions:
                raw, reward, done, _ = self.env.step(action)
                state_history.append(_history_state(raw))
                reward_history.append(float(reward))
                self.steps += 1
                success = self.env.check_success()
                self.finished = bool(done or success or self.steps >= 280)
                if self.finished:
                    break
        finally:
            del sim.render
        self.cameras.finish(sim, raw)
        meta, pixels = self._pack(raw, reward, success)
        meta.update(state_history=state_history, reward_history=reward_history)
        return [(meta, pixels)]


def serve(out):
    scene = None
    task = None
    try:
        for line in sys.stdin.buffer:
            request = json.loads(line)
            if request["cmd"] == "close":
                break
            if request["cmd"] == "reset":
                if task != request["task"]:
                    if scene is not None:
                        scene.env.close()
                        scene = None
                        gc.collect()
                    task = request["task"]
                    scene = Scene(task, request["seed"])
                scene.seed = request["seed"]
                rows = [scene.reset(request["init"], request["hard"])]
            elif request["cmd"] == "chunk" and task == request["task"] and scene is not None:
                rows = scene.chunk(request["actions"], request["sparse"])
            else:
                raise RuntimeError("A task must be reset before stepping it")
            out.write(json.dumps([meta for meta, _ in rows], allow_nan=False).encode() + b"\n")
            for _, pixels in rows:
                out.write(pixels)
            out.flush()
    except Exception:
        out.write(json.dumps(dict(error=traceback.format_exc())).encode() + b"\n")
        out.flush()
        raise
    finally:
        if scene is not None:
            scene.env.close()


if __name__ == "__main__":
    serve(kept_stdout.buffer)
