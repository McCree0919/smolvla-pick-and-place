"""Fast tests and an opt-in local engineering replay, with no policy or new starts."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stage7 import objects

ROOT = Path(__file__).resolve().parents[1]


class ObjectTransfer(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(set(objects.TASKS), set(range(10)))
        self.assertEqual(len(set(objects.TASKS.values())), 5)
        near = [0, 4, 6, 7, 8]
        far = [1, 2, 3, 5, 9]
        for tasks in (near, far):
            self.assertEqual({objects.MESHES[t] for t in tasks}, set(objects.ASSET_HASH))
        for task, words in objects.TASKS.items():
            self.assertIn(objects.WORDS[objects.MESHES[task]], words)
            self.assertNotIn(objects.SOURCE[task].replace("_", " "), words)

    def test_adapt(self):
        x = np.zeros((2, 110), np.float64)
        x[:, 1:12] = np.arange(11)
        x[:, 16:59:7] = 1.
        ref = x.copy()
        for task in objects.TASKS:
            y = objects.adapt(task, x)
            np.testing.assert_array_equal(x, ref)
            np.testing.assert_array_equal(x[:, :12], y[:, :12])
            np.testing.assert_array_equal(x[:, 17:], y[:, 17:])
            np.testing.assert_array_equal(y[:, 13:17], [[1., 0., 0., 0.]] * 2)
            self.assertFalse(np.shares_memory(x, y))
            np.testing.assert_array_equal(y, objects.adapt(task, y))
        for bad in (x[:, :-1], x[0], x.astype(np.float32), x[:0]):
            with self.assertRaises(ValueError):
                objects.adapt(0, bad)
        for idx, value in ((0, 1), (16, 0), (10, np.nan), (59, 1)):
            bad = ref.copy()
            bad[0, idx] = value
            with self.assertRaises(ValueError):
                objects.adapt(0, bad)
        for task in (-1, 10, True, 0.0):
            with self.assertRaises(ValueError):
                objects.adapt(task, x)

    def test_bad_source(self):
        with self.assertRaises(ValueError):
            objects._description(0, "(:language pick up a loaf of bread)")

    def test_publish(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "nested" / "transfer.bddl"
            objects._publish(path, b"A")
            objects._publish(path, b"A")
            with self.assertRaises(ValueError):
                objects._publish(path, b"B")
            self.assertEqual(path.read_bytes(), b"A")


def _touching(sim, target):
    body = sim.model._model.geom_bodyid
    contacts = sim.data._data.contact
    return {int(g2) for c in contacts
            for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1))
            if body[g1] == target}


def _visible(sim, target):
    # Engineering replay only. A/B-render the same frozen scene to verify the
    # target is visible to the fixed camera; never supply these images to a model.
    m = sim.model._model
    visible = np.flatnonzero((m.geom_bodyid == target) & (m.geom_group == 1))
    if len(visible) != 1:
        raise AssertionError("Expected one target visual")
    kwargs = dict(camera_name="agentview", height=256, width=256)
    before = sim.render(**kwargs).copy()
    geom = int(visible[0])
    saved = sim.data._data.geom_xpos[geom].copy()
    try:
        sim.data._data.geom_xpos[geom, 2] = -10.
        after = sim.render(**kwargs).copy()
    finally:
        sim.data._data.geom_xpos[geom] = saved
    changed = np.any(np.abs(before.astype(int)-after.astype(int)) > 8, axis=2)
    return int(changed.sum())


def physics():
    """Use only the 20 historical non-scored engineering starts, twice each."""
    from stage6.offline import guard
    sys.addaudithook(guard)
    sys.path.insert(0, str(ROOT / "sim"))
    import worker
    from stage6c.consistent import postwarm

    if not __debug__:
        raise RuntimeError("Run engineering checks without -O")
    with TemporaryDirectory(dir=ROOT / "stage7") as d:
        for t in objects.TASKS:
            bddl, language = objects.build(t, Path(d))
            assert objects.build(t, Path(d)) == (bddl, language)
            starts = np.load(ROOT / "runs/stage6c/check-01" / f"t{t}.npy", allow_pickle=False)
            assert starts.shape == (2, 110)
            adapted = objects.adapt(t, starts)
            env = worker.OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                                            camera_widths=256, control_freq=20, hard_reset=False)
            try:
                sim = env.sim
                m = sim.model._model
                name = objects.target_name(t)
                target = env.env.obj_body_id[name]
                floor = sim.model.geom_name2id("floor")
                assert env.language_instruction == language
                assert env.obj_of_interest == [name, "basket_1"]
                assert list(env.env.objects_dict)[:2] == [name, "basket_1"]
                assert m.nq == 58 and m.nv == 51 and m.jnt_qposadr[m.body_jntadr[target]] == 9
                assert 0 < m.body_mass[target] < .5
                assert np.isclose(sim.data.geom_xpos[floor, 2], 0., atol=1.e-9)
                drift, pixels = [], []
                for x in adapted:
                    previous = None
                    for repeat in range(2):
                        env.seed(1000)
                        for robot in env.robots:
                            robot.gripper.current_action = np.zeros(robot.gripper.dof)
                        env.env.reset()
                        env.set_init_state(x)
                        assert not env.check_success() and not _touching(sim, target)
                        np.testing.assert_allclose(sim.data.body_xpos[target], x[10:13], rtol=0, atol=1e-10)
                        for _ in range(10):
                            raw, _, done, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
                            assert not done and not env.check_success()
                            assert not (_touching(sim, target) - {floor})
                        warm = env.get_sim_state()
                        postwarm(x, warm, env.check_success())
                        assert _touching(sim, target) == {floor}
                        assert abs(warm[13]) > .99
                        drift.append(np.linalg.norm(x[10:13]-warm[10:13]))
                        assert drift[-1] < .004
                        replay = [warm.tobytes()]
                        for camera in ("agentview", "robot0_eye_in_hand"):
                            image = raw[camera + "_image"]
                            assert image.shape == (256, 256, 3) and image.dtype == np.uint8
                            replay.append(image.tobytes())
                        if repeat:
                            assert previous == replay
                        previous = replay
                        pixels.append(_visible(sim, target))
                        assert pixels[-1] > 20
                print(t, name, "max drift mm", round(max(drift)*1000, 3),
                      "minimum visible pixels", min(pixels), "mass g", round(m.body_mass[target]*1000, 2),
                      flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--physics"]:
        physics()
    else:
        unittest.main()
