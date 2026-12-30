"""Portable platform unit tests and opt-in native engineering checks. No policies."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from stage7 import platform_task as pad

ROOT = Path(__file__).resolve().parents[1]
ENGINEERING = ROOT / "runs/stage6c/check-01"


class PlatformTests(unittest.TestCase):
    def test_adapt_destination_only(self):
        x = np.zeros((2, 110), dtype=np.float64)
        x[:, 10:59] = np.arange(49)
        x[:, 10:59].reshape(2, 7, 7)[:, :, 3:] = [0., 0., 0., 1.]
        expected = x.copy()
        expected[:, 19:24] = [.021, 1., 0., 0., 0.]
        for i in range(10):
            output = pad.adapt(i, x)
            np.testing.assert_array_equal(output, expected)
            np.testing.assert_array_equal(pad.adapt(i, x[0]), expected[0])
            self.assertFalse(np.shares_memory(x, output))

    def test_bad_inputs(self):
        x = np.zeros((2, 110), dtype=np.float64)
        for i in [-1, 10, 0.1, True]:
            with self.assertRaises(ValueError):
                pad.adapt(i, x)
        for bad in [x[:, :-1], x[None], x[:0], x.astype(np.float32), x+1, x+np.nan]:
            with self.assertRaises(ValueError):
                pad.adapt(0, bad)

    def test_no_overwrite(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "platform.bddl"
            pad._install(path, b"a")
            pad._install(path, b"a")
            with self.assertRaises(ValueError):
                pad._install(path, b"b")
            self.assertEqual(path.read_bytes(), b"a")

    def test_geometry(self):
        geoms = ET.parse(pad.PAD).findall(".//geom")
        support, *decor = geoms
        self.assertEqual(support.get("type"), "cylinder")
        self.assertEqual(support.get("size"), "0.080 0.020")
        self.assertTrue(decor)
        for geom in decor:
            for attr in ["mass", "contype", "conaffinity"]:
                self.assertEqual(geom.get(attr), "0")

    def test_instructions(self):
        self.assertEqual(len(set(pad.TASKS)), 10)
        for item, text in zip(pad.OBJECTS, pad.TASKS):
            self.assertIn(item, text)
            self.assertTrue(text.endswith("on the platform"))
            self.assertNotIn("basket", text)


def native():
    """Exercise all ten scenes on the existing two starts/slot, without scoring."""
    from stage6.offline import guard
    sys.addaudithook(guard)
    sys.path.insert(0, str(ROOT / "sim"))
    import multi_worker
    from stage6c.draw import load_starts
    from stage6c.consistent import postwarm
    from libero.libero.envs import OffScreenRenderEnv
    test = unittest.TestCase()
    with TemporaryDirectory() as folder:
        for task in range(10):
            path, text = pad.build(task, Path(folder))
            test.assertEqual(pad.build(task, Path(folder)), (path, text))
            test.assertNotIn("basket", path.read_text(encoding="utf-8"))
            scene = multi_worker.Scene.__new__(multi_worker.Scene)
            scene.instruction = text
            scene.seed = 1000
            scene.starts = pad.adapt(task, load_starts(ENGINEERING, task))
            scene.env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256,
                                           camera_widths=256, control_freq=20, hard_reset=False)
            env = scene.env
            try:
                name = pad.OBJECTS[task].replace(" ", "_") + "_1"
                desc = env.env.parsed_problem
                test.assertEqual(desc["goal_state"], [["on", name, "landing_pad_1"]])
                test.assertEqual(" ".join(desc["language_instruction"]), text)
                test.assertEqual(len(scene.starts), 2)
                for obj, offset in [(name, 9), ("landing_pad_1", 16)]:
                    joint, = env.env.objects_dict[obj].joints
                    test.assertEqual(env.sim.model.get_joint_qpos_addr(joint), (offset, offset+7))
                for i, source in enumerate(scene.starts):
                    info, images = scene.reset(i)
                    warm = env.get_sim_state().copy()
                    postwarm(source, warm, env.check_success())
                    test.assertEqual(len(images), 2*256*256*3)
                    test.assertEqual(info["task"], text)
                    test.assertAlmostEqual(warm[19], .020, delta=.0005)
                    np.testing.assert_allclose(warm[17:19], source[17:19], rtol=0., atol=.0005)
                    info2, images2 = scene.reset(i)
                    test.assertEqual(info, info2)
                    test.assertEqual(images == images2, True)
                    np.testing.assert_array_equal(warm, env.get_sim_state())
                # Temporary geometry probes derived from the last engineering reset.
                # They never become bank rows or inputs to a policy.
                for dx in [0., .041]:
                    state = warm.copy()
                    state[10:12] = state[17:19] + [dx, 0.]
                    state[12] += .043  # 3 mm clear of the 40 mm surface
                    state[59:] = 0.
                    env.set_init_state(state)
                    test.assertFalse(env.check_success(), "No contact cannot count as On")
                    for _ in range(3):
                        env.step([0., 0., 0., 0., 0., 0., -1.])
                    objs = env.env.object_states_dict
                    test.assertTrue(objs["landing_pad_1"].check_contact(objs[name]))
                    test.assertEqual(bool(env.check_success()), dx == 0.)
                print(f"slot {task}: two starts, double warmup, contact controls passed", flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--native"]:
        native()
    else:
        unittest.main()
