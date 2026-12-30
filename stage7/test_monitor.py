"""All evidence here is synthetic. Neither the project nor its runs are scanned."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stage7 import monitor as m


class Monitor(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage = self.root / "runs/stage7"

    def mark(self, name, data=b"secret outcome", stamp=1790000000):
        path = self.stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, (stamp, stamp))
        return path

    def test_missing(self):
        page, done = m.board(self.root)
        self.assertFalse(done)
        self.assertIn("暂无记录", page)
        self.assertIn("未见记录", page)
        self.assertIn('http-equiv="refresh" content="30"', page)
        self.assertIn("3,520", page)
        self.assertNotIn("数量已齐", page)
        self.assertFalse(self.stage.exists())

    def test_counts_without_opening_any_file(self):
        self.mark("dev/manifest.json")
        self.mark("branches/t9_i39.json")
        self.mark("branches/t0_i40.json")
        self.mark("branches/t0_i2.json")
        self.mark("branches/t3_i11.json.tmp")
        self.mark("branches/t0_i3.json", b"")
        self.mark("model.npz")
        self.mark("pilot/cases/episode.json")
        self.mark("pilot/cases/.note.json")
        self.mark("rep1/manifest.json")
        lock = self.root / "stage7/candidate.json"
        lock.parent.mkdir()
        lock.write_bytes(b"x")
        os.utime(lock, (1790000000, 1790000000))
        for key, _, _ in m.PANELS:
            self.mark(f"confirm/{key}/cases/episode.json")
        self.mark("confirm/object/cases/another.json")
        self.mark("confirm/clean/cases/wip.json.tmp", stamp=1791000000)
        self.mark("confirm/clean/cases/nested.json/nothing.json")
        self.mark("confirm/audit.json")
        self.mark("confirm/results.json", stamp=1790000010)
        with patch("io.open", side_effect=AssertionError("read file")), \
                patch("builtins.open", side_effect=AssertionError("read file")):
            dev, panels, review = m.snapshot(self.root)
            page, done = m.board(self.root)
        self.assertEqual([r.count for r in dev], [1, 2, 1, 1, 1, 1])
        self.assertEqual([r.target for r in dev], [1, 400, 2, 160, 1, 1])
        self.assertEqual([r.count for r in panels], [1, 1, 1, 2, 1])
        self.assertEqual([r.target for r in panels], [1280, 1280, 320, 320, 320])
        self.assertEqual([r.count for r in review], [1, 1])
        self.assertFalse(done)
        self.assertIn("<strong>6</strong>", page)
        self.assertIn(m._date(1790000010), page)
        self.assertNotIn("secret outcome", page)
        self.mark("fit.json")
        self.assertEqual(m.snapshot(self.root)[0][2].count, 2)

    def test_count_mismatch_and_done(self):
        def status(count, error=False):
            r = m.Row("合成测试", count, 1, "份文件", 1., error)
            with patch.object(m, "snapshot", return_value=((r,), (r,), (r,))):
                return m.board(self.root)
        self.assertTrue(status(1)[1])
        self.assertFalse(status(2)[1])
        self.assertIn("数量超出目标", status(2)[0])
        self.assertFalse(status(1, True)[1])
        self.assertIn("读取受限", status(1, True)[0])

    def test_write_once(self):
        path = self.stage / "progress.html"
        self.mark("progress.html", b"old")
        m.run(self.root, path)
        self.assertIn("世界模型", path.read_text(encoding="utf-8"))
        self.assertEqual(list(self.stage.iterdir()), [path])

    def test_watch_stops(self):
        path = self.stage / "progress.html"
        with patch.object(m, "board", side_effect=[("a", False), ("b", True)]), \
                patch.object(m.time, "sleep") as sleep:
            m.run(self.root, path, watch=True)
        sleep.assert_called_once_with(25)
        self.assertEqual(path.read_bytes(), b"b")
        self.assertEqual(m.WATCH_SECONDS, 12*3600)
        with patch.object(m, "board", return_value=("c", False)) as board, \
                patch.object(m.time, "monotonic", side_effect=[0, 43198, 43200]), \
                patch.object(m.time, "sleep") as sleep:
            m.run(self.root, path, watch=True)
        board.assert_called_once_with(self.root)
        sleep.assert_called_once_with(2)


if __name__ == "__main__":
    unittest.main()
