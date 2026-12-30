"""Synthetic selection, integrity and donor checks. No simulator or rollout assets."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stage6b import show
from stage6b.recheck import read, sha


def case(rows, split, task, servo=True, wam=True, reuse=None):
    key = split, task, 10, 42
    for arm, result in (("servo", servo), ("fixed", wam), ("wam", wam)):
        donor = reuse if arm == "wam" else None
        source = donor or arm
        rows[(*key, arm)] = dict(task=task, init=10, seed=42, stress=split == "stress", arm=arm,
                                 steps=31, success=result, reuse=donor, option=0, events=[],
                                 trace=f"traces/t{task}_i10_s42_{source}.npz",
                                 trace_sha256=source, initial_hash="shared")


def selected(rows):
    return show.choose(rows, lambda split, a, b: a["trace"] != b["trace"])


class SelectionTest(unittest.TestCase):
    def test_first_gain_and_counterexample(self):
        rows = {}
        case(rows, "stress", 3, False)
        case(rows, "final", 7, False)
        case(rows, "final", 4, False)
        case(rows, "final", 5, wam=False)
        case(rows, "stress", 2)
        self.assertEqual([(r["task"], r["outcome"]) for r in selected(rows)],
                         [(4, "gain"), (3, "gain"), (5, "loss")])

    def test_show_placement_contribution_if_available(self):
        rows = {}
        case(rows, "stress", 0)
        case(rows, "final", 2, False)
        case(rows, "final", 5, False)
        rows["final", 5, 10, 42, "wam"]["motion"] = 2
        rows["final", 5, 10, 42, "grasp"] = dict(success=False)
        self.assertEqual(selected(rows)[0]["reason"], "placement_gain")

    def test_transparent_changed_tie_and_no_change(self):
        rows = {}
        case(rows, "stress", 1, reuse="servo")
        case(rows, "final", 0, reuse="servo")
        case(rows, "final", 2)
        self.assertEqual([(r["changed"], r["reason"]) for r in selected(rows)],
                         [(True, "no_gain_changed_tie"), (False, "no_change")])
        case(rows, "final", 3, False)
        self.assertEqual(selected(rows)[2]["reason"], "changed_tie_new_task")

    def test_invalid_reuse_cannot_be_a_gain(self):
        rows = {}
        case(rows, "final", 0, False, reuse="servo")
        case(rows, "stress", 0)
        with self.assertRaises(ValueError):
            selected(rows)

    def test_rejects_stale_logs_or_model(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lock = folder / "candidate.json"
            show.write(lock, {})
            sources = {"final": {"sha256": "f"}, "stress": {"sha256": "s"}}
            show.write(folder / "audit.json", dict(ok=True, candidate_sha256=sha(lock),
                                                   rollouts_sha256={"final": "f", "stress": "s"}))
            with patch.object(show, "read_logs", return_value=({}, sources)):
                show.checked(folder, lock)
                for split in sources:
                    with patch.dict(sources[split], sha256="tampered"):
                        with self.assertRaisesRegex(ValueError, "logs changed"):
                            show.checked(folder, lock)
                show.write(lock, {"model": 1})
                with self.assertRaisesRegex(ValueError, "candidate"):
                    show.checked(folder, lock)

    def test_aliased_media_retains_physical_source(self):
        for donor in ("fixed", "servo", None):
            rows = {}
            case(rows, "final", 0, reuse=donor)
            case(rows, "stress", 1)
            spec = selected(rows)[0]
            with self.subTest(donor=donor), TemporaryDirectory() as tmp:
                out = Path(tmp)

                def resolve(split, row):
                    mock = out / Path(row["trace"]).name
                    mock.write_bytes(row["trace_sha256"].encode())
                    return mock

                def render(run, task, init, seed, arms, media):
                    media.mkdir()
                    logged = [json.loads(s) for s in (run / "rollouts.jsonl").read_text().splitlines()]
                    self.assertEqual({r["arm"] for r in logged}, {"servo", donor or "wam"})
                    for r in logged:
                        self.assertIsNone(r["reuse"])
                        stem = run.name + "_" + Path(r["trace"]).stem
                        video = media / (stem + ".mp4")
                        video.write_bytes((run / r["trace"]).read_bytes())
                        show.write(media / (stem + ".json"),
                                   dict(verified=True, arm=r["arm"], video_sha256=sha(video),
                                        trace_sha256=r["trace_sha256"], setup_sha256=sha(run / "setup.json")))

                show.pair(spec, rows, {}, out, resolve, render)
                sidecar = read(out / "final_t0_i10_s42_wam.json")
                self.assertEqual(sidecar["arm"], "wam")
                self.assertEqual(sidecar["source_arm"], donor or "wam")
                self.assertEqual(sidecar["video_sha256"], sha(out / sidecar["video"]))


if __name__ == "__main__":
    unittest.main()
