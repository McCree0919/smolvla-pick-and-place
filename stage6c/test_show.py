"""Synthetic examples only. Never open an experiment log or start LIBERO."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from stage6c import film, show
from stage6c.recheck import read, sha


def case(rows, split, task, servo=True, wam=True, fixed=True, grasp=True, motion=None, reuse=None, init=23):
    key = split, task, init, 42
    for arm, success in (("servo", servo), ("fixed", fixed), ("prior", fixed),
                         ("grasp", grasp), ("wam", wam)):
        owner = reuse if arm == "wam" else None
        rows[(*key, arm)] = dict(task=task, init=init, seed=42, arm=arm, success=success,
                                 steps=145 if success else 280, events=[], reuse=owner, option=2,
                                 motion=motion if arm == "wam" else None, initial_hash="scene",
                                 trace=f"traces/t{task}_i{init}_s42_{owner or arm}.npz",
                                 trace_sha256=owner or arm)


def different(split, a, b):
    return a["trace"] != b["trace"]


class ShowTest(unittest.TestCase):
    def test_both_then_placement_then_counterexample(self):
        rows = {}
        case(rows, "final", 0, servo=False)
        case(rows, "final", 1, servo=False, grasp=False, motion=3)
        case(rows, "final", 2, servo=False, fixed=False)
        case(rows, "stress", 0, servo=False)
        case(rows, "stress", 1, servo=False, grasp=False, motion=2)
        case(rows, "stress", 2, servo=False, wam=False)
        case(rows, "stress", 3, wam=False)
        cases = show.choose(rows, different)
        self.assertEqual([(x["task"], x["reason"]) for x in cases],
                         [(2, "gain_both"), (1, "placement_gain"), (3, "loss_to_servo")])
        self.assertEqual([x["outcome"] for x in cases], ["gain", "gain", "loss"])
        self.assertEqual(set(cases[2]["arms"]), {"servo", "wam"})

    def test_include_actual_gain_when_two_placement_ties(self):
        rows = {}
        case(rows, "final", 8, grasp=False, motion=1)
        case(rows, "stress", 7, grasp=False, motion=1)
        case(rows, "final", 1, servo=False, motion=1)
        case(rows, "final", 2, wam=False)
        examples=show.choose(rows, different)
        self.assertEqual([c["outcome"] for c in examples], ["gain","both_success","loss"])
        self.assertEqual(examples[1]["reason"],"placement_gain")

    def test_fixed_loss_when_servo_also_fails(self):
        rows = {}
        case(rows, "final", 0, servo=False, wam=False)
        case(rows, "final", 1, servo=False, motion=0)
        case(rows, "stress", 6, servo=False)
        third = show.choose(rows, different)[2]
        self.assertEqual((third["reason"], third["outcome"]), ("loss_to_fixed", "both_failure"))
        self.assertIn("Fixed succeeded", film.caption(third))

    def test_no_gains_and_shared_commands(self):
        rows = {}
        case(rows, "final", 0, reuse="servo")
        case(rows, "stress", 1, reuse="servo")
        case(rows, "stress", 2, motion=4)
        picks = show.choose(rows, different)
        self.assertEqual([x["changed"] for x in picks], [False, True])
        self.assertEqual(picks[1]["arms"]["wam"]["motion"], 4)
        case(rows, "stress", 3, servo=False, reuse="servo")
        with self.assertRaisesRegex(ValueError, "Identical actions"):
            show.choose(rows, different)

    def test_invalid_bank_index(self):
        rows = {}
        case(rows, "final", 0, init=24)
        case(rows, "stress", 1)
        with self.assertRaisesRegex(ValueError, "bank key"):
            show.choose(rows, different)

    def test_both_log_digests_and_lock_required(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lock = folder / "candidate.json"
            show.write(lock, {})
            sources = {"final": {"sha256": "f"}, "stress": {"sha256": "s"}}
            show.write(folder / "audit.json", dict(ok=True, candidate_sha256=sha(lock),
                                                   rollouts_sha256={"final": "f", "stress": "s"}))
            with patch("stage6c.statistics_c.read_logs", return_value=({}, sources)):
                show.checked(folder, lock)
                for split in sources:
                    with patch.dict(sources[split], sha256="tampered"):
                        with self.assertRaisesRegex(ValueError, "logs changed"):
                            show.checked(folder, lock)
                show.write(lock, {"version": 2})
                with self.assertRaisesRegex(ValueError, "candidate"):
                    show.checked(folder, lock)

    def test_replay_binds_bank_preserves_donor_and_checks_sidecar(self):
        rows = {}
        case(rows, "final", 1, servo=False, reuse="fixed")
        case(rows, "stress", 9, motion=4, grasp=False)
        specs = show.choose(rows, different)
        evidence = dict(bank="independent", audit_sha256="audit", candidate_sha256="candidate")
        default, bank = object(), object()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)

            def resolve(split, row):
                src = out / Path(row["trace"]).name
                src.write_bytes(row["trace_sha256"].encode())
                return src

            def render(run, task, init, seed, owners, media):
                self.assertIs(renderer.Libero, bank)
                media.mkdir()
                for arm in owners:
                    name = f"{run.name}_t{task}_i{init}_s{seed}_{arm}"
                    video = media / (name + ".mp4")
                    video.write_bytes(arm.encode())
                    show.write(media / (name + ".json"), dict(
                        verified=True, arm=arm, video_sha256=sha(video), trace_sha256=arm,
                        setup_sha256=sha(run / "setup.json")))

            renderer = SimpleNamespace(render=render, Libero=default)
            modules = {"stage4.render": renderer, "stage6c.bank": SimpleNamespace(Libero=bank),
                       "stage6c.decision": SimpleNamespace(trace=resolve)}
            with patch.dict(sys.modules, modules), patch("stage4.render", renderer, create=True):
                for spec in specs:
                    show.replay(spec, rows, evidence, out)
                    self.assertIs(renderer.Libero, default)
            report = out / specs[0]["arms"]["wam"]["sidecar"]
            self.assertEqual(read(report)["source_arm"], "fixed")
            with patch.object(show, "choose", return_value=specs):
                film.verify_specs(specs, rows, evidence, out, read, sha)
                show.write(report, dict(read(report), bank="official"))
                with self.assertRaisesRegex(ValueError, "provenance"):
                    film.verify_specs(specs, rows, evidence, out, read, sha)


if __name__ == "__main__":
    unittest.main()
