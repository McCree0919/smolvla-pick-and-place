"""Tests on synthetic matched outcomes only. No simulation assets required."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stage6c import statistics_c as s, recheck as r


def design():
    return dict(tasks=list(s.TASKS), starts=list(s.STARTS), seeds=list(s.SEEDS), arms=list(s.ARMS),
                blocks={key: list(ids) for key, ids in s.BLOCKS.items()}, splits=list(s.CONDITIONS),
                primary="wam", reference="servo", ablation="fixed")


def fixture():
    rows = {}
    for condition in s.CONDITIONS:
        group = []
        for task, init, seed, arm in itertools.product(s.TASKS, s.STARTS, s.SEEDS, s.ARMS):
            success = {"wam": True, "servo": task >= 5, "fixed": task < 5, "prior": task >= 5,
                       "grasp": task >= 4}[arm]
            group.append(dict(
                task=task, init=init, seed=seed, arm=arm, stress=(condition == "stress"),
                success=success, retries=0, queries=9 if arm == "wam" else 10, steps=100 if success else 280,
                initial_hash=hashlib.sha256(f"{task}:{init}".encode()).hexdigest(),
            ))
        if condition == "stress":
            group.reverse()
        rows[condition] = group
    return rows


class Statistics6CTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.proto = self.folder / "protocol.json"
        self.proto.write_text(json.dumps(design()), encoding="utf-8")
        self.rows = fixture()

    def write(self):
        for condition, rows in self.rows.items():
            dest = self.folder / condition
            dest.mkdir(exist_ok=True)
            text = "".join(json.dumps(r) + "\n" for r in rows)
            (dest / "rollouts.jsonl").write_text(text, encoding="utf-8")

    def report(self):
        self.write()
        return s.analyze(self.folder)

    def test_complete_grid_and_cli(self):
        self.write()
        with redirect_stdout(io.StringIO()):
            s.main([str(self.folder), "--protocol", str(self.proto)])
        report = json.loads((self.folder / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(report, s.analyze(self.folder, design()))
        self.assertTrue(report["stability"]["passed"])
        self.assertTrue(report["attribution"]["all_positive"])
        group = report["groups"]["equal"]
        self.assertEqual(len(group["comparisons"]), 10)
        pair = group["comparisons"][s.PRIMARY]
        self.assertEqual((pair["n_pairs"], pair["win"], pair["loss"], pair["tie"]), (960, 480, 0, 480))
        self.assertEqual(pair["task_net"], [96] * 5 + [0] * 5)
        self.assertEqual(pair["delta_total_queries"], -960)
        self.assertEqual(pair["delta_total_steps"], -86400)
        self.assertEqual(pair["delta_pp"], 50)
        flipped = group["comparisons"]["fixed_minus_servo"]
        self.assertEqual((flipped["win"], flipped["loss"], flipped["tie"]), (480, 480, 0))
        self.assertEqual(group["arms"]["wam"]["ci95_pct"], [100, 100])
        for name, split in report["groups"].items():
            n = 960 if name == "equal" else 480
            self.assertEqual(split["by_seed"]["42"]["arms"]["wam"]["n"], n // 2)
            self.assertEqual(split["by_block"]["A"]["by_seed"]["137"]["arms"]["prior"]["n"], n // 4)
        summary = self.folder / "summary.csv"
        self.assertEqual(summary.read_bytes(), s.csv_bytes(report))
        with summary.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3 * 3 * 3 * 10)
        self.assertEqual(sum(1 for r in rows if r["n_pairs"] == "960"), 10)
        self.assertNotIn("without_butter", report)
        self.assertEqual(report["design"]["initial_observations"], 240)

    def test_historical_cut_is_strict(self):
        # 936 / 960 is exactly 97.5%. Vary only one candidate outcome.
        for r in self.rows["final"]:
            if r["arm"] == "wam" and r["task"] == 0 and r["seed"] == 42:
                r["success"] = False
                r["steps"] = 280
                last = r
        gate = self.report()["stability"]
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["above_historical_97_5"])
        self.assertEqual(gate["absolute_rate_pct"], 97.5)
        last.update(success=True, steps=100)
        self.assertTrue(self.report()["stability"]["passed"])

    def test_primary_success_does_not_imply_attribution(self):
        for rows in self.rows.values():
            for r in rows:
                if r["arm"] == "fixed":
                    r.update(success=True, steps=100, queries=9, reuse="wam")
        result = self.report()
        overall = result["groups"]["equal"]
        self.assertTrue(result["stability"]["passed"])
        self.assertEqual(overall["arms"]["fixed"]["reused"], 960)
        self.assertEqual(overall["comparisons"]["wam_minus_fixed"]["tie"], 960)
        self.assertFalse(result["attribution"]["all_positive"])
        self.assertTrue(result["attribution"]["positive_ci95_lower"]["wam_minus_prior"])

    def test_reuse_chain_must_resolve_to_matching_run(self):
        case = {r["arm"]: r for r in self.rows["final"]
                if (r["task"], r["seed"], r["init"]) == (0, 42, 7)}
        case["fixed"].update(queries=9, reuse="wam")
        self.assertEqual(self.report()["groups"]["equal"]["arms"]["fixed"]["reused"], 1)
        case["wam"].update(reuse="fixed")
        with self.assertRaisesRegex(ValueError, "cyclic"):
            self.report()
        case["wam"].update(reuse=None)
        for name, value in (("success", False), ("queries", 8), ("steps", 99), ("retries", 1),
                            ("reuse", "fixed"), ("reuse", "missing"), ("reuse", False)):
            orig = case["fixed"][name]
            case["fixed"][name] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "reuse"):
                self.report()
            case["fixed"][name] = orig

    def test_transport_specific_ablation_and_reuse(self):
        for rows in self.rows.values():
            for r in rows:
                if r["arm"] == "grasp":
                    r.update(success=True, steps=100, queries=9)
                if r["arm"] == "wam":
                    r["reuse"] = "grasp"
        result = self.report()
        self.assertTrue(result["stability"]["passed"])
        self.assertEqual(result["groups"]["equal"]["comparisons"]["wam_minus_grasp"]["tie"], 960)
        self.assertFalse(result["attribution"]["all_positive"])
        self.assertFalse(result["attribution"]["positive_ci95_lower"]["wam_minus_grasp"])

    def test_duplicate_across_tasks_fails_even_when_all_arms_match(self):
        for rows in self.rows.values():
            for row in rows:
                if row["task"] == 1 and row["init"] == 0:
                    row["initial_hash"] = hashlib.sha256(b"0:0").hexdigest()
        with self.assertRaisesRegex(ValueError, "duplicate initial observation"):
            self.report()

    def test_seed_and_block_marginal_gates(self):
        for target in ("seed", "block"):
            self.rows = fixture()
            for rows in self.rows.values():
                for r in rows:
                    match = r["seed"] == 42 if target == "seed" else r["init"] in s.BLOCKS["A"]
                    if r["arm"] == "servo" and match:
                        r.update(success=True, steps=100)
            gate = self.report()["stability"]
            self.assertFalse(gate["passed"])
            self.assertFalse(gate["checks"][f"strict_gain_each_{target}"])
            self.assertEqual(sum(gate["checks"].values()), len(gate["checks"]) - 1)

    def test_condition_can_tie_at_ceiling_but_not_regress(self):
        for r in self.rows["final"]:
            r.update(success=True, steps=100)
        self.assertTrue(self.report()["stability"]["passed"])
        first = next(r for r in self.rows["final"] if r["arm"] == "wam")
        first.update(success=False, steps=280)
        gate = self.report()["stability"]
        self.assertFalse(gate["checks"]["nonnegative_each_condition"])
        self.assertFalse(gate["passed"])

    def test_concentrated_improvement_and_exact_percentiles(self):
        for rows in self.rows.values():
            for r in rows:
                if r["arm"] == "servo" and r["task"] != 0:
                    r.update(success=True, steps=100)
        gate = self.report()["stability"]
        self.assertEqual(gate["equal_ci95_lower_pp"], 0)
        self.assertFalse(gate["passed"])
        self.assertEqual(sum(gate["checks"].values()), len(gate["checks"]) - 1)
        net = [2, -1, 1, 0]
        empirical = sorted(100 * sum(draw) / 12 for draw in itertools.product(net, repeat=4))
        self.assertEqual(s.task_interval(net, 12), [empirical[6], empirical[249]])

    def test_no_shortcuts_in_protocol(self):
        bad = [dict(primary="fixed"), dict(ablation="servo"), dict(reference="prior"),
               dict(blocks=dict(A=s.BLOCKS["A"], B=s.BLOCKS["A"])), dict(tasks=[False, *s.TASKS[1:]]),
               dict(starts=list(s.STARTS[:-1])), dict(arms=["servo", "servo", "prior", "wam"]),
               dict(seeds=[42]), dict(splits=["final"])]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.read_logs(self.folder, dict(design(), **change))

    def test_missing_duplicate_or_invalid(self):
        first = self.rows["final"][0]
        for name, value in (("task", False), ("init", 34), ("seed", 43), ("success", 1),
                            ("queries", 0), ("steps", 281), ("retries", -1), ("arm", "unknown"),
                            ("initial_hash", "invalid"), ("stress", True)):
            orig = first[name]
            first[name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                self.report()
            first[name] = orig
        last = self.rows["stress"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.report()
        self.rows["stress"].extend([last, last])
        with self.assertRaisesRegex(ValueError, "duplicate rollout"):
            self.report()

    def test_cross_condition_scene_mismatch(self):
        for row in self.rows["stress"]:
            if row["task"] == 0 and row["init"] == 7:
                row["initial_hash"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "initial_hash mismatch"):
            self.report()

    def test_repeated_field_and_nonfinite_json(self):
        self.write()
        path = self.folder / "final" / "rollouts.jsonl"
        raw = path.read_bytes()
        for extra in (b'"success":true,', b'"invalid":NaN,'):
            path.write_bytes(raw[:1] + extra + raw[1:])
            with self.assertRaises(ValueError):
                s.read_logs(self.folder)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data) + "\n").encode("utf-8"))


def stamp(label):
    return hashlib.sha256(label.encode()).hexdigest()


class PortableArchive(unittest.TestCase):
    """Construct an isolated synthetic archive directly. Never invoke the exporter."""

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = root = Path(work.name)
        self.folder = folder = root / "stage6c/evidence"
        self.bank = bank = folder / "independent"
        for source in r.SOURCES:
            write_json(root / source, dict(file=source))
        for target in r.PREVIOUS.values():
            write_json(root / target, dict(mock=target))
        write_json(root / "stage6c/protocol.json", design())
        write_json(folder / "protocol.json", design())
        write_json(folder / "model.npz", {"mock": "model"})
        write_json(folder / "fit.json", {"mock": "fit"})
        spec = dict(version=1, master_seed=87, tasks=list(s.TASKS), per_task=24, max_attempts=128,
                    rejection_reasons=list(r.REASONS), source_sha256=r.sha(root / "stage6c/draw.py"))
        write_json(bank / "protocol.json", spec)
        self.attempts, self.samples, self.banks = [], [], []
        for task in s.TASKS:
            path = bank / f"t{task}.npy"
            write_json(path, {"mock": task})
            self.banks.append(dict(task=task, file_sha256=r.sha(path)))
            for attempt in range(1, 26):
                seed = (87 + 2654435761 * (1 + 10 * attempt + task)) % 2**32
                row = dict(task=task, attempt=attempt, seed=seed, rejected="placement_error")
                if attempt > 1:
                    i = attempt - 2
                    key = f"{task}:{i}"
                    row.update(index=i, rejected=None, layout_sha256=stamp("l"+key), state_sha256=stamp("s"+key))
                    self.samples.append(dict(task=task, init=i, initial_hash=stamp(key),
                                             warm_state_sha256=stamp("w"+key), max_displacement_m=.01))
                self.attempts.append(row)
        for label, rows in fixture().items():
            path = folder / label / "rollouts.jsonl"
            path.parent.mkdir(parents=True)
            path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())
        self.report = s.analyze(folder)
        write_json(folder / "results.json", self.report)
        (folder / "summary.csv").write_bytes(s.csv_bytes(self.report))
        self.seal()

    def seal(self):
        bank, folder, root = self.bank, self.folder, self.root
        ledger = bank / "attempts.jsonl"
        ledger.write_bytes("".join(json.dumps(row) + "\n" for row in self.attempts).encode())
        write_json(bank / "manifest.json", dict(banks=self.banks, per_task=24, attempts_sha256=r.sha(ledger),
                                                protocol_sha256=r.sha(bank / "protocol.json")))
        write_json(folder / "initial.json", dict(samples=self.samples, bank_sha256=r.sha(bank / "manifest.json")))
        files = {key: r.sha(folder / dest) for key, dest in r.PORTABLE.items()}
        files.update({key: r.sha(root / dest) for key, dest in r.PREVIOUS.items()})
        files["stage6c/protocol.json"] = r.sha(root / "stage6c/protocol.json")
        for path in (root / "stage6c/candidate.json", folder / "candidate.json"):
            write_json(path, dict(files=files))
        write_json(folder / "audit.json", dict(ok=True, candidate_sha256=r.sha(folder / "candidate.json"),
                                               rollouts_sha256={k: v["sha256"] for k,v in self.report["sources"].items()}))
        write_json(folder / "manifest.json", r.manifest(folder, root))

    def test_clean_archive_and_byte_tamper(self):
        self.assertFalse((self.root / "runs").exists())
        self.assertEqual(r.reproduce(self.folder, self.root), self.report)
        files = [self.folder / name for name in r.FILES] + [self.root / path for path in r.PREVIOUS.values()]
        for path in files:
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                r.reproduce(self.folder, self.root)
            path.write_bytes(raw)

    def test_wrong_warmup_scene_rejected_even_if_rehashed(self):
        self.samples[0]["initial_hash"] = stamp("other scene")
        self.seal()
        with self.assertRaisesRegex(ValueError, "wrong initial observation"):
            r.reproduce(self.folder, self.root)

    def test_malformed_ledger_or_warmup_rejected_after_rehash(self):
        for row, name, invalid in (
            (self.banks[0], "file_sha256", stamp("other bank")),
            (self.attempts[0], "rejected", "failure"),
            (self.attempts[1], "seed", 12),
            (self.attempts[2], "layout_sha256", self.attempts[1]["layout_sha256"]),
            (self.attempts[2], "index", 0),
            (self.samples[0], "init", 1),
            (self.samples[0], "max_displacement_m", .121),
        ):
            original = row[name]
            row[name] = invalid
            self.seal()
            with self.subTest(name=name), self.assertRaises(ValueError):
                r.check_bank(self.folder, self.root)
            row[name] = original


if __name__ == "__main__":
    unittest.main()
