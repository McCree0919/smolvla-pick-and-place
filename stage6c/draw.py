"""Freeze fresh LIBERO-Object reset states without rendering or running a policy.

Use the simulator's Python for --per-task N --seed S or --verify. The offline
--check path and load_starts() need only NumPy. Rows are raw pre-warmup states.
Independently replay through sim.multi_worker.Scene using the established reset
seed and ten open-gripper stabilization steps before evaluating any controller.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = range(10)
WIDTH = 110
REASONS = ("placement_error", "nonfinite", "invalid_quaternion", "already_solved",
           "official_duplicate", "draw_duplicate")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def protocol(seed, n):
    if type(seed) is not int or not 0 <= seed < 2**32 or type(n) is not int or not 1 <= n <= 1_000_000:
        raise ValueError("Specify an unsigned 32-bit seed and a positive per-task count up to 1000000")
    return dict(version=1, master_seed=seed, per_task=n, max_attempts=4*n+32,
                tasks=list(TASKS), rejection_reasons=list(REASONS),
                seed_rule="(master + 2654435761 * (1 + 10*attempt + task)) mod 2^32. Attempt 0 constructs the scene.",
                duplicate_key="Same-task seven free-joint poses in simulator order, excluding robot joints",
                state="float64 [time=0, qpos(58), qvel(51)=0] immediately after reset, before any control step",
                initialization_noise="default", control_freq=20, hard_reset=False,
                source_sha256=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))


def seed_for(spec, task, attempt):
    # Odd multiplier permutes uint32. Capped attempt indices cannot wrap the domain.
    return (spec["master_seed"] + 2654435761 * (1 + 10*attempt + task)) % 2**32


def state_error(x):
    if x.dtype != np.dtype("<f8") or x.shape != (WIDTH,):
        raise ValueError("Unexpected LIBERO state layout")
    if not np.isfinite(x).all():
        return "nonfinite"
    if x[0] != 0 or np.any(x[59:] != 0) or not np.allclose(x[8:10], [.020833,-.020833], atol=1e-7, rtol=0):
        raise ValueError("Expected raw pre-step Panda reset. Check simulator versions and configuration")
    norms = np.linalg.norm(x[10:59].reshape(7,7)[:,3:], axis=1)
    if not np.allclose(norms, 1., atol=1e-5, rtol=0):
        return "invalid_quaternion"
    return None


def layout(x):
    # Canonicalize signed zero and the quaternion q versus -q ambiguity.
    poses = x[10:59].reshape(7,7).copy()
    q = poses[:,3:]
    q[q[np.arange(7), np.abs(q).argmax(axis=1)] < 0] *= -1
    poses[poses == 0] = 0.
    return sha(poses.tobytes())


def collect(spec, task, official, draw_once, record):
    if official.shape != (50,WIDTH) or any(state_error(x) for x in official):
        raise ValueError("Official task bank is inconsistent with the pinned simulator")
    prior = {layout(x) for x in official}
    seen, rows = set(), []
    for attempt in range(1, spec["max_attempts"]+1):
        seed = seed_for(spec, task, attempt)
        x, solved = draw_once(seed)
        row = dict(task=task, attempt=attempt, seed=seed)
        reason = "placement_error" if x is None else state_error(x)
        if x is not None:
            row["state_sha256"] = sha(x.tobytes())
        if not reason:
            key = row["layout_sha256"] = layout(x)
            if solved:
                reason = "already_solved"
            elif key in prior:
                reason = "official_duplicate"
            elif key in seen:
                reason = "draw_duplicate"
            else:
                seen.add(key)
                row["index"] = len(rows)
                rows.append(x.copy())
        row["rejected"] = reason
        record(row)  # Record rejected attempts before drawing any replacement.
        if len(rows) == spec["per_task"]:
            return np.stack(rows)
    raise RuntimeError(f"Task {task} exhausted the fixed attempt budget")


def native(spec, record):
    # Lazy import keeps offline checks independent of the simulator and torch.
    from importlib.metadata import version
    sys.path.insert(0, str(ROOT / "sim"))
    import worker
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = worker.benchmark.get_benchmark_dict()["libero_object"]()
    if suite.get_num_tasks() != len(TASKS):
        raise ValueError("Unexpected task count")
    versions = {p: version(p) for p in ("numpy","mujoco","hf_libero","robosuite")}
    for task in TASKS:
        selected = suite.get_task(task)
        bddl = Path(suite.get_task_bddl_file_path(task))
        official = np.asarray(suite.get_task_init_states(task))
        np.random.seed(seed_for(spec,task,0))
        env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False,
                         control_freq=spec["control_freq"], initialization_noise=spec["initialization_noise"],
                         hard_reset=spec["hard_reset"])
        try:
            def draw_once(seed):
                env.seed(seed)
                # Bypass ControlEnv.reset's unbounded retry on underlying exceptions.
                try:
                    env.env.reset()
                except worker.RandomizationError:
                    return None, False
                return env.get_sim_state().copy(), env.check_success()

            states = collect(spec, task, official, draw_once, record)
        finally:
            env.close()
        yield task, states, dict(task=task, instruction=selected.language, packages=versions,
                                 bddl_sha256=sha(bddl.read_bytes()), official_sha256=sha(official.tobytes()))


def load_starts(directory, task):
    if task not in TASKS:
        raise ValueError("Invalid task")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    path = directory / f"t{task}.npy"
    entry = manifest["banks"][task]
    if entry["task"] != task or sha(path.read_bytes()) != entry["file_sha256"]:
        raise ValueError(f"Task {task} file mismatch")
    states = np.load(path,allow_pickle=False)
    if states.shape != (manifest["per_task"],WIDTH) or any(state_error(x) for x in states):
        raise ValueError(f"Invalid state bank for task {task}")
    return states


def create(directory, spec):
    directory.mkdir(exist_ok=False, parents=True)
    proto = encoded(spec)
    with (directory / "protocol.json").open("xb") as out:
        out.write(proto)
    banks = []
    attempts = directory / "attempts.jsonl"
    with attempts.open("xb") as log:
        def record(row):
            log.write(encoded(row))
            log.flush()

        for task, states, info in native(spec,record):
            file = directory / f"t{task}.npy"
            with file.open("xb") as out:
                np.save(out,states,allow_pickle=False)
            banks.append(dict(**info, file_sha256=sha(file.read_bytes())))
    manifest = dict(banks=banks, per_task=spec["per_task"], protocol_sha256=sha(proto),
                    attempts_sha256=sha(attempts.read_bytes()))
    with (directory / "manifest.json").open("xb") as out:
        out.write(encoded(manifest))


def check(directory, redraw=False):
    proto = (directory / "protocol.json").read_bytes()
    spec = json.loads(proto)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    log = (directory / "attempts.jsonl").read_bytes()
    if (spec != protocol(spec["master_seed"],spec["per_task"]) or
            manifest["protocol_sha256"] != sha(proto) or manifest["attempts_sha256"] != sha(log)
            or manifest["per_task"] != spec["per_task"] or len(manifest["banks"])!=len(TASKS)):
        raise ValueError("Draw protocol or manifest mismatch")
    ledger = iter(log.splitlines())
    total = 0
    for task in TASKS:
        arrays = load_starts(directory,task)
        seen = set()
        for attempt in range(1,spec["max_attempts"]+1):
            row = json.loads(next(ledger,b"{}"))
            if (row.get("task"),row.get("attempt"),row.get("seed")) != (task,attempt,seed_for(spec,task,attempt)):
                raise ValueError("Draw log order or seed mismatch")
            total += 1
            if row["rejected"] is not None:
                if row["rejected"] not in REASONS or "index" in row:
                    raise ValueError("Unknown or malformed rejection")
                continue
            x = arrays[len(seen)]
            key = layout(x)
            if (row.get("index")!=len(seen) or key in seen or row["layout_sha256"]!=key
                    or row["state_sha256"]!=sha(x.tobytes())):
                raise ValueError(f"Duplicate or altered start in task {task}")
            seen.add(key)
            if len(seen)==len(arrays):
                break
        if len(seen)!=len(arrays):
            raise ValueError("Wrong accepted count")
    if next(ledger,None) is not None:
        raise ValueError("Excess ledger rows")
    if redraw:
        expected = iter(log.splitlines(keepends=True))
        def compare(row):
            if encoded(row)!=next(expected,None):
                raise ValueError(f"Attempt mismatch {row['task']}/{row['attempt']}")
        for task, states, meta in native(spec,compare):
            saved = manifest["banks"][task]
            if any(saved[k]!=v for k,v in meta.items()) or states.tobytes()!=load_starts(directory,task).tobytes():
                raise ValueError(f"Redraw mismatch for task {task}")
        if next(expected,None) is not None:
            raise ValueError("Redraw ended prematurely")
    accepted = len(TASKS)*spec["per_task"]
    print(f"Verified {accepted} accepted and {total-accepted} rejected attempts. Native redraw: {redraw}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--per-task",type=int)
    mode.add_argument("--verify",action="store_true",help="Check files and repeat native draws, without saving")
    mode.add_argument("--check",action="store_true",help="Offline consistency checks without native draws")
    args=p.parse_args()
    if args.per_task is not None:
        if args.seed is None:
            p.error("--seed is required for new draws")
        create(args.out,protocol(args.seed,args.per_task))
    elif args.seed is not None:
        p.error("Use the seed recorded in the existing protocol")
    check(args.out,redraw=args.verify)


if __name__ == "__main__":
    main()
