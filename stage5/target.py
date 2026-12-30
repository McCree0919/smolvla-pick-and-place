"""Estimate the successful grasp EEF position from the initial agent-view RGB.

Fit with python -m stage5.target --fit. Inputs are task ID 0..9 and the fixed
camera after the same 180 degree rotation as LeRobot. No simulator state is used.
The target is the demonstrated end effector, not an object centroid.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/multi"
MODEL = ROOT / "runs/stage5/target.npz"
# (u,v,half-width,half-height), selected on train images only. Focus on
# distinctive upper bodies of bottles and avoid adjacent distractors.
BOXES = np.array([
    [192,120,13,10], [157,156,12,12], [159,139,11,16], [159,145,11,18],
    [193,114,11,21], [159,148,13,16], [191,128,10,8], [192,114,13,20],
    [192,124,9,7], [159,140,11,21],
], dtype=np.int32)
R = 6


def episodes(task, split):
    """Read only initial RGB frames, avoiding loading both full videos into RAM."""
    path = DATA / f"t{task}_{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        starts = np.flatnonzero(data["frame_index"] == 0)
        actions, states, ids = data["action"], data["state"], data["episode_index"]
    with zipfile.ZipFile(path) as archive, archive.open("camera1.npy") as raw:
        if np.lib.format.read_magic(raw) != (1, 0):
            raise ValueError("Expected NumPy v1 camera storage")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(raw)
        if fortran or shape != (len(actions), 256, 256, 3) or dtype != np.uint8:
            raise ValueError("Unexpected camera format")
        base = raw.tell()
        size = 256 * 256 * 3
        for s, e in zip(starts, [*starts[1:], len(actions)]):
            close = int(s + np.flatnonzero(actions[s:e, 6] > 0)[0])
            if close + 5 >= e:
                raise ValueError("Missing post-close state")
            raw.seek(base + int(s) * size)
            image = np.frombuffer(raw.read(size), dtype=np.uint8).reshape(256, 256, 3)
            yield image, states[close+5, :3].astype(np.float64), int(ids[s])


def patch(image, box):
    image = np.asarray(image)
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError("Expected 256x256 RGB uint8 from the initial fixed camera")
    x, y, w, h = box
    region = image[y-h-R:y+h+R, x-w-R:x+w+R]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0.85)


def locate(region, template):
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    confidence = float(scores[row, col])
    if min(row, col, 2*R-row, 2*R-col) == 0 or confidence < 0.6:
        return None

    def offset(left, mid, right):
        return np.clip(.5*(right-left)/(2*mid-left-right+1e-6), -.5, .5)

    return np.array([col-R + offset(*scores[row, col-1:col+2]),
                     row-R + offset(*scores[row-1:row+2, col])])


def centers(labels):
    """Robust, partially pooled xy prior. Keep z specific to each object."""
    means = labels.mean(axis=1)
    robust = means.copy()
    for _ in range(4):
        resid = np.linalg.norm(labels - robust[:, None], axis=-1)
        weights = np.minimum(1., .017 / np.maximum(resid, 1e-8))
        robust = (labels * weights[:, :, None]).sum(1) / weights.sum(1)[:, None]
    result = robust.copy()
    for k, point in enumerate(robust):
        nearby = np.linalg.norm(robust[:, :2] - point[:2], axis=1) < .065
        result[k, :2] = .5 * point[:2] + .5 * robust[nearby, :2].mean(0)
    # A thin box and a tall bottle may occupy the same xy neighborhood.
    result[:, 2] = np.median(labels[:, :, 2], axis=1)
    return result


def fit(path=MODEL):
    values = {"boxes": BOXES}
    targets, offsets, ids = [], [], []
    for task, box in enumerate(BOXES):
        images, labels, indices = zip(*episodes(task, "train"))
        crops = np.stack([patch(image, box) for image in images])
        template = np.median(crops[:, R:-R, R:-R], axis=0).astype(np.uint8)
        values[f"template_{task}"] = template
        uv = [locate(crop, template) for crop in crops]
        good = [point for point in uv if point is not None]
        median = np.median(good, axis=0) if good else np.zeros(2)
        offsets.append(np.stack([median if v is None else v for v in uv]))
        targets.append(labels)
        ids.extend(indices)
    labels, pixels = np.array(targets), np.array(offsets)
    centers_uv = np.median(pixels, axis=1)
    x = np.clip(pixels - centers_uv[:, None], -3., 3.).reshape(-1, 2)
    y = (labels - labels.mean(axis=1, keepdims=True))[:, :, :2].reshape(-1, 2)
    # First-order perspective prior for this camera in metres per pixel.
    # Shared slope, shrunk toward local geometry because many scenes vary by <1 px.
    reference = np.array([[0., -.0036], [.006, .001]])
    scale = 65. * np.eye(2)
    beta = np.linalg.solve(x.T @ x + scale, x.T @ y + scale @ reference)
    values.update(prior=labels.mean(axis=1), center=centers(labels), uv=centers_uv,
                  beta=beta, train_ids=np.array(ids, dtype=np.int64))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **values)
    tmp.replace(path)


class Target:
    """Return the estimated world-frame EEF xyz in metres, as float32."""
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as data:
            self.boxes, self.templates = data["boxes"], [data[f"template_{i}"] for i in range(10)]
            self.prior, self.center, self.uv = data["prior"], data["center"], data["uv"]
            self.beta, self.train_ids = data["beta"], set(data["train_ids"].tolist())

    def __call__(self, image, task):
        k = int(task)
        if not 0 <= k < len(self.templates):
            raise ValueError("LIBERO-Object task must be in 0..9")
        pos = self.center[k].copy()
        point = locate(patch(image, self.boxes[k]), self.templates[k])
        if point is not None:
            delta = np.clip(point - self.uv[k], -3., 3.) @ self.beta
            pos[:2] += np.clip(delta, -.012, .012)
        return pos.astype(np.float32)


def evaluate(path=MODEL):
    model = Target(path)
    errors = []
    for task in range(10):
        for im, truth, episode in episodes(task, "val"):
            if episode in model.train_ids:
                raise ValueError("Train/val episode overlap")
            guesses = [model.prior[task], model.center[task], model(im, task)]
            errors.append((task, episode, (guesses - truth)*1000))

    def summary(rows):
        diffs = np.stack([row[2] for row in rows])
        result = {}
        for i, name in enumerate(("per_task_mean", "robust_prior", "target")):
            e = diffs[:, i]
            result[name] = dict(mean_xyz_mm=float(np.linalg.norm(e, axis=1).mean()),
                                mean_xy_mm=float(np.linalg.norm(e[:, :2], axis=1).mean()),
                                xyz_bias_mm=e.mean(0).tolist(),
                                axis_mae_mm=np.abs(e).mean(0).tolist())
        return result

    stats = dict(model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                 label="EEF xyz at first close +5", train_episodes=len(model.train_ids),
                 val_episodes=[row[1] for row in errors], overall=summary(errors),
                 tasks={k: summary([row for row in errors if row[0] == k]) for k in range(10)})
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.fit:
        fit()
    result = evaluate()
    MODEL.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result["overall"], indent=2))
