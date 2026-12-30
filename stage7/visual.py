"""Estimate residual XY motion from the same initial RGB used by Stage 5.

No policy, candidate, simulator state, condition or rollout data is read. The
task argument only selects the existing Stage 5 reference patch and calibration.
"""
from functools import lru_cache
import operator

import cv2
import numpy as np

from stage5.target import Target

FIELDS = ("residual_x_m", "residual_y_m", "confidence", "peak_margin",
          "edge_similarity", "scale_minus_one", "local_contrast", "accepted")
RADIUS = 14
SCALES = (1., .88, 1.12)
# The 256 x 256 fixed agentview in LIBERO_Floor_Manipulation. Image axes
# account for the exact rotation used by the local simulator client.
FOCAL = 128. / np.tan(np.pi / 8.)
CX = 127.5
CAMERA_X = .8965773716836134
# Optical axis toward the table is (-A, 0, -B). Roll and yaw deviations
# of order 1e-6 in the reference camera are ignored.
A, B = np.array([2*.6182166934013367*.3432307541370392*2,
                 1.-4*.3432307541370392**2])
A, B = (np.array([A, B]) / np.hypot(A, B)).tolist()


@lru_cache(maxsize=1)
def _target():
    return Target()


def _gradient(gray):
    return np.stack([cv2.Sobel(gray, cv2.CV_32F, dx, dy, ksize=3)
                     for dx, dy in ((1, 0), (0, 1))], axis=-1)


@lru_cache(maxsize=10)
def _references(task):
    original = _target().templates[task]
    rows = []
    for scale in SCALES:
        half_y, half_x = np.rint(np.array(original.shape) * scale / 2).astype(int)
        template = cv2.resize(original, (2*half_x, 2*half_y), interpolation=cv2.INTER_LINEAR)
        # Exclude boundaries where gradients would require pixels beyond the template.
        rows.append((scale, half_x, half_y, template, _gradient(template)[1:-1, 1:-1].copy()))
    return rows


def _motion(x0, pixel, displacement):
    """Intersect both pinhole rays with a common horizontal plane.

    The reference grasp x coordinate provides the approximate original depth.
    Only the change is used, preserving the training reference XY bias.
    """
    u, v = (pixel - CX) / FOCAL
    du, dv = displacement / FOCAL
    depth = (CAMERA_X - x0) / (A - B*v)
    ratio = dv / (B + A*(v+dv))
    return depth * np.array([ratio, -du + (u+du)*A*ratio])


def _subpixel(left, peak, right):
    curvature = 2.*peak - left - right
    if curvature < 1e-6:
        return 0.
    return np.clip(.5*(right-left)/curvature, -.5, .5)


def measure(image, task, goal):
    """Return FIELDS as float32[8]. A rejected match always has zero correction."""
    image = np.asarray(image)
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError("expected initial 256 x 256 uint8 RGB")
    if isinstance(task, (bool, np.bool_)):
        raise ValueError("expected task index 0..9")
    try:
        task = operator.index(task)
    except TypeError as e:
        raise ValueError("expected task index 0..9") from e
    if not 0 <= task < 10:
        raise ValueError("expected task index 0..9")
    goal = np.asarray(goal, dtype=np.float64)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("expected finite Stage 5 goal XYZ")

    base = _target()
    x, y, w, h = base.boxes[task]
    r = RADIUS
    # Extra margin keeps the blur and derivative kernels inside the scene.
    ex, ey = r + w + 6, r + h + 6
    rgb = image[y-ey:y+ey, x-ex:x+ex]
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), .85)
    gradient = _gradient(gray)
    choices = []
    for scale, a, b, template, edge in _references(task):
        x0, x1 = ex-r-a, ex+r+a
        y0, y1 = ey-r-b, ey+r+b
        intensity = cv2.matchTemplate(gray[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
        similarity = cv2.matchTemplate(gradient[y0+1:y1-1, x0+1:x1-1], edge, cv2.TM_CCORR_NORMED)
        score = .76*intensity + .24*similarity - .06*abs(scale-1.)
        choices.append((score, similarity, scale, a, b))
    score, similarity, scale, a, b = max(choices, key=lambda row: float(row[0].max()))
    i, j = np.unravel_index(score.argmax(), score.shape)
    peak = float(score[i, j])
    gy, gx = np.ogrid[:2*r+1, :2*r+1]
    other = (gy-i)**2 + (gx-j)**2 >= 6**2
    runner = max(float(row[0][other].max()) for row in choices)
    margin = peak - runner
    edge = float(similarity[i, j])
    row, col = ey + i-r, ex + j-r
    contrast = float(gray[row-b:row+b, col-a:col+a].std())
    accepted = (0 < i < 2*r and 0 < j < 2*r and peak >= .66 and margin >= .075
                and edge >= .30 and contrast >= 12.)
    residual = np.zeros(2)
    if accepted:
        # Refine the peak only when a complete local neighborhood exists.
        du = _subpixel(score[i, j-1], peak, score[i, j+1])
        dv = _subpixel(score[i-1, j], peak, score[i+1, j])
        uv = base.uv[task]
        shift = np.array([j-r+du, i-r+dv]) - uv
        point = np.array([x-.5, y-.5]) + uv
        motion = _motion(base.center[task, 0], point, shift)
        # Reject out-of-support matches instead of snapping to a distractor.
        accepted = np.linalg.norm(motion) <= .065
        if accepted:
            residual = base.center[task, :2] + motion - goal[:2]

    return np.array([*residual, np.clip(peak, 0., 1.), np.clip(margin, 0., 1.),
                     np.clip(edge, -1., 1.), scale-1., min(1., contrast/64.), float(accepted)],
                    dtype=np.float32)
