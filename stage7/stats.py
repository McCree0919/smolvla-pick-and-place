"""Single-panel paired comparisons, candidate minus fixed control.

Every input row index must denote the same physical start in both arms, at both
policy seeds and in all conditions. The caller must verify identities before
constructing the grids. We condition on these two frozen policies and assign
equal weight to each task, start, seed and condition. The analyst must apply the
prespecified decision thresholds and multiple-testing rules outside this module.

p_greater tests a joint null of arm-label exchangeability within each start
(task, start index), independently across starts. It swaps all seeds and
conditions of a start as a unit. Equivalently, conditional on the magnitudes,
the nonzero start-level differences must have independent fair signs under the
null. Equal overall success rates alone do not imply this symmetry. p_task is a
sensitivity analysis requiring exchangeability only for whole-task swaps, with
independent signs across the ten tasks. Neither statistic treats repeated
control or noise variants of one start as independent draws. All p-values
include ties at the observed statistic and are unadjusted, one-sided tails.

The 95% interval resamples ten intact, equally sized task clusters, retaining
all within-task pairings. This follows Stage 6's exact percentile convention.
It reflects task composition in this panel. Generalizing the interval beyond
the panel requires representative independent task clusters. The enumeration
is exact, but the bootstrap's coverage remains approximate with only ten tasks.
"""
from collections import Counter
import math

import numpy as np


def _interval(task_net, n):
    """Compute integer counts of all 10**10 ordered task resamples."""
    weights = Counter(task_net)
    mass = {0: 1}
    for _ in task_net:
        next_mass = Counter()
        for step, frequency in weights.items():
            for subtotal, count in mass.items():
                next_mass[subtotal + step] += frequency * count
        mass = next_mass
    # Smallest value whose empirical CDF equals or exceeds 1/40, 39/40.
    total = len(task_net) ** len(task_net)
    ranks = [(total + 39) // 40, (39 * total + 39) // 40]
    endpoints, cumulative = [], 0
    for net, count in sorted(mass.items()):
        cumulative += count
        while len(endpoints) < 2 and cumulative >= ranks[len(endpoints)]:
            endpoints.append(100 * net / n)
    return endpoints


def _tail(deltas):
    """P(sum(random signed magnitudes) >= observed net), without simulation.

    The sum equals total magnitude minus twice the sum of magnitudes assigned
    negative signs. Count subsets whose negative weight is at most the observed
    negative weight. Zero clusters cancel from numerator and denominator.
    """
    values = [int(d) for d in deltas if d]
    if not values:
        return 1.0
    positive = sum(d for d in values if d > 0)
    negative = -sum(d for d in values if d < 0)
    if positive == 0:
        return 1.0
    # On the longer side, count the strict complementary tail via sign symmetry.
    complement = negative >= positive
    limit = positive - 1 if complement else negative
    counts = [1] + [0] * limit
    reachable = 0
    for delta in values:
        w = abs(delta)
        reachable = min(limit, reachable + w)
        for s in range(reachable, w - 1, -1):
            counts[s] += counts[s - w]
    total = 1 << len(values)
    mass = sum(counts)
    favorable = total - mass if complement else mass
    # Integer tail counts are exact. At the JSON float boundary, conservatively
    # report the smallest positive float in the event of binary64 underflow.
    return favorable / total or math.nextafter(0., 1.)


def contrast(full, baseline):
    """Compare two complete bool arrays shaped (10, starts, 2, conditions).

    The last axis has one or two levels. n counts paired binary outcomes.
    success and base_success count successes. wins and losses count discordant
    binary outcomes. Every *_net is an integer count in original axis order.
    block_net groups even then odd local start indices across tasks (zero-based).
    pp and ci95_pp use percentage points. The returned values are JSON-native.
    """
    for arm in (full, baseline):
        if (not isinstance(arm, np.ndarray) or np.ma.isMaskedArray(arm)
                or arm.dtype != np.bool_ or arm.ndim != 4 or arm.shape[0] != 10
                or not arm.shape[1] or arm.shape[2] != 2 or arm.shape[3] not in (1, 2)):
            raise ValueError("Expected complete bool arrays shaped (10, n>0, 2, 1 or 2)")
    if full.shape != baseline.shape:
        raise ValueError("Candidate and baseline must have identical shapes")
    n = int(full.size)
    delta = np.asarray(full, dtype=np.int8) - np.asarray(baseline, dtype=np.int8)
    starts = delta.sum(axis=(2, 3), dtype=np.int64)
    tasks = starts.sum(axis=1).tolist()
    net = sum(tasks)
    return dict(
        n=n,
        success=int(np.count_nonzero(full)),
        base_success=int(np.count_nonzero(baseline)),
        wins=int(np.count_nonzero(delta > 0)),
        losses=int(np.count_nonzero(delta < 0)),
        net=net,
        pp=100 * net / n,
        ci95_pp=_interval(tasks, n),
        p_greater=_tail(starts.ravel()),
        p_task=_tail(tasks),
        seed_net=delta.sum(axis=(0, 1, 3), dtype=np.int64).tolist(),
        block_net=[int(starts[:, parity::2].sum()) for parity in (0, 1)],
        condition_net=delta.sum(axis=(0, 1, 2), dtype=np.int64).tolist(),
        task_net=tasks,
    )
