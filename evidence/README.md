# Paired results for stages 8–10

The [success counts](summary.csv) and [paired changes](contrasts.csv) come from nine untouched CSV exports. All measurements are from simulation with two fixed SmolVLA checkpoints (seeds 42 and 137). Each stage uses fresh layouts. Compare controllers **within a row**.

| Experiment | Paired cases per arm | Successes | What changed |
| --- | ---: | --- | --- |
| [8 · Lemon and cereal](stage8/focus.csv) | 128 | 76 → 107 → 123 | Baseline, adjusted grasp height, then overhead approach |
| [9 · Lemon and cereal](stage9/focus.csv) | 128 | 121 → 122 → 122 | Approach, adjusted placement height, then delayed release |
| [9 · Five transfer objects](stage9/object.csv) | 320 | 255 → 309 → 312 → 312 | Earlier controller, approach, placement, delayed release |
| [10 · Bread](stage10/focus.csv) | 128 | 121 → 128 | Placement baseline vs. grasp centering |
| [10 · Five transfer objects](stage10/object.csv) | 640 | 625 → 628 | Placement baseline vs. grasp centering |

**Stage 9.** The placement controller recovered 57 cases and lost none relative to the earlier controller on 320 matched transfer cases. Its gain over the immediately preceding approach controller was 3 cases. Delaying release by 150 ms traded one win for one loss in the focused test.

**Stage 10.** Centering recovered 7 bread cases in the focused test and 3 on separate regression layouts. The latter gain was 0.47 percentage points across all 640 transfer cases, with a descriptive 95% interval of 0 to 1.09 points. Limiting horizontal commands alone lost one regression case. Combining the limit with centering produced the same outcomes as centering alone.

All four arms reached 320/320 in each native panel for [stage 9 normal](stage9/clean.csv), [stage 9 delayed](stage9/delay.csv), [stage 10 normal](stage10/clean.csv) and [stage 10 delayed](stage10/delay.csv). Each stage's two native panels share starts. The delayed condition overrides the first 14 steps of closure. The episode ends on the first basket success signal or after 280 steps at 20 Hz. The tests do not measure stability after release or real-world performance.

## Check the results

Run from the repository root with Python 3.10+ and the standard library.

```sh
python -B evidence/verify.py
```

Add `--sources` to compare all 34 stage 8–10 source and protocol files against the frozen SHA-256 values. The default command also works with just this evidence folder.

The script checks the file digests and full paired grids, recovers each A export by selecting its two arms from B, then recomputes all group counts, paired differences and intervals. The [manifest](manifest.json) records the original run paths, SHA-256 values and audit counts. The frozen protocols and source fingerprints are in the [stage 8](stage8/lock.json), [stage 9](stage9/lock.json) and [stage 10](stage10/lock.json) locks. With the original workspace available, append `--archive PATH` to check the listed source files against the manifest.

The expected total is **10,240 scores from 3,610 simulator executions and 6,630 verified replays**. In each stage, B includes A. Counting B once plus the independent C panels avoids double counting. A `reused` value of 1 records that the original runner matched the full action sequence and feedback schedule to an existing trajectory. The public checker verifies reported outcome and step agreement. Raw trajectory replay requires the original local data.

## Reading the tables

- A case pairs `task`, `init` and `seed` within one stage and panel. Stage 8 has a single transfer panel. In later stages, the focus files also use `panel=object` and occupy separate layout ranges from the regression files.
- Transfer task IDs map to soda can (0, 5), bread (1, 8), bottle (2, 4), lemon (3, 6) and cereal box (7, 9). The native panels retain the original LIBERO-Object task IDs. Groups overlap. Use `group=all` for panel totals.
- `base` and `full` denote the stage 7C reference. `height` adds grasp-height correction, `path` also changes the approach, and `place` adds a placement correction on stalled descents. `release` adds a release delay. Stage 10 starts from `place` and tests depth correction (`center`), a horizontal command cap (`slow`) and their combination (`both`).
- A win changes failure to success. A loss reverses that change. Differences and interval endpoints are in percentage points. The empirical bootstrap resamples layouts within each task, keeping both checkpoints together. The verifier computes exact percentile bounds by counting possible sums. Intervals are descriptive for these tasks and a zero-width interval does not establish equivalence.
