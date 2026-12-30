# SmolVLA for robotic pick and place

A simulated Franka Panda follows language instructions to pick up objects and place them in a basket. A fine-tuned **SmolVLA** proposes actions, a learned model predicts how each grasp will move the object, and feedback rules adjust the motion. The final system succeeded in **628 of 640 trials (98.13%)** on five transfer objects in MuJoCo.

[![Watch the 78-second demo of a simulated Panda arm picking up objects, with matched comparisons of failed and successful grasps](docs/media/demo-poster.jpg)](https://mccree0919.github.io/smolvla-pick-and-place/)

[Watch the 78-second demo](https://mccree0919.github.io/smolvla-pick-and-place/) · [Demo chapters](docs/demo/README.md) · [Experiment data](evidence/README.md) · [中文实验记录](README.zh-CN.md)

## What changed the outcome?

The gripper sometimes closed above a lemon, knocked a cereal box flat or dropped bread on the way to the basket. Replaying the same start with one change at a time helped separate those failure modes. **The policy checkpoints and learned predictor stayed fixed throughout stages 8–10.**

| Test | Controller change | Successful trials |
| --- | --- | ---: |
| [8 · Lemon](stage8/control.py) | Estimate target height from the fixed camera and lower the grasp for short objects. | 31 → 62 of 64 |
| [8 · Cereal box](stage8/control.py) | Move above tall objects before descending with the fingers open. | 45 → 61 of 64 |
| [9 · Five transfer objects](stage9/control.py) | Detect a stalled descent over the basket and raise the placement target by 48 mm. | 309 → 312 of 320 |
| [10 · Bread](stage10/control.py) | Estimate the near edge of a compact object and center the grasp along the depth axis. | 121 → 128 of 128 |

**The largest gain came before release.** On the same 320 stage 9 cases, the stage 7C controller scored 255/320. Adding the two stage 8 changes brought it to 309/320. The placement correction reached 312/320, a combined **+17.81 percentage points** with 57 wins and zero losses against stage 7C. An extra 150 ms before opening yielded no further gain.

**Slowing the carry did little for bread.** In the [matched replay](docs/demo/README.md), the original grasp lifted the bread and then lost it in transit. A 24 mm change in the grasp position kept it in hand. On the 128 focused cases, a horizontal command cap alone left all outcomes unchanged. Combining it with centering matched centering alone, so the final controller uses only the correction.

## Final regression on fresh layouts

Each transfer object replaces the target in two LIBERO-Object scenes. The final test covers 10 scenes × 32 starts × 2 checkpoints. Each controller sees the same starts and checkpoint seeds. This test uses different layouts from the focused bread study above.

| Transfer object | Before centering | With centering |
| --- | ---: | ---: |
| Bread | 125/128 | **128/128** |
| Glass bottle | 128/128 | 128/128 |
| Soda can | 127/128 | 127/128 |
| Lemon | 124/128 | 124/128 |
| Cereal box | 121/128 | 121/128 |
| **Total** | **625/640** | **628/640** |

All three additional successes came from bread. The gain was **0.47 percentage points** with a descriptive 95% bootstrap interval of **0 to 1.09 points**. Seven of the remaining twelve failures involved the cereal box. The same controller also scored **320/320** on the ten original tasks and **320/320** with a 14-step delay on the first closure. Those two conditions share starts and are reported separately.

[Per-trial data](evidence/stage10/object.csv) · [All success counts](evidence/summary.csv) · [Paired wins, losses and intervals](evidence/contrasts.csv)

## How the robot decides

[![Two cameras, an instruction and robot state feed SmolVLA and a grasp predictor. A scripted controller executes actions in MuJoCo and receives feedback. Offline scoring runs separately.](docs/media/architecture.svg)](docs/media/architecture.png)

1. **Propose an action plan.** SmolVLA reads an English instruction, fixed and wrist RGB images and an eight-dimensional robot state. It proposes 50 actions at a time. Each action specifies a change in hand position and orientation plus a gripper command.
2. **Choose a grasp.** An [ensemble of eight networks](stage7/world.py) forecasts contact and object motion for nine candidate poses. The [calibration step](stage7c/world.py) blends most predictions with action averages. The [controller](stage7/control.py) ranks candidates and uses the expected object offset to guide transport.
3. **Execute with feedback.** Scripted rules can interrupt the plan, adjust grasp geometry, monitor the gripper and recover a stalled descent. The simulator runs at 20 Hz with a 280-step budget. Ground-truth object poses and contacts are available for training labels and offline diagnosis only.

The [training pipeline](stage4/PORTFOLIO.md) fine-tuned the 450M-parameter base model on **100 demonstrations across ten tasks** using one RTX 5080. It cached frozen visual features, trained 99.9M parameters for 3,000 updates per seed (42 and 137), and checked CUDA Graph outputs against eager execution.

## Verify the results

From the repository root, run these checks with Python 3.10+ and its standard library. They work offline without a GPU, model weights or simulator.

```sh
python -B evidence/verify.py --sources
python -B docs/demo/verify.py
```

The [evidence checker](evidence/README.md) verifies the frozen stage 8–10 files and recalculates the paired statistics from nine CSV exports. Across the three stages, **10,240 controller scores** came from **3,610 simulator runs** and **6,630 verified trajectory reuses**. Reusing a trajectory scores another controller on the same start. The second check matches all 13 demo clips to published trials and checks four paired starts.

| Experiment | Frozen protocol | Evaluation code | Trial data |
| --- | --- | --- | --- |
| 8 · Grasp height and approach | [Design](stage8/protocol.json) | [Runner](stage8/execute.py) | [Focus](evidence/stage8/focus.csv) |
| 9 · Placement and release | [Design](stage9/protocol.json) | [Runner](stage9/execute.py) | [Focus](evidence/stage9/focus.csv) · [Regression](evidence/stage9/object.csv) |
| 10 · Grasp position and transit speed | [Design](stage10/protocol.json) | [Runner](stage10/execute.py) | [Focus](evidence/stage10/focus.csv) · [Regression](evidence/stage10/object.csv) |

Replaying physics requires the original local checkpoints, start banks, simulator assets and saved traces. These large artifacts are outside the repository. See the [demo build notes](docs/demo/README.md), [simulation setup](sim/README.md) and [earlier experiments](README.zh-CN.md).

## Scope of the result

This is a custom simulation study of the **complete hybrid controller**. The five transfer meshes appear in known target regions with a calibrated camera and scene-specific reference crops. Their failures informed the later designs. Fresh layouts test repeatability on those objects. Generalization to arbitrary objects and real hardware remains open.

An episode succeeds on the first positive basket signal. The benchmark stops there, so it cannot establish stable placement after release. These results apply to this protocol and do not represent an official LIBERO leaderboard score.
