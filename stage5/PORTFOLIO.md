# Closed-loop grasp correction for SmolVLA

**Robot manipulation in simulation · LIBERO-Object · PyTorch · MuJoCo · one RTX 5080**

A pick-and-place policy can reach the right object, close slightly off center and lift an empty gripper. I built a controller that intervenes just before the first grasp. It estimates the grasp location from demonstrations and the initial camera image, corrects the approach every three steps, checks finger motion and hands control back to SmolVLA after a short lift.

## What changed

I reused two SmolVLA checkpoints fine-tuned locally on 100 demonstrations across 10 tasks. In [earlier experiments](../stage4/PORTFOLIO.md), a learned predictor changed both replanning and recovery. In all 160 matched comparisons with the gripper heuristic, actions diverged as early as step 10, before grasping. I kept the baseline approach intact and moved the intervention to the grasp itself.

I fitted a visual target estimator and an action-conditioned three-step displacement model. The predictive controller solves for a short movement toward the target and blends it with proportional feedback. A second controller uses the same target and gripper logic with proportional feedback alone. Neither receives simulator object coordinates or fault labels.

## Evaluation

The [protocol](protocol.json) fixed the primary comparison before evaluation. Four controllers ran on 10 tasks, six initial states, two checkpoint seeds and two conditions. The stress test blocked gripper closure for 14 steps. All 960 rollouts counted toward the results, each with a 280-step limit.

| Controller | Normal | Blocked closure | Equally weighted | Policy queries |
| --- | ---: | ---: | ---: | ---: |
| Original heuristic | 103/120 | 96/120 | 82.92% | 3,006 |
| Heuristic with wait | 103/120 | 95/120 | 82.50% | 2,885 |
| Predictive correction, primary | 117/120 | 113/120 | 95.83% | 2,033 |
| Proportional correction | 119/120 | 115/120 | 97.50% | 2,044 |

Predictive correction rescued 36 episodes and lost five relative to the original heuristic. The gain was **12.92 percentage points** with a paired task-cluster bootstrap 95% interval of **+7.08 to +18.75 points**. Every prespecified seed-by-layout block gained successes across both conditions. Matching camera observations, state, policy proposals and actions were verified up to the intervention. Query counts include exact cache hits. Wall-clock speedup was not measured.

Removing learned dynamics yielded four more successes. The predictive-minus-proportional interval spans −5.42 to +1.67 points, leaving the value of dynamics alone unresolved. For the current setup I would use proportional correction and investigate predicting whether the object stays in the gripper after lift. The study covers known objects, manually selected camera regions and simulated faults. Training layouts can overlap test layouts. No real-robot or novel-object performance was measured.

## Résumé bullet

- Built a closed-loop grasp controller for fine-tuned SmolVLA on one RTX 5080, raising simulated pick-and-place success from 82.9% to 95.8% versus a gripper-aware baseline across 240 matched cases and validating the design in a 960-rollout, four-arm study.

[Recompute the statistics](recheck.py) · [Paired results](evidence/summary.csv) · [Controller](control.py) · [Reproduction guide](README.md)
