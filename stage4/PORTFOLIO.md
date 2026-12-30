# Adaptive replanning for language-guided manipulation

**SmolVLA · PyTorch · CUDA Graphs · LIBERO-Object · MuJoCo · single RTX 5080**

A tabletop arm receives a pick-and-place instruction, a fixed camera view, a wrist view and its own state. The policy proposes 50 actions at a time. The controller has to decide how long to follow that plan and when to interrupt a failed grasp.

## What I built

- Fine-tuned the 450M-parameter SmolVLA base model twice on 100 demonstrations across 10 tasks. Cached frozen visual features, trained 99.9M parameters for 3,000 updates per seed, and checked CUDA Graph outputs against eager execution. Peak PyTorch allocation during policy training was 6.42 GiB.
- Trained a 379K-parameter action-conditioned dynamics model to predict visual features, end-effector position, gripper aperture and an empty-grasp proxy 5 to 30 steps ahead. It uses compressed features from both cameras and only the candidate actions available before each prediction target.
- Implemented an adaptive controller that keeps short feedback intervals on approach and extends them during stable transport. Added a separate recovery routine that can open the gripper, lift and retreat once, using part of the same 280-step budget.
- Logged and checked 880 simulation episodes across a six-controller main experiment and a separate five-controller follow-up. Paired starts, checkpoint seeds, control budgets and noise at matching control times. Reconstructed the control decisions from stored plans and states.

## Main experiment

| Controller | Nominal success | Policy calls | Delayed-close success | Policy calls |
| --- | ---: | ---: | ---: | ---: |
| Fixed 10 | 52/60 | 979 | 12/20 | 413 |
| Fixed 30 | 42/60 | 393 | 12/20 | 146 |
| Gripper rule with retry | 53/60 | 710 | 14/20 | 287 |
| Learned scheduling only | 52/60 | 850 | 12/20 | 387 |
| Fixed 10 with predictive retry | 50/60 | 976 | 13/20 | 399 |
| Learned scheduling with predictive retry | 50/60 | 850 | 14/20 | 366 |

**Efficiency.** Scheduling alone reduced policy calls by 13.2% on the 60 matched nominal trials. Every paired outcome agreed. Mean calls fell by 2.15 per episode, with a task-cluster bootstrap 95% interval of 1.70 to 2.57 fewer calls. Total recorded query time including the dynamics model fell from 40.89 s to 36.93 s. The time excludes queueing and simulation.

**Recovery.** The primary comparison was the full controller against fixed 10 on nominal starts. It lost two successes, a difference of −3.3 percentage points with a task-cluster 95% interval of [−8.3, 0.0]. When the first close command was blocked for 14 steps, it gained two successes on 20 matched trials. The simple gripper rule also achieved 14/20 while using fewer calls. These observations do not establish a general success-rate advantage.

**Failure analysis.** In a milk rollout, the base policy was preparing to regrasp when the controller interrupted it. That observation motivated a guard that defers retreat if the policy requests opening and the dynamics model predicts opening and descent. The follow-up used other starts and the same weights, with both conditions reported separately.

| Follow-up controller | Nominal success | Policy calls | Delayed-close success | Policy calls |
| --- | ---: | ---: | ---: | ---: |
| Fixed 10 | 35/40 | 631 | 32/40 | 742 |
| Learned scheduling with retry | 35/40 | 532 | 35/40 | 625 |
| Deferred retry | 35/40 | 530 | 34/40 | 627 |
| Learned scheduling only | 35/40 | 536 | 31/40 | 665 |
| Gripper rule with retry | 37/40 | 403 | 30/40 | 564 |

The follow-up reproduced the reduction in nominal policy calls, from 631 to 536 (−15.1%), with identical outcomes in 40 matched trials. The gripper rule had the best nominal sample result in both studies, but scored 30/40 under delayed closure in the second study. The full controller scored 35/40 against 32/40 for fixed 10 under that fault, a paired difference of +7.5 percentage points with a 95% interval of [0.0, 15.0]. Deferring retreat traded one nominal win for one loss and cost one additional delayed-close success. I kept this variant experimental.

## How to audit it

Run `python -m stage4.recheck` from the repository root to reproduce the tables from the recorded logs with the Python standard library. With the trained local checkpoints installed, run the following command to replay the milk comparison in a fresh simulation.

```powershell
.\run.ps1 -m stage4.play --task 7 --init 48 --seed 42 --arms fixed10 full guarded
```

The study covers ten simulated pick-and-place tasks with a fixed catalog of objects. Seeds share layouts, and reference demonstrations may overlap the finite layout pool. The dynamics model predicts latent features and state. Real hardware and general-purpose video generation remain outside this evaluation.

[Scores](evidence/summary.csv) · [Main protocol](protocol.json) · [Follow-up protocol](holdout.json) · [Implementation](control.py) · [Verification](verify.py)
