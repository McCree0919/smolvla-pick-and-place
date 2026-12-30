# Testing action-conditioned dynamics for robot manipulation

I evaluated whether predicting object motion before committing to a grasp or placement improves two fine-tuned SmolVLA policies on LIBERO-Object. Training and evaluation ran on one local RTX 5080 and a local CPU.

## Implementation

- Reconstructed 280 historical pre-grasp simulator states and collected 3,360 labeled action and actuator outcomes. Trained an ensemble of eight small networks to predict gripper response, object motion and finger contact across six closed-loop grasp options.
- Trained a second ensemble on 276 eligible historical carrying states, each branched into five placement choices. The planner uses proprioception and the policy's current action proposal. Simulator object positions and contacts serve as training labels only.
- Matched the same starts, checkpoints, inference noise and 280-step budget across five methods. Replayed each controller against a stored trace and ran a fresh simulation on any action divergence. Checked both camera inputs, action timing, intervention events and terminal outcomes.
- Prespecified success and stability criteria and kept the initial study and the follow-up separate. Recomputed paired task-level bootstrap intervals with a portable Python verifier.

## Findings

The first grasp experiment reached 385/400, compared with 378/400 for the original proportional correction. A constant 42 mm clearance with a pre-lift gripper check reached 394/400.

In the follow-up, 720 paired cases per method covered ten tasks, eighteen starts per task, two checkpoints and two actuation conditions. There were 3,600 scoring records from 1,535 distinct simulator runs. The complete approach reached 711/720 (98.75%), compared with 698/720 (96.94%) for proportional correction. It won 14 discordant pairs and lost one. The 95% task-cluster interval for the difference was [0.00, 4.44] percentage points. This missed the prespecified stability requirement.

The placement predictor reduced mean endpoint position error from 18.43 mm to 10.57 mm on held-out historical branches. It changed 42 placement decisions without changing any episode's success relative to the grasp-only model. Ten of the thirteen net additional successes over the proportional controller were also achieved in aggregate by a context-free prior. These ablations limit how much improvement can be attributed to learned dynamics.

## Scope

Simulation only, with known object categories, fixed cameras and manually selected image regions. Nine of the thirteen net gains came from butter. The benchmark checks entry into the basket and does not require stable release. No real-robot transfer or general advantage over fixed control has been established.

[Protocol](protocol.json) · [Full results](RESULTS.md) · [Recompute archived statistics](recheck.py) · [Run-level evidence](evidence)
