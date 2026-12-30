# Predicting object motion for robot manipulation on a single RTX 5080

I built a local simulation, training and evaluation system for ten LIBERO-Object manipulation tasks. I fine-tuned two SmolVLA policies on 100 demonstrations and trained two small action-conditioned models to make decisions during closed-loop execution.

## What I built

- A counterfactual data collector that restores MuJoCo and controller state at a decision point. It verifies the common prefix and simulates alternate actions, using object positions and contact signals for training only.
- A grasp planner that forecasts object motion and finger contact through lifting, lateral transport and lowering. It compares six actions under two possible gripper responses. A paired ensemble uncertainty penalty discourages changing a known approach when the predicted advantage is small.
- A separate placement predictor that considers five actions. The base policy resumes after a bounded correction. Both decisions share a 280-step budget with the base controller.
- A paired evaluator that checks starting observations, query timing, requested and applied actions, retry behavior and episode outcomes. It reuses a trajectory only when the controllers agree throughout. I exported a self-contained dashboard with synchronized replays, an explicit failure case and all 4,800 scored records.

## What the evidence supports

The first two studies missed at least one of the prespecified criteria. For the third study, I generated 240 new physical starts from the native task sampler and verified all starts twice before evaluation. I compared five methods on 960 matched cases each, covering two fine-tuned checkpoints and both nominal and delayed closure.

The complete system succeeded on 950/960 cases (98.96%), compared with 928/960 (96.67%) for the original proportional correction. It won 29 paired cases and lost seven. The task-cluster bootstrap 95% interval for the gain was +0.52 to +4.27 percentage points. Each checkpoint gained 11 successes. Most of the improvement occurred under delayed closure.

A stronger fixed grasp already reached 945/960. The learned system added five successes with no new failures against that control, but the paired interval touched zero. The data support a system-level gain over the original proportional controller. They do not establish a reliable independent gain from each predictor.

## Scope and reproduction

This is simulation with known object categories, fixed cameras and task-specific image crops. The benchmark's terminal condition does not require stable release. The confidence intervals are study-specific. Earlier studies were retained separately. No hardware deployment or generalization to unseen object categories is claimed.

[Methods](README.md) · [Protocol](protocol.json) · [Paired results](RESULTS.md) · [Portable evidence](evidence) · [Recompute statistics](recheck.py)

**Resume version**

Built a single-GPU SmolVLA manipulation pipeline with action-conditioned grasp and placement models, achieving 98.96% vs. 96.67% for proportional correction across 960 matched LIBERO-Object simulation cases. Audited five methods with task-level bootstrap intervals and synchronized failure replays.
