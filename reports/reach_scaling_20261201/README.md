# ObstacleReach scaling and starting-configuration search

**Sharing/reproduction update:** the measured implementation has been consolidated into this
branch. The scripts now use this checkout, the active environment's `python`, and `models/`;
`ROBOJEPA_PYTHON` and `ROBOJEPA_MODELS_DIR` override those locations. Historical source hashes
and absolute raw-data paths below describe the original runs; archived patches are provenance,
not patches that need to be applied to this branch. Historical inline commands should use
`--preset legacy` plus their recorded overrides. The default is now the original N256 recipe.

**Found 10/10 observed successes** on seeds 10–19 with `higher_closer`. Mean episode wall time: **106.5 s**; summed ten-episode time: **17.74 minutes**.

Changes relative to the previous 7/10 left-to-right recipe:

- `obstacle_clearance`: `0.03` → `0.01`.
- `obstacle_endpoint_below_top`: `0.05` → `0.02`.

Actual reset poses are recorded alongside requested sampler targets. Maximum start/goal reset residual in this selected set: 7.50 cm. As in the baseline, success is measured against the actual rendered goal-image pose, not the requested sampler target.

## Results and timing

| Configuration | Completed success | Mean wall s | Mean planning s | Evaluated seeds |
|---|---:|---:|---:|---|
| Previous 1B/N64 left-to-right | 7/10 | 116.0 | 31.1 | 10–19 |
| 4b_n64 | 0/1 | 207.8 | 92.8 | 13 |
| higher_closer | 10/10 | 106.5 | 30.7 | 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 |
| higher_endpoints | 0/1 | 124.8 | 31.1 | 13 |
| lower_100m_n16 | 4/5 | 80.1 | 2.0 | 10, 11, 12, 13, 14 |
| lower_100m_n64 | 2/2 | 80.0 | 6.8 | 10, 11 |
| n256 | 9/10 | 208.6 | 122.5 | 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 |

The early feasibility screens are deliberately enriched for known failures and stop once 10/10 is ruled out. The lower-budget grid instead completes every prespecified seed; compare its cells on their common five-seed subset. All completed episodes and failed candidates are included. Wall times include fresh model/simulator startup, reset, planning, execution and outputs; total times sum episode wall times and exclude gaps between invocations.

## Does scaling solve it?

The completed original-geometry comparison is N64 **7/10** versus N256 **9/10**, on exactly the same seeds 10–19. Rescued seeds: [13, 17, 19]; regressions: [11]. Mean N256 wall time is 208.6s, summing to 34.76 minutes for ten episodes. The initial six-episode check was extended to all ten at the user's request. See `n256_comparison.md` for the full paired table.

4B/N64 improved seed 13 from31.08cm to11.20cm but still failed, so its screen stopped at0/1. This rules out 10/10 for that tested setting, not a benefit from larger models generally. 4B used batch8 because a previous batch16 attempt exceeded memory; its released checkpoint is450k versus1B at300k, so training duration also differs. 2B,8B,larger sample budgets, and combined model/sample increases were not evaluated.

## Per-seed outcomes

| Candidate | Seed | Final cm | Success | Wall s |
|---|---:|---:|:---:|---:|
| 4b_n64 | 13 | 11.20 | no | 207.8 |
| higher_closer | 10 | 2.10 | yes | 110.8 |
| higher_closer | 11 | 1.81 | yes | 115.3 |
| higher_closer | 12 | 3.20 | yes | 102.4 |
| higher_closer | 13 | 4.72 | yes | 119.3 |
| higher_closer | 14 | 0.73 | yes | 116.0 |
| higher_closer | 15 | 4.17 | yes | 101.9 |
| higher_closer | 16 | 1.54 | yes | 95.3 |
| higher_closer | 17 | 2.40 | yes | 104.2 |
| higher_closer | 18 | 2.02 | yes | 97.3 |
| higher_closer | 19 | 1.58 | yes | 102.2 |
| higher_endpoints | 13 | 11.88 | no | 124.8 |
| lower_100m_n16 | 10 | 2.08 | yes | 80.9 |
| lower_100m_n16 | 11 | 2.02 | yes | 79.9 |
| lower_100m_n16 | 12 | 5.23 | no | 69.8 |
| lower_100m_n16 | 13 | 4.03 | yes | 81.3 |
| lower_100m_n16 | 14 | 4.55 | yes | 88.8 |
| lower_100m_n64 | 10 | 3.95 | yes | 78.3 |
| lower_100m_n64 | 11 | 0.36 | yes | 81.8 |
| n256 | 10 | 1.00 | yes | 206.4 |
| n256 | 11 | 6.22 | no | 215.9 |
| n256 | 12 | 1.23 | yes | 214.4 |
| n256 | 13 | 4.57 | yes | 216.5 |
| n256 | 14 | 1.29 | yes | 184.4 |
| n256 | 15 | 3.76 | yes | 209.5 |
| n256 | 16 | 0.68 | yes | 210.4 |
| n256 | 17 | 3.76 | yes | 214.0 |
| n256 | 18 | 1.94 | yes | 206.1 |
| n256 | 19 | 2.29 | yes | 207.9 |

## Scope and reproducibility

The fixed ten seeds 10–19 are a development benchmark: geometry was selected using known failures, followed by all ten for any perfect-score candidate. No failed seed was replaced. A10/10 result is observed performance on this set, not a guarantee of100% true SR or an untouched holdout estimate. The descriptive Wilson95% interval for10/10 is72.2–100%.

All candidates retain the CoffeeMachine fixture, scene 0, left-to-right task direction, horizon 2, eight executed actions, and success at final goal-image-pose distance ≤ 5 cm. No early stopping on success, privileged waypoint or goal coordinate was added to the policy. Raised endpoints and reduced clearance change the task distribution and may make obstacle avoidance easier; these results do not establish performance on default mixed-direction ObstacleReach or prove complex detour reasoning.

Scaling checks were verified to use exactly identical actual start and goal poses to the N64 baseline. Source hashes, resolved settings, final metric, and eight-action completion were checked for all runs. The measured runs used a frozen implementation throughout. Raw runs, commands, checkpoints provenance and protocol are under `outputs/reach_perfect_20261201/`; the original source snapshot is retained in isolated sibling checkout `../robo_jepa_start_configs_20261201`, and its implementation is now consolidated into this branch.

Reproduce the selected recipe:

```bash
bash reports/reach_scaling_20261201/reproduce_winner.sh /absolute/new/output
```

## Current branch and paused work

The original N256 recipe is now the default for `obstacle_reach`; `--preset legacy` retains previous defaults. The integrated branch ran 64 unit tests with one GPU-specific skip, and reproduction dry-runs match both recorded recipes. No integrated-branch GPU benchmark was rerun.

The smaller-model sweep is stopped at the user’s request: 100M/N16 completed 4/5; 100M/N64 completed 2/2 so far; 1B/N16 has not run on the new easier geometry. These partial cells do not establish a general model-size advantage. No speculative-decoding code was included.
