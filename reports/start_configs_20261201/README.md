# Higher-success starting configurations for ObstacleReach

**Sharing/reproduction update:** the measured implementation has been consolidated into this
branch. The scripts now use this checkout, the active environment's `python`, and `models/`;
`ROBOJEPA_PYTHON` and `ROBOJEPA_MODELS_DIR` override those locations. Historical source hashes
and absolute raw-data paths below describe the original runs; archived patches are provenance,
not patches that need to be applied to this branch. Historical inline commands should use
`--preset legacy` plus their recorded overrides. The default is now the original N256 recipe.

**Result: 7/10 successes (70%) on fresh task/planner seeds 10–19**, versus 2/10 in the previous mixed-direction start distribution. Average episode wall time is 116.0 s; ten episode timings sum to 19.33 minutes.

## What changed

Only the start/goal direction was constrained. `--obstacle-direction left_to_right` places the start on the higher robot-base Y side of the CoffeeMachine and the goal on the lower-Y side (increasing world X in scene 0). The opposite-side geometry, obstacle, 20–35 cm distance band, endpoint anchor 5 cm below the fixture top, 3 cm clearance, model, planner and success criterion are unchanged.

This is an explicitly **direction-constrained task distribution**. The result is conditional on those starts; it is not a policy improvement or a replacement success-rate estimate for the original mixed-direction task. No obstacle was removed and no privileged waypoint or goal coordinate was supplied to the policy.

## Selection and confirmation

The prior mixed-direction benchmark had 2/2 successes in this direction and 0/8 in the reverse direction. That motivated this configuration. Before new outcomes were observed, seeds 10–19 were fixed and the promotion rule was written: screen 10–12, extend if at least 2/3 succeed, and retain every promoted seed in the denominator.

The pilot achieved 3/3. The seven subsequent confirmation episodes achieved **4/7**. These seven were not used to choose the direction. No failed seed was dropped or replaced.

## Frozen recipe

- Scene 0, CoffeeMachine, left-to-right direction; task/planner seeds 10–19.
- 1B checkpoint 300k, N64, batch16, FP16/Sage, corrected native RoboCasa proprioception.
- Horizon 2, eight executed actions, CEM 4 initial / 2 later iterations; no early stopping.
- Gaussian proposals, best sampled final plan, stage-cost weight 0.5, external/wrist objective weights 1/0; both camera inputs retained.
- 25% elites (16), action bound 0.12 m, initial std 0.07 m, std momentum 0.3, action repeat one.
- Success: final distance to the rendered goal-image pose ≤0.05 m.

## Results and timing

| Seed | Final cm | Success | Wall s | Planning s |
|---:|---:|:---:|---:|---:|
| 10 | 2.77 | yes | 111.9 | 31.0 |
| 11 | 2.50 | yes | 117.8 | 31.0 |
| 12 | 2.59 | yes | 115.8 | 31.1 |
| 13 | 31.08 | no | 125.4 | 31.1 |
| 14 | 1.38 | yes | 102.8 | 31.1 |
| 15 | 4.76 | yes | 121.4 | 31.0 |
| 16 | 2.55 | yes | 119.3 | 31.1 |
| 17 | 7.40 | no | 122.3 | 31.1 |
| 18 | 1.37 | yes | 97.9 | 31.0 |
| 19 | 16.19 | no | 124.9 | 31.2 |

Mean wall time: **116.0 s**; median 118.6 s; range 97.9–125.4 s. Mean planning time: **31.1 s**. The sum of all ten episode wall times is **19.33 minutes**. Each episode starts a fresh model and simulator process. Wall time includes loading, reset, planning, simulation and outputs, excluding small outer orchestration overhead.

Descriptive 95% Wilson interval for the conditional SR: 39.7–89.2%. Ten episodes do not establish performance across kitchens or opposite-direction starts.

## Geometry and reproducibility

All actual reset displacements were checked to follow the requested robot-base Y direction. Each scene retains the physical fixture. `summary.json` records actual reset residuals and whether the straight EEF segment intersects the fixture bounding box; this is a geometric proxy, not an exact collision/route-necessity proof. The previous raised-endpoint task could be solved by a privileged straight-to-goal controller on seed 0, so high SR here does not by itself demonstrate long-detour reasoning.

`starting_configurations.json` contains every seed, task specification, sampled endpoint pair, actual start/goal pose, and outcome. Reproduce using:

```bash
bash reports/start_configs_20261201/reproduce.sh /absolute/new/output
```

The implementation lives in the isolated sibling checkout `../robo_jepa_start_configs_20261201`; prior benchmark checkouts were preserved. The default `random` sampler is unchanged, including its RNG consumption (bitwise parity checked against the previous sampler on 20 seeds). Source hashes and checkpoint provenance are checked before and after runs. Source patch and machine-readable results are preserved alongside this report. Raw data and exact commands are under `outputs/start_configs_20261201/`.

## Prespecified lower-sample check

Seeds 13–15 were reserved for this comparison before their N64 outcomes were observed. Same task, model and CEM settings; N16 changes the derived elite count from 16 to four and consumes a different random stream. This is a small paired development check, not evidence of monotonic scaling in general.

| Seed | N16 final cm | N64 final cm | N16 wall s | N64 wall s |
|---:|---:|---:|---:|---:|
| 13 | 21.48 | 31.08 | 102.0 | 125.4 |
| 14 | 3.73 | 1.38 | 78.3 | 102.8 |
| 15 | 3.80 | 4.76 | 90.8 | 121.4 |

Matched subset success counts: N16 **2/3**, N64 **2/3**.

Matched-subset mean wall time: N16 **90.4 s**, N64 **116.5 s** (22.5% reduction). Mean planning time: N16 **8.0 s**, N64 **31.1 s**. Actual initial and goal poses matched exactly across each pair. This check provides no evidence of an N64 success-rate advantage. Lower-sample SR across all ten seeds and model-size scaling remain untested.
