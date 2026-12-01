# Short-horizon ObstacleReach experiments — 2026-12-01

**Sharing/reproduction update:** the measured implementation has been consolidated into this
branch. The scripts now use this checkout, the active environment's `python`, and `models/`;
`ROBOJEPA_PYTHON` and `ROBOJEPA_MODELS_DIR` override those locations. Historical source hashes
and absolute raw-data paths below describe the original runs; archived patches are provenance,
not patches that need to be applied to this branch. Historical inline commands should use
`--preset legacy` plus their recorded overrides. The default is now the original N256 recipe.

Follow-up: the [ten-rollout 1B/N64 benchmark](benchmark_10.md) measured **2/10 successes (20%)**, **115.3 s mean episode wall time**, and **19.2 min summed episode time**. See that report for the fixed seeds, reuse provenance and timing breakdown.

Exploratory task and planner screening. Success is final distance to the goal-image pose ≤5 cm; all episodes run to their declared execution budget. Counts below are development results, not unbiased population SR estimates. No forward-pass acceleration was introduced.

## Findings and recommendation

The raised-endpoint H2/eight-action variant succeeds on development seed 0 in **113.4 s**, versus **274.1 s** for the matched default-task H5/18-action reference: **2.42× faster end to end** and **5.19× faster planning**. Simply shortening the unchanged task fails. This is a joint task/planning-budget result, not an isolated effect of endpoint height or horizon.

All rows below use scene/task seed 0, 1B/N64, batch16, CEM 4/2 and the same inference settings:

| Task configuration | Horizon / actions | Final cm | Planning s | Wall s |
|---|---:|---:|---:|---:|
| Default geometry | 5 / 18 | 1.45 | 160.9 | 274.1 |
| Default geometry, short budget | 2 / 8 | 34.37 | 31.0 | 127.3 |
| 20–35 cm band, original height | 3 / 10 | 2.56 | 55.2 | 148.8 |
| 20–35 cm band, 5 cm below top | 2 / 8 | 1.67 | 31.0 | 113.4 |

The fast variant is suitable for development screening and selected demonstrations, **not yet a robust model-scaling benchmark**. On development task seeds 0–2, 100M/N64 succeeds 2/3, while 1B/N16 and 1B/N64 each succeed 1/3. These small, reused development samples do not establish population differences.

### Selected scaling demonstrations

All use the raised-endpoint H2/eight-action task, CEM 4/2 and planner seed equal to task seed:

| Task seed | Comparison | Final cm, smaller → larger | Wall s, smaller → larger |
|---|---|---:|---:|
| 0 | 100M → 1B, both N16 | 5.38 → 4.44 | 70.7 → 85.3 |
| 0 | N16 → N64, both 100M | 5.38 → 3.08 | 70.7 → 80.8 |
| 1 | N16 → N64, both 100M | 32.22 → 4.73 | 82.8 → 87.2 |

The seed-0 model-size result is close to the 5 cm boundary: a useful fixed-seed demonstration, not strong evidence of a general capacity advantage. The seed-1 sample-count success did **not** replicate with planner RNG 101: N16/N64 finished at 25.83/22.56 cm, both failures (84.3/86.8 s). Samples also change elite count under the fixed 25% elite fraction and consume different random streams; these are complete CEM-budget comparisons, not nested fixed-candidate-bank comparisons.

### CEM and larger-model checks

- On upper-endpoint seed 1, increasing CEM from 4/2 to 6/4 worsened final distance from 12.46 to 22.62 cm and increased wall time from 119.8 to 145.8 s. Keep 4/2 for this screen; no general optimizer optimum is claimed.
- Extending 1B/N64 from eight to ten actions improved seed 1 from 12.46 to 9.17 cm, still a failure, at 119.8→137.9 s. N16 also failed at ten actions (25.85 cm). The final N64 action had 38 guarded controller substeps and a 12.2 cm command residual.
- 4B/N64 with batch8 failed seed 2 at 24.11 cm in 202.5 s. The batch16 attempt ran out of memory. This is not evidence that larger models reliably solve the task; the retry's different batch size also precludes an isolated model-size timing comparison.
- N256 was considered, then deferred in favor of the cheaper execution-budget and CEM checks. No N256 result is claimed.

### Run the demonstration

The script uses the isolated corrected-proprioception checkout and requires a new absolute output directory:

```bash
bash reports/short_reach_20261201/reproduce.sh /absolute/new/seed1_sample_demo
TASK_SEED=0 MODEL_SIZE=100m bash reports/short_reach_20261201/reproduce.sh /absolute/new/seed0_100m
TASK_SEED=0 MODEL_SIZE=1b bash reports/short_reach_20261201/reproduce.sh /absolute/new/seed0_1b
```

`PLANNER_SEED_OFFSET=100` reproduces the alternate RNG condition. Each command runs N16 and N64. Use these as selected development cases and retain separate held-out tasks for SR/model-scaling claims.

## Complete measured results

Wall time includes simulator/model startup, reset, planning, action execution, and trial output generation. Planning time is the sum of measured CEM decisions. One GPU experiment ran at a time; times are single-episode measurements, not repeated microbenchmarks.

| Run | Task seed | Planner offset | Batch | H / actions | Final cm | Success | Planning s | Wall s |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| coffee_default_h2_1b_n64_s0 | 0 | 0 | 16 | 2 / 8 | 34.37 | no | 31.0 | 127.3 |
| coffee_default_h5_1b_n64_s0 | 0 | 0 | 16 | 5 / 18 | 1.45 | yes | 160.9 | 274.1 |
| coffee_h3_1b_n64_s0 | 0 | 0 | 16 | 3 / 10 | 2.56 | yes | 55.2 | 148.8 |
| coffee_upper_h2_100m_n16_s0 | 0 | 0 | 16 | 2 / 8 | 5.38 | no | 2.0 | 70.7 |
| coffee_upper_h2_100m_n16_s1 | 1 | 0 | 16 | 2 / 8 | 32.22 | no | 2.0 | 82.8 |
| coffee_upper_h2_100m_n16_s1_rng101 | 1 | 100 | 16 | 2 / 8 | 25.83 | no | 2.0 | 84.3 |
| coffee_upper_h2_100m_n64_s0to2 | 0 | 0 | 16 | 2 / 8 | 3.08 | yes | 6.9 | 80.8 |
| coffee_upper_h2_100m_n64_s0to2 | 1 | 0 | 16 | 2 / 8 | 4.73 | yes | 6.9 | 87.2 |
| coffee_upper_h2_100m_n64_s0to2 | 2 | 0 | 16 | 2 / 8 | 32.34 | no | 6.9 | 87.2 |
| coffee_upper_h2_100m_n64_s1_rng101 | 1 | 100 | 16 | 2 / 8 | 22.56 | no | 6.8 | 86.8 |
| coffee_upper_h2_1b_n16_s0to2 | 0 | 0 | 16 | 2 / 8 | 4.44 | yes | 8.0 | 85.3 |
| coffee_upper_h2_1b_n16_s0to2 | 1 | 0 | 16 | 2 / 8 | 30.75 | no | 8.0 | 96.2 |
| coffee_upper_h2_1b_n16_s0to2 | 2 | 0 | 16 | 2 / 8 | 18.89 | no | 8.0 | 96.2 |
| coffee_upper_h2_1b_n64_cem6_4_s1 | 1 | 0 | 16 | 2 / 8 | 22.62 | no | 58.2 | 145.8 |
| coffee_upper_h2_1b_n64_s0 | 0 | 0 | 16 | 2 / 8 | 1.67 | yes | 31.0 | 113.4 |
| coffee_upper_h2_1b_n64_s1to2 | 1 | 0 | 16 | 2 / 8 | 12.46 | no | 31.0 | 119.8 |
| coffee_upper_h2_1b_n64_s1to2 | 2 | 0 | 16 | 2 / 8 | 32.42 | no | 31.0 | 119.2 |
| coffee_upper_h2_4b_n64_b8_s2 | 2 | 0 | 8 | 2 / 8 | 24.11 | no | 92.9 | 202.5 |
| coffee_upper_h2_t10_1b_n16_s1 | 1 | 0 | 16 | 2 / 10 | 25.85 | no | 9.9 | 107.2 |
| coffee_upper_h2_t10_1b_n64_s1 | 1 | 0 | 16 | 2 / 10 | 9.17 | no | 38.4 | 137.9 |
| toaster_h2_1b_n64_s0 | 0 | 0 | 16 | 2 / 8 | 2.17 | yes | 31.1 | 112.9 |

## Failed runtime attempt

4B/N64 at batch16 ran out of memory on decision two (31.33 GiB GPU). It has no completed task metric and is excluded from success counts and completed-episode time means. The batch8 retry is reported separately.

## Task variants and controls

- `toaster_h2`: Toaster, 15–35 cm sampled distance, H2/eight actions, 10 cm action bound, 6 cm proposal std. Seed 0 succeeds but its actual start–goal line clears the fixture bounding box; treat it as a reach control.
- `coffee_h3`: CoffeeMachine, 20–35 cm sampled distance, H3/ten actions, 12 cm action bound, 7 cm proposal std. Default fixture-center endpoint height.
- `coffee_upper_h2`: same CoffeeMachine band and action scale, but endpoint height anchored 5 cm below the fixture top; H2/eight actions unless `t10` is named. Lateral straddling, collision geometry and 3 cm clearance are preserved. This is an explicit easier task variant, not the original benchmark.
- `coffee_default_h2`: unchanged default geometry, H2/eight actions; this isolates the short budget from the altered geometry.
- `coffee_default_h5`: default CoffeeMachine geometry, 25–50 cm band, default endpoint height, H5/18 actions. Planner and inference settings match the short task: this is a controlled task/budget reference, not the original 15/10-CEM stock command.

Shared inference/planner settings: released checkpoints, FP16, Sage attention, batch16 (4B retry uses batch8 after an OOM), corrected native RoboCasa proprioception, Gaussian proposals, best final sampled plan, stage-cost weight 0.5, external/wrist objective weights 1/0, 25% elites (minimum four), std momentum 0.3, predictor action repeat one. CEM 4 initial / 2 later refinements unless `cem6_4` is named. Both cameras remain inputs. Model sizes also differ in checkpoint training duration.

## Geometry and feasibility limitations

The actual reset poses can differ from sampled targets. Upper-endpoint seed 0 has 1.6 mm goal and 4.8 mm start residuals; seed 1 retains a 6.9 cm start residual. Per-episode residuals and straight-line fixture bounding-box overlap are retained in `results.json`. Bounding-box overlap is not an exact collision test.

A privileged controller pointing directly toward the rendered goal succeeds on upper-endpoint seed 0 (within 5 cm by action four, approximately 1 mm by action five), despite deflection upward across the fixture. This variant is an easier visual-control screen; its success does not prove explicit obstacle-route reasoning.

## Reproducibility

Experiments ran in the isolated sibling checkout `../robo_jepa_short_reach_20261201` because the main checkout lacks the proprio correction and planner controls used in historical runs. The historical implementation was restored from the saved scaling patch; current main-workspace edits were preserved. The optional endpoint-height parameter is implemented in that isolated checkout.

Exact commands, checkpoint/hardware provenance, task descriptions, scene poses, NPZ trajectories, action diagnostics, logs and metrics are under `outputs/short_reach_20261201/<run>/`. `run_batch.py` and the job JSON files reproduce the queue. `source.patch` captures the initial screen; `source_upper_endpoints.patch` captures the height variant. Full current critical-file hashes are in `source_hashes.json`.

Development task seeds: 0–2. Planner-seed replication uses the same task seed with offset 100. Task seeds 3–5 were reserved for held-out validation; do not infer results for them from this development screen.

## Validation and completion

21 completed episodes and one failed runtime attempt are preserved. All 34 targeted tests pass; both worktrees pass `git diff --check`. Critical source hashes match the frozen experiment hashes. Fifteen matched-reset comparisons have exactly equal recorded poses, native proprioception and sampled start/goal coordinates. Goal-camera pixels match exactly in ten comparisons; five differ only in 12–18 external-camera channel values (of 230,400), by one uint8 level. Wrist images match exactly. Numerical trajectory reproducibility under rerendering is therefore not claimed. See `validation.json` and `tests.log`.

No experiment GPU worker remains running. Wall times are the runner's `trial_wall_s`, excluding small outer CLI orchestration overhead. Full raw evidence is local under `outputs/short_reach_20261201/`.
