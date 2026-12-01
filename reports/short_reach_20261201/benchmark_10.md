# Ten-rollout benchmark: short-horizon CoffeeMachine

**Success rate: 2/10 (20%).** Mean end-to-end episode time: **115.3 s**. Sum of the ten episode wall times: **19.21 minutes**.

Configuration: 1B checkpoint 300k, N64, batch16, FP16/Sage; scene 0; task/planner seeds 0–9. CoffeeMachine endpoints sampled in the 20–35 cm distance band, height anchored 5 cm below the fixture top, 3 cm lateral clearance. H2, eight executed actions, CEM 4 first / 2 later iterations; Gaussian proposals, best sampled final plan, stage-cost weight 0.5, 25% elites (16), 12 cm action bound, 7 cm initial std, std momentum 0.3, action repeat one, view weights 1/0. Corrected native RoboCasa proprioception. No early stopping.

Success means **final end-effector distance to the goal-image pose ≤5 cm**, not any-step success or the host kitchen task flag.

## Success and timing

| Metric | Measured value |
|---|---:|
| Final success | 2/10 (20%) |
| Descriptive 95% Wilson interval | 5.7–51.0% |
| Mean episode wall time | 115.3 s |
| Median episode wall time | 116.8 s |
| Episode wall-time range | 97.4–125.4 s |
| Episode wall-time sample SD | 8.7 s |
| Sum of ten episode wall times | 1152.5 s (19.21 min) |
| Mean planning time per episode | 31.0 s |
| Mean planning time per decision | 3.88 s |
| Mean time outside planning per episode | 84.2 s |
| Mean final goal distance | 19.86 cm |

Wall time includes model/simulator startup, task reset, CEM planning, controller execution and trial outputs (raw camera videos and metrics data); it excludes small outer CLI orchestration overhead. Each episode starts a fresh model and simulator process. These are measured complete episodes, not forward-pass timing probes. The ten-episode total is the sum of individual timings across the reused and new runs, not a new contiguous ten-run stopwatch measurement.

## Reuse and new-seed results

The three exact matching development episodes (seeds 0–2) were reused: 1/3 successes. Seven new episodes (seeds 3–9) yielded 1/7 successes (14.3%). Their launch-to-completion elapsed time was 13.37 minutes; their summed episode wall time was 13.33 minutes.

The seed list and settings were fixed before the seven new runs. No outcomes were dropped or substituted. Source hashes, resolved settings (apart from seed range/output path), checkpoint path/size/mtime provenance, and recorded hardware/runtime metadata (apart from RNG seeds) match the original runs. Seeds 0–2 were used during task development, so the combined ten are a development benchmark rather than ten independent held-out tasks.

## Per-episode results

| Seed | Final cm | Success | Planning s | Wall s | Source |
|---:|---:|:---:|---:|---:|---|
| 0 | 1.67 | yes | 31.0 | 113.4 | reused |
| 1 | 12.46 | no | 31.0 | 119.8 | reused |
| 2 | 32.42 | no | 31.0 | 119.2 | reused |
| 3 | 2.95 | yes | 31.0 | 97.4 | new |
| 4 | 32.15 | no | 31.1 | 124.3 | new |
| 5 | 33.52 | no | 31.1 | 125.4 | new |
| 6 | 31.82 | no | 31.0 | 113.9 | new |
| 7 | 25.90 | no | 31.1 | 119.8 | new |
| 8 | 6.06 | no | 31.1 | 104.9 | new |
| 9 | 19.64 | no | 31.0 | 114.3 | new |

## Reproduce ten fresh episodes

Use a new absolute output directory:

```bash
bash reports/short_reach_20261201/benchmark_10.sh /absolute/new/benchmark10
```

The script uses the isolated corrected-proprioception checkout `../robo_jepa_short_reach_20261201`. Full raw data, frozen protocol, checkpoint provenance, timing status and per-trial source paths are in `outputs/short_reach_benchmark10_20261201/`. Compact machine-readable results are in `benchmark_10.json`. All ten episodes completed the full eight-action budget; no runtime failures occurred. Source hashes matched before and after execution.
