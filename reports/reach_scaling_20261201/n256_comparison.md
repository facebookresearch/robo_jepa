# ObstacleReach sample-budget comparison

The 1B model achieved **9/10 successes at N256**, versus **7/10 at N64**, on the same left-to-right task seeds 10–19.

Only CEM population size changed from 64 to 256; the fixed 25% elite rule therefore changed the elite count from 16 to 64. Model checkpoint, task geometry, actual initial and goal poses, eight executed actions, horizon two, CEM 4 initial / 2 later iterations, and final-distance success threshold of 5 cm were held fixed. No early stopping or relaxed threshold was used.

| Setting | Success | Mean wall s | Mean planning s | Ten episodes min |
|---|---:|---:|---:|---:|
| 1B / N64 | 7/10 | 116.0 | 31.1 | 19.33 |
| 1B / N256 | 9/10 | 208.6 | 122.5 | 34.76 |

Wall time includes each episode’s fresh model/simulator startup, reset, planning, execution and outputs. Totals sum episode wall times; idle gaps between separate invocations are excluded.

## Paired results

| Seed | N64 final cm | N256 final cm | N64 success | N256 success | N64 wall s | N256 wall s |
|---:|---:|---:|:---:|:---:|---:|---:|
| 10 | 2.77 | 1.00 | yes | yes | 111.9 | 206.4 |
| 11 | 2.50 | 6.22 | yes | no | 117.8 | 215.9 |
| 12 | 2.59 | 1.23 | yes | yes | 115.8 | 214.4 |
| 13 | 31.08 | 4.57 | no | yes | 125.4 | 216.5 |
| 14 | 1.38 | 1.29 | yes | yes | 102.8 | 184.4 |
| 15 | 4.76 | 3.76 | yes | yes | 121.4 | 209.5 |
| 16 | 2.55 | 0.68 | yes | yes | 119.3 | 210.4 |
| 17 | 7.40 | 3.76 | no | yes | 122.3 | 214.0 |
| 18 | 1.37 | 1.94 | yes | yes | 97.9 | 206.1 |
| 19 | 16.19 | 2.29 | no | yes | 124.9 | 207.9 |

## Scope and selection

The three known N64 failures (13, 17, 19) were screened first at N256. All three succeeded, so evaluation expanded to the other seven original seeds, retaining all ten in the denominator. This is an adaptive development-set comparison, not an untouched holdout. Ten successes, if achieved, are observed outcomes and do not establish a true 100% success probability or monotonic improvement with samples.

The task remains the previously selected direction-constrained CoffeeMachine scene-0 variant: start at higher robot-base Y and move toward lower Y; endpoint anchor 5 cm below fixture top; lateral clearance 3 cm; sampled separation 20–35 cm. It does not estimate success on the default mixed-direction ObstacleReach distribution. Geometry was not further eased for this sample-budget comparison.

## Reproduction

```bash
bash reports/reach_scaling_20261201/reproduce_n256.sh /absolute/new/output
```

The script now uses the current checkout and active Python environment; the measured runs used the isolated source snapshot retained in the provenance. `n256_starting_configurations.json` records all ten starts and goals, and `sample_budget_comparison.json` contains paired outcomes, timing and source paths. Source hashes, checkpoint provenance, resolved settings, exact reset poses, final-distance metric and eight-action completion were checked. The previous direction/default-sampler tests remain applicable; no implementation changes were made in this experiment.
