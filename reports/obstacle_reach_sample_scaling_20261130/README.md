# ObstacleReach: 1B sample scaling, 2026-11-30

Completed within the four-hour budget (14:30–18:21 UTC). Increasing samples through 2,048 did not solve the fixed hard task seed. All four matched runs failed the final 5 cm goal-pose criterion. These are single-seed observations, not estimates of population success rate.

| Samples | Elites | Final distance (cm) | Success | Wall time (min) |
|---:|---:|---:|:---:|---:|
| 64 | 16 | 50.09 | No | 6.85 |
| 256 | 64 | 42.48 | No | 18.31 |
| 1,024 | 256 | 13.68 | No | 66.22 |
| 2,048 | 512 | 37.01 | No | 130.43 |

512 samples were not tested. Additional task seeds did not fit the remaining budget. Sample counts were executed in the prespecified priority order 64, 1,024, 2,048, then 256; seed 1 was chosen before observing these runs.

## Interpretation

The final distance improved from 50.09 cm at 64 samples to 13.68 cm at 1,024, then worsened to 37.01 cm at 2,048. Thus even this paired trajectory does not show monotonic improvement. At 2,048 samples, the late trajectory plateaued around 37 cm (steps 10–18); additional search did not produce useful executed progress. Contact, objective mismatch, and model error remain hypotheses rather than isolated causal findings from this sweep.

The common proposal family, objective, and execution budget were held fixed. Larger sample counts also increased the absolute elite count because the elite fraction stayed at 25%. Different sample counts consume different random streams; one paired task and planner seed cannot establish expected performance or an 80% SR.

## Fixed settings

- Model: 1B, checkpoint step 300k; corrected native RoboCasa proprioception.
- Precision: `w8a8_smooth`, SmoothQuant alpha 0.7, calibration `experiments/calib/droid_1b.pt`; Sage attention; CPU quantized loading.
- Batch size 32 throughout the matched sweep; fast planner enabled.
- Gaussian translation proposals; best sampled final plan; stage-cost weight 0.5; external camera weight 1, wrist weight 0.
- CEM iterations 6 initially, 4 subsequently; horizon 5; action repeat 1; 18 executed actions.
- Elite fraction 0.25, minimum elites 4; maximum translation norm 0.15; initial translation std 0.08; momentum std 0.3.
- Task and planner seed 1, scene 0; reach-distance band 0.25–0.5 m; obstacle clearance 0.03 m. Success uses final distance to the goal-image pose, not a substituted target or any-step success.

## Throughput probe and budget

A separate FP16/B32/N64 throughput probe finished at 15.94 cm in 7.19 minutes. Its planning time was 296.60 s; the matched quantized N64 baseline used 264.27 s. FP16 is excluded from the sample-count table. The large difference between these individual final distances does not establish a precision effect from one trajectory.

FP16 extrapolation could not fit both 1,024 and 2,048 samples, so the entire comparison switched to the authorized quantized setting and reran its 64-sample baseline. An initially conservative estimate stopped admission after 1,024; the actual completed 1,024 runtime provided a more representative throughput estimate. Using that measurement, 2,048 fit with the same 15% safety margin and 18:25 deadline. The orchestrator resumed immediately, reused completed metrics, and preserved all inference settings. The initial budget error and estimate revision remain recorded.

## Evidence and reproducibility

- [Matched results](../../outputs/sample_scaling_20261130/scaling_results.json)
- [Protocol](../../outputs/sample_scaling_20261130/scaling_protocol.json) and [precision selection](../../outputs/sample_scaling_20261130/scaling_precision_selection.json)
- [Decisions](../../outputs/sample_scaling_20261130/scaling_decisions.jsonl), [estimate revision](../../outputs/sample_scaling_20261130/scaling_estimate_revision.json), and [orchestrator](../../outputs/sample_scaling_20261130/run_scaling.py)
- [Source patch](../../outputs/sample_scaling_20261130/scaling_source.patch) and [final verification](../../outputs/sample_scaling_20261130/scaling_final_verification.json)

All recorded critical source hashes match at completion. Evaluations ran serially; no evaluation GPU workers remained after completion. Per-trial directories contain configuration, hardware, action diagnostics, metrics, efficiency measurements, and logs.
