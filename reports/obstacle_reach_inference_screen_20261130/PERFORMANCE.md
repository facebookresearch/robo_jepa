# Performance and efficient scaling evaluation

Measured on the RTX5090 with the actual 1B model, FP16/Sage, the same cached RoboCasa context, 64 fixed candidate sequences, and horizon5. Each result is the median of three warm timed rollouts. Timing synchronizes the whole window; model loading, image encoding, environment execution and final CPU feature copies are excluded. Each candidate batch rebuilds the same two-frame context. This is a fixed-bank throughput measurement, not complete CEM or robot episode timing.

| Batch | Mode | Median seconds | Peak allocated GiB | Feature/score/rank parity |
|---:|---|---:|---:|---|
| 8 | raw_original | 6.6453 | 6.38 | Exact within batch |
| 8 | sync_original | 6.6615 | 6.28 | Exact within batch |
| 8 | events_original | 6.6449 | 6.38 | Exact within batch |
| 8 | events_torch_pose | 6.6497 | 6.38 | Exact within batch |
| 32 | raw_original | 4.7174 | 15.62 | Exact within batch |
| 32 | sync_original | 4.7198 | 15.62 | Exact within batch |
| 32 | events_original | 4.7169 | 15.62 | Exact within batch |
| 32 | events_torch_pose | 4.7164 | 15.62 | Exact within batch |

Increasing batch8 to32 improved throughput by **1.409×**, with higher memory use. The tested horizon is5; this does not establish that batch32 fits horizon10, which encountered cache-rollover memory pressure elsewhere in this screen.

Replacing synchronized per-forward instrumentation with deferred CUDA events, and replacing NumPy round-trip state-delta addition with a Torch-native addition, produced **no meaningful speedup** in this workload. Differences were below roughly0.3% and comparable to run variation. All tested within-batch features and scores were bitwise equal, with identical complete rankings and top choices. The specialized helper remains outside production; these results do not justify a performance claim or a production change.

## Precision throughput control

Separately loading SmoothQuant INT8/Sage at batch32 gave **3.8813s**, versus FP16 **4.7174s**: **1.215× throughput**. Peak allocated memory was 14.91GiB. Model loads took 8.90s for FP16 and 9.12s for INT8. Models were loaded serially; timed repeats followed a warmup including compilation.

This comparison measures throughput only. It does not establish numerical parity, ranking fidelity or control quality across precision modes. Quantization may change the policy even when it is faster.

## Cheaper, credible scaling study

Use a predeclared fixed-state panel covering initial, middle and late frames across all selected task seeds. Reuse identical encoder features only after verifying encoder checkpoint/config identity. Load each predictor once and score one immutable Gaussian bank of2,048 trajectories. Sample counts16,64,256,1,024,2,048 use prefixes of that bank; keep structured diagnostic probes separate so smallN is not mostly probes. Save bank and input hashes.

Scoring separate banks would evaluate3,408 candidates; one max-size bank evaluates2,048, **1.664× fewer candidate evaluations**. The existing18-action CEM6/4,H5 configuration uses330 candidate-batch forward calls perN/B, versus5 for one H5 bank: **66× fewer forward calls** for the diagnostic bank. These are arithmetic call ratios, not measured end-to-end speedups or equivalent success-rate evaluations.

Using this measured 1B FP16/B32 throughput as a linear estimate, one2,048-candidate bank would take approximately2.52minutes per state, versus4.19minutes for all five independently scored banks. Actual larger-bank timing, allocations and state mix must still be measured.

Execute the deduplicated union of plans selected by model×N cells from exactly restored simulator states. This provides actual ranking and regret **against the selected union**, not oracle regret against all2,048 unexecuted candidates. Report feature prediction error versus persistence, intended-versus-realized action gaps, actual selected-plan progress, ranking, latency and memory separately. Nested-bank maximum predicted score is monotonic by construction and is not evidence that real performance improves.

Retain a separate, predeclared heldout closed-loop screen. Three episodes are a coarse screen, not a reliable estimate of80% SR. Do not choose easy states after inspecting outcomes or stop evaluation at a favorable interim rate. Adaptive CEM should be a separate experiment because its later populations are not nested acrossN.

## CPU validation and historical sampler qualification

The isolated Torch state-delta helper passed48 bitwise CPU parity cases spanning batch1/8/32,14/25-dimensional prefixes and FP16/FP32. Tests also verified input immutability, restoration after exceptions and rejection of invalid embodiment specialization. GPU parity subsequently matched all tested within-batch outputs.

For the historical legacy sampler with momentum0.7 and initial scale0.3, an uninformative-ranking population calculation predicts actual proposal standard deviations after10 refits of(7.854,7.854,17.349)mm, and after15 refits of(2.365,2.365,6.530)mm. These include the legacy unit-noise variance factor. Eight large-population CPU controls agreed within0.5%. The sampled population in iteration10/15 uses9/14 prior refits, respectively, so its corresponding standard deviations are(9.985,9.985,21.093)mm and(3.007,3.007,7.939)mm. This establishes biased shrink under the controlled no-ranking assumption; it does not prove that every historical robot run collapsed. Current Gaussian sampling does not have this unit-variance mismatch.

## Artifacts

- [GPU measurements](../../outputs/screen_20261130/performance_gpu_results.json)
- [CPU parity and contraction controls](../../outputs/screen_20261130/performance_cpu_tests.json)
- [Study protocol](../../outputs/screen_20261130/performance_study_plan.json)
- [Isolated helpers](../../outputs/screen_20261130/performance_helpers.py) and [GPU benchmark](../../outputs/screen_20261130/performance_gpu_bench.py)
- [GPU release marker](../../outputs/screen_20261130/performance_gpu_complete.json)

The benchmark completed in219.46seconds. Its process exited successfully and GPU compute processes were absent before the release marker permitted the separate continuation experiment.
