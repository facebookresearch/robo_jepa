# ObstacleReach: efficient inference screen and benchmark design

Completed in approximately 53 minutes, including 24 saved-state comparisons, a GPU performance audit, and six new closed-loop decisions. **None of the three tested changes establishes a consistent solution to the success-rate ceiling.** More search can improve predicted scores while favoring motions the controller cannot execute. No new 80% success-rate claim is supported.

## Approved comparisons

The checkpoint and environment remain fixed. We test generic inference changes without hand-designed obstacle routes, privileged collision penalties, training, or changed initial conditions:

1. Smaller translations and a longer planning horizon: H10 with 7.5 cm maximum translation versus H5 with 15 cm. Both allow at most 75 cm summed translation. This doubles action count and changes the discretization of the stage objective; it is not an equal-compute comparison. Halving proposal standard deviation also reduces the unclipped net-displacement standard deviation from 17.9 to 12.6 cm per axis for independent draws. It is a joint configuration test, not a pure horizon or action-size ablation; a negative result does not rule out longer horizons with different proposal coverage or larger search budgets.
2. More thorough CEM: 10 refinements, 20 elites, and best-ever candidate retention versus 4 refinements and 25% elites. This is a combined optimizer intervention. An additional incumbent-only comparison reuses exactly the baseline populations to isolate candidate retention.
3. More execution steps: replay the original 1B/N1024 seed-1 episode's 18 commands, then plan six new decisions. This tests whether its unfinished approach can be completed without recomputing the original episode.

The saved-state screen uses 1B FP16/Sage, N128, batch16, Gaussian proposals, external-view cost, and 0.5 terminal plus 0.5 mean-stage cost. Three fixed states cover initial motion, known contact, and an already near-goal state. Each uses two declared planner seeds. These diagnostic states are deliberately chosen to expose mechanisms; they are not a representative sample for estimating SR. All configurations use the same states and precision. The initial H10/batch32 attempt exceeded GPU memory; the entire comparison was restarted at batch16 and the batch32 probe excluded.

Plans are executed open loop from exactly reconstructed simulator states. Full pose and joints are checked against the source before each execution. This measures plan quality, command realization, and predicted-versus-observed cost. It does not substitute for MPC policy evaluation with replanning after every command.

The continuation preserves the original quantized 1B/N1024 recipe, declares a new RNG seed because the original RNG state was not saved, and starts with no warm-start suffix because the original episode ended at H1. It is a conditional extension of the recorded trajectory, not a fresh 24-action episode: the original late-episode shrinking horizons remain in its replayed prefix.

## Results

Final goal-image-pose distance in centimeters (success threshold 5 cm):

| Saved state | Planner seed | Initial | Baseline | Same-pool incumbent | H10 / smaller actions | Stronger CEM |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 1 | 40.72 | 22.91 | 3.79 | 12.98 | 15.70 |
| Initial | 101 | 40.72 | 16.52 | 29.20 | 21.07 | 13.25 |
| Blocked | 1 | 42.42 | 31.44 | 31.44 | 34.96 | 34.23 |
| Blocked | 101 | 42.42 | 32.57 | 25.14 | 22.06 | 31.48 |
| Near goal | 1 | 1.68 | 9.85 | 3.88 | 5.16 | 8.80 |
| Near goal | 101 | 1.68 | 8.98 | 9.82 | 3.57 | 7.90 |

**No variant consistently wins across states and sampling seeds.** Incumbent retention improves geometric distance in three of six paired comparisons, ties one, and worsens two. It guarantees retaining the best predicted score in the sampled populations, not the best physical plan. It adds no predictor calls. This applies to our current sampled-best mode; it is not a diagnosis of the original paper planner's mean-selection mode.

The initial-state seed-1 result is a real zero-extra-inference improvement: retaining an earlier candidate changes 22.91 cm to 3.79 cm. But the same change under seed101 worsens 16.52 cm to 29.20 cm. The latter reverses rankings in the **same visual objective**, not only geometric distance:

| Initial-state seed101 selection | Predicted visual cost | Actual visual cost | Final distance |
|---|---:|---:|---:|
| Final-iteration best | 0.14745 | **0.14390** | **16.52 cm** |
| Best across iterations | **0.14070** | 0.18518 | 29.20 cm |

Simulator telemetry explains this particular reversal. Both plans initially collide. The baseline then escapes: actions 2–5 realize their commands to within 1 mm and converge before the 200-substep limit. The incumbent remains in contact with the coffee machine and cabinet/robot links; every action reaches the 200-substep limit, with later command errors as large as 14.51 cm. Neither plan triggers joint guarding or workspace clipping. The model prefers a plan whose imagined displacements repeatedly do not happen.

Stronger CEM also lowers blocked-state predicted cost substantially (seed1: 0.13169 to 0.11823), while actual cost barely changes (0.19485 to 0.19333) and geometric distance worsens. Better optimization of an imperfect model is not sufficient to resolve this failure.

Visual cost and geometric success can also disagree: near-goal seed101 incumbent retention improves actual visual cost from 0.09424 to 0.08968 while geometric distance worsens from 8.98 to 9.82 cm. Thus both prediction errors and objective alignment matter.

Mean planning times are approximately 39.7 seconds for baseline, 86.2 seconds for H10, and 99.4 seconds for stronger CEM. Incumbent-only selection reuses baseline populations and needs no extra inference. Times include diagnostic population capture. All 24 comparisons completed (23 unique executions); all reconstructed full poses and joints match exactly. Actual and predicted cost use the identical shared encoder checkpoint, preprocessing, and dtype; re-encoding all three goal images was bitwise equal.

These are deliberately selected, open-loop plans. Their goal-reaching counts are **not closed-loop success rates**, and two sampling seeds do not establish robustness. Raw evidence and scripts: `outputs/screen_20261130/`.

## Six additional execution decisions

The original 18-action endpoint was **13.68 cm** from the goal. Six more decisions ended at **13.15 cm**, with no intermediate success:

| Total action index | Goal distance (cm) | Planning time (s) | Controller residual (cm) |
|---:|---:|---:|---:|
| 19 | 12.74 | 235.2 | 1.61 |
| 20 | 12.31 | 235.0 | 14.50 |
| 21 | 13.90 | 182.8 | 11.13 |
| 22 | 13.43 | 133.6 | 8.13 |
| 23 | 13.00 | 87.0 | 12.30 |
| 24 | 13.15 | 42.5 | 14.52 |

The extension took **17.23 minutes** wall time, including exact replay of the old actions; new planning consumed 15.27 minutes. All six actions reached the 200-substep controller limit, with no joint guarding or workspace clipping. Most commanded motions remained substantially unrealized. This does not establish that no longer run could ever succeed, but six additional decisions did not resolve the failure or produce steady progress.

The replay matched every recorded full pose exactly. Only the new decisions required model planning, avoiding a rerun of the original 66-minute episode. Results are a conditional continuation with the RNG/warm-start limitations stated above, not a fresh 24-step SR benchmark. See [continuation evidence](continuation_result.json).

## Measured inference performance

Fixed-input 1B/Sage benchmark, N64/H5, three timed repetitions after warm-up, synchronized whole-window wall time:

| Precision / batch | Median seconds | Peak allocated GPU memory |
|---|---:|---:|
| FP16 / batch8 | 6.645 | 6.38 GiB |
| FP16 / batch32 | 4.717 | 15.62 GiB |
| SmoothQuant INT8 / batch32 | 3.881 | 14.91 GiB |

Batch32 gives 1.41× throughput relative to batch8 on these inputs. Quantization gives a further 1.22× relative to FP16/batch32 (17.7% less time). **Batch32 and quantization were already enabled in the expensive N1024/N2048 episodes**, so these are measured benefits of the existing recipe, not newly available multiplicative speedups for those runs. Quantization is a separate precision comparison, not an exact-output optimization; its prediction/ranking effects are documented in the prior diagnosis.

Removing per-forward synchronization and replacing the small CPU pose update with torch-native addition provide no meaningful gain here: less than 0.1% at batch32. Within each batch size, full final features, scores, and rankings are exactly equal across the timing/pose variants. The corresponding 48 CPU pose-parity cases also pass. These helpers remain isolated from production. The audit took 219 seconds; loading took about nine seconds per model, and only one model occupied the GPU at a time.

The dominant practical saving is therefore changing how we **screen** configurations and reuse evaluations, rather than expecting a large additional speedup from these CPU overhead fixes. The diagnostic method does not accelerate a full closed-loop episode by the same factor.

## Reducing benchmark cost while testing scaling honestly

Use three separate measurements rather than treating every question as a full robot episode:

- **Predictive model scaling:** score the same saved transitions with all checkpoints. Cache shared encoder features after verifying encoder identity. Report achieved-action prediction separately from intended-command prediction and compare with persistence. Existing evidence shows larger models improve achieved-motion prediction while the contact-related command mismatch remains.
- **Candidate coverage and ranking:** score one immutable maximum-size action bank per model/state, then reuse nested prefixes for N16/64/256/1024/2048. This evaluates 2,048 candidates instead of 3,408 across separate banks, a 1.66× reduction in candidate evaluations. Reusing prefixes also removes candidate-draw differences from the N comparison. Adaptive CEM must be evaluated separately because refits change its later populations.
- **Physical validation:** execute the deduplicated union of plans selected by the model/sample configurations from each saved state. Compare predicted and actual scores and command realization. Regret is relative to this executed union, not an unobserved best among all 2,048 candidates. Reserve full held-out episodes for the configurations that survive these checks.

A full 18-action H5 episode with 6 first-step and 4 subsequent CEM refinements uses 330 horizon-step evaluations per candidate batch; a single H5 bank uses five. This is **66× fewer predictor calls for the diagnostic**, not a measured 66× speedup for the same task or a replacement SR estimate. Measured startup, encoding, simulation, and predictor costs must be accounted for separately.

The positive scaling result must be earned by actual outcomes. Best predicted score in a nested bank improves monotonically by construction; that alone does not show improved physical behavior. Predeclare states and task seeds, disclose all results, and report predictive error, actual selected-plan quality, runtime/memory, and closed-loop SR separately. Released checkpoints also differ in training duration, so this is checkpoint scaling rather than an isolated parameter-count experiment.

There is already a defensible model-scaling result to motivate measuring larger checkpoints, from the preceding saved-transition diagnosis:

| External-view prediction error, lower is better | 100M | 1B | 4B |
|---|---:|---:|---:|
| Well-tracked requested commands | 0.13187 | 0.07636 | 0.06578 |
| Poorly tracked requested commands | 0.14147 | 0.09744 | 0.09998 |
| Same poorly tracked transitions, conditioned on realized translation | 0.11420 | 0.05652 | 0.04694 |

These are the same 12 well-tracked and 36 poorly tracked transitions across models, drawn from three existing trajectories; they are not an independent held-out dataset. The realized-translation row is an oracle diagnostic, not information available to a deployed planner. The result supports a precise project claim: larger checkpoints improve prediction of realizable motion, while contact-induced command mismatch can mask that benefit in control. It does **not** yet support claiming that larger N or larger models improve ObstacleReach SR. A credible study should show both the capacity benefit and the control bottleneck, rather than selecting states to manufacture a rising SR curve.

## Scope and reproducibility

One heavy GPU model runs at a time; simulator execution and CPU analysis run alongside it. Performance changes are isolated helpers, with numerical parity checked before any recommendation to adopt them. Production planner and environment behavior are unchanged by this screen.

See the preceding [causal diagnosis](../obstacle_reach_diagnosis_20261130/README.md) and [sample-count sweep](../obstacle_reach_sample_scaling_20261130/README.md) for the evidence motivating these comparisons.

Compact evidence is copied alongside this report: [paired screen](screen_results.json), [execution feasibility](execution_feasibility_summary.json), [encoder identity](encoder_identity_check.json), and [timing measurements](performance_gpu_results.json). The [detailed performance report](PERFORMANCE.md) includes the benchmark method and cost estimates.

## Completion checks

All planned tests completed; no heavy GPU jobs remain. Saved-state image scoring has zero missing executions. Encoder identity and numerical parity checks passed, and the production source hashes recorded for this screen remain unchanged. `git diff --check` passed. No production performance or planner changes were introduced by this screen.
