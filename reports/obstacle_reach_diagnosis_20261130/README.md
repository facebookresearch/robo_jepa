# ObstacleReach: causal diagnosis of inconsistent scaling

The strongest identified failure is **planning in achieved-displacement space without checking whether the controller can achieve that displacement**. Controlled simulator replay confirms coffee-machine contact blocks the selected motion, while a different command from exactly the same state executes successfully. Larger models predict achieved motion more accurately, but that does not make an infeasible requested motion executable. There are also concrete sampler/search limitations. This investigation does not establish that these mechanisms explain every failure or that a proposed fix achieves 80% SR.

No full policy episode was rerun for this diagnosis. Evidence consists of eight one-action simulator branches, two five-action controlled continuations, 54 saved transitions from three trajectories, fixed candidate-bank comparisons, and 960 small CPU toy planning runs using the production CEM implementation. Prediction tests use one GPU model at a time.

## 1. Contact causes a large command/execution mismatch

We replayed the initial reset and first action of the 1B/N2048 seed-1 episode. Every branch exactly reproduces the recorded anchor position, full pose, and joints. MuJoCo reports contact between `gripper0_right_hand_collision` and coffee-machine geometry. This is observed contact, not an inference from a stalled trajectory.

| Command from the same state | Actual movement / effect | Final goal-image-pose distance |
|---|---|---:|
| Original planner-selected crossing, norm 11.54 cm | Only 1.83 mm movement; 11.42 cm command error; 200 simulator steps; no guard or workspace clipping | 42.35 cm |
| Up 10 cm | 9.93 cm upward; converges to within 1 mm | 39.44 cm |
| Up 10 cm plus forward 5 cm | Approximately 9.0 cm upward and 4.6 cm forward | 35.30 cm |

Initial goal-image-pose distance is 42.42 cm. These branches demonstrate feasible local motion, not a complete successful route. Actual images and all eight commands are saved. External anchor renders differ between processes by at most one intensity level in 12 of 230,400 channel values; wrist and goal images match exactly.

![Same-state commands and realized movements](contact_counterfactual.png)

**Why the interface matters:** embodiment 3 was trained on numerical differences of realized proprioception. `compute_new_pose` adds the candidate delta directly to the imagined state. There is no separate prediction of whether the controller will realize that delta. During contact, the candidate describes a motion that did not happen. Searching more such candidates can improve predicted visual scores without solving the physical obstruction.

### Full-horizon counterfactual check

The one-step comparison was followed by executing two five-action plans from the same anchor: the original selected plan, and the same plan with only its first command replaced by up-and-forward. The four remaining actions are identical and recovered from the rounded planner log. Neither plan replans between these five actions.

| Plan | Goal distances after actions 1–5 | Final distance |
|---|---|---:|
| Original selected plan | 42.35, 42.29, 37.46, 36.81, 36.01 cm | 36.01 cm |
| Up-and-forward first, same suffix | 35.30, 33.13, 20.48, 18.57, 20.27 cm | 20.27 cm |

Neither plan triggers joint guarding or workspace clipping. With the exact two-frame context and production five-step objective, 1B FP16/Sage nevertheless predicts a **better** cost for the original plan (0.11893) than the alternative (0.15405). Quantized 1B and FP16 4B have the same preference. This is a demonstrated mismatch between predicted preference and geometric progress over the full horizon, not just the first action. The actual encoded observations confirm a reversal in the **same objective** used by the planner (0.5 terminal + 0.5 mean stage external latent L1; lower is better):

| Cost source | Original selected plan | Up-and-forward alternative | Preferred plan |
|---|---:|---:|---|
| 1B FP16 prediction | 0.11893 | 0.15405 | Original |
| 1B quantized prediction | 0.12304 | 0.15773 | Original |
| 4B FP16 prediction | 0.11857 | 0.15743 | Original |
| Actual encoded five-step observations | 0.19417 | 0.18473 | **Alternative** |

For the original plan, actual-minus-predicted cost is approximately 0.075 for both FP16 models, versus approximately 0.027–0.031 for the alternative. Thus the original plan receives a substantially more optimistic prediction. This establishes a specific model-ranking failure, not merely a discrepancy between geometric distance and a visual objective.

![Predicted versus actual visual distance over the five-action plans](predicted_vs_actual_horizon.png)

The recorded suffix is rounded to four decimal places; both physical branches and all model predictions use the same rounded suffix. This is a controlled diagnostic comparison, not a replay of a complete MPC policy with replanning.

## 2. Larger models improve prediction, but the command mismatch remains

We encoded saved observations once and evaluated identical transitions with 100M, 1B, and 4B FP16/SDPA models. For each transition we compared predictions conditioned on the requested translation with predictions conditioned on the **actual translation**, keeping rotation and gripper inputs zero in both cases. The latter is an oracle diagnostic using the known future displacement, not an action available to a deployed planner.

External-view next-observation latent L1, lower is better:

| Model | Poorly tracked commands: requested | Poorly tracked: realized translation | Well-tracked commands: requested | Well-tracked: realized translation |
|---|---:|---:|---:|---:|
| 100M | 0.14147 | 0.11420 | 0.13187 | 0.13182 |
| 1B | 0.09744 | 0.05652 | 0.07636 | 0.07637 |
| 4B | 0.09998 | 0.04694 | 0.06578 | 0.06553 |

Poor tracking means command error >5 cm (36 transitions); good tracking means error <1 cm (12 transitions); six intermediate cases are excluded from this table. All models receive the same observations/actions. On poor-tracking transitions, 1B→4B improves realized-translation-conditioned external prediction error by about 17%, yet requested-command error does not improve. On well-tracked transitions, prediction error improves normally with model size. This supports a failure of the control/planning interface rather than a blanket claim that the larger model predicts worse.

For 1B, substituting the actual delta reduces poor-tracking error about 42% externally and 35% at the wrist. On accurately tracked commands the difference is small. A persistence baseline is competitive on stalled, nearly stationary trajectories; it is not evidence that prediction is universally useless. On the successful trajectory, learned prediction performs better than persistence.

![Patchwise feature errors on a blocked transition](blocked_prediction_errors.png)

The heatmaps are feature-patch L1 errors, not decoded pixel errors or exact spatial localization of a physical defect. They use compressed replay images; the fresh branch tests separately use lossless PNGs and native proprioception.

## 3. Specific sampler and optimizer problems

1. **Original spherical sampler: scale/refit mismatch.** Its unit-scale coordinate variances are 1/12, 1/12, and 1/6, but CEM reuses empirical elite standard deviation as the next distribution's scale without correcting those factors. Exploration contracts even under uninformative ranking. With momentum 0.3 and initial scale 0.08, the flat-ranking expected scale after six iterations is about 1.3/1.3/3.2 mm. Those numbers refer to the diagnostic configuration, not the historical 0.7-momentum/0.3-scale recipe. The latest Gaussian runs already avoid this defect.
2. **Averaging obstacle routes can produce an invalid route.** A deterministic regression gives two safe candidates whose average collides. In a perfect-dynamics obstacle toy, mean selection worsens as samples preserve opposing modes more symmetrically; sampled-best selection benefits from more samples. The latest best-selection runs already avoid the final averaging issue, although the proposal refit is still a single Gaussian.
3. **Current best mode retains only the final iteration's winner.** An earlier better candidate can be discarded. A deterministic test returns an 11 cm-error plan after sampling a 1 cm-error plan earlier. Maintaining the best scored incumbent would prevent this particular regression in predicted score, but would not guarantee physical success.
4. **Sample count does not increase selection pressure with 25% elites.** N1024 retains 256 elites and N2048 retains 512. Four later refinements can remain broad. In a perfect-dynamics obstacle toy at N2048/six refinements, fixed-20 elites lowers mean final error from 3.04 to 1.65 cm relative to 25% elites. This is a search-pressure ablation, not a measured robot improvement. The accelerated recipe differs substantially from the paper's 20 elites and 15/10 refinements.
5. **Batch size changes which random draws form each trajectory.** An identical seed does not preserve candidate sequences when batch size changes. The latest sample-count sweep fixed batch32, avoiding this particular comparison confound. First-iteration populations are nested with N at fixed batch size, but later refits and random streams differ.

With perfect dynamics, the current Gaussian/best CEM benefits from more candidates in the toy obstacle task. Thus there is no evidence of a general candidate-count or sorting failure that makes large N intrinsically ineffective. The synthetic results identify mechanisms; they are not robot success rates.

## 4. Quantization and attention: measured separately from closed-loop outcomes

On two identical 128-candidate, five-step banks, 1B SmoothQuant/Sage and FP16/Sage select the same best candidate and have 10/10 top-ten overlap. Spearman rank correlations are about 0.999. FP16 Sage versus FP16 SDPA also preserves both best candidates and top-ten sets. This does not support catastrophic ranking corruption on those inputs.

Quantization nevertheless increases external-view prediction error on poorly tracked transitions (approximately 0.0527→0.0617 when conditioning on the full realized state delta). Prediction-error degradation and control-SR degradation are different quantities. The earlier one-episode FP16/quantized distance difference is not enough to attribute the closed-loop outcome to quantization. A second test captures the actual 64-candidate final population after six production CEM refinements and rescores it with quantization. The best candidate remains identical, 15/16 elites overlap, rank correlation is 0.9944, and 2.28% of pair orderings flip. Small changes could accumulate through refits and closed-loop feedback; the test does not establish zero control degradation. It does not show a winner reversal in this tested refined population.

A corrected smoothing-only control starts from original FP32 weights, folds scales, and converts only Linear layers to FP16. It preserves winners/top-ten sets with score differences around 4.5e-5. An earlier improperly constructed control was explicitly excluded and archived. The measured quantized score offsets are not explained by a demonstrated smoothing-folding implementation bug.

## 5. What to change next, in priority order

- **Address execution feasibility and contact feedback.** Compare intended versus realized displacement online; detect repeated blocked motion and test feasible detours. Any learned or heuristic correction needs a controlled validation. A command-conditioned dynamics model or explicit feasibility predictor is a more principled alternative to treating achieved deltas as guaranteed commands. Privileged simulator collision geometry was used only for diagnosis, not added to the policy.
- **Correct search bookkeeping.** Keep the best scored incumbent across CEM iterations; explicitly score hold/warm-start candidates. These changes preserve useful candidates but cannot fix a wrong objective.
- **Ablate elite count and refinements before another expensive N sweep.** Fixed20 versus25% elites and4 versus10 later iterations test convergence directly. Keep precision, seeds, action limits, horizon, and success definition fixed.
- **Validate with short controlled branches first.** Only then run full paired episodes for a concrete proposed change. More samples, longer episodes, or larger checkpoints alone are not a demonstrated fix.

## Scope, reproducibility, and limits

The saved transitions come from two failed seed-1 trajectories and one successful seed-0 trajectory; they are not a representative held-out benchmark. Models are released checkpoints at different training steps, not a pure parameter-count intervention. Reconstructed non-gripper proprio agrees with saved native initial/goal state within 4.5e-8; the finger half-width approximation differs by at most 0.072 mm. Raw videos are H264-compressed. Fresh simulator branches use exact native state and lossless images. Initial branch prediction tests use one-frame context. The full-horizon controls and refined-CEM test use exact lossless inputs and the production two-frame context.

Source files used for reasoning: `app/robo_jepa/mpc/mpc_utils.py`, `app/robo_jepa/world_model.py`, `app/robo_jepa/embodiment_preprocessing.py`, and the RoboCasa blocking controller. Diagnostic scripts and detailed outputs are under `outputs/diagnosis_20261130/`. No production inference source was modified by this investigation.


## Final validation

The investigation finished in approximately 20 minutes. GPU models were evaluated serially; no heavy GPU jobs remain. Production inference source was not changed. Three deterministic sampler regressions and 960 production-CEM toy runs completed. `git diff --check` passed. Final measurements include the oracle-conditioning caveat and the fixed-state/horizon controls above; no new robot success-rate claim is made.
