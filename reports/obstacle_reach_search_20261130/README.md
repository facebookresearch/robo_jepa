# ObstacleReach search · 2026-11-30

**Final result: the 80% target was not achieved.** The corrected-input search finished at 13:23:58 UTC (08:23:58 Eastern), before the original 13:37 deadline. The selected 4B / 64-candidate recipe achieved **5/8 successes (62.5%)**; the five new confirmation episodes contributed **3/5 (60%)**. Eight of the intended ten episodes fit the remaining budget. No GPU experiment remains running. The earlier internal review gate cost approximately 3h39, as documented below; the subsequent automatic queue completed without errors.

This search investigates why increasing candidates or model size alone did not reliably solve the task, and seeks a faster configuration worth evaluating. The earlier [100M–1B report](../obstacle_reach_100m_n16-512/README.md) found nearly flat success when scaling candidates at 100M, with clearer improvement from model size. This report separates controlled evidence from hypotheses and joint configuration changes.

## Final corrected-input scaling results

All cells use the same task seeds 0–2 and planner recipe. These are small screening samples, not reliable population SR estimates. Tuning seeds 1/2 overlap the grid, and matching corrected 1B/N64 pilot episodes were reused with explicit provenance.

| Model | 16 candidates: successes | 64 candidates: successes | Mean final distance, N16 → N64 |
|---|---:|---:|---:|
| 100M | 0/3 | 2/3 | 12.87 → 6.15 cm |
| 1B | 2/3 | 1/3 | 19.13 → 9.61 cm |
| 4B | 0/3 | 2/3 | 20.40 → 5.78 cm |

Increasing candidates improved average final distance for every tested model, but success rate was **not consistently monotonic**, and increasing model size did not produce a monotonic SR trend. The 4B/N64 cell won the prespecified success-rate/mean-distance ranking narrowly over 100M/N64 (both 2/3; 5.78 versus 6.15 cm). That small screening advantage does not establish superiority. The 100M/N64 cell took roughly 3.3–3.8 minutes per episode versus 17.7–18.3 minutes for 4B/N64.

The selected 4B/N64 extension on seeds 0–7 finished at **1.56, 13.55, 2.21, 2.18, 2.21, 1.41, 44.37, and 30.01 cm**. It temporarily reached 5/6 successes; continuing evaluation reduced this to 5/8, so stopping at the favorable intermediate result would have overstated performance. The three failed episodes never came within 5 cm during the recorded actions. Seed 6 accumulated 2,441 guarded simulator substeps; seeds 1 and 7 had no joint guards. Thus guard trapping is a real failure mode but does not explain every failure.

**Frozen grid recipe:** FP16 predictor, CPU-side model loading, SageAttention, batch 8, Gaussian proposals, best sampled final plan, 25% elites (minimum 4), stage-cost weight 0.5, external/wrist scoring weights 1/0, H=5, 18 decisions, CEM 6 initial/4 later iterations, action repeat 1, max translation norm 0.15 m, initial std 0.08, std momentum 0.3. Both camera inputs remain present. Released checkpoint training steps differ between model sizes, so this is a comparison of released variants, not parameter count in isolation.

Reproduce the selected recipe in a **new output directory**:

```bash
PYTHONNOUSERSITE=1 /home/aryannav/mit/envs/envs/robo_jepa/bin/python -m experiments run \
  --task obstacle_reach --models-dir ../models --model-size 4b \
  --scene 0 --seed 0 --trials 10 --samples 64 --batch-size 8 \
  --planning-steps 18 --horizon 5 --cem-iterations 6 --later-cem-iterations 4 \
  --proposal-distribution gaussian --final-selection best --stage-cost-weight 0.5 \
  --elite-fraction 0.25 --min-elites 4 --maxnorm 0.15 --robot-init-std 0.08 \
  --momentum-std 0.3 --action-repeat 1 --view-weights 1 0 \
  --quant fp16 --quant-load-cpu --attn sage --flops off --no-report --raw-video-only \
  --output outputs/obstacle_reach_corrected_4b_n64_reproduction
```

The proprio correction fixes an actual interface inconsistency, but the isolated mean-selection pilot remained 0/2, so it is not an established explanation for the entire SR ceiling. Evidence instead points to several issues: visual scoring can rank counterproductive movement highly; a model conditioned on achieved state deltas is asked to score commands that the real controller may not realize; and the policy can reach the goal then leave it. More candidates optimize the learned objective more thoroughly, which need not improve physical success. Contact as the cause of individual stalls is inferred, not directly logged.

Next targeted experiments would add an exact zero-action candidate to test goal holding, and compare temporally coherent proposals to independent per-step proposals to test detour coverage. These are **unimplemented and untested hypotheses**, not promised fixes. Broadly increasing model size or sample count is not justified by this grid alone.

Validation: 48 CPU-accessible tests passed with one GPU test skipped; final critical-source hashes matched the frozen search hashes. The queue recorded no errors. Full paired results and confirmation metrics are preserved in [final_grid_metrics.json](final_grid_metrics.json) and [final_confirmation.json](final_confirmation.json).

## Task and success definition

All new pilots use ObstacleReach scene 0, CoffeeMachine, the 25–50 cm sampled start–goal band, 3 cm clearance, 18 executed actions, and state-delta embodiment 3. Success means **final** end-effector distance to the **goal-image pose ≤5 cm**. Reaching the goal temporarily and then leaving it is a failure. No privileged goal coordinate or obstacle geometry is added to the planner objective.

The sampled environment target and the pose actually rendered in the goal image can differ. The reset-time endpoint validator checks rotation and joint constraints but does not reject positional residual. For tuning seed 1, the rendered goal is **15.88 cm** from the sampled target. The external-camera pilot finishes **2.52 cm from the rendered goal**, but **18.03 cm from the sampled target**. Its success is therefore specific to the stated goal-image metric; it is not success against the original sampled target. Both distances are retained in the metrics. The host RoboCasa task's success flag is not the reach-task metric.

## Confirmed training/inference proprio mismatch

RoboCasa's native `robot0_base_pos` and `robot0_base_to_eef_pos` use the mobile base's **center site at the arm mount**. The old inference code instead used the `mobilebase0_base` **floor-level body**. The exact Omron XML puts the center site 0.70 m above that body, plus the torso-joint displacement. The corrected code reads native sensors directly, with an equivalent site-based fallback; it does not hardcode a height.

The first live corrected episode (scene 0, seed 1) confirms the following changes:

| Predictor-state component | Old input | Correct native input |
|---|---:|---:|
| Base world z | 0.000000 m | 0.700000 m |
| Initial EE relative z | 1.071234 m | 0.371234 m |
| Goal EE relative z | 1.260611 m | 0.560611 m |
| Initial EE relative quaternion xyz | (+0.989310, +0.032144, +0.140867) | (−0.989310, −0.032144, −0.140867) |

The quaternion sign is also part of the learned numeric input: the native convention uses robosuite's `mat2quat` hemisphere, while the old SciPy reconstruction chose the opposite sign here. These quaternions represent the same physical orientation but produce different state vectors. The fix preserves the native **EEF body quaternion**, not the newer EEF-site quaternion observable.

**Controlled reset check:** the old and corrected goal/init world poses are exactly equal; all saved scene fields except `proprio_robocasa` are equal; both goal-camera PNG SHA256 hashes are identical. Task generation, control frames, joint guards, workspace bounds, and success scoring are unchanged. Five CPU regression tests cover native packing, quaternion sign/body convention, rotated and translated bases, variable torso height, state-delta slots, and explicit failure when the center site is unavailable.

Evidence: [live reset comparison](proprio_live_comparison_seed1.json) and [source/XML audit](proprio_frame_audit.json). Raw training H5/converter data were unavailable locally, so the packing diagnosis rests on the repository training-state documentation, installed native RoboCasa sensor implementation, exact Omron XML, and live observations. The direction and magnitude of any SR improvement remain unproven until corrected episodes finish. All results below explicitly identified as *before correction* use the old predictor input.

## Paired camera-weight experiment — before correction

The following three trials use the same 1B checkpoint, N=64, Gaussian proposals, best-sampled-plan execution, and the settings below. Only objective weights differ after accounting for output paths and episode selection. Camera order is external `robot0_agentview_left`, then wrist `robot0_eye_in_hand`.

| External / wrist objective weight | Final goal-image distance | Final success | First planned displacement alignment with goal | Guarded simulator substeps |
|---|---:|---|---:|---:|
| 0.5 / 0.5 | 51.89 cm | No | −0.171 | 1,173 |
| 0.8 / 0.2 | 6.85 cm | No | +0.999 | 0 |
| 1.0 / 0.0 | 2.52 cm | Yes | +0.998 | 0 |

![Paired seed-1 distance trajectories and final distances for three camera objective weights](paired_camera_weights.png)

Alignment is the cosine between the **sum of the first five planned translations** and the initial goal displacement, in robot-base coordinates. It is approximate because plans were parsed from four-decimal log output. With equal weights, the first action also points away from the goal (cosine −0.303); the observed distance increases from 49.11 to 50.82 cm. With external-only scoring, the first action points toward the goal (cosine +0.979), and observed distance falls to 38.21 cm.

This is evidence that the visual objective can prefer counterproductive motion before any joint trap develops. It supports objective weighting as a practical tuning dimension. It does **not** establish that the wrist view is generally harmful or that external-only weighting generalizes to other scenes. Both cameras remain model inputs; zero wrist weight removes its contribution to the objective, not its input tokens.

Equal numerical weights do not imply equal influence on ranking. Across the equal-weight run's 74 logged CEM populations, the wrist score's standard deviation is a median **3.35×** the external score's (mean ratio 3.67×, maximum 7.72×, calculated from four-decimal logs). More candidates can therefore optimize a wrist-dominated objective more thoroughly without selecting motion that reduces physical goal distance.

Comparability checks found identical scene data, goal-image hashes, recorded checkpoint metadata, and hardware metadata. Rounded initial population scores differ by 0.0001, so exact numerical replay is not claimed. Checkpoint identity uses path/size/mtime rather than a full weight hash; the runs also record a dirty source checkout. Completed `metrics.json` is authoritative for final distances; the camera-comparison JSON was captured before the balanced trial finished.

## Other completed pilots — before correction

| Configuration | Task seeds | Final successes | Final distances, seed order | Mean planning time/action |
|---|---|---:|---|---:|
| Legacy proposals/mean, N=64, CEM 5/3, action-repeat 1 | 0, 1, 2 | 0/3 | 27.20, 27.60, 19.68 cm | 10.62 s |
| Gaussian/best, N=64, CEM 6/4, smaller actions, equal camera weights | 0, 1, 2 | 2/3 | 2.39, 51.89, 1.39 cm | 13.99 s |
| Gaussian/best, external-only objective | 1 | 1/1 | 2.52 cm | 13.96 s |

The first two rows change several settings together; their difference cannot be attributed to Gaussian proposals alone. The last row is the paired camera ablation above. Successes across different recipes must not be combined into a single three-seed success rate. All these episodes were used for tuning.

## Confirmed implementation and execution issues

- **Checkpoint loading is complete.** Metadata-only audits of the 100M, 1B, 4B, and 8B checkpoints find exact released-config matches, no missing/unexpected state keys, no shape mismatches, and 100% parameter coverage. This rules out silent partial loading despite the loader's `strict=False`; it does not establish prediction quality.
- **Proposal scale and selection matter.** The legacy translation sampler uses a bounded spherical construction rather than independent normal noise. Its fitted coordinate standard deviations are then reused as multipliers on that distribution. The added Gaussian option samples independent unit-normal coordinates before scaling. The optional `best` selection executes a sampled plan rather than an elite mean, avoiding an unscored average of different paths. Their individual benefit still requires controlled ablations.
- **Proposed deltas need not be executable.** Embodiment 3 was trained with realized state differences. The planner proposes those differences as commands, while the simulator can clip them or fail to realize them because of contact or joint constraints. This discrepancy is a plausible failure mechanism, not proof that every unsuccessful plan exploits the model.
- **Joint guards can create persistent traps.** The reach controller zeros translation when a joint is within 0.15 rad of its limit. In the fast legacy run, seed 2 spent the final ten actions with all 200 simulator substeps guarded, at about 0.13885 rad margin. Seed 0 reached essentially a physical joint limit. The controller can remain unable to realize new translational commands despite replanning.
- **Joint trapping is not the general historical explanation.** Exact Panda XML limits applied to 63 saved historical episodes find only three with any action endpoint below the guard threshold; all fail. Among 26 comparable historical `band25` episodes, only two have such endpoints. The other 24 achieve 15 successes and nine failures. Historical 1B failures on seeds 1 and 5 have minimum margins 0.5613 and 0.4552 rad. Endpoint snapshots cannot detect guards that activate and clear within an action.
- **Historical elite settings differ.** The older 1B N=64 run uses 16 elites and reaches 4/6 successes on seeds 0–5; the newer runner defaults to four elites. Other explicit full-budget settings match, and old seed-1 start/goal coordinates match the current reset exactly. Process isolation and instrumentation also differ, so this is a useful future ablation, not an isolated elite-count result.

New telemetry records intended and realized base-frame translation, command error, blocking residual, simulator steps, exact guard counts, minimum joint margin, target workspace clipping, and clipping counts across all substeps. The simulator control rules were preserved. CPU checks compared controller outputs with the original implementation and verified accumulation when a guard fires and later clears.

## First screened recipe and evaluation status — before correction

This screened recipe is **1B at checkpoint 300k, 64 candidates per CEM iteration**, batch 16, horizon 5, four elites, 18 executed actions, first/later CEM iterations 6/4, independent Gaussian proposals, best sampled final plan, 15 cm maximum action norm, initial proposal standard deviation 0.08, and standard-deviation momentum 0.3. It uses one predictor substep per action, SmoothQuant int8 linear layers (`w8a8_smooth`, alpha 0.7, shipped 1B calibration), SageAttention, rollout caching, and external/wrist objective weights 1/0. It is **not** an established 80% recipe.

```bash
python -m experiments run --task obstacle_reach \
  --models-dir ../models --model-size 1b --checkpoint-step 300k \
  --scene 0 --seed 0 --trials 10 --samples 64 --batch-size 16 \
  --planning-steps 18 --horizon 5 --cem-iterations 6 --later-cem-iterations 4 \
  --elite-fraction 0.02 --min-elites 4 \
  --proposal-distribution gaussian --final-selection best \
  --maxnorm 0.15 --robot-init-std 0.08 --momentum-std 0.3 --action-repeat 1 \
  --view-weights 1 0 --quant w8a8_smooth --smooth-alpha 0.7 --attn sage \
  --reach-min-distance 0.25 --reach-max-distance 0.50 --obstacle-clearance 0.03 \
  --success-distance 0.05 --success-reference goal_pose --flops off --no-report \
  --output outputs/search_20261130/benchmark_1b_external
```

**Screening result: stopped after four completed episodes.** Seeds 0–3 finished at approximately **2.4, 22.3, 5.1, and 17.2 cm**: one success, three policy failures. Three failures make 8/10 impossible in that planned run even if every remaining episode succeeds, so the remaining budget was redirected. The next trial's startup was interrupted by this pruning rule and is not a policy outcome. The pilot seed-1 success at 2.52 cm did not reproduce: the repeated run followed identical first six commands, then diverged and entered a late joint-guard trap. Thus the paired objective result is useful diagnostic evidence, not evidence of robust 80% SR.

A subsequent FP16, batch-8, elite-mean pilot with a fixed 25% elite fraction finished seeds 1/2 at **43.3/3.2 cm**. The matching **4B N=64 seed-1 pilot also failed: 42.68 cm after 18 actions**, taking **18.26 minutes total wall time**, including **15.64 minutes of planning** (52.15 seconds/action), with 18.96 GiB peak predictor-forward allocated memory. It repeatedly commanded motion across the obstacle while actual lateral progress was very small, without joint-guard activation. Contact is suggested but was not directly measured. Increasing capacity did not solve this episode under the old interface.

The first scaling queue stopped at a readiness gate after this 4B pilot; configured grid cells are not completed results. File timestamps show readiness at **05:49:54 UTC** and the next trial launch at **09:28:57 UTC**, an approximately **3 h 39 min workflow delay**. This consumed search time and is not counted as evaluation runtime. The scaling grid was not silently assumed to have run. After discovering the input defect, work moved to corrected-input screening, with serial orchestration for the remaining time budget. These screening episodes are not an untouched holdout.

## Corrected-input evaluation — mean-selection pilot complete

`corrected_1b_mean` evaluated seeds **1 and 2** with the same model and planner settings as the earlier `scaling_recipe_pilot_1b`, changing the WM proprio convention. It uses 1B/300k, FP16 predictor weights, SageAttention, N=64, batch 8, horizon 5, 18 actions, CEM 6/4, Gaussian proposals, **elite mean execution and 16 elites (25%)**, maximum action norm 0.15 m, initial standard deviation 0.08, standard-deviation momentum 0.3, one predictor substep/action, and external/wrist weights 1/0. CPU staging and raw-video-only output keep loading/rendering overhead bounded.

```bash
python -m experiments run --models-dir ../models --model-size 1b \
  --seed 1 --trials 2 --samples 64 --batch-size 8 \
  --quant fp16 --quant-load-cpu --attn sage \
  --cem-iterations 6 --later-cem-iterations 4 --action-repeat 1 \
  --proposal-distribution gaussian --final-selection mean --elite-fraction 0.25 \
  --maxnorm 0.15 --robot-init-std 0.08 --momentum-std 0.3 --view-weights 1 0 \
  --flops off --no-report --raw-video-only \
  --output outputs/search_20261130/corrected_1b_mean
```

Corrected seed 1 finished at **43.285 cm (failure)**, versus **43.290 cm** before correction under the same recipe. Corrected seed 2 finished at **12.750 cm (failure)**, versus **3.162 cm (success)** before correction. This is **0/2 final successes**, versus 1/2 on the old interface, on tuning seeds rather than an untouched holdout. The corrected episodes took 8.73 and 8.41 minutes wall time, including 6.50 and 6.49 minutes planning. The input fix did not resolve the planning problem.

Seed 2 nevertheless reached **2.86 cm at step 11** and remained within threshold at step 12 (4.12 cm), then moved away to 10.00 cm at step 13. Joint guarding began later, with 192 guarded substeps at action 15 and all 200 substeps at actions 16–18; final joint margin was about 0.147 rad. Thus this failure combined leaving a reached goal with a subsequent joint trap. Seed 1 continued pushing into the wall. [Completed paired metrics](corrected_mean_comparison.json) preserve the trajectories. Both seeds' physical reset poses and goal-image hashes are unchanged by the packing fix.

The older reproduction command above records historical hyperparameters; running it on the corrected checkout uses the new proprio packing and should not be expected to reproduce old trajectories exactly.

The remaining search is managed by a durable serial queue: finish the corrected mean pilot, test best-candidate selection with intermediate-stage cost weighting, then freeze a recipe for a paired 100M/1B/4B × N=16/64 screen on seeds 0–2. A final time reserve is intended for confirmation of the selected cell. These are planned evaluations, not completed results. Corrected pilot reuse is recorded explicitly through symlink lineage; pre-correction outcomes are excluded from the corrected grid. Queue decisions and results are saved in `continue_decisions.jsonl`, `continue_grid_metrics.json`, and `continue_confirmation.json` under the search output directory.

## Runtime and memory

Measured on one RTX 5090 with PyTorch 2.7.1/CUDA 12.8, the external-only pilot spends **251.31 seconds in planning over 18 actions**: 13.96 seconds/action, or 4.19 minutes of planning per episode, excluding model/simulator startup, execution, and output rendering. The earlier 1B N=64 report averaged 96.3 seconds/action; this pilot is approximately **6.9× faster**, but combines fewer CEM iterations, fewer predictor substeps, and quantized kernels. It is not a measurement of quantization speedup alone.

Predictor-forward peak allocated GPU memory is **8.95 GiB**; encoder-forward peak is **8.95 GiB**. These are process allocations measured at module forwards, not exclusive module memory or whole-system peaks. Predictor storage falls from **4.071 GB to 1.037 GB** after quantization (202 quantized linear layers, 161 smoothed). The 32-candidate initial pilot using two predictor substeps peaked at 14.49 GiB, versus 8.95 GiB for the selected 64-candidate recipe with one substep; several settings differ. The quantized hardware record's remaining `predictor_parameters` count excludes weights stored as quantized buffers and must not be interpreted as model size.

Runs use one GPU experiment at a time. CPU-side quantized loading was added for larger-model trials, but the reported 1B pilot did not enable it. No larger-model success result is claimed here.

## Local evidence

Raw outputs are local and may be ignored by Git. The report's tracked [pilot snapshot](pilot_snapshot.json) preserves the completed pilot metrics and selected configuration at this writing.

- `outputs/search_20261130/{fast_1b_legacy,fast_1b_gaussian,gaussian_1b_balanced_s1,gaussian_1b_external_s1}`: configs, commands, checkpoint provenance, per-trial metrics, action diagnostics, videos, and logs.
- `outputs/search_20261130/camera_weight_comparison.json`: paired scene/image/config checks and first-plan analysis; balanced final metrics were still pending when this file was generated.
- `outputs/search_20261130/historical_diagnostics.json` and `historical_joint_guards.json`: historical episode analysis with explicit definitions and limitations.
- `outputs/search_20261130/benchmark_1b_external` and `benchmark_pruned.json`: first benchmark screening and its explicit stopping rule.
- `outputs/search_20261130/checkpoint_key_audit.json`: checkpoint/config coverage audit without GPU allocation.

- `outputs/search_20261130/proprio_frame_audit.json` and `proprio_live_comparison_seed1.json`: input-convention proof and unchanged physical reset checks.
- `outputs/search_20261130/corrected_1b_mean`: completed corrected-input seed-1/2 mean-selection evaluation (0/2).
