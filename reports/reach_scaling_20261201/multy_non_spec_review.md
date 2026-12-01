# Useful non-speculative work from Multy

Reviewed the merged fast-benchmark work in commit `60898365350f6197a87d6ab601c1e7152a5a3ff0` (PR #3), `FAST_BENCHMARK.md`, `experiments/planner_cem.py`, and its instrumentation hook. These changes are already ancestors of the benchmark checkout's base commit `aa08db8`. No remote code was merged and no active benchmark source was changed. Speculative decoding and draft-model cascades are excluded at the user's request.

Source: [Multy's fast-benchmark report](https://github.com/Aryan-Naveen/robo_jepa/blob/60898365350f6197a87d6ab601c1e7152a5a3ff0/FAST_BENCHMARK.md).

| Item | Evidence / relationship to our setup | Recommendation |
|---|---|---|
| External/wrist cost weights 0.8/0.2 | His 100M Toaster mean error fell from 31.2 cm at 0.5/0.5 to 17.3 cm at 0.8/0.2; both scored 2/5. Left-only1/0 gave 18.6 cm and 2/5. Our current setup is 1/0, with both views still passed as model inputs. | Most useful next isolated SR/precision ablation: try 0.8/0.2 on the failed original-geometry seed 11, then validate all ten if promising. Not yet run here. |
| Running goal cost at every predicted step | His implementation sums all step rewards. We already blend mean stage reward and terminal reward at weight 0.5. At fixed horizon, our stage weight 1.0 has the same all-step ranking as an unweighted sum. | Test through our `--stage-cost-weight 1` control if needed. Do not blindly enable his `--running-cost` route: it dispatches to a separate CEM implementation using the legacy sampler and mean-plan return, and accepts our newer Gaussian/best-selection arguments through ignored `**_unused`. That would change several factors at once. |
| Lower CEM budget and bounded actions | His fast recipe is N32, CEM 5/3, action bound/std 0.1 m, H5/16 actions. Our current recipe uses CEM 4/2, bound 0.12 m/std 0.07 m, H2/8 actions. | Same useful principle already adopted. His full recipe would increase our horizon and execution budget, so it is not an automatic speed improvement. |
| Easier obstacle / reachable goal images | His report flags shallow, positive-X goals as easier and notes reset goal poses can miss sampled targets. We explicitly control direction and endpoint height and save actual reset poses. | Supports our geometry approach. A Toaster control is available, but our prior Toaster seed 0's straight EEF line cleared its bounding box; do not treat that as evidence of difficult obstacle avoidance. |
| Existing fast planner and diagnostics | His merged work includes avoiding per-batch garbage collection, GPU-resident state, runtime decomposition, final-distance metrics, and simulator-free predictor checks. | Already used where applicable. Simulator-free checks can screen ranking quality but cannot replace closed-loop SR. |

Our experiment checkout also contains the native RoboCasa proprioception correction and newer CEM controls absent from the checked-in fast-benchmark baseline. Revalidate any imported settings under this corrected interface rather than combining historical success counts. His tables do not establish a high-SR configuration: the final reported 100M and 300M fast recipes both scored 2/5.

No additional GPU tests were launched for this review. The user-prioritized N256 ten-episode run remains frozen, and the smaller-model sweep remains stopped.
