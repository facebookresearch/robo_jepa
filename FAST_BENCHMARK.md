# Fast ObstacleReach benchmark

A full ObstacleReach evaluation (see [REPRODUCE_REPORTS.md](REPRODUCE_REPORTS.md)) takes too long to iterate on. At
N = 64, 100M needs about 85 min for 10 episodes and 1B about 5 h. We wanted a setting that:

1. finishes in well under an hour,
2. gives reasonable final distances, and
3. still shows final distance improving as the model gets bigger.

This page covers what we tried, what we settled on, and how long it takes. The options are documented in
[experiments/README.md](experiments/README.md#fast-obstaclereach-benchmark).

## Current decision

```bash
python -m experiments run --preset legacy --task obstacle_reach --model-size 100m --obstacle-class Toaster \
  --reach-min-distance 0.15 --planning-steps 16 --horizon 5 --cem-iterations 5 --later-cem-iterations 3 \
  --samples 32 --trials 5 --maxnorm 0.1 --init-std 0.1 --running-cost --view-weights 0.8 0.2 \
  --quant w8a8_smooth --attn sage --output results/toaster_bench_100m/n0032
```

| | full preset (reports) | fast benchmark |
|---|---|---|
| obstacle | CoffeeMachine (27 cm wide, top 1.28 m) | Toaster (top 1.11 m) |
| start–goal distance | 25–50 cm | 15–50 cm (seeds 0–4 start at 37.8 cm mean) |
| episodes / steps | 10 / 18 | **5 / 16** |
| candidates N, CEM iterations | 64 (ladder 16–512), 15+10 | **32, 5+3** |
| action bound / initial std per step | 0.3 m / 0.3 m | **0.1 m / 0.1 m** |
| CEM cost | goal distance at the final rollout step | **summed over every rollout step** |
| camera weights (left / wrist) | 0.5 / 0.5 | **0.8 / 0.2** |
| predictor | fp32 | **int8 SmoothQuant + 8-bit SageAttention** |
| **100M: planning s/decision, min/episode** | 21.3 s, 8.5 min (N=64) | **2.9 s, 2.8 min** |
| **100M: whole run** | ~85 min | **~14 min** |
| 300M: planning s/decision, min/episode | 46.6 s, 16 min (N=64) | 6.5 s, 3.9 min |
| 300M: whole run | ~2.7 h | ~20 min |
| 1B: planning s/decision, min/episode | 96.3 s, 31 min (N=64) | ~11–14 s, ~5 min (estimate, not yet run) |

About 42 s of each episode is start-up, and the simulator adds about 5 s per executed step. With the faster settings,
planning is no longer the main cost for 100M.

Current results (same seeds 0–4, start distance 37.8 cm mean):

| model | success | mean final distance | per seed (cm) | planning s/decision | whole run |
|---|---|---|---|---|---|
| 100M | 2/5 | 17.3 cm | 0.8, 0.7, 32.8, 36.8, 15.5 | 2.9 s | ~14 min |
| 300M | 2/5 | 15.6 cm | 0.9, 0.9, 27.7, 33.3, 15.4 | 6.5 s | ~20 min |

300M is closer than 100M on the two hardest seeds (2 and 3), but the gap is small at 5 episodes. We are iterating on
100M only for now. If a change helps 100M, we check it on the bigger models afterwards.

The int8 setting (SmoothQuant) needs a calibration file per model size. Files ship for 100M, 300M and 1B; see
[experiments/README.md](experiments/README.md#smoothquant-w8a8_smooth) to make one for another size. SmoothQuant's
error on the DROID holdout (rollout L1 vs fp16): 100M +0.16%, 300M +0.25%, 1B +0.52%.

## What we tried

| step | result | decision |
|---|---|---|
| **ObjectReach** instead of ObstacleReach | 100M at N=16 already reaches 10/10 (1.1 cm mean) | too easy: saturated, no model-size trend |
| **ObjectPush** | the paper reports no success below ~1e22 training FLOPs; only our 1B is close (1.5e22) | too hard for 100M |
| **ObstacleReach, cheaper budget** (CoffeeMachine, N=64) | mean final distance 50M 36.6, 100M 37.1, 300M 24.2, 1B 17.9 cm | shows the size trend, but small models barely move toward the goal |
| **Shorter start–goal distance** (15–30 cm, CoffeeMachine) | env reset fails | not possible: start and goal sit on opposite sides of the obstacle, so the minimum is ~33 cm for the coffee machine |
| **Smaller obstacle**, N=32, CEM 5+3, 5 episodes | toaster: 100M 27.3 cm, 1B 17.4 cm. Coffee machine: 39.9 vs 24.3 cm. Paper towel: 19.7 vs 18.3 cm | **Toaster**: shorter paths and still a clear 100M → 1B gap. The paper towel gap is too small |
| **int8 quantization** for evaluation | predictor time −10% (100M) / −23% (1B); holdout L1 +0.2% / +0.5% | **on**, accuracy cost is negligible |
| **Smaller actions** (0.1 m bound and std, 16 steps) | 100M 1/5, 33.2 cm. Episodes that succeed now settle within 1 cm instead of overshooting with 0.3 m steps | **on** |
| **Running cost** (score every rollout step, MPPI-style) | 2/5, 32.3 cm (horizon 3); 2/5, 31.2 cm (horizon 5) | **on**, small gain. A longer horizon did not fix the failing seeds |
| **Camera weights** 0.8/0.2 and 1.0/0.0 (left/wrist) | **17.3 cm** and 18.6 cm, both 2/5 | **0.8 / 0.2** |

### Why the camera weights matter

Seeds 2–4 failed in the same way: the arm moved away from the toaster and hovered over empty counter. Their goals are
low, behind the toaster. From there the wrist camera sees almost nothing but plain counter. With equal camera weights,
half of the score is satisfied by hovering over *any* empty counter, so retreating scores well.

Giving the left (side) camera, which shows where the arm is, more weight removes that shortcut. 100M, all other
settings as in the current decision, final distance per seed in cm:

| camera weights (left / wrist) | success | mean | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|---|
| 0.5 / 0.5 (stock) | 2/5 | 31.2 | 0.6 | 1.1 | 54.1 | 49.0 | 51.1 |
| **0.8 / 0.2** | 2/5 | **17.3** | 0.8 | 0.7 | 32.8 | 36.8 | 15.5 |
| 1.0 / 0.0 (left only) | 2/5 | 18.6 | 2.6 | 1.4 | 27.6 | 27.5 | 34.1 |

Seeds 2–4 go from ~50 cm (retreating) to 15–37 cm. Keeping a little wrist weight (0.2 instead of 0) helps fine
positioning: seed 0 ends at 0.8 cm with it and 2.6 cm without.

### Why seed 0 usually succeeds

The env builds the goal image by running a scripted controller toward the target. That controller often stops 12–20
cm short (above the target). For seeds 0 and 5, the resulting goal pose ends up just 1–5 cm below the coffee machine
top, and the arm moves in +x, which makes the goal easy. Seeds with goals 17–23 cm below the top fail more often.
Treat per-seed differences as partly a property of the goal, not just of the planner.

## Caveats

- 5 episodes give wide confidence intervals: 2/5 is a 12–77% CI. Compare mean and per-seed final distance, not just
  success rate. All runs use the same seeds (0–4), so the comparison is paired.
- Success means a final distance of at most 5 cm to the **goal-image pose**, not the env's sampled target. The two
  differ by ~10 cm on average because the scripted controller stops short (see the
  [goal image vs env target](experiments/README.md#goal-image-vs-env-target) note).
- 1B has not been run with the final configuration yet. In this configuration the size trend so far is 100M 17.3 cm
  vs 300M 15.6 cm. At 0.3 m actions it was clearer: 100M 27.3 cm vs 1B 17.4 cm.
