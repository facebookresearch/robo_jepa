# Where the RoboCasa evaluation time goes

**TL;DR:** one predictor call is fast (57 ms at 100M, 255 ms at 1B), but an episode makes about 116 × N of them, one
after another. The predictor is 99% of planning time. (One RTX 5090, `--preset full`.)

## Calls per episode

```
episode    18 decisions (one per executed action)
decision   CEM: 15 iterations (first decision), 10 after
iteration  N candidate plans, run in N/16 batches of 16
batch      5-step rollout × 2 predictor calls per step (action_repeat = 2)
```

18 × ~10.3 × N/16 × 10 ≈ 116 N calls: about 6,600 at N = 64 and 53,000 at N = 512.

Measured breakdown (100M, N = 64, one episode of 498 s):
- **Predictor:** 380 s (6,617 calls).
- **Encoder:** 2 s.
- **Simulator, model loading and video:** about 115 s.

Bigger batches don't help: batch 64 takes about 4× as long as batch 16, so the GPU is already full.

| run | 100M | 1B |
|---|---|---|
| one episode, N = 64 | 8.5 min | 31 min |
| 10 episodes, N = 64 | ~1.4 h | ~5 h |
| 10 episodes, N = 512 | ~9 h | ~30–40 h |

## What a CEM iteration does

CEM searches for a good 5-step plan by repeating four steps:
1. **Sample** N plans from a Gaussian.
2. **Score** each one with the world model: how close the predicted features get to the goal image.
3. **Keep** the best few (4 at N = 64).
4. **Refit** the Gaussian to them.

Each iteration samples closer to the good plans. At the end the robot executes the first action of the mean plan.

**Why not just a bigger N?**
- **Good plans are rare.** A plan is 15 numbers (5 steps × xyz), and good ones fill a tiny part of that space. One
  big round of samples stays at the initial broad spread; iterations zoom in on where good plans were found.
- **N is breadth, iterations are depth.** N sets how reliably each round finds good plans; iterations set how far the
  search moves and converges.
- **Related methods:** CEM comes from importance sampling, but uses no reweighting, only "keep the top few".

**Our data:** at fixed iterations, raising N from 16 to 512 (32× the time) left 100M success at 1–3/10. A bigger
model helped more: 1B at N = 64 reached 4/10, with a mean final distance of 18 cm vs 37 cm. Search breadth isn't the
bottleneck; prediction quality is the more likely limit.

## How to make it faster

1. **Faster predictor call:**
   - int8 SmoothQuant + SageAttention: −10% at 100M, −23% at 1B (see [QUANTIZATION.md](QUANTIZATION.md));
   - compiling the whole step.
2. **Fewer calls:**
   - `action_repeat` 1 halves the calls;
   - fewer CEM iterations or a shorter horizon.
3. **Fewer tokens per call:** for example, one camera view instead of two.

Options 2 and 3 change the planner's behaviour, so they need their own success-rate check.
