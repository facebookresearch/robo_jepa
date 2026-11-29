# Reproducing the reports

How to regenerate [`obstacle_reach_100m_n16-512`](reports/obstacle_reach_100m_n16-512/README.md):

- **Candidates ladder:** the 100M model at N = 16 to 512 candidates per CEM iteration.
- **Model-size comparison:** 50M, 300M and 1B at N = 64.

All runs use ObstacleReach scene 0, seeds 0–9 (10 episodes per setting) and the full preset: 18 steps, horizon 5,
CEM 15+10, batch 16. They ran on one RTX 5090 (32 GB).

## 1. Setup

Start from the main [README](README.md) §1–2: the conda env `robo_jepa`, then checkpoints in
`models/wm-scaling-<size>-norms/`. You need these predictors:

| size | weights file |
|---|---|
| 50M | `cooldown_50m_120k.pth.tar` |
| 100M | `cooldown_100m_150k.pth.tar` |
| 300M | `cooldown_300m_300k.pth.tar` |
| 1B | `cooldown_1b_300k.pth.tar` |

Each directory also needs its `config.json` (from `configs/released/wm-<size>/`) and the shared encoder symlink.

Run everything from the repo root with `export PYTHONNOUSERSITE=1`. Run one job at a time: two planners on one GPU
run out of memory.

## 2. Runs

```bash
# (a) 100M candidates ladder: one sub-directory per N, same seeds for every N
python -m experiments run --preset full --task obstacle_reach --model-size 100m \
    --samples 16 32 64 128 256 512 --output results/ladder_100m

# (b) other model sizes at N = 64
for size in 50m 300m 1b; do
  python -m experiments run --preset full --task obstacle_reach --model-size $size --samples 64 \
      --output results/ladder_$size/n0064
done
```

- **Long jobs:** start them with `setsid nohup ... > results/<name>.log 2>&1 &` so they survive closing the terminal.
- **Resume:** if a run stops, repeat the exact same command with `--resume`. Completed trials are skipped.
- **Adding N later:** a new `--samples` value can be added to `results/ladder_100m` afterwards. It merges into the same
  ladder.

Approximate wall time (10 episodes each). Planning time grows linearly with N:

| run | time |
|---|---|
| 100M, N = 16 / 32 / 64 / 128 / 256 / 512 | 0.6 / 0.9 / 1.4 / 2.5 / 4.6 / 8.9 h (about 19 h in total) |
| 50M / 300M / 1B, N = 64 | 1.0 / 2.7 / 5.2 h |

## 3. Report

```bash
python -m experiments report results/ladder_100m \
    --compare results/ladder_50m/n0064 results/ladder_300m/n0064 results/ladder_1b/n0064
```

This writes `results/ladder_100m/report/`:
- `README.md`: the tables;
- the plots: success vs candidates, success vs time, time vs candidates, distance per step and trajectories;
- `episodes/<run>/`: a trajectory plot and video for each episode.

Add `--no-videos` to make it faster.

To publish a snapshot here, copy it without the videos and CSVs (they're not tracked in git), then write the summary
block at the top of its `README.md` by hand:

```bash
rsync -a --exclude '*.mp4' --exclude '*.csv' results/ladder_100m/report/ reports/obstacle_reach_100m_n16-512/
```

## 4. What to expect

Success counts can differ by an episode or so: the simulator and GPU kernels are not bit-exact across machines. The
trends should hold:

- **More candidates (100M):** planning time grows linearly with N (5.4 → 170 s per decision). Success stays at
  1–3/10, and the mean final distance stays at 34–39 cm.
- **Larger model (N = 64):** the mean final distance falls from 36.6 cm (50M) to 17.9 cm (1B). Success at 5 cm is
  4/10 at 1B, against 2/10 at 100M.

For the quantized predictor (int8, SmoothQuant, 8-bit attention), see [QUANTIZATION.md](QUANTIZATION.md).
