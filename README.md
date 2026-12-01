# RoboJEPA experiment interface

Run frozen RoboJEPA models on RoboCasa tasks and measure robot performance alongside encoder and predictor efficiency. This fork provides one command-line interface, reproducible trial settings, and JSON/CSV results, including the local ObstacleReach adjustments.

Built on **[facebookresearch/robo_jepa](https://github.com/facebookresearch/robo_jepa)**, the original RoboJEPA repository. See its [README](https://github.com/facebookresearch/robo_jepa#readme) for the paper, model catalog, training instructions, and upstream deployment tools. The original model and simulator code is retained here; this fork's experiment interface lives in [`experiments/`](experiments/).

## 1. Clone and install

```bash
git clone https://github.com/Aryan-Naveen/robo_jepa.git
cd robo_jepa
```

Run all commands below from this repository root.

Python 3.11, Linux, an NVIDIA CUDA GPU, RoboCasa assets, a frozen predictor checkpoint, and the frozen V-JEPA 2.1 encoder are required. The local development machine uses an RTX 5090 (32 GiB), PyTorch 2.7.1 and CUDA 12.8. For that setup:

```bash
conda env create -f experiments/environment-cu128.yml
conda activate robo_jepa
export PYTHONNOUSERSITE=1
python -m robocasa.scripts.setup_macros
python -m robosuite.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
```

The upstream `environment.yml` is the CUDA 12.6 alternative. The environment includes upstream training dependencies too; these are retained to avoid breaking imports in the existing policy client. Cosmos decoder weights and tokenizer are not needed for this interface. Setup needs internet access and about 23 GB for kitchen assets, in addition to packages and model weights.

## 2. Download checkpoints

The following example prepares the 1B predictor and its shared frozen encoder:

```bash
mkdir -p models/wm-scaling-1b-norms
cp configs/released/wm-1b/config.json models/wm-scaling-1b-norms/config.json
curl -fL --retry 3 -o models/wm-scaling-1b-norms/cooldown_1b_300k.pth.tar \
  https://dl.fbaipublicfiles.com/robojepa/wm/wm-1b/cooldown_1b_300k.pth.tar
curl -fL --retry 3 -o models/vjepa2_1_vitG_384.pt \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt
ln -s ../vjepa2_1_vitG_384.pt models/wm-scaling-1b-norms/encoder.pth.tar
```

Other model URLs and checkpoint steps are listed in the [original RoboJEPA README](https://github.com/facebookresearch/robo_jepa#readme). Models default to these final steps: 22M/150k, 50M/120k, 100M/150k, 300M/300k, 1B/300k, 2B/450k, 4B/450k, 8B/300k. Override with `--checkpoint-step`. Alternatively use `--checkpoint-dir DIR` containing `config.json`, `world_model.pth.tar`, and `encoder.pth.tar`; in that mode `--model-size` is a reporting label and you must match it to the supplied weights.

## 3. Run experiments

```bash
python -m experiments run \
  --task obstacle_reach --model-size 1b --trials 10 \
  --models-dir models --output outputs/obstacle-1b
```

This selects the validated **original left-to-right N256 recipe**: 1B, seeds 10–19,
horizon 2, eight actions, CEM 4/2, CoffeeMachine, 20–35 cm sampled distance,
endpoints anchored 5 cm below the fixture top, and 3 cm clearance. It achieved
**9/10 at 208.6 seconds/episode (34.76 minutes total)** on the development set.
The easier 2-cm-below-top / 1-cm-clearance variant achieved 10/10 at N64; it is
**not** the default. See [paired results](reports/reach_scaling_20261201/n256_comparison.md)
and [the easier recipe](reports/reach_scaling_20261201/README.md).

The default uses FP16/SageAttention; install SageAttention if absent:
`pip install --no-deps sageattention==1.0.6`. Explicit flags override defaults.
Use `--preset legacy` for the previous settings; `smoke` and `full` also retain
historical defaults. Other tasks keep their previous defaults. `1B` and `1b` are both accepted.

The main arguments are `--task {reach,object_reach,obstacle_reach,push}`, `--model-size {22m,50m,100m,300m,1b,2b,4b,8b}`, and `--trials N`. All parameters are available via `python -m experiments run --help`.

Quantized predictor (int8, SmoothQuant, 8-bit attention) and the simulator-free `python -m experiments bench` for speed, memory and prediction error: see [QUANTIZATION.md](QUANTIZATION.md).

To regenerate the report in `reports/` (100M candidates ladder and model-size comparison), see [REPRODUCE_REPORTS.md](REPRODUCE_REPORTS.md).

Useful variations:

```bash
# Cheap pipeline smoke test, not a task-performance measurement
python -m experiments run --task obstacle_reach --model-size 300m --trials 1 \
  --samples 4 --batch-size 4 --planning-steps 1 --horizon 1 \
  --cem-iterations 1 --output outputs/smoke

# Change task, model, scene, seeds, and CEM budget
python -m experiments run --task reach --model-size 50m --trials 10 \
  --scene 0 --seed 10 --samples 64 --output outputs/reach-50m

# Smaller batches for a larger model (total candidate budget stays 256)
python -m experiments run --model-size 2b --batch-size 8 --trials 3 \
  --output outputs/obstacle-2b

# Inspect all resolved options and exact subprocess commands, without GPU/model loading
python -m experiments run --output outputs/example --dry-run

# Repeat the exact original command with --resume to skip completed trials
python -m experiments run --task obstacle_reach --model-size 1b --trials 10 \
  --models-dir models --output outputs/obstacle-1b --resume

python -m experiments summarize outputs/obstacle-1b

# Candidates-per-iteration ladder: quick check first, then the full run; then tables, plots and videos
python -m experiments run --preset smoke --model-size 100m --output outputs/ladder-smoke
python -m experiments run --preset full --model-size 100m --output outputs/ladder-100m
python -m experiments report outputs/ladder-100m      # -> outputs/ladder-100m/report/README.md
```

See [candidates ladder and report](experiments/README.md#candidates-ladder-and-report) (adding N to an existing ladder, cost per episode).

**Preliminary results:** [100M ObstacleReach ladder, N = 16–512, and model sizes 50M–1B at N = 64, 10 seeds](reports/obstacle_reach_100m_n16-512/README.md) (success, planning time, trajectories with the obstacle).

Each trial runs one episode with a distinct task seed; the scene stays fixed. Encoder and predictor weights remain frozen. Runs use a single GPU in eager mode. Download the corresponding checkpoints before switching model sizes.

A failed trial is recorded in `failure.json` and the run continues. Repeat the same command with `--resume` to retry it and skip completed trials. Resume requires identical settings and unchanged checkpoint files. For concurrent runs, choose distinct output directories, `--port`, and `--master-port` values.

## Configure a run

| Argument | Purpose | Default |
|---|---|---|
| `--task` | `reach`, `object_reach`, `obstacle_reach`, or `push` | `obstacle_reach` |
| `--model-size` | Frozen predictor size, from `22m` through `8b` | `1b` for ObstacleReach; `300m` otherwise |
| `--trials` | Number of episodes, one per task seed | `10` for ObstacleReach; `3` otherwise |
| `--scene` / `--seed` | Fixed kitchen and first task/planner seed | Scene `0` (`4` for push); seed `10` for ObstacleReach, `0` otherwise |
| `--preset` | `legacy` (previous defaults), `smoke`, or `full`; explicit flags take precedence | none |
| `--samples` | Total CEM candidates per iteration; several values run a ladder | `256` for ObstacleReach; `1024` otherwise |
| `--batch-size` | Candidates evaluated together; must divide `--samples` | `16` |
| `--planning-steps` | Maximum executed planning decisions | `8` for ObstacleReach, `18` for push, `5` otherwise |
| `--horizon` | Predicted rollout length | `2` for ObstacleReach, `5` for push, `1` otherwise |
| `--models-dir` | Directory containing downloaded model folders | `models` |
| `--output` | Run directory for metrics, logs, and trajectories | Required |
| `--flops` | `once` per input shape (cheap), `all` (slow), or `off` | `off` for ObstacleReach; `once` otherwise |
| `--success-distance` | Reach tasks: success if the final distance to the goal is at most this (m) | `0.05` |
| `--success-reference` | Reach tasks: measure distance to the goal-image pose (`goal_pose`) or the env's sampled target (`target`) | `goal_pose` |
| `--no-fast-planner` | Keep the stock planner's per-batch `gc.collect()` and GPU->CPU state copy | fast planner on |
| `--quant` | Predictor variant: `none` (stock), `fp16`, `w8a16`, `w8a8`, `w8a8_fused` (fast int8), `w8a8_smooth` (SmoothQuant + fast int8; `--smooth-alpha`, `--calib-stats`), `w8a8_fake`; see [quantized predictor](experiments/README.md#quantized-predictor-variants) | `fp16` for ObstacleReach; `none` otherwise |
| `--attn` | Predictor attention: `sdpa` (stock) or `sage` (8-bit SageAttention, needs `pip install --no-deps sageattention==1.0.6`); see [8-bit attention](experiments/README.md#8-bit-attention---attn-sage) | `sage` for ObstacleReach; `sdpa` otherwise |
| `--obstacle-class` | ObstacleReach obstacle fixture, e.g. `Toaster` for shorter paths; see [fast ObstacleReach benchmark](experiments/README.md#fast-obstaclereach-benchmark) | `CoffeeMachine` |
| `--maxnorm` / `--robot-init-std` | CEM per-step translation bound and initial std (m) | ObstacleReach: `0.12` / `0.07`; otherwise `0.3` / `0.3` |
| `--view-weights` | Left (side) and wrist camera weights in CEM elite selection | ObstacleReach: `1 0`; otherwise `0.5 0.5` |
| `--running-cost` | CEM scores the goal distance after every rollout step (summed), not only the last | off |

Additional flags control checkpoint selection, objects, obstacle distances, GPU, ports, timeouts, and CEM iteration counts. Inspect them with `python -m experiments run --help`.

**ObstacleReach defaults:** eight execution steps, horizon two, 256 samples, CEM 4/2,
25% elites, Gaussian proposals, best sampled final plan, stage-cost weight 0.5,
and one predictor step per action. The task is left-to-right across the CoffeeMachine,
with a 20–35 cm sampled separation, a height anchor 5 cm below the fixture top, and
3 cm clearance. Success remains final distance ≤5 cm to the actual goal-image pose.
Raw videos are retained; automatic reports and FLOP counting are off. Deferred camera
rendering remains opt-in. See [task defaults](experiments/README.md#defaults-and-local-adjustments).

## Read the results

```text
outputs/obstacle-1b/
├── config.json                   # resolved experiment settings
├── checkpoint_provenance.json    # model config and checkpoint metadata
├── revision.json                 # source revision and Python version
├── summary.json                  # aggregate task and efficiency metrics
├── trials.csv                    # one row per completed trial
└── trial_00000/                  # repeated for each seed
    ├── metrics.json              # task metrics and per-decision predictor totals
    ├── efficiency.json           # raw encoder/predictor measurements
    ├── hardware.json             # GPU, runtime, parameter counts
    ├── commands.json             # exact simulator and planner commands
    ├── server.log / planner.log
    └── episode_*.npz / *.mp4     # trajectory and videos
```

Robot metrics include **success rate (SR)**, **final distance to the goal**, **task progress**, and **planning steps to first success**. Encoder and predictor metrics include **output tokens/second**, **average/peak GPU allocation**, **FLOPs/MACs**, and **forward latency** across batches and amortized per sample.

Success rate excludes trials that failed to execute, so check completed/requested trial counts. Tokens are visual latent embeddings; per-sample latency is amortized batch latency. Average memory is sampled at call boundaries, and peak memory includes other tensors resident in the planner process. FLOPs are counted once per input shape and those calls are excluded from latency statistics. See [precise metric definitions](experiments/README.md#outputs-and-metric-definitions) before comparing results.

## Reference and validation

- [Experiment reference](experiments/README.md): task defaults, metric definitions, execution behavior, and previous results.
- [Preliminary report: 100M ObstacleReach ladder](reports/obstacle_reach_100m_n16-512/README.md): success and planning time for N = 16–512 candidates per CEM iteration, 10 seeds, plus 50M / 300M / 1B at N = 64.
- [Historical ObstacleReach baseline](experiments/baselines/obstacle_band25_300m.json): the local 300M sample-budget ladder.
- [Original repository](https://github.com/facebookresearch/robo_jepa): upstream research, checkpoints, and training documentation.
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

```bash
python -m unittest discover -s experiments/tests -v
python -m compileall -q experiments
```

The integration is covered by the experiment unit tests, including exact configuration parity with the recorded N256 recipe, legacy/default compatibility, and sampler fixtures. Measured GPU runs and their source provenance are preserved in the linked reports; the integrated branch was validated with tests and reproduction dry-runs rather than rerunning the entire GPU benchmark.
