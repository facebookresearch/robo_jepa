# Reproducing the quantized-predictor results

Two predictor speed-ups, both selectable on the command line:

- **`--quant w8a8_smooth`:** int8 weights and activations, after SmoothQuant scaling. The scaling moves activation
  outliers into the weights, so int8 loses much less accuracy.
- **`--attn sage`:** 8-bit attention (SageAttention).

Details: [experiments/README.md](experiments/README.md#quantized-predictor-variants).

## 1. Setup

Start from the main [README](README.md) setup (conda env `robo_jepa`, checkpoints in `models/`). Then:

```bash
pip install --no-deps sageattention==1.0.6     # only needed for --attn sage
```

Download the 100M and/or 1B checkpoints as in README §2. Use `wm-scaling-<size>-norms`, with the
`cooldown_100m_150k` and `cooldown_1b_300k` weights. SmoothQuant calibration stats for these two sizes ship in
`experiments/calib/`. Other sizes have none yet.

## 2. Speed, memory and error without the simulator (`bench`)

This is the quickest way to compare variants. It builds one planner-shaped input (16 candidates, 4 context frames,
5-step rollout) and times the predictor:

```bash
python -m experiments bench --model-size 1b \
    --variants fp16 w8a8_fused w8a8_smooth w8a8_smooth+sage --out results/bench/1b.json
```

- **Output:** a table of ms per step, peak GPU memory, KV-cache size and predictor size, printed and saved as
  `results/bench/1b.md`.
- **Variants:** each is written `<quant>` or `<quant>+sage`. The first variant is the reference for the relative
  columns.
- **Time:** about a minute per variant.

Add `--holdout` to also measure prediction error: the rollout L1 on 1024 DROID holdout clips, averaged over
steps 1–9.

```bash
python -m experiments bench --model-size 1b --variants fp16 w8a8_smooth w8a8_smooth+sage \
    --holdout --holdout-data /path/to/droid --out results/bench/1b_holdout.json
```

- **Data:** DROID converted with `scripts/data_processing/convert_droid.py`. See
  [scripts/evals/README.md](scripts/evals/README.md).
- **First run:** the encoder (`models/vjepa2_1_vitG_384.pt`) encodes the clips once. They're cached next to the data
  folder.
- **Time per variant:** about 6 min at 100M and 25 min at 1B.
- **Faster check:** `--n-clips 128` is quicker but noisier.

Expected results (RTX 5090; error relative to fp16):

| variant | 100M ms/step | 1B ms/step | 100M L1 | 1B L1 |
|---|---|---|---|---|
| `fp16` | 57.3 | 255.3 | 0.26392 | 0.23093 |
| `w8a8_fused` | 53.2 | – | +0.28% | +1.81% |
| `w8a8_smooth` | 52.6 (−8%) | 214.8 (−16%) | +0.16% | +0.52% |
| `fp16+sage` | 55.6 (−3%) | 238.2 (−7%) | +0.005% | +0.009% |
| `w8a8_smooth+sage` | 51.3 (−10%) | 196.7 (−23%) | +0.17% | +0.53% |

Times vary by about 1 ms between runs. The `w8a8_fused` 100M time comes from an earlier, separate benchmark run.

## 3. RoboCasa task success

Rough runtime on one RTX 5090 (one episode = 18 decisions; times scale linearly with N):

| run | 100M | 1B |
|---|---|---|
| one episode, N = 64, fp16 | 8.5 min | 31 min |
| one episode, N = 64, `w8a8_smooth+sage` | 7.7 min | ~24 min (estimated from the step time) |
| 10 episodes, N = 64 | ~1.3–1.4 h | ~4–5 h |
| 10 episodes, N = 512 | ~8–9 h | ~30 h (int8) to ~40 h (fp16) |

`bench` takes about a minute per variant without `--holdout`; the holdout eval takes about 6 min per variant at 100M
and 25 min at 1B.

The procedure is the same as for the stock model; just add the variant flags. One verification episode first, then
the 10-episode comparison with its plots:

```bash
python -m experiments run --preset full --model-size 100m --samples 64 --trials 1 \
    --quant w8a8_smooth --attn sage --output results/quant_100m_smooth_sage_verify/n0064

python -m experiments run --preset full --model-size 100m --samples 64 \
    --quant w8a8_smooth --attn sage --output results/quant_100m_smooth_sage/n0064
python -m experiments report results/quant_100m_smooth_sage/n0064 --compare results/ladder_100m/n0064
```

- **What we got:** at 100M, N = 64, seed 0, every variant reached the goal (fp16 3.5 cm, int8 0.8 cm, int8 SmoothQuant
  1.9 cm, + SageAttention 4.9 cm).
- **Predictor time per call:** 57.3 → 51.6 ms.
- **10 episodes, int8 vs fp16:** 1/10 vs 2/10 successes, which is within noise.
- **What's open:** whether the faster model raises success at a fixed time budget. That needs the samples ladder,
  ideally at 1B, where the speed-up is largest.
- **Recorded:** `hardware.json` in each trial records the variant, α, the calibration file and the attention kernel.
