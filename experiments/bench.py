# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Predictor speed, memory and prediction error per variant, without the simulator (`python -m experiments bench`).

Speed and memory: one planner-shaped input, as one CEM batch sees it. A batch-1 context of `--ctx-frames` frames
(the first frame, then a KV-cache warm-up over the rest) is repeated to `--batch-size` candidates and rolled out
`--horizon` KV-cached steps under fp16 autocast, with the GPU-state step of experiments/fast_planner.py. Features are
random: speed does not depend on them. The median over `--iters` rollouts is reported as ms per predictor step.
Memory is the peak allocated during timing, plus the stored predictor size.

Error (`--holdout`): the DROID holdout forward-prediction eval of scripts/evals/eval_droid_holdout.py (its own clip
selection, KV-cached rollout and metric). The reported number is the rollout L1 averaged over steps 1-9. The encoded
clips are cached next to `--holdout-data`, so the ViT-G encoder runs only the first time.

Variants are `<quant>` or `<quant>+sage`, with quant one of the `run --quant` modes. The first variant is the
reference for the relative columns.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def parse_variant(v, quant_modes):
    quant, _, attn = v.partition("+")
    if quant not in quant_modes or attn not in ("", "sage"):
        raise ValueError(f"bad variant {v!r}: use <quant>[+sage] with quant in {quant_modes}")
    return quant, attn == "sage"


def load(model_dir, weights, quant, sage, smooth_alpha, calib_stats, encoder=False):
    """Load on CPU, apply the variant there, then move to the GPU (large predictors do not fit on it in fp32)."""
    from app.robo_jepa.world_model import WorldModel
    from . import sage_attn
    from .quant import apply_variant
    sage_attn.apply() if sage else sage_attn.remove()
    wm = WorldModel.load_pretrained(str(model_dir), weights_filename=weights, load_decoder=False,
                                    load_encoder=encoder, device="cpu")
    wm.eval()
    wm.transition_model.requires_grad_(False)
    info = apply_variant(wm.transition_model, quant, smooth_alpha, calib_stats)
    wm.to("cuda")
    return wm, info


def planner_state(wm, samples, ctx_frames, seed=0, views=2, embodiment_id=2, proprio_dim=7):
    from app.robo_jepa.world_model import WorldModelState
    g = torch.Generator().manual_seed(seed)
    tm = wm.transition_model
    feats = torch.randn(1, ctx_frames, views, tm.grid_height, tm.grid_width, 1664, generator=g)
    poses = torch.randn(1, ctx_frames, proprio_dim, generator=g) * 0.1
    meta = dict(view_map=torch.tensor([[0, 2][:views]]), embodiment_ids=torch.tensor([[embodiment_id]]))
    st = WorldModelState.from_features(features=feats[:, :1], states=poses[:, :1], **meta).to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for k in range(1, ctx_frames):  # batch-1 KV-cache warm-up over the remaining context, as policy_client does
            _, st = wm.step(torch.randn(1, 1, 7, generator=g) * 0.05, st, no_grad=True, device="cuda", use_cache=True)
            st.features, st.states = feats[:, k:k + 1].to("cuda"), poses[:, k:k + 1].to("cuda")
    return st.repeat(samples)


@torch.no_grad()
def rollout(wm, state, actions):
    hist = state.to("cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for h in range(actions.shape[1]):
            _, hist = wm.step(actions[:, h:h + 1], hist, no_grad=True, device="cuda", use_cache=True)
    return hist


def speed(wm, samples, horizon, ctx_frames, iters, warmup=3):
    state = planner_state(wm, samples, ctx_frames)
    actions = torch.randn(samples, horizon, 7, generator=torch.Generator().manual_seed(1)) * 0.05
    actions[..., 3:] = 0
    for _ in range(warmup):  # includes torch.compile autotuning of the int8 GEMMs
        rollout(wm, state, actions)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        hist = rollout(wm, state, actions)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated()
    kv = sum(t.numel() * t.element_size() for t in hist.cache.keys + hist.cache.values)
    med = sorted(times)[len(times) // 2]
    return {"step_ms": med * 1e3 / horizon, "rollout_ms": med * 1e3, "peak_mem_mb": peak / 2**20,
            "rollout_mem_mb": (peak - base) / 2**20, "kv_cache_mb": kv / 2**20}


def holdout_clips(data, encoder_wm_loader, n_clips, seed):
    import eval_droid_holdout as E
    cache = Path(data).resolve().parent / f"droid_holdout_clips_n{n_clips}_s{seed}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)["clips"]
    print(f"encoding {n_clips} DROID holdout clips (once; cached at {cache})", flush=True)
    E.ensure_metadata(data)
    wm = encoder_wm_loader()
    clips, n_episodes = E.encode_clips(wm.encoder, data, n_clips, seed, "cuda")
    torch.save({"clips": clips, "n_episodes": n_episodes}, cache)
    del wm
    gc.collect()
    torch.cuda.empty_cache()
    return clips


def holdout_error(wm, clips, batch_size, seed):
    import eval_droid_holdout as E
    wm.predictor_window_steps, wm.eval_rollout_steps = 1, E.EVAL_ROLLOUT_STEPS
    wm.rollout_steps, wm.rollout_stop_gradient = 2, True
    E.seed_all(seed)
    metrics, _ = E.eval_checkpoint(wm, clips, "cuda", batch_size, kv_cache=True)
    per_step = [metrics[f"rollout/l1_loss/{i}"] for i in range(1, E.EVAL_ROLLOUT_STEPS)]
    return {"l1": sum(per_step) / len(per_step), "l1_per_step": per_step}


def calibrate(a, steps):
    """SmoothQuant calibration stats for `run/bench --quant w8a8_smooth` (`python -m experiments calibrate`).

    Per-input-channel absmax of every predictor nn.Linear, recorded while the unquantized predictor runs the DROID
    holdout eval (KV-cached 9-step rollouts) on `--n-clips` clips drawn with `--clip-seed`. The defaults (64 clips,
    seed 7, batch 16) are the recipe of the shipped experiments/calib/droid_<size>.pt files.
    """
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from .smoothquant import collect_act_stats, outlier_summary
    torch.set_grad_enabled(False)
    model_dir = (a.checkpoint_dir or a.models_dir / f"wm-scaling-{a.model_size}-norms").expanduser().resolve()
    weights = "world_model.pth.tar" if a.checkpoint_dir else f"cooldown_{a.model_size}_{a.checkpoint_step or steps[a.model_size]}.pth.tar"
    out = (a.out or ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt").resolve()
    if out.exists() and not a.force:
        raise ValueError(f"{out} exists; pass --force to overwrite or --out for another path")
    clips = holdout_clips(a.holdout_data, lambda: load(model_dir, weights, "none", False, None, None, True)[0],
                          a.n_clips, a.clip_seed)
    wm, _ = load(model_dir, weights, "none", False, None, None)
    t = time.time()
    stats = collect_act_stats(wm.transition_model, lambda: holdout_error(wm, clips, a.batch_size, a.clip_seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, out)
    worst = max(outlier_summary(stats).items(), key=lambda kv: kv[1]["max_over_median"])
    print(f"{len(stats)} linear layers calibrated on {len(clips)} clips in {time.time() - t:.0f} s; largest "
          f"channel outlier: {worst[0]} (max/median absmax {worst[1]['max_over_median']:.0f})\nwrote {out}", flush=True)


def table(rows, ref):
    def rel(r, k):
        return "" if r is ref or k not in ref else f" ({(r[k] / ref[k] - 1) * 100:+.1f}%)"

    head = ["variant", "ms / step", "peak GPU MB", "KV cache MB", "predictor MB"]
    has_l1 = any("l1" in r for r in rows)
    head += ["holdout L1", "L1 vs ref"] if has_l1 else []
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["variant"], f"{r['step_ms']:.1f}{rel(r, 'step_ms')}", f"{r['peak_mem_mb']:.0f}",
                 f"{r['kv_cache_mb']:.0f}", f"{r['predictor_mb']:.0f}"]
        if has_l1:
            cells += [f"{r['l1']:.5f}", "–" if r is ref else f"{(r['l1'] / ref['l1'] - 1) * 100:+.3f}%"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bench(a, steps, quant_modes):
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from . import fast_planner
    fast_planner.apply()  # GPU-state WorldModel.step, as in planner runs
    from .quant import model_size_bytes
    torch.set_grad_enabled(False)
    variants = [parse_variant(v, quant_modes) for v in a.variants]
    model_dir = (a.checkpoint_dir or a.models_dir / f"wm-scaling-{a.model_size}-norms").expanduser().resolve()
    weights = "world_model.pth.tar" if a.checkpoint_dir else f"cooldown_{a.model_size}_{a.checkpoint_step or steps[a.model_size]}.pth.tar"
    calib = (a.calib_stats or ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt").resolve()
    if any(q == "w8a8_smooth" for q, _ in variants) and not calib.exists():
        raise ValueError(f"no calibration stats {calib}; create it with python -m experiments "
                         f"calibrate --model-size {a.model_size}, or pass --calib-stats")
    clips = None
    if a.holdout:
        clips = holdout_clips(a.holdout_data, lambda: load(model_dir, weights, "none", False, None, None, True)[0],
                              a.n_clips, a.clip_seed)
    rows = []
    for name, (quant, sage) in zip(a.variants, variants):
        print(f"== {name}", flush=True)
        wm, info = load(model_dir, weights, quant, sage, a.smooth_alpha, calib)
        r = {"variant": name, "quant": quant, "attn": "sage" if sage else "sdpa",
             "predictor_mb": model_size_bytes(wm.transition_model) / 2**20, **info}
        r.update(speed(wm, a.batch_size, a.horizon, a.ctx_frames, a.iters))
        if clips is not None:
            t = time.time()
            r.update(holdout_error(wm, clips, a.holdout_batch_size, a.clip_seed))
            r["holdout_s"] = time.time() - t
        if sage:
            from . import sage_attn
            r["sage_calls"] = dict(sage_attn.STATS)
        print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items() if k != "l1_per_step"}, flush=True)
        rows.append(r)
        del wm
        gc.collect()
        torch.cuda.empty_cache()
    from . import sage_attn
    sage_attn.remove()
    settings = (f"{a.model_size} · batch {a.batch_size} · {a.ctx_frames} context frames · horizon {a.horizon} · "
                f"median of {a.iters} rollouts · {torch.cuda.get_device_name()}"
                + (f" · holdout {a.n_clips} clips (seed {a.clip_seed}), L1 = mean rollout L1 over steps 1-9"
                   if clips is not None else ""))
    md = f"{settings}\n\n{table(rows, rows[0])}\n"
    print("\n" + md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"settings": settings, "args": {k: str(v) for k, v in vars(a).items()},
                                     "rows": rows}, indent=2))
        a.out.with_suffix(".md").write_text(md)
        print(f"wrote {a.out} and {a.out.with_suffix('.md')}")
