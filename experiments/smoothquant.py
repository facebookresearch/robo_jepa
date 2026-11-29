"""SmoothQuant (Xiao et al., ICML 2023) for the predictor: the `w8a8_smooth` variant.

A few activation channels carry large values for every token, which makes per-token int8 activations lossy. For a
linear Y = X W^T preceded by a channel-wise op, divide input channel j by s_j and multiply weight column j by s_j:
Y = (X diag(s)^-1)(W diag(s))^T, unchanged in exact arithmetic, with
    s_j = max|X_j|^alpha / max|W_:,j|^(1 - alpha)          (alpha = migration strength).
s^-1 is folded into the op that produces X, so there is no runtime cost; the model is then quantized exactly like
`w8a8_fused` (experiments/quant.py).

Folds in a predictor Block (pre-norm, RMSNorm, GELU MLP or SwiGLU, RoPE attention):
    norm1 -> attn.qkv (attn.q + attn.kv with GQA)       into norm1.weight (and bias for LayerNorm)
    norm2 -> mlp.fc1 (SwiGLU: fc1 + fc2)                into norm2.weight
    V rows of qkv/kv -> attn.proj                        attention output is linear in V; with GQA one scale per
                                                         (KV head, dim), shared by that KV head's query heads
    SwiGLU fc2 rows -> fc3                               silu(x1) * x2 is linear in x2
    predictor_norm -> predictor_proj
The GELU MLP's fc2 and predictor_embed are not foldable and keep plain per-token int8.

Calibration stats (per-input-channel absmax of every predictor nn.Linear) ship in experiments/calib/droid_<size>.pt.
They were collected on 64 DROID holdout clips with KV-cached 9-step rollouts (tinyml/eval_holdout_q.py --quant smooth
--stats-out, in the course workspace). DROID holdout rollout L1 vs fp16 (1024 clips): 100M int8 +0.28% -> +0.16%
(alpha 0.5/0.7), 1B +1.81% -> +0.52% (alpha 0.7). Same speed as w8a8_fused.
"""

import torch
import torch.nn as nn

# ----------------------------------------------------------------------------------------------- calibration
@torch.no_grad()
def collect_act_stats(model: nn.Module, run):
    """Run `run()` with hooks on every nn.Linear of `model`; return {name: per-input-channel absmax (fp32, CPU)}."""
    stats, hooks = {}, []

    def make_hook(name):
        def hook(mod, inp):
            x = inp[0].detach()
            a = x.reshape(-1, x.shape[-1]).abs().float()
            cm = a.amax(0)
            prev = stats.get(name)
            stats[name] = cm if prev is None else torch.maximum(prev, cm)
        return hook

    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_pre_hook(make_hook(name)))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    return {k: v.cpu() for k, v in stats.items()}


def outlier_summary(stats):
    """Per layer: max/median of the per-channel absmax (large = a few channels dominate) and the top channels."""
    out = {}
    for name, cm in stats.items():
        med = cm.median().clamp(min=1e-8)
        top = torch.topk(cm, k=min(5, cm.numel()))
        out[name] = {"absmax": float(cm.max()), "median_ch_absmax": float(med),
                     "max_over_median": float(cm.max() / med), "top_channels": top.indices.tolist(),
                     "top_values": [round(v, 3) for v in top.values.tolist()]}
    return out


# ------------------------------------------------------------------------------------------------- smoothing
def _scales(act_max, w_cols_max, alpha):
    w = w_cols_max.float().clamp(min=1e-5)
    a = act_max.float().to(w.device).clamp(min=1e-5)
    return (a.pow(alpha) / w.pow(1 - alpha)).clamp(min=1e-5)


def _cols_max(*lins):
    return torch.stack([l.weight.detach().abs().amax(0).float() for l in lins]).amax(0)


@torch.no_grad()
def _fold_into_norm(norm, lins, act_max, alpha):
    s = _scales(act_max, _cols_max(*lins), alpha).to(norm.weight.device)
    norm.weight.div_(s.to(norm.weight.dtype))
    if getattr(norm, "bias", None) is not None:
        norm.bias.div_(s.to(norm.bias.dtype))
    for l in lins:
        l.weight.mul_(s.to(l.weight.dtype)[None, :])
    return s


@torch.no_grad()
def _fold_rows(src, rows, dst, s):
    """Divide output rows `rows` of `src` by s and multiply input columns of `dst` by s."""
    s = s.to(src.weight.device)
    src.weight[rows] /= s.to(src.weight.dtype)[:, None]
    if src.bias is not None:
        src.bias[rows] /= s.to(src.bias.dtype)
    dst.weight.mul_(s.to(dst.weight.dtype)[None, :])


@torch.no_grad()
def _fold_v_into_proj(attn, act_max, alpha):
    if getattr(attn, "_tp_head_major", False):
        raise NotImplementedError("head-major (TP) qkv layout")
    hd, hq = attn.head_dim, attn.num_heads
    hk = getattr(attn, "num_kv_heads", hq)
    g = hq // hk
    # proj input channel c = head * hd + d; head h reads KV head h // g. One scale per (KV head, d).
    w = attn.proj.weight.detach().abs().amax(0).float().view(hk, g, hd).amax(1)
    a = act_max.float().to(w.device).view(hk, g, hd).amax(1)
    s_kv = _scales(a.reshape(-1), w.reshape(-1), alpha)
    s_proj = s_kv.view(hk, 1, hd).expand(hk, g, hd).reshape(-1)
    if hk == hq:
        src, start = attn.qkv, 2 * hq * hd   # rows laid out (3, heads, hd)
    else:
        src, start = attn.kv, hk * hd       # rows laid out (2, kv_heads, hd)
    rows = torch.arange(start, start + hk * hd, device=src.weight.device)
    src.weight[rows] /= s_kv.to(src.weight)[:, None]
    if src.bias is not None:
        src.bias[rows] /= s_kv.to(src.bias)
    attn.proj.weight.mul_(s_proj.to(attn.proj.weight)[None, :])
    return s_proj


@torch.no_grad()
def smooth_model(model: nn.Module, stats: dict, alpha: float):
    """Apply SmoothQuant scaling in place. Returns {linear name: s} for every smoothed linear (its input is now
    X / s, so its calibrated per-channel absmax becomes stats[name] / s)."""
    applied = {}
    for name, m in model.named_modules():
        if not (hasattr(m, "norm1") and hasattr(m, "attn") and hasattr(m, "norm2") and hasattr(m, "mlp")):
            continue
        p = f"{name}." if name else ""
        attn, mlp = m.attn, m.mlp
        if hasattr(attn, "qkv"):
            qkv_names = [p + "attn.qkv"]
            lins = [attn.qkv]
        else:
            qkv_names = [p + "attn.q", p + "attn.kv"]
            lins = [attn.q, attn.kv]
        act = torch.stack([stats[n] for n in qkv_names]).amax(0)
        s = _fold_into_norm(m.norm1, lins, act, alpha)
        for n in qkv_names:
            applied[n] = s
        applied[p + "attn.proj"] = _fold_v_into_proj(attn, stats[p + "attn.proj"], alpha)
        if hasattr(mlp, "fc3"):  # SwiGLU
            s = _fold_into_norm(m.norm2, [mlp.fc1, mlp.fc2], stats[p + "mlp.fc1"], alpha)
            applied[p + "mlp.fc1"] = applied[p + "mlp.fc2"] = s
            s3 = _scales(stats[p + "mlp.fc3"], _cols_max(mlp.fc3), alpha)
            _fold_rows(mlp.fc2, torch.arange(mlp.fc2.out_features, device=mlp.fc2.weight.device), mlp.fc3, s3)
            applied[p + "mlp.fc3"] = s3
        else:
            applied[p + "mlp.fc1"] = _fold_into_norm(m.norm2, [mlp.fc1], stats[p + "mlp.fc1"], alpha)
    if hasattr(model, "predictor_norm") and isinstance(getattr(model, "predictor_proj", None), nn.Linear):
        applied["predictor_proj"] = _fold_into_norm(model.predictor_norm, [model.predictor_proj],
                                                    stats["predictor_proj"], alpha)
    return applied


