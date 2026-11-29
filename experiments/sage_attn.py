"""8-bit attention for the predictor: the `--attn sage` option.

SageAttention (Zhang et al., ICLR 2025; `pip install --no-deps sageattention==1.0.6`, Triton): int8 Q K^T with
per-block scales after subtracting K's per-channel mean (exact, softmax is shift-invariant per query row), fp16 P V
with fp32 accumulation. `apply()` replaces `modules.attention` (imported by name in modules.py) with a wrapper that
calls `sageattn` for plain unmasked, non-causal, no-dropout attention -- the KV-cached planner path -- and the stock
dispatcher otherwise. `STATS` counts both.

DROID holdout rollout L1 vs fp16 (1024 clips): 100M +0.005%, 1B +0.009%; with w8a8_smooth 100M +0.17%, 1B +0.53%
(w8a8_smooth alone: +0.16%, +0.52%). Predictor step (batch 16, 4 context frames, RTX 5090), fp16 -> fp16 + sage:
100M 57.3 -> 55.6 ms, 1B 255.3 -> 238.2 ms; w8a8_smooth -> w8a8_smooth + sage: 100M 52.6 -> 51.3, 1B 214.8 -> 196.7.
"""

from app.robo_jepa.robo_jepa.models.utils import modules as _modules

STATS = {"sage": 0, "fallback": 0}
_orig = _modules.attention


def _attention(q, k, v, attn_mask, is_causal=False, proj_drop_prob=0.0, scale=None, use_alibi=False, **kw):
    if attn_mask is None and not is_causal and not use_alibi and proj_drop_prob == 0.0 and q.shape[-1] in (64, 96, 128):
        from sageattention import sageattn
        STATS["sage"] += 1
        return sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale)  # GQA handled by the kernel
    STATS["fallback"] += 1
    return _orig(q, k, v, attn_mask, is_causal=is_causal, proj_drop_prob=proj_drop_prob, scale=scale,
                 use_alibi=use_alibi, **kw)


def apply():
    import sageattention  # noqa: F401  fail at startup, not on the first planner call
    _modules.attention = _attention
    STATS.update(sage=0, fallback=0)


def remove():
    _modules.attention = _orig
