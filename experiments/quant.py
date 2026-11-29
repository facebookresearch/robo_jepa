# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""8-bit linear quantization of the frozen predictor, in pure PyTorch (`run --quant <mode>`).

Applied after loading to every nn.Linear of the predictor (`WorldModel.transition_model`) whose sizes are multiples
of 8; norms, embeddings, attention softmax and the KV cache stay in floating point. The encoder is not quantized.

  none        stock: fp32 weights under the planner's fp16 autocast (the baseline)
  fp16        weights cast to fp16
  w8a16       int8 weights (symmetric, per output channel), dequantized to fp16 for an fp16 GEMM: saves weight memory
  w8a8        int8 weights + int8 activations (symmetric, per token, dynamic); real int8 GEMM (torch._int_mm, int32
              accumulate) rescaled by s_x * s_w. Eager, so slower than fp16 on this GPU (separate quantize kernels)
  w8a8_fused  same numerics as w8a8, but quantize -> int8 GEMM -> rescale is one torch.compile graph (max-autotune), so
              Inductor emits a fused Triton int8 GEMM. The fast variant (~8-9% faster predictor steps at 50M/100M)
  w8a8_fake   same numerics as w8a8 simulated in fp32: isolates rounding error from kernel speed

r = S * q, S = max|r| / 127, q = clamp(round(r / S), -128, 127). Ported from the course workspace's tinyml/quant.py.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F

QMAX = 127


def quantize_per_channel(w: torch.Tensor):
    """Symmetric per-output-channel int8: w [out, in] -> (q int8 [out, in], scale fp32 [out])."""
    scale = w.detach().abs().amax(dim=1).clamp(min=1e-8) / QMAX
    q = torch.clamp(torch.round(w / scale[:, None]), -QMAX - 1, QMAX).to(torch.int8)
    return q, scale.float()


def quantize_per_token(x: torch.Tensor):
    """Symmetric per-row (token) dynamic int8: x [M, K] -> (q int8 [M, K], scale fp32 [M])."""
    scale = x.abs().amax(dim=1).float().clamp(min=1e-8) / QMAX
    q = torch.clamp(torch.round(x.float() / scale[:, None]), -QMAX - 1, QMAX).to(torch.int8)
    return q, scale


class _QLinearBase(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        q, s = quantize_per_channel(lin.weight.data.float())
        self.register_buffer("w_int8", q)
        self.register_buffer("w_scale", s)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.data.float().clone())

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"


class W8A16Linear(_QLinearBase):
    mode = "w8a16"

    def forward(self, x):
        dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        w = self.w_int8.to(dt) * self.w_scale.to(dt)[:, None]
        b = None if self.bias is None else self.bias.to(dt)
        return F.linear(x.to(dt), w, b)


class W8A8Linear(_QLinearBase):
    mode = "w8a8"

    def forward(self, x):
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        m = x2.shape[0]
        xq, xs = quantize_per_token(x2)
        if m <= 16:  # _int_mm needs M > 16: pad rows
            xq = F.pad(xq, (0, 0, 0, 17 - m))
        acc = torch._int_mm(xq, self.w_int8.t())  # mat2 [K, N], column-major view[:m]  # int32 [M, N]
        y = acc.float() * xs[:, None] * self.w_scale[None, :]
        if self.bias is not None:
            y = y + self.bias
        return y.to(out_dtype).reshape(*shape[:-1], self.out_features)


class W8A8FakeLinear(_QLinearBase):
    mode = "w8a8_fake"

    def forward(self, x):
        out_dtype = x.dtype
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        xq, xs = quantize_per_token(x2)
        xd = xq.float() * xs[:, None]
        wd = self.w_int8.float() * self.w_scale[:, None]
        y = F.linear(xd, wd, self.bias)
        return y.to(out_dtype).reshape(*shape[:-1], self.out_features)


import torch._dynamo
torch._dynamo.config.cache_size_limit = 256  # one static graph per (layer shape, token count)


def _w8a8_linear(x, w_int8_t, w_scale, bias, out_dtype: torch.dtype):
    """quantise (per-token) -> int8 GEMM -> rescale (+bias). Compiled as ONE graph with max-autotune, so Inductor
    picks a Triton int8 GEMM template and fuses the activation quantisation and the s_x * s_w rescale into it."""
    xs = x.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-8) / QMAX
    xq = torch.clamp(torch.round(x.float() / xs), -QMAX - 1, QMAX).to(torch.int8)
    acc = torch._int_mm(xq, w_int8_t)
    y = acc.float() * xs * w_scale
    if bias is not None:
        y = y + bias
    return y.to(out_dtype)


_w8a8_linear_compiled = torch.compile(_w8a8_linear, mode="max-autotune-no-cudagraphs", dynamic=False)


class W8A8FusedLinear(_QLinearBase):
    """Same numerics as W8A8Linear; the whole quantise/GEMM/rescale chain is compiled and fused (see above)."""
    mode = "w8a8_fused"

    def forward(self, x):
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        m = x2.shape[0]
        if m <= 16:
            x2 = F.pad(x2, (0, 0, 0, 17 - m))
        y = _w8a8_linear_compiled(x2, self.w_int8.t(), self.w_scale[None, :], self.bias, out_dtype)[:m]
        return y.reshape(*shape[:-1], self.out_features)


MODES = {"w8a16": W8A16Linear, "w8a8": W8A8Linear, "w8a8_fake": W8A8FakeLinear, "w8a8_fused": W8A8FusedLinear}


def quantize_model(model: nn.Module, mode: str, skip=()):
    """Replace nn.Linear submodules in place. Returns the list of replaced module names."""
    if mode == "none":
        return []
    if mode == "fp16":
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.half()
        return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    cls = MODES[mode]
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                if child.in_features % 8 or child.out_features % 8:
                    continue
                setattr(module, child_name, cls(child).to(child.weight.device))
                replaced.append(full)
    return replaced


def apply_variant(model: nn.Module, quant: str, smooth_alpha=None, calib_stats=None):
    """Apply a `--quant` variant to the predictor in place; `w8a8_smooth` first applies SmoothQuant scaling
    (experiments/smoothquant.py) with calibration stats `calib_stats` (a .pt path). Returns metadata for
    hardware.json."""
    info = {}
    if quant == "w8a8_smooth":
        from .smoothquant import smooth_model
        smoothed = smooth_model(model, torch.load(calib_stats), smooth_alpha)
        info = {"smooth_alpha": smooth_alpha, "calib_stats": str(calib_stats), "smoothed_linears": len(smoothed)}
        quant = "w8a8_fused"
    info["quantized_linears"] = len(quantize_model(model, quant))
    return info


def model_size_bytes(model: nn.Module):
    """Bytes of parameters + persistent buffers as stored (int8 weights count 1 byte)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + [b for _, b in model.named_buffers()]:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
