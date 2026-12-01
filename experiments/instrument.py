# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Run the upstream policy client with scoped, frozen-model instrumentation."""
import atexit
from contextlib import nullcontext
import inspect
import os
from pathlib import Path
import random
import runpy
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from .runner import ROOT, write_json

aten = torch.ops.aten


def sdpa_flops(query_shape, key_shape, value_shape, *args, out_shape=None, **kwargs):
    """Attention FLOPs that also allow grouped-query attention (fewer key/value heads than query heads, as in the
    1B/2B predictors). torch's built-in formula asserts equal head counts. Every query head still attends over s_k
    keys, so the cost is the same as with h key/value heads: QK^T plus scores @ V."""
    b, h, s_q, d_q = query_shape
    s_k, d_v = key_shape[-2], value_shape[-1]
    return 2 * b * h * s_q * s_k * d_q + 2 * b * h * s_q * s_k * d_v


FLOP_FORMULAS = {op: sdpa_flops for op in (aten._scaled_dot_product_efficient_attention,
                                            aten._scaled_dot_product_flash_attention,
                                            aten._scaled_dot_product_cudnn_attention)}


class Recorder:
    """Times every encoder/predictor forward. FLOPs: "off", "once" (count the first forward of each input shape and
    reuse that count for later forwards of the same shape; the counted forwards are flagged and left out of latency
    statistics because FlopCounterMode slows them down), or "all" (count every forward; slow)."""

    def __init__(self, flops="once"):
        self.flops_mode = flops
        self.flop_cache = {}
        self.calls = []
        self.decisions = []
        self.decision = None

    def wrap(self, function, module):
        def measured(*args, **kwargs):
            tensor = args[0]
            batch = int(tensor.shape[0])
            cuda = tensor.is_cuda
            if cuda:
                torch.cuda.synchronize(tensor.device)
                before = torch.cuda.memory_allocated(tensor.device)
                torch.cuda.reset_peak_memory_stats(tensor.device)
            else:
                before = 0
            key = (module, tuple(tensor.shape), kwargs.get("cache_size"))
            count = self.flops_mode == "all" or (self.flops_mode == "once" and key not in self.flop_cache)
            counter = FlopCounterMode(display=False, custom_mapping=FLOP_FORMULAS) if count else None
            start = time.perf_counter()
            with counter if counter is not None else nullcontext():
                output = function(*args, **kwargs)
            if cuda:
                torch.cuda.synchronize(tensor.device)
            elapsed = time.perf_counter() - start
            features = output[0] if isinstance(output, tuple) else output
            # Count visual embeddings, excluding channel dimension. Predictor output
            # can include context positions: these are computed output tokens too.
            tokens = features.numel() // features.shape[-1]
            after = torch.cuda.memory_allocated(tensor.device) if cuda else 0
            peak = torch.cuda.max_memory_allocated(tensor.device) if cuda else 0
            flops = counter.get_total_flops() if counter is not None else self.flop_cache.get(key)
            if counter is not None:
                self.flop_cache[key] = flops
            self.calls.append({
                "module": module, "decision": self.decision, "batch_size": batch,
                "output_tokens": tokens, "latency_s": elapsed,
                "amortized_sample_latency_s": elapsed / batch,
                "flops": flops, "flops_counted": counter is not None,
                "allocated_before_bytes": before if cuda else None,
                "allocated_after_bytes": after if cuda else None,
                "peak_allocated_bytes": peak if cuda else None,
                "peak_increment_bytes": max(0, peak - before) if cuda else None,
            })
            return output
        return measured

    def dump(self, path):
        write_json(path, {"schema_version": 2, "flops_mode": self.flops_mode,
                          "calls": self.calls, "decisions": self.decisions})


SCENE_KEYS = ("pose", "proprio_robocasa", "success")


def small(value):
    """JSON-friendly copy of a scalar / short vector / string, else None (images and long arrays are skipped)."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.size <= 32 and value.dtype.kind in "biuf":
        return value.tolist()
    return None


def action_diagnostic(action, before, after, info, scene):
    """Compare the submitted metric command with observed motion without changing control.

    Workspace projection is inferred using the reach environment's fixed 0.40 m bound;
    exact workspace and joint-guard telemetry is copied when the server exposes it.
    """
    row = {k: small(info[k]) for k in ("blocking_converged", "blocking_residual_m", "sim_steps",
           "joint_guard_active", "joint_guard_steps", "joint_margin_observed", "joint_margin_min_rad",
           "target_workspace_clipped", "target_workspace_clip_m", "workspace_clipped_steps",
           "position_norm_clipped_steps")
           if k in info}
    row.setdefault("joint_guard_active", None)
    if not isinstance(action, dict) or "eef_translation" not in action:
        row["unsupported_action_format"] = True
        return row
    intended = np.asarray(action["eef_translation"], dtype=float).reshape(-1)[:3]
    row["intended_xyz_base_m"] = intended.tolist()
    row["intended_norm_m"] = float(np.linalg.norm(intended))
    if "proprio_robocasa" in before and "proprio_robocasa" in after:
        p0 = np.asarray(before["proprio_robocasa"], dtype=float)
        p1 = np.asarray(after["proprio_robocasa"], dtype=float)
        realized = p1[7:10] - p0[7:10]
        row["realized_xyz_base_m"] = realized.tolist()
        row["realized_norm_m"] = float(np.linalg.norm(realized))
        row["command_error_m"] = float(np.linalg.norm(realized - intended))
        denom = float(np.dot(intended, intended))
        row["realized_fraction_along_command"] = float(np.dot(realized, intended) / denom) if denom > 1e-12 else None
        if "pose" in before and "reach_home_world" in scene.get("init", {}):
            # Rotate base-frame intent with the observed xyzw base quaternion.
            q = p0[3:7] / np.linalg.norm(p0[3:7])
            world_delta = intended + 2 * np.cross(q[:3], np.cross(q[:3], intended) + q[3] * intended)
            target = np.asarray(before["pose"], dtype=float)[:3] + world_delta
            radius = float(np.linalg.norm(target - np.asarray(scene["init"]["reach_home_world"])))
            row["intended_target_home_radius_m"] = radius
            row["workspace_projection_expected"] = bool(radius > 0.40)
    if "pose" in after:
        position = np.asarray(after["pose"], dtype=float)[:3]
        row["position_world_m"] = position.tolist()
        if "pose" in scene.get("goal", {}):
            row["distance_goal_pose_m"] = float(np.linalg.norm(position - np.asarray(scene["goal"]["pose"])[:3]))
        if "reach_goal_world" in scene.get("init", {}):
            row["distance_env_target_m"] = float(np.linalg.norm(position - np.asarray(scene["init"]["reach_goal_world"])))
    return row


def capture_scene(trial):
    """Save what the env reports at reset (start/goal positions, obstacle footprint, base pose) to scene.json and
    the goal camera images to goal_img_<i>.png, for the report's trajectory and video panels."""
    import imageio.v2 as imageio
    from gym_tcp import GymEnvClient

    original_reset = GymEnvClient.reset
    original_step_chunk = GymEnvClient.step_chunk
    scene = {}
    previous = {}
    diagnostics = []

    def reset(self, **kwargs):
        result = original_reset(self, **kwargs)
        obs = result[0] if isinstance(result, (tuple, list)) else result  # msgpack returns lists
        mode = kwargs.get("mode", "init")
        if isinstance(obs, dict):
            previous[id(self)] = obs
            keep = {k: small(v) for k, v in obs.items()
                    if k in SCENE_KEYS or k.startswith(("obstacle_", "reach_", "object_"))}
            scene[mode] = {k: v for k, v in keep.items() if v is not None}
            if mode == "goal":
                for k, v in obs.items():
                    if k.startswith("img_") and isinstance(v, np.ndarray) and v.ndim == 3:
                        imageio.imwrite(trial / f"goal_{k}.png", v.astype(np.uint8))
            write_json(trial / "scene.json", scene)
        return result

    def step_chunk(self, actions, *args, **kwargs):
        result = original_step_chunk(self, actions, *args, **kwargs)
        obs, _, _, info = result
        observations = info.get("chunk_obs", [obs])
        infos = info.get("chunk_infos", [info] * len(observations))
        for action, after, step_info in zip(actions, observations, infos):
            before = previous.get(id(self), {})
            row = action_diagnostic(action, before, after, step_info, scene)
            row["step"] = len(diagnostics) + 1
            diagnostics.append(row)
            previous[id(self)] = after
        write_json(trial / "action_diagnostics.json", {
            "schema_version": 1,
            "notes": "Commands and realized deltas are in robot base coordinates. workspace_projection_expected is inferred; server guard/clipping fields are exact when present. joint_margin_min_rad=-1 means unobserved. Contact flags are unavailable.",
            "steps": diagnostics,
        })
        return result

    GymEnvClient.reset = reset
    GymEnvClient.step_chunk = step_chunk


def load_with_variant(original_load, cls, args, kwargs, quant, *, load_cpu=False,
                      smooth_alpha=0.0, calib_stats=None):
    """Load eager weights on CPU before quantization, avoiding a temporary FP32 GPU copy.

    Opt-in because CPU/GPU rounding at quantization boundaries can differ. CPU staging
    uses host RAM for the original weights; it does not offload inference computation.
    """
    from .quant import apply_variant, model_size_bytes

    target_device = None
    if load_cpu:
        if quant == "none":
            raise ValueError("CPU quantization loading requires a non-none quant variant")
        bound = inspect.signature(original_load).bind(cls, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get("load_compiled") or bound.arguments.get("load_compiled_decoder"):
            raise ValueError("CPU quantization loading supports eager models only")
        target_device = bound.arguments["device"]
        bound.arguments["device"] = "cpu"
        wm = original_load(*bound.args, **bound.kwargs)
    else:
        wm = original_load(cls, *args, **kwargs)
    for module in (wm.transition_model, wm.encoder):
        if module is not None:
            module.eval()
            module.requires_grad_(False)
    fp_bytes = model_size_bytes(wm.transition_model)
    info = apply_variant(wm.transition_model, quant, smooth_alpha, calib_stats)
    if load_cpu:
        wm.to(target_device)
        wm.device = target_device
    return wm, fp_bytes, info


def main():
    from app.robo_jepa.mpc import mpc_utils
    from app.robo_jepa.world_model import WorldModel

    trial = Path(os.environ["EXPERIMENT_TRIAL"])
    seed = int(os.environ["EXPERIMENT_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)
    recorder = Recorder(os.environ.get("EXPERIMENT_FLOPS", "once"))
    quant = os.environ.get("EXPERIMENT_QUANT", "none")
    attn = os.environ.get("EXPERIMENT_ATTN", "sdpa")
    if attn == "sage":
        from . import sage_attn
        sage_attn.apply()
        print("[experiments] predictor attention: SageAttention (8-bit)", flush=True)
    if os.environ.get("EXPERIMENT_FAST_PLANNER", "1") == "1":
        from . import fast_planner
        fast_planner.apply()
    running_cost = os.environ.get("EXPERIMENT_RUNNING_COST") == "1"
    if running_cost:
        print("[experiments] CEM objective: running cost (goal distance summed over every rollout step)", flush=True)
    capture_scene(trial)
    stats = trial / "efficiency.json"
    atexit.register(recorder.dump, stats)
    original_load = WorldModel.load_pretrained.__func__
    original_cem = mpc_utils.cem

    def load(cls, *args, **kwargs):
        load_cpu = os.environ.get("EXPERIMENT_QUANT_LOAD_CPU", "0") == "1"
        wm, fp_bytes, smooth = load_with_variant(
            original_load, cls, args, kwargs, quant, load_cpu=load_cpu,
            smooth_alpha=float(os.environ.get("EXPERIMENT_SMOOTH_ALPHA") or 0),
            calib_stats=os.environ.get("EXPERIMENT_CALIB_STATS"))
        from .quant import model_size_bytes
        n_quantized = smooth.pop("quantized_linears")
        if "smoothed_linears" in smooth:
            print(f"[experiments] SmoothQuant alpha={smooth['smooth_alpha']}: {smooth['smoothed_linears']} linear "
                  f"layers smoothed", flush=True)
        print(f"[experiments] predictor variant {quant}: {n_quantized} linear layers replaced", flush=True)
        wm.forward = recorder.wrap(wm.forward, "predictor")
        if wm.encoder is not None:
            wm.encoder.forward = recorder.wrap(wm.encoder.forward, "encoder")
        write_json(trial / "hardware.json", {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "seed": seed,
            "planner_seed": seed, "task_seed": int(os.environ.get("EXPERIMENT_TASK_SEED", seed)),
            "predictor_parameters": sum(p.numel() for p in wm.transition_model.parameters()),
            "predictor_quant": quant, "predictor_quantized_linears": n_quantized,
            "predictor_quant_load_cpu": load_cpu,
            "predictor_bytes_before_quant": fp_bytes, "predictor_bytes": model_size_bytes(wm.transition_model),
            **smooth,
            "predictor_attention": attn,
            "encoder_parameters": sum(p.numel() for p in wm.encoder.parameters()),
            "trainable_parameters": sum(p.numel() for m in (wm.transition_model, wm.encoder) for p in m.parameters() if p.requires_grad),
        })
        return wm

    def cem(*args, **kwargs):
        kwargs["proposal_distribution"] = os.environ.get("EXPERIMENT_PROPOSAL_DISTRIBUTION", "legacy")
        kwargs["final_selection"] = os.environ.get("EXPERIMENT_FINAL_SELECTION", "mean")
        kwargs["stage_cost_weight"] = float(os.environ.get("EXPERIMENT_STAGE_COST_WEIGHT", "0"))
        if not recorder.decisions:
            # Preserve the original sweep's paired CEM seed, independent of
            # random numbers consumed while initializing different model sizes.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        recorder.decision = len(recorder.decisions) + 1
        first = len(recorder.calls)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            if running_cost:
                from .planner_cem import cem as running_cem
                kwargs.pop("step_func", None)
                result = running_cem(*args[:3], running_cost=True, **kwargs)
            else:
                result = original_cem(*args, **kwargs)
            torch.cuda.synchronize()
            recorder.decisions.append({"index": recorder.decision, "global_step": kwargs.get("global_step"),
                                       "latency_s": time.perf_counter() - start,
                                       "first_call": first, "last_call_exclusive": len(recorder.calls)})
            return result
        finally:
            recorder.decision = None
            recorder.dump(stats)

    WorldModel.load_pretrained = classmethod(load)
    mpc_utils.cem = cem
    client = ROOT / "scripts/deployment/agents/world_model/policy_client.py"
    sys.path.insert(0, str(client.parent))
    sys.argv = [str(client)] + sys.argv[1:]
    try:
        runpy.run_path(str(client), run_name="__main__")
    finally:
        recorder.dump(stats)


if __name__ == "__main__":
    main()
