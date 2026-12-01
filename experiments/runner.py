# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Portable single-GPU experiment launcher; no shell rewriting or machine paths."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUANT_MODES = ("none", "fp16", "w8a16", "w8a8", "w8a8_fused", "w8a8_fake", "w8a8_smooth")
INT8_MODES = ("w8a16", "w8a8", "w8a8_fused", "w8a8_fake", "w8a8_smooth")
STEPS = {"22m": "150k", "50m": "120k", "100m": "150k", "300m": "300k", "1b": "300k", "2b": "450k", "4b": "450k", "8b": "300k"}
TASKS = ("reach", "object_reach", "obstacle_reach", "push")
# Presets fill only the options left unset on the command line.
#   smoke: check that runs, plots and videos work end to end (~10 min for 100M on one GPU)
#   full:  the candidates-per-iteration ladder at the paper's settings
PRESETS = {
    "legacy": {},  # opt out of the task-specific short ObstacleReach defaults
    "smoke": {"samples": [16, 64, 256], "trials": 1, "planning_steps": 6, "cem_iterations": 3, "later_cem_iterations": 2},
    "full": {"samples": [16, 32, 64, 128, 256, 512, 1024], "trials": 10, "cem_iterations": 15, "later_cem_iterations": 10},
}
PLANNER_DEFAULTS = {"proposal_distribution": "legacy", "final_selection": "mean",
                    "maxnorm": 0.3, "robot_init_std": 0.3, "momentum_std": 0.70, "action_repeat": 2}
DEFAULTS = {"samples": [1024], "trials": 3, "cem_iterations": 15, "later_cem_iterations": 10}


# Explicit command-line values win over these task defaults. Named presets retain
# the historical defaults so old smoke/full/fast-benchmark recipes remain usable.
LEGACY_RUN_DEFAULTS = {
    "model_size": "300m", "seed": 0, "elite_fraction": 0.02,
    **PLANNER_DEFAULTS, "stage_cost_weight": 0.0, "view_weights": None,
    "reach_min_distance": 0.25, "reach_max_distance": 0.50,
    "obstacle_clearance": 0.03, "obstacle_direction": "random",
    "obstacle_endpoint_below_top": None, "obstacle_class": None,
    "flops": "once", "quant": "none", "quant_load_cpu": False,
    "attn": "sdpa", "report": True, "raw_video_only": False,
}
OBSTACLE_DEFAULTS = {
    "model_size": "1b", "samples": [256], "trials": 10, "seed": 10,
    "planning_steps": 8, "horizon": 2, "cem_iterations": 4,
    "later_cem_iterations": 2, "elite_fraction": 0.25,
    "proposal_distribution": "gaussian", "final_selection": "best",
    "stage_cost_weight": 0.5, "maxnorm": 0.12, "robot_init_std": 0.07,
    "momentum_std": 0.3, "action_repeat": 1, "view_weights": [1.0, 0.0],
    "reach_min_distance": 0.20, "reach_max_distance": 0.35,
    "obstacle_clearance": 0.03, "obstacle_direction": "left_to_right",
    "obstacle_endpoint_below_top": 0.05, "obstacle_class": "CoffeeMachine",
    "flops": "off", "quant": "fp16", "quant_load_cpu": True,
    "attn": "sage", "report": False, "raw_video_only": True,
}


def elites(samples, fraction, minimum):
    """CEM elites kept per iteration: a fixed fraction of the candidates (0.02 x 1024 = 20, the upstream setting),
    at least `minimum` so the refit std is not degenerate, and at most half the candidates."""
    return min(max(2, samples // 2), max(minimum, round(fraction * samples)))


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run frozen-model RoboCasa trials")
    r.add_argument("--task", choices=TASKS, default="obstacle_reach")
    r.add_argument("--model-size", type=str.lower, choices=STEPS, default="300m")
    r.add_argument("--preset", choices=PRESETS, help="legacy: previous defaults; smoke/full: historical evaluation presets")
    r.add_argument("--trials", type=positive, help="episodes per candidate count (ObstacleReach: 10; legacy: 3)")
    r.add_argument("--defer-camera-rendering", action="store_true",
                   help="skip unused simulator camera observations inside controller substeps")
    r.add_argument("--seed", type=int, default=0, help="first task/planner seed; incremented for each trial")
    r.add_argument("--planner-seed-offset", type=int, default=0,
                   help="nonnegative offset added only to each planner RNG seed; task/environment seeds stay fixed")
    r.add_argument("--scene", type=int, help="fixed kitchen seed (push: kitchen ID); default 0, push 4")
    r.add_argument("--models-dir", type=Path, default=Path("models"))
    r.add_argument("--checkpoint-step", help="e.g. 300k; defaults to the released final checkpoint")
    r.add_argument("--checkpoint-dir", type=Path, help="explicit directory with config.json, world_model.pth.tar, encoder.pth.tar")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--samples", type=positive, nargs="+",
                   help="total CEM candidates per iteration (ObstacleReach: 256; legacy: 1024); several values run a ladder, one "
                        "sub-directory per value, with the same episodes (seeds) for every value")
    r.add_argument("--batch-size", type=positive, default=16, help="candidates evaluated together; use 8 for 2B on 32 GiB")
    r.add_argument("--planning-steps", type=positive, help="execution budget (ObstacleReach: 8; push/legacy obstacle: 18; other tasks: 5)")
    r.add_argument("--horizon", type=positive, help="rollout length (ObstacleReach: 2; push/legacy obstacle: 5; other tasks: 1)")
    r.add_argument("--cem-iterations", type=positive, help="CEM iterations for the first decision (ObstacleReach: 4; legacy: 15)")
    r.add_argument("--later-cem-iterations", type=positive, help="CEM iterations for later decisions (ObstacleReach: 2; legacy: 10)")
    r.add_argument("--elite-fraction", type=float, default=0.02, help="CEM elites as a fraction of the candidates")
    r.add_argument("--min-elites", type=positive, default=4)
    r.add_argument("--proposal-distribution", choices=("legacy", "gaussian"), default="legacy",
                   help="legacy: bounded spherical translation noise; gaussian: normal noise with fitted std")
    r.add_argument("--final-selection", choices=("mean", "best"), default="mean",
                   help="execute the elite mean or the best sampled sequence of the final CEM iteration")
    r.add_argument("--stage-cost-weight", type=float, default=0.0,
                   help="blend mean rollout goal similarity with terminal similarity; in [0,1], default0 terminal-only")
    r.add_argument("--maxnorm", type=float, default=0.3, help="maximum translation per planned action, metres")
    r.add_argument("--init-std", type=float, help="legacy name for the initial translation proposal scale")
    r.add_argument("--running-cost", action="store_true",
                   help="legacy CEM with goal distance summed over every rollout step")
    r.add_argument("--robot-init-std", type=float, default=0.3, help="initial translation proposal scale")
    r.add_argument("--momentum-std", type=float, default=0.70, help="old std weight in each CEM refit")
    r.add_argument("--action-repeat", type=positive, default=2,
                   help="predictor substeps per planned action (legacy default 2); independent of simulator substeps")
    r.add_argument("--view-weights", type=float, nargs=2, metavar=("EXTERNAL", "WRIST"),
                   help="nonnegative visual objective weights, normalized to sum to one (default .5 .5)")
    r.add_argument("--success-distance", type=float, default=0.05,
                   help="reach tasks: success = final end-effector distance to the goal <= this (metres; provisional)")
    r.add_argument("--success-reference", choices=("goal_pose", "target"), default="goal_pose",
                   help="goal_pose: where the goal image was taken (what the planner sees); target: the env's "
                        "sampled target point (its reward), which the goal image may not reach")
    r.add_argument("--object", help="object_reach: banana; push: flourbag001")
    r.add_argument("--reach-min-distance", type=float, default=0.25, help="ObstacleReach start–goal minimum, metres")
    r.add_argument("--reach-max-distance", type=float, default=0.50, help="ObstacleReach start–goal maximum, metres")
    r.add_argument("--obstacle-clearance", type=float, default=0.03, help="metres")
    r.add_argument("--obstacle-direction", default="random",
                   choices=("random", "left_to_right", "right_to_left"),
                   help="task distribution: start on higher/lower robot-base Y side")
    r.add_argument("--obstacle-endpoint-below-top", type=float, default=None,
                   help="task variant: endpoint height below fixture top, metres")
    r.add_argument("--obstacle-class",
                   help="fixture defining the obstacle; e.g. CoffeeMachine or Toaster")
    r.add_argument("--gpu", default="0")
    r.add_argument("--port", type=int, default=7300)
    r.add_argument("--master-port", type=int, default=29531)
    r.add_argument("--startup-timeout", type=positive, default=600)
    r.add_argument("--trial-timeout", type=positive, default=14400)
    r.add_argument("--flops", choices=("off", "once", "all"), default="once",
                   help="once: count each input shape's FLOPs once and reuse (default); all: count every forward (slow)")
    r.add_argument("--quant", choices=QUANT_MODES, default="none",
                   help="predictor variant (experiments/quant.py): none = stock fp; w8a8_fused = int8 weights and "
                        "activations with a fused int8 GEMM (the fast one); w8a8_smooth = the same after SmoothQuant "
                        "scaling (experiments/smoothquant.py). int8 modes turn FLOP counting off")
    r.add_argument("--quant-load-cpu", action=argparse.BooleanOptionalAction,
                   help="quantize eager predictor on CPU before GPU transfer (avoids temporary FP32 GPU weights)")
    r.add_argument("--smooth-alpha", type=float, default=0.7, help="w8a8_smooth: migration strength (0-1)")
    r.add_argument("--calib-stats", type=Path, default=None,
                   help="w8a8_smooth: calibration stats (default experiments/calib/droid_<size>.pt)")
    r.add_argument("--attn", choices=("sdpa", "sage"), default="sdpa",
                   help="predictor attention: sdpa = stock; sage = 8-bit SageAttention (experiments/sage_attn.py; "
                        "needs pip install --no-deps sageattention==1.0.6)")
    r.add_argument("--fast-planner", action=argparse.BooleanOptionalAction, default=True,
                   help="skip the planner's per-batch gc.collect() and GPU->CPU state copy (same numerics)")
    r.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                   help="refresh <output>/report after every trial")
    r.add_argument("--raw-video-only", action=argparse.BooleanOptionalAction,
                   help="skip post-episode composite video rendering; retain raw camera videos and NPZ metrics")
    r.add_argument("--resume", action="store_true", help="reuse this configuration and skip completed trials; only increasing --trials is allowed")
    r.add_argument("--dry-run", action="store_true", help="print resolved configuration and commands without running")
    # None distinguishes an omitted value from an explicit CLI override.
    for action in r._actions:
        if action.dest in OBSTACLE_DEFAULTS:
            action.default = None
    b = sub.add_parser("bench", help="predictor speed, memory and DROID holdout error per variant (no simulator)",
                       description=__import__("experiments.bench", fromlist=["x"]).__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    b.add_argument("--model-size", choices=STEPS, default="100m")
    b.add_argument("--variants", nargs="+", default=["fp16", "w8a8_fused", "w8a8_smooth", "w8a8_smooth+sage"],
                   help="<quant>[+sage]; the first is the reference (default: fp16 w8a8_fused w8a8_smooth "
                        "w8a8_smooth+sage)")
    b.add_argument("--models-dir", type=Path, default=Path("models"))
    b.add_argument("--checkpoint-step", help="e.g. 300k; defaults to the released final checkpoint")
    b.add_argument("--checkpoint-dir", type=Path, help="explicit directory with config.json and world_model.pth.tar")
    b.add_argument("--smooth-alpha", type=float, default=0.7)
    b.add_argument("--calib-stats", type=Path, default=None, help="default experiments/calib/droid_<size>.pt")
    b.add_argument("--batch-size", type=positive, default=16, help="candidates per predictor call")
    b.add_argument("--ctx-frames", type=positive, default=4, help="context frames already in the KV cache (1-8)")
    b.add_argument("--horizon", type=positive, default=5)
    b.add_argument("--iters", type=positive, default=20, help="timed rollouts (median reported)")
    b.add_argument("--holdout", action="store_true", help="also measure DROID holdout prediction error")
    b.add_argument("--holdout-data", type=Path, default=Path("data/droid"), help="converted DROID dataset")
    b.add_argument("--n-clips", type=positive, default=1024, help="holdout clips (1024 = the reported numbers)")
    b.add_argument("--clip-seed", type=int, default=2026)
    b.add_argument("--holdout-batch-size", type=positive, default=16)
    b.add_argument("--out", type=Path, help="write <out> (JSON) and <out>.md (table)")
    cal = sub.add_parser("calibrate", help="SmoothQuant calibration stats for --quant w8a8_smooth (no simulator)",
                         description=__import__("experiments.bench", fromlist=["x"]).calibrate.__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter)
    cal.add_argument("--model-size", choices=STEPS, required=True)
    cal.add_argument("--models-dir", type=Path, default=Path("models"))
    cal.add_argument("--checkpoint-step", help="e.g. 300k; defaults to the released final checkpoint")
    cal.add_argument("--checkpoint-dir", type=Path, help="explicit directory with config.json and world_model.pth.tar")
    cal.add_argument("--holdout-data", type=Path, default=Path("data/droid"), help="converted DROID dataset")
    cal.add_argument("--n-clips", type=positive, default=64, help="calibration clips (64 = the shipped stats)")
    cal.add_argument("--clip-seed", type=int, default=7, help="7 = the shipped stats (the bench eval uses 2026)")
    cal.add_argument("--batch-size", type=positive, default=16)
    cal.add_argument("--out", type=Path, help="default experiments/calib/droid_<size>.pt")
    cal.add_argument("--force", action="store_true", help="overwrite an existing stats file")
    s = sub.add_parser("summarize", help="rebuild aggregate JSON/CSV from completed trials")
    s.add_argument("output", type=Path)
    rep = sub.add_parser("report", help="tables, plots and per-episode videos for a run or a ladder")
    rep.add_argument("output", type=Path)
    rep.add_argument("--no-videos", action="store_true", help="skip the per-episode videos (faster)")
    rep.add_argument("--force", action="store_true", help="re-render per-episode trajectories and videos")
    rep.add_argument("--compare", type=Path, nargs="*", default=None,
                     help="other runs or ladders (e.g. another model size, same seeds) shown alongside; saved for "
                          "later refreshes; pass with no value to clear")
    return p


def fill_defaults(a):
    if a.init_std is not None and a.robot_init_std is None:
        a.robot_init_std = PLANNER_DEFAULTS["robot_init_std"]
    if a.quant == "none" and a.quant_load_cpu is None:
        a.quant_load_cpu = False
    task_defaults = OBSTACLE_DEFAULTS if a.task == "obstacle_reach" and a.preset is None else {}
    for source in (PRESETS.get(a.preset, {}), task_defaults, LEGACY_RUN_DEFAULTS, DEFAULTS):
        for key, value in source.items():
            if getattr(a, key, None) is None:
                setattr(a, key, value)
    return a


def ladder(a):
    """One resolved configuration per candidate count."""
    fill_defaults(a)
    configs = []
    for n in a.samples:
        b = argparse.Namespace(**vars(a))
        b.samples = n
        if len(a.samples) > 1:
            b.output = a.output / f"n{n:04d}"
        configs.append(resolve(b))
    return configs


def resolve(a):
    c = vars(a).copy()
    for k in ("command", "resume", "dry_run", "preset", "report"):
        c.pop(k, None)
    if not c.get("raw_video_only"):
        c.pop("raw_video_only", None)  # preserve historical default configs for resume
    if not 0 < a.elite_fraction < 1:
        raise ValueError("--elite-fraction must be in (0, 1)")
    if not 0 <= a.momentum_std < 1 or not 0 < a.maxnorm < float("inf") or not 0 < a.robot_init_std < float("inf"):
        raise ValueError("require positive finite maxnorm/init std and momentum std in [0, 1)")
    if a.init_std is None:
        c.pop("init_std")
    elif not 0 < a.init_std < float("inf"):
        raise ValueError("--init-std must be finite and positive")
    elif a.robot_init_std != PLANNER_DEFAULTS["robot_init_std"]:
        raise ValueError("use either --init-std or --robot-init-std, not both")
    if not c["running_cost"]:
        c.pop("running_cost")
    elif a.proposal_distribution != "legacy" or a.final_selection != "mean" or a.stage_cost_weight:
        raise ValueError("--running-cost uses legacy CEM; use --stage-cost-weight 1 with the newer planner options")
    if c["obstacle_class"] is None:
        c.pop("obstacle_class")
    # Omit unchanged defaults so historical configs still resume identically.
    for key, default in PLANNER_DEFAULTS.items():
        if c[key] == default:
            c.pop(key)
    weights = c.pop("view_weights", None)
    if weights is not None:
        if any(not 0 <= w < float("inf") for w in weights) or sum(weights) <= 0:
            raise ValueError("view weights must be finite, nonnegative and have positive sum")
        weights = [w / sum(weights) for w in weights]
        if weights != [0.5, 0.5]:
            c["view_weights"] = weights
    if not 0 <= a.stage_cost_weight <= 1:
        raise ValueError("--stage-cost-weight must be in [0, 1]")
    if not c["stage_cost_weight"]:
        c.pop("stage_cost_weight")
    c["elites"] = elites(a.samples, a.elite_fraction, a.min_elites)
    c["scene"] = a.scene if a.scene is not None else (4 if a.task == "push" else 0)
    c["planning_steps"] = a.planning_steps or (18 if a.task in ("obstacle_reach", "push") else 5)
    c["horizon"] = a.horizon or (5 if a.task in ("obstacle_reach", "push") else 1)
    c["object"] = a.object or ("flourbag001" if a.task == "push" else "banana")
    c["batch_size"] = min(a.batch_size, a.samples)
    if a.samples < 2:
        raise ValueError("--samples must be at least 2 for CEM elite variance")
    if a.samples % c["batch_size"]:
        raise ValueError("--samples must be divisible by --batch-size")
    if a.seed < 0 or c["scene"] < 0 or a.planner_seed_offset < 0:
        raise ValueError("seeds and planner seed offset must be nonnegative")
    if not c["planner_seed_offset"]:
        c.pop("planner_seed_offset")
    if not 0 <= a.reach_min_distance <= a.reach_max_distance or a.obstacle_clearance < 0:
        raise ValueError("invalid distance/clearance range")
    if a.port == a.master_port or not all(0 < p < 65536 for p in (a.port, a.master_port)):
        raise ValueError("choose distinct valid server and distributed ports")
    c["checkpoint_step"] = a.checkpoint_step or STEPS[a.model_size]
    for k in ("models_dir", "output", "checkpoint_dir"):
        c[k] = str(c[k].expanduser().resolve()) if c[k] is not None else None
    if c["quant"] in INT8_MODES and c["flops"] != "off":
        # FlopCounterMode counts no FLOPs for the int8 GEMM and, once used, makes later torch.compile'd calls run
        # uncompiled (4x slower), which would distort exactly the timing int8 is meant to improve. The multiply-adds
        # are the same as for the fp model of the same size, so take FLOPs from that run.
        print(f"--quant {c['quant']}: FLOP counting turned off (use the fp run's FLOPs)", flush=True)
        c["flops"] = "off"
    if not c["quant_load_cpu"]:
        c.pop("quant_load_cpu")
    elif c["quant"] == "none":
        raise ValueError("--quant-load-cpu requires --quant other than none")
    smooth_alpha, calib = c.pop("smooth_alpha"), c.pop("calib_stats")
    if c["quant"] == "w8a8_smooth":  # only smooth runs record these, so older configs still --resume
        calib = calib or ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt"
        if not calib.exists():
            raise ValueError(f"no calibration stats {calib}; available sizes: "
                             f"{sorted(p.stem[6:] for p in (ROOT / 'experiments' / 'calib').glob('droid_*.pt'))}; create it with "
                             f"python -m experiments calibrate --model-size {a.model_size}")
        if not 0 <= smooth_alpha <= 1:
            raise ValueError("--smooth-alpha must be in [0, 1]")
        c["smooth_alpha"], c["calib_stats"] = smooth_alpha, str(calib.expanduser().resolve())
    if c.pop("attn") == "sage":  # only sage runs record it, so older configs still --resume
        c["attn"] = "sage"
    c["embodiment_id"] = 3
    if not c["defer_camera_rendering"]:
        c.pop("defer_camera_rendering")
    if c["obstacle_direction"] == "random":
        c.pop("obstacle_direction")
    if c["obstacle_endpoint_below_top"] is None:
        c.pop("obstacle_endpoint_below_top")
    elif not 0 < c["obstacle_endpoint_below_top"] < float("inf"):
        raise ValueError("--obstacle-endpoint-below-top must be finite and positive")
    c["schema_version"] = 2
    return c


def commands(c, trial):
    server = [sys.executable, str(ROOT / "scripts/deployment/robots/robocasa/robot_env_server.py"),
              "--host", "127.0.0.1", "--port", str(c["port"]), "--camera_names", "robot0_agentview_left", "robot0_eye_in_hand",
              "--camera_width", "320", "--camera_height", "240", "--robot", "PandaOmron", "--chunk_size", "4",
              "--wm_embodiment", "franka_omron_state_delta", "--seed", str(c["scene"] if c["task"] != "push" else 0),
              "--blocking_control", "--blocking_pos_tol", "0.001", "--blocking_max_steps", "200"]
    if c.get("defer_camera_rendering"):
        server += ["--defer-camera-rendering"]
    if "obstacle_endpoint_below_top" in c:
        server += ["--obstacle-endpoint-below-top", str(c["obstacle_endpoint_below_top"])]
    if "obstacle_direction" in c:
        server += ["--obstacle-direction", c["obstacle_direction"]]
    if c["task"] == "push":
        server += ["--object_push_task", "--object_push_target_kitchen_id", str(c["scene"]),
                   "--object_push_object_name", c["object"], "--object_push_forward_cone_deg", "60", "--object_push_clear_radius", "1.0"]
    elif c["task"] == "object_reach":
        server += ["--task_name", "ObjectReachKitchen", "--object_reach_task", "--object_reach_object_name", c["object"],
                   "--object_reach_task_seed", str(c["scene"]), "--object_reach_max_distance", "0.15",
                   "--object_reach_clear_radius", "1.0", "--object_reach_max_retries", "3"]
    else:
        server += ["--task_name", "CloseStandMixerHead", "--reach_task_seed", str(c["scene"]), "--reach_clear_radius", "1.0"]
        if c["task"] == "obstacle_reach":
            server += ["--obstacle_reach_task", "--reach_min_distance", str(c["reach_min_distance"]),
                       "--reach_max_distance", str(c["reach_max_distance"]), "--obstacle_clearance_m", str(c["obstacle_clearance"]),
                       "--kitchen_split", "target", "--obstacle_classes", c.get("obstacle_class", "CoffeeMachine")]
        else:
            server += ["--reach_task", "--reach_max_distance", "0.30"]
    planner = [sys.executable, "-m", "experiments.instrument", "--checkpoint_path", str(Path(c["output"]) / "checkpoint"),
               "--host", "localhost", "--port", str(c["port"]), "--embed_dim", "1664", "--image_size", "240", "320",
               "--use_cameras", "0", "1", "--camera_id", "0", "2", "--embodiment_id", "3",
               "--task_path", str(trial / "tasks"), "--episodes", "1", "--init_ep", "0",
               "--total_steps", str(c["planning_steps"]), "--rollout", str(c["horizon"]),
               "--cem", str(c["cem_iterations"]), "--step_cem", str(c["later_cem_iterations"]),
               "--cutoff", str(c["elites"]),  # > 1: an absolute elite count in mpc_utils.cem
               "--samples", str(c["batch_size"]), "--num_batches", str(c["samples"] // c["batch_size"]),
               "--maxnorm", str(c.get("maxnorm", 0.3)), "--maxgripper", "0.99", "--robot_init_std", str(c.get("robot_init_std", c.get("init_std", 0.3))), "--gripper_init_std", "0.8",
               "--momentum_std", str(c.get("momentum_std", 0.70)), "--momentum_mean_gripper", "0.15", "--momentum_std_gripper", "0.45",
               "--execution_prefix", "1", "--closed_loop_context_len", "2", "--gamma", "0.99",
               "--translation_only", "--use_cache", "--load_compiled", "false", "--action_substeps", "1",
               "--bypass_input", "--view_weights", *map(str, c.get("view_weights", [0.5, 0.5])),
               "--output_filename", str(trial / "episode")]
    if "action_repeat" in c:
        planner += ["--action_repeat", str(c["action_repeat"])]
    if c.get("raw_video_only"):
        planner += ["--raw-video-only"]
    return server, planner


def task_spec(c, seed):
    if c["task"] == "push":
        data = {"object_push_task_seed": seed}
    elif c["task"] == "object_reach":
        data = {"seed": c["scene"], "object_reach_task_seed": seed, "object_reach_object_name": c["object"]}
    else:
        data = {"seed": c["scene"], "reach_task_seed": seed}
    return {mode: dict(data, mode=mode) for mode in ("init", "goal")}


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def stage_checkpoint(c):
    source = Path(c["checkpoint_dir"]) if c["checkpoint_dir"] else Path(c["models_dir"]) / f'wm-scaling-{c["model_size"]}-norms'
    weight = "world_model.pth.tar" if c["checkpoint_dir"] else f'cooldown_{c["model_size"]}_{c["checkpoint_step"]}.pth.tar'
    files = {"config.json": source / "config.json", "encoder.pth.tar": source / "encoder.pth.tar", "world_model.pth.tar": source / weight}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {path}. See experiments/README.md.")
    target = Path(c["output"]) / "checkpoint"
    target.mkdir(exist_ok=True)
    provenance = {}
    for name, source_path in files.items():
        dest = target / name
        if dest.is_symlink():
            dest.unlink()
        dest.symlink_to(source_path.resolve())
        provenance[name] = {"source": str(source_path.resolve()), "bytes": source_path.stat().st_size,
                            "mtime_ns": source_path.stat().st_mtime_ns}
    # Preserve exact model architecture config alongside the source paths.
    provenance["model_config"] = json.loads(files["config.json"].read_text())
    return provenance


def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run_trial(c, seed):
    trial = Path(c["output"]) / f"trial_{seed:05d}"
    trial.mkdir(exist_ok=True)
    (trial / "tasks").mkdir(exist_ok=True)
    write_json(trial / "tasks/task.json", task_spec(c, seed))
    server_cmd, planner_cmd = commands(c, trial)
    write_json(trial / "commands.json", {"server": server_cmd, "planner": planner_cmd})
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "scripts/deployment")]),
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               CUDA_VISIBLE_DEVICES=c["gpu"], LOCAL_RANK="0", RANK="0", WORLD_SIZE="1", MASTER_ADDR="localhost",
               MASTER_PORT=str(c["master_port"]), EXPERIMENT_TRIAL=str(trial), EXPERIMENT_TASK_SEED=str(seed),
               EXPERIMENT_SEED=str(seed + c.get("planner_seed_offset", 0)),
               EXPERIMENT_FLOPS=c["flops"], EXPERIMENT_FAST_PLANNER=str(int(c["fast_planner"])),
               EXPERIMENT_QUANT_LOAD_CPU=str(int(c.get("quant_load_cpu", False))),
               EXPERIMENT_QUANT=c.get("quant", "none"), EXPERIMENT_SMOOTH_ALPHA=str(c.get("smooth_alpha", "")),
               EXPERIMENT_CALIB_STATS=c.get("calib_stats", ""),
               EXPERIMENT_ATTN=c.get("attn", "sdpa"),
               EXPERIMENT_RUNNING_COST=str(int(c.get("running_cost", False))),
               EXPERIMENT_PROPOSAL_DISTRIBUTION=c.get("proposal_distribution", "legacy"),
               EXPERIMENT_FINAL_SELECTION=c.get("final_selection", "mean"),
               EXPERIMENT_STAGE_COST_WEIGHT=str(c.get("stage_cost_weight", 0.0)))
    # Fail before spawning if another experiment owns either port.
    for port in (c["port"], c["master_port"]):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    server = planner = None
    started = time.monotonic()
    try:
        with (trial / "server.log").open("w") as log:
            server = subprocess.Popen(server_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while "[GymEnvServer] listening" not in (trial / "server.log").read_text(errors="replace"):
                if server.poll() is not None:
                    raise RuntimeError(f"Environment exited ({server.returncode}); see {trial / 'server.log'}")
                if time.monotonic() - started > c["startup_timeout"]:
                    raise TimeoutError("Environment startup timed out")
                time.sleep(0.5)
            with (trial / "planner.log").open("w") as plog:
                planner = subprocess.Popen(planner_cmd, cwd=ROOT, env=env, stdout=plog, stderr=subprocess.STDOUT, start_new_session=True)
                planner.wait(timeout=c["trial_timeout"])
                if planner.returncode:
                    raise RuntimeError(f"Planner exited ({planner.returncode}); see {trial / 'planner.log'}")
        from .metrics import trial_metrics
        metrics = trial_metrics(trial, c)
        metrics["trial_wall_s"] = time.monotonic() - started
        write_json(trial / "metrics.json", metrics)
        (trial / "failure.json").unlink(missing_ok=True)
    except BaseException as exc:
        write_json(trial / "failure.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    finally:
        stop(planner)
        stop(server)


def prepare(c, resume):
    """Create or resume a run; resume may extend its contiguous seed range via more trials.

    Seed, task, planner/model settings, and checkpoint identity must remain unchanged.
    Existing completed trials are preserved and skipped by the main loop.
    """
    out = Path(c["output"])
    if out.exists() and any(out.iterdir()):
        if not resume or not (out / "config.json").exists():
            raise ValueError(f"{out} is not empty; use a new directory or --resume")
        old = json.loads((out / "config.json").read_text())
        old.setdefault("quant", "none")  # runs from before --quant existed used the stock model
        comparable = dict(c)
        if c["trials"] < old["trials"]:
            raise ValueError(f"--resume cannot decrease --trials ({out})")
        comparable["trials"] = old["trials"]
        if old != comparable:
            raise ValueError(f"--resume requires identical settings except an increased --trials ({out})")
    out.mkdir(parents=True, exist_ok=True)
    provenance = stage_checkpoint(c)
    if resume and (out / "checkpoint_provenance.json").exists():
        if json.loads((out / "checkpoint_provenance.json").read_text()) != provenance:
            raise ValueError("checkpoint files changed since the original run")
    write_json(out / "config.json", c)
    write_json(out / "checkpoint_provenance.json", provenance)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if not (out / "revision.json").exists():
        write_json(out / "revision.json", {"commit": git.stdout.strip(), "python": sys.version,
            "dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)})


def refresh_report(root):
    """Rebuild the report from the finished episodes; a plotting problem must never stop the experiment."""
    try:
        from .report import report
        report(root, quiet=True)
        print(f"report updated: {root / 'report' / 'README.md'}", flush=True)
    except (Exception, SystemExit) as exc:  # noqa: BLE001  (report() exits when no episode has finished yet)
        print(f"report refresh failed (run continues): {exc}", flush=True)


def main():
    p = parser()
    a = p.parse_args()
    if a.command == "bench":
        from .bench import bench
        bench(a, STEPS, QUANT_MODES)
        return
    if a.command == "calibrate":
        from .bench import calibrate
        calibrate(a, STEPS)
        return
    if a.command == "summarize":
        from .metrics import summarize
        summarize(a.output.resolve())
        return
    if a.command == "report":
        from .report import report
        report(a.output.resolve(), videos=not a.no_videos, force=a.force, compare=a.compare)
        return
    try:
        configs = ladder(a)
        if a.dry_run:
            for c in configs:
                server, planner = commands(c, Path(c["output"]) / f'trial_{c["seed"]:05d}')
                print(json.dumps({"config": c, "server": server, "planner": planner}, indent=2))
            return
        for c in configs:
            prepare(c, a.resume)
        if len(configs) > 1:
            # Merge with an existing ladder so more N can be added to the same directory later.
            path = a.output.resolve() / "ladder.json"
            known = dict(zip(*(json.loads(path.read_text())[k] for k in ("samples", "runs")))) if path.exists() else {}
            known.update({c["samples"]: Path(c["output"]).name for c in configs})
            write_json(path, {"runs": [known[n] for n in sorted(known)], "samples": sorted(known)})
        from .metrics import summarize
        # Seeds outside, candidate counts inside: a partial ladder still covers every count.
        first = configs[0]
        for seed in range(first["seed"], first["seed"] + first["trials"]):
            for c in configs:
                out = Path(c["output"])
                if a.resume and (out / f"trial_{seed:05d}/metrics.json").exists():
                    print(f"skip completed trial {seed} (N={c['samples']})", flush=True)
                    continue
                print(f"Running {c['task']} / {c['model_size']} / N={c['samples']}, trial seed {seed}", flush=True)
                try:
                    run_trial(c, seed)
                except (RuntimeError, TimeoutError, subprocess.TimeoutExpired, ValueError) as exc:
                    # Recorded in failure.json and counted by summarize; keep going with the rest of the ladder.
                    print(f"trial {seed} (N={c['samples']}) failed: {exc}", flush=True)
                finally:
                    summarize(out)
                if a.report:
                    refresh_report(a.output.resolve())
    except (ValueError, FileNotFoundError, RuntimeError, TimeoutError, subprocess.TimeoutExpired, OSError) as exc:
        p.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
