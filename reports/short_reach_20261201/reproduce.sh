#!/usr/bin/env bash
set -euo pipefail
# Reproduce the development-seed sample-count comparison in a NEW output directory.
: "${1:?Usage: bash reports/short_reach_20261201/reproduce.sh /absolute/new/output}"
case "$1" in /*) ;; *) echo 'Use an absolute output path.' >&2; exit 2;; esac
task_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_repo_root="$(cd -- "$task_script_dir/../.." && pwd)"
task_python="${ROBOJEPA_PYTHON:-python}"
task_models_dir="${ROBOJEPA_MODELS_DIR:-$task_repo_root/models}"
cd "$task_repo_root"
PYTHONNOUSERSITE=1 "$task_python" -m experiments run --preset legacy \
  --task obstacle_reach --models-dir "$task_models_dir" --model-size "${MODEL_SIZE:-100m}" \
  --obstacle-class CoffeeMachine --obstacle-endpoint-below-top .05 \
  --reach-min-distance .20 --reach-max-distance .35 --obstacle-clearance .03 \
  --scene 0 --seed "${TASK_SEED:-1}" --planner-seed-offset "${PLANNER_SEED_OFFSET:-0}" --trials 1 --horizon 2 --planning-steps 8 \
  --samples 16 64 --batch-size 16 --cem-iterations 4 --later-cem-iterations 2 \
  --proposal-distribution gaussian --final-selection best --stage-cost-weight .5 \
  --elite-fraction .25 --min-elites 4 --maxnorm .12 --robot-init-std .07 \
  --momentum-std .3 --action-repeat 1 --view-weights 1 0 \
  --quant fp16 --quant-load-cpu --attn sage --flops off --no-report --raw-video-only \
  --port 7410 --master-port 29641 --output "$1" "${@:2}"
