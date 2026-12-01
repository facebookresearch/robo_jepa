#!/usr/bin/env bash
set -euo pipefail
: "${1:?Usage: bash reports/reach_scaling_20261201/reproduce_winner.sh /absolute/new/output}"
case "$1" in /*) ;; *) echo 'Use an absolute output path.' >&2; exit 2;; esac
task_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_repo_root="$(cd -- "$task_script_dir/../.." && pwd)"
task_python="${ROBOJEPA_PYTHON:-python}"
task_models_dir="${ROBOJEPA_MODELS_DIR:-$task_repo_root/models}"
cd "$task_repo_root"
PYTHONNOUSERSITE=1 "$task_python" -m experiments run --preset legacy \
  --task obstacle_reach --models-dir "$task_models_dir" --model-size 1b \
  --obstacle-class CoffeeMachine --obstacle-direction left_to_right \
  --obstacle-endpoint-below-top 0.02 --reach-min-distance .20 --reach-max-distance .35 \
  --obstacle-clearance 0.01 --scene 0 --seed 10 --trials 10 --horizon 2 --planning-steps 8 \
  --samples 64 --batch-size 16 --cem-iterations 4 --later-cem-iterations 2 \
  --proposal-distribution gaussian --final-selection best --stage-cost-weight .5 \
  --elite-fraction .25 --min-elites 4 --maxnorm .12 --robot-init-std .07 \
  --momentum-std .3 --action-repeat 1 --view-weights 1 0 \
  --quant fp16 --quant-load-cpu --attn sage --flops off --no-report --raw-video-only \
  --port 7410 --master-port 29641 --output "$1" "${@:2}"
