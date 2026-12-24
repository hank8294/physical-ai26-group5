#!/bin/bash
# Diffusion Policy on cup-stacking-v3, original 480x640 images.
# 60 fps data: horizon 64 = 1.07 s, 32 executed actions = 0.53 s. DDIM with 10 steps at inference.
# Speed-ups: bf16 mixed precision, 8 data workers, torch.compile on the U-Net.
#   trial: 300 steps without and with torch.compile, no checkpoints
#   full [true|false] [steps] [save_freq]: torch.compile on/off, default true 100000 20000
cd ~/projects/physical-ai26-group5 || exit 1
set -o pipefail

if nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep .; then
  echo "GPU is busy, not starting."; exit 1
fi

run() { # name steps compile extra-args...
  local name=$1 steps=$2 compile=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "outputs/gpumem-$name.log" & local mon=$!
  { .venv/bin/accelerate launch --num_processes=1 --num_machines=1 --dynamo_backend=no --mixed_precision=bf16 \
      .venv/bin/lerobot-train \
      --dataset.repo_id=luikdb/cup-stacking-v3 --dataset.root=datasets/luikdb/cup-stacking-v3 \
      --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
      --policy.compile_model="$compile" --policy.compile_mode=default \
      --policy.n_obs_steps=2 --policy.horizon=64 --policy.n_action_steps=32 --policy.drop_n_last_frames=31 \
      --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 \
      --batch_size=32 --num_workers=8 --steps="$steps" --seed=42 \
      --output_dir="outputs/train/$name" --job_name="$name" --wandb.enable=false "$@" 2>&1
    echo "EXIT:$?"; } | tee "outputs/train-$name.log"
  kill "$mon"
}

case "$1" in
  trial)
    t=${2:-$(date +%m%d-%H%M%S)}
    run "diffusion-trial-$t-nocompile" 300 false --log_freq=50 --save_checkpoint=false
    run "diffusion-trial-$t-compile" 300 true --log_freq=50 --save_checkpoint=false ;;
  full) run diffusion-v3 "${3:-100000}" "${2:-true}" --log_freq=200 --save_freq="${4:-20000}" ;;
  *) echo "usage: $0 trial | full [true|false] [steps] [save_freq]"; exit 2 ;;
esac
