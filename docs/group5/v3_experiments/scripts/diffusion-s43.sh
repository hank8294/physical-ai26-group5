#!/bin/bash
# Diffusion v3, seed 43, same settings as the seed-42 run in diffusion-tail.sh
cd ~/projects/physical-ai26-group5 || exit 1
S=outputs/diffusion-tail-status.log; say() { echo "$(date "+%F %T") $*" | tee -a $S; }
say "START rollout diffusion-s43"
( source scripts/sim_env.sh
  timeout -k 60 2h python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
    --policy_checkpoint_path=outputs/train/diffusion-v3/checkpoints/last/pretrained_model \
    --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=50 --seed=43
) > outputs/rollout-diffusion-s43.log 2>&1 < /dev/null
echo "EXIT:$?" >> outputs/rollout-diffusion-s43.log
j=$(grep -oE "outputs/rollout/[0-9-]+\.jsonl" outputs/rollout-diffusion-s43.log | tail -n 1)
[ -f "$j" ] || { say "FAILED rollout diffusion-s43"; exit 1; }
say "ENDED s43: succeeded/failed/aborted = $(bash outputs/experiments-v3.sh count "$j"), $j"
