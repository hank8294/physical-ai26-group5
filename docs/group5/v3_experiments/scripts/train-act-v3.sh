#!/bin/bash
cd ~/projects/physical-ai26-group5
set -o pipefail
{ .venv/bin/lerobot-train --dataset.repo_id=luikdb/cup-stacking-v3 --dataset.root=datasets/luikdb/cup-stacking-v3 --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=8 --steps=140000 --save_freq=20000 --log_freq=200 --seed=42 --output_dir=outputs/train/act-v3 --job_name=act-v3 --wandb.enable=false --policy.push_to_hub=false 2>&1; echo "EXIT:$?"; } | tee outputs/train-act-v3.log
