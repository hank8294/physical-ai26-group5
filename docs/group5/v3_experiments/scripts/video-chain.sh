#!/bin/bash
# After Diffusion seed 43 ends: record seed-42 rounds (all failures plus a few successes) for both models.
cd ~/projects/physical-ai26-group5 || exit 1
until grep -qE "ENDED s43|FAILED rollout diffusion-s43" outputs/diffusion-tail-status.log; do sleep 10; done
sleep 15
bash outputs/record-videos.sh diffusion-v3 lerobot-diffusion outputs/train/diffusion-v3/checkpoints/065000/pretrained_model 3,5,14,18,30,36,44,0,2,29
bash outputs/record-videos.sh act-v3-140k lerobot-act outputs/train/act-v3/checkpoints/140000/pretrained_model 2,3,5,6,11,14,27,29,34,35,36,38,41,44,45,47,0,1,42
echo "VIDEOS ENDED" >> outputs/diffusion-tail-status.log
