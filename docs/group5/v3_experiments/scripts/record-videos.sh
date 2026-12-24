#!/bin/bash
# Records chosen seed-42 rounds. Usage: record-videos.sh name policy_type checkpoint ep,ep,...
cd ~/projects/physical-ai26-group5 || exit 1
export REC_DIR=outputs/video/$1 REC_EPISODES=$4
[ -e "$REC_DIR" ] && { echo "$REC_DIR exists"; exit 1; }
mkdir -p "$REC_DIR"; n=$(tr ',' '\n' <<< "$4" | wc -l)
( source scripts/sim_env.sh
  PYTHONPATH="scripts:$PYTHONPATH" timeout -k 60 1h python outputs/video/rollout_record.py --task=eval/cup_stacking_eval.py \
    --policy_type="$2" --policy_checkpoint_path="$3" --device=cuda --enable_cameras --headless --num_envs=1 \
    --eval_rounds="$n" --seed=42 ) > "$REC_DIR/run.log" 2>&1 < /dev/null
echo "EXIT:$?" >> "$REC_DIR/run.log"
