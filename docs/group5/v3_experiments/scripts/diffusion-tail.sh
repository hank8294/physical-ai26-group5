#!/bin/bash
# After the experiments chain ends with every stage successful: Diffusion trials, a training run sized to
# end by 10:00 Taiwan time on 12/24, then a 50-round rollout. Deletes nothing, uploads nothing.
cd ~/projects/physical-ai26-group5 || exit 1
STATUS=outputs/diffusion-tail-status.log
CHAIN=outputs/experiments-status.log
say() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# steps that fit: seconds_left sec_per_step -> 97% of the time, rounded down to 5k, at most 100k
fit() { awk -v l="$1" -v s="$2" 'BEGIN {n=int(l*0.97/s/5000)*5000; if (n>100000) n=100000; if (n<0) n=0; print n}'; }
# save every 10k if the checkpoints (3.3 GB each) leave 5 GB free, else every 20k
save() { awk -v n="$1" -v g="$2" 'BEGIN {print ((int(n/10000)+1)*3.3+5 <= g) ? 10000 : 20000}'; }
free_gb() { df -BG --output=avail ~ | tail -n 1 | tr -dc 0-9; }
case "$1" in fit) fit "$2" "$3"; exit ;; save) save "$2" "$3"; exit ;; free) free_gb; exit ;; esac

say "WAITING for the experiments chain"
while pgrep -f 'bash outputs/experiments-v3.sh' >/dev/null && ! grep -qE 'ALL FINISHED|STOPPED' "$CHAIN"; do sleep 30; done
sleep 30
grep -q 'ALL FINISHED' "$CHAIN" || { say "NOT STARTED: the chain did not finish: $(tail -n 1 "$CHAIN")"; exit 1; }
if grep -E 'FAILED|FLAGGED|STOPPED' "$CHAIN"; then say "NOT STARTED: a stage failed, see $CHAIN"; exit 1; fi
n=$(wc -l < outputs/experiments-results.tsv)
[ "$n" = 12 ] || { say "NOT STARTED: $n of 12 rollouts recorded"; exit 1; }
[ "$(tail -n 1 outputs/train-act-v3-sub171.log)" = EXIT:0 ] || { say "NOT STARTED: sub171 training did not exit cleanly"; exit 1; }
gpu_free() {
  for _ in $(seq 36); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    sleep 5
  done
  return 1
}
gpu_free || { say "NOT STARTED: GPU is busy"; exit 1; }
g=$(free_gb); [ "$g" -ge 12 ] || { say "NOT STARTED: only $g GB free"; exit 1; }

t=$(date +%m%d-%H%M%S); T=diffusion-trial-$t; Q=outputs/queue-diffusion-v3.sh
say "TRIAL start $T"
bash outputs/train-diffusion-v3.sh trial "$t"
read -r at al <<< "$(bash $Q stats "outputs/train-$T-nocompile.log")"
read -r bt bl <<< "$(bash $Q stats "outputs/train-$T-compile.log")"
for k in nocompile compile; do say "TRIAL $k peak_MiB=$(sort -n "outputs/gpumem-$T-$k.log" | tail -n 1)"; done
say "TRIAL nocompile sec/step=${at:-failed} loss=${al:--}; compile sec/step=${bt:-failed} loss=${bl:--}"
[ -z "$at$bt" ] && { say "STOPPED: both trials failed"; exit 1; }
c=$(bash $Q pick "$at" "$al" "$bt" "$bl"); s=$([ "$c" = true ] && echo "$bt" || echo "$at")
left=$(( $(date -d '2026-12-24 10:00 +0800' +%s) - $(date +%s) ))
steps=$(fit "$left" "$s"); g=$(free_gb); f=$(save "$steps" "$g")
[ "$steps" -ge 40000 ] || { say "NOT STARTED: only $steps steps fit before 10:00"; exit 1; }
[ $(( (steps / f + 1) * 33 / 10 + 2 )) -le "$g" ] || { say "NOT STARTED: $g GB free is too little for the checkpoints"; exit 1; }
gpu_free || { say "NOT STARTED: GPU is busy"; exit 1; }
say "FULL start compile=$c steps=$steps save_freq=$f hours=$(awk -v a="$steps" -v b="$s" 'BEGIN{printf "%.1f", a*b/3600}')"
bash outputs/train-diffusion-v3.sh full "$c" "$steps" "$f"
r=$(tail -n 1 outputs/train-diffusion-v3.log); say "FULL ended: $r"
[ "$r" = EXIT:0 ] || exit 1

gpu_free || { say "FAILED rollout: GPU is busy"; exit 1; }
say "START rollout diffusion-s42"
( source scripts/sim_env.sh
  timeout -k 60 2h python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
    --policy_checkpoint_path=outputs/train/diffusion-v3/checkpoints/last/pretrained_model \
    --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=50 --seed=42
) > outputs/rollout-diffusion-s42.log 2>&1 < /dev/null
echo "EXIT:$?" >> outputs/rollout-diffusion-s42.log
j=$(grep -oE 'outputs/rollout/[0-9-]+\.jsonl' outputs/rollout-diffusion-s42.log | tail -n 1)
[ -f "$j" ] || { say "FAILED rollout, see outputs/rollout-diffusion-s42.log"; exit 1; }
say "ENDED rollout: succeeded/failed/aborted = $(bash outputs/experiments-v3.sh count "$j"), $j"
