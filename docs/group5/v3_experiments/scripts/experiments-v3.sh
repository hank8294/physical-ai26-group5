#!/bin/bash
# After ACT v3 finishes: update the repo, evaluate v3 and v2, train a 171-episode control, evaluate more.
# Deletes nothing, uploads nothing. Status: outputs/experiments-status.log
cd ~/projects/physical-ai26-group5 || exit 1
export GIT_TERMINAL_PROMPT=0
STATUS=outputs/experiments-status.log
RESULTS=outputs/experiments-results.tsv   # name, successes, rounds, minutes, jsonl
V3=outputs/train/act-v3/checkpoints
V2=checkpoints/act-cup-stacking-v2
SUB=outputs/train/act-v3-sub171
EPISODES="[1,5,6,7,8,10,14,15,17,18,21,22,23,25,28,29,31,32,36,37,38,41,42,43,45,46,47,48,49,50,52,53,54,55,57,58,59,60,62,63,65,66,67,68,72,73,74,75,77,79,80,83,84,85,86,87,90,91,92,93,94,95,97,98,99,103,104,105,106,108,109,112,113,114,115,116,117,118,119,122,124,127,128,129,131,132,133,135,136,139,140,141,143,146,147,149,153,154,155,157,159,160,162,163,165,167,168,169,$(seq -s, 171 233)]"

say() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# Prints "succeeded failed aborted" from a rollout jsonl.
count() {
  python3 -I - "$1" <<'P'
import json, sys
s = [e["status"] for e in map(json.loads, open(sys.argv[1])) if e["type"] == "episode"]
print(*(s.count(k) for k in ("succeeded", "failed", "aborted")))
P
}

gpu_free() { # wait up to 3 minutes for the previous job to leave the GPU
  for _ in $(seq 36); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    sleep 5
  done
  return 1
}

rollout() { # name checkpoint rounds seed [extra args]
  local name=$1 ckpt=$2 rounds=$3 seed=$4 log=outputs/rollout-$1.log t0=$SECONDS rc j ok bad ab min
  shift 4
  [ -f "$ckpt/model.safetensors" ] || { say "FAILED rollout $name: no checkpoint at $ckpt"; return 1; }
  gpu_free || { say "FAILED rollout $name: GPU still busy"; return 1; }
  say "START rollout $name"
  ( source scripts/sim_env.sh
    timeout -k 60 2h python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
      --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --num_envs=1 \
      --eval_rounds="$rounds" --seed="$seed" "$@" ) > "$log" 2>&1 < /dev/null
  rc=$?; echo "EXIT:$rc" >> "$log"
  min=$(( (SECONDS - t0 + 30) / 60 ))
  j=$(grep -oE 'outputs/rollout/[0-9-]+\.jsonl' "$log" | tail -n 1)
  [ -f "$j" ] || { say "FAILED rollout $name: exit $rc, no jsonl, see $log"; return 1; }
  read -r ok bad ab <<< "$(count "$j")"
  if [ "$ab" != 0 ] || [ $((ok + bad)) != "$rounds" ] || ! grep -q 'Final success rate' "$log"; then
    say "FLAGGED rollout $name, not counted: exit $rc, ok=$ok failed=$bad aborted=$ab of $rounds, $j"; return 1
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$ok" "$rounds" "$min" "$j" >> "$RESULTS"
  say "DONE rollout $name: $ok/$rounds in $min min, exit $rc, $j"
}

score() { awk -F'\t' -v n="$1" '$1==n {s=$2} END {print (s=="" ? -1 : s)}' "$RESULTS" 2>/dev/null; }

case "$1" in count) count "$2"; exit ;; episodes) echo "$EPISODES"; exit ;; esac
[ -e "$RESULTS" ] && { say "STOPPED: $RESULTS already exists"; exit 1; }
: > "$RESULTS"

# a. ACT v3
say "WAITING for ACT v3"
while :; do
  r=$(tail -n 1 outputs/train-act-v3.log | grep -E '^EXIT:[0-9]+$')
  running=$(pgrep -f -- '--job_name=act-v3( |$)')
  if [ -n "$r" ] && [ "$r" != EXIT:0 ]; then say "STOPPED: ACT ended with $r"; exit 1; fi
  [ -n "$r" ] && [ -z "$running" ] && break
  if [ -z "$r" ] && [ -z "$running" ]; then
    sleep 10
    tail -n 1 outputs/train-act-v3.log | grep -q '^EXIT:' || { say "STOPPED: ACT is gone without an exit status"; exit 1; }
  fi
  sleep 20
done
say "DONE ACT v3"

# b. Repo update; rollouts need the damping and seeding fixes.
old=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "GIT not updated: uncommitted tracked changes"
elif out=$(timeout 120 git fetch origin 2>&1 && git merge --ff-only origin/main 2>&1); then
  say "GIT old HEAD $old, now $(git rev-parse HEAD)"
else
  say "GIT update failed: $(echo "$out" | tail -n 1)"
fi
for c in 969c40f 46249f8; do
  git merge-base --is-ancestor "$c" HEAD || { say "STOPPED: fix $c is not in HEAD, rollouts would not be valid"; exit 1; }
done

# c. v2 model
if .venv/bin/hf download hank8294/act-cup-stacking-v2 --revision 38bc34309a9bb8d96664217a6bf84011ea8e8cc1 \
    --local-dir "$V2" > outputs/download-act-v2.log 2>&1; then say "DONE v2 download"
else say "FAILED v2 download, see outputs/download-act-v2.log"; fi

# d. Main comparison, seed 42
rollout smoke-v3-140k "$V3/140000/pretrained_model" 1 42 || { say "STOPPED: smoke test failed"; exit 1; }
rollout v3-140k-s42 "$V3/140000/pretrained_model" 50 42
rollout v3-100k-s42 "$V3/100000/pretrained_model" 50 42
rollout v2-s42 "$V2" 50 42
say "STAGE d finished"

# e. Same amount of data as v2, but with v3's coverage
gpu_free; say "START train act-v3-sub171"; t0=$SECONDS
{ .venv/bin/lerobot-train --dataset.repo_id=luikdb/cup-stacking-v3 --dataset.root=datasets/luikdb/cup-stacking-v3 \
    --dataset.episodes="$EPISODES" --policy.type=act --policy.device=cuda \
    --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=8 --steps=100000 --save_freq=20000 \
    --log_freq=200 --seed=42 --output_dir="$SUB" --job_name=act-v3-sub171 \
    --wandb.enable=false --policy.push_to_hub=false 2>&1; echo "EXIT:$?"; } > outputs/train-act-v3-sub171.log < /dev/null
say "ENDED train act-v3-sub171: $(tail -n 1 outputs/train-act-v3-sub171.log) in $(( (SECONDS - t0) / 60 )) min"
rollout sub171-s42 "$SUB/checkpoints/100000/pretrained_model" 50 42
say "STAGE e finished"

# f. New seed
best=140000; b=140k
[ "$(score v3-100k-s42)" -gt "$(score v3-140k-s42)" ] && { best=100000; b=100k; }
say "BEST v3 checkpoint: $b"
rollout "v3-$b-s43" "$V3/$best/pretrained_model" 50 43
rollout v2-s43 "$V2" 50 43
rollout sub171-s43 "$SUB/checkpoints/100000/pretrained_model" 50 43
say "STAGE f finished"

# g. Fewer executed actions per inference
rollout "v3-$b-s42-h50" "$V3/$best/pretrained_model" 50 42 --policy_action_horizon=50
rollout "v3-$b-s42-h25" "$V3/$best/pretrained_model" 50 42 --policy_action_horizon=25
say "STAGE g finished"

# h. Earlier checkpoints
rollout v3-20k-s42 "$V3/020000/pretrained_model" 50 42
rollout v3-60k-s42 "$V3/060000/pretrained_model" 50 42
say "ALL FINISHED"
