#!/bin/bash
# I23b on eval-d: practice with some expert clips dreamed the planner's way (from one note). From idm-s0 on round 1's record.
#   b = expert_planner_share 0.5 (round 51, control 510), c = 1.0 (round 52, control 520). A control stops at its own arm's chosen step.
# Order: both arms train, near probe, 200 rows, then the controls. Finished steps are skipped on a rerun. Code: /scratch/repo-b (merged PR #113).
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-b; cd $R; export PYTHONPATH=$R/src; O=/scratch/outputs; I=/scratch/i23; PY=.venv/bin/python; B=cube-sigreg-idm-s0; F=$I/idm-s0/record_p1.npz
grep -q expert_planner_share src/jepa_research/sleep.py || { echo "I23b FAILED: this code has no expert_planner_share"; exit 1; }
say() { echo "$(date -u +%H:%M) I23b $*"; }; mem() { sleep $((RANDOM % 20)); until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
w() { ls $O/$1/checkpoints/weights_epoch_*.pt | sort -V | tail -1; }
train() { local n=$1 c t; shift; [ -f $I/logs/$n.ok ] && return 0; mem 6; t=$(date +%s); $PY -m jepa_research.sleep $O/$B sleep.mode=practice sleep.out_dir=$O loader.num_workers=2 "$@" > $I/logs/$n.log 2>&1; c=$?
  [ $c = 0 ] || { say "$n TRAINING FAILED rc $c: $(grep Error $I/logs/$n.log | tail -1)"; return 1; }; touch $I/logs/$n.ok
  say "$n trained in $(( ($(date +%s)-t)/60 )) min: $(grep -E '^\[practice\] keeping' $I/logs/$n.log) $(grep -E '^ +(share|expert_planner_share):' $O/$n/config.yaml | tr -d ' ' | tr '\n' ' ') last step $(tail -1 $O/$n/train.csv | cut -d, -f1)"; }
probe() { local n=$1 c; [ -f $I/near/$n.json ] || { mem 6; $PY /scratch/near_probe.py $O/$n $I/near/$n.json > $I/logs/near-$n.log 2>&1; c=$?; say "$n near probe rc $c: $(grep '^\[near\]' $I/logs/near-$n.log | cut -c1-420)"; }; }
score() { local n=$1 c t; probe $n & p=$!; [ -f $I/plan/$n.ok ] || { mem 9; t=$(date +%s); $PY scripts/diag/cost_weights_eval.py --policy $(w $n) --lo 144 --hi 168 --only-variants base --out $I/plan/$n > $I/logs/plan-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/plan/$n.ok; say "$n planned rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep 'running success' $I/logs/plan-$n.log | tail -1)"; }; wait $p
  [ -f $I/eval/$n.ok ] || { mem 6; $PY scripts/eval_run.py --run $O/$n --out $I/eval --skip-planning --probe-readers linear > $I/logs/eval-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/eval/$n.ok; say "$n drift rc $c: $(grep '\[eval\] drift' $I/logs/eval-$n.log | tail -1 | cut -c1-200)"; }
  [ -f $I/grip/$n.json ] || { mem 6; $PY /scratch/gripper_probe_main.py $O/$n $I/grip/$n.json > $I/logs/grip-$n.log 2>&1; c=$?; say "$n gripper rc $c: $(grep 'close in place' $I/logs/grip-$n.log | head -1 | cut -c1-220)"; }; }
arm() { local r=$1 s=$2 st; train $B-practice$r "sleep.practice.records=[$F]" sleep.practice.round=$r sleep.practice.expert_planner_share=$s || return 1; score $B-practice$r & local q=$!
  st=$($PY -c "import json; print(json.load(open('$O/$B-practice$r/practice.json'))['chosen_step'])"); until [ -f $I/plan/$B-practice$r.ok ] || ! kill -0 $q 2>/dev/null; do sleep 10; done   # the arm's own score first
  train $B-practice${r}0 sleep.practice.share=0 sleep.practice.stop_at=$st sleep.practice.round=${r}0 sleep.practice.expert_planner_share=$s && score $B-practice${r}0; wait $q; }
arm 51 0.5 & arm 52 1.0 & wait
A="$O/$B"; for r in 51 510 52 520; do [ -f $I/logs/$B-practice$r.ok ] && A="$A $O/$B-practice$r"; done; mem 6
$PY /scratch/near_context.py $I/near_context_b.json $A > $I/logs/near_context_b.log 2>&1; c=$?; say "near scenes from 1, 2, 3 notes rc $c"
for x in 0 1; do $PY /scratch/dream_offset_ctx.py dream --runs $A --h5 /scratch/cube_single_expert.h5 --out $I/dream_b_ctx$x --context $x > $I/logs/dream_b_ctx$x.log 2>&1; c=$?; say "drift from $([ $x = 0 ] && echo 3 notes || echo 1 note) rc $c"; done
say "ALL DONE"
