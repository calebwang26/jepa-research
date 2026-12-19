#!/bin/bash
# on the box: the I23 loop (docs/worker-briefs/practice-retraining.md) on idm-s0. Detached; every finished step is skipped on a restart.
# Round k: train Mk, then beside each other: record round k+1 with Mk | train control k | plan, drift and gripper probe of both.
# Before M2 and M3: waits for /scratch/i23/go<k>, or 40 min, and stops if /scratch/i23/stop exists.
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-main; cd $R; export PYTHONPATH=$R/src
O=/scratch/outputs; B=cube-sigreg-idm-s0; I=/scratch/i23; PY=.venv/bin/python; mkdir -p $I/plan $I/eval $I/grip $I/logs
say() { echo "$(date -u +%H:%M) I23 $*"; }
mem() { sleep $((RANDOM % 20)); until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
w() { ls $O/$1/checkpoints/weights_epoch_*.pt 2>/dev/null | sort -V | tail -1; }
rec() { [ $1 = 1 ] && echo $I/idm-s0/record_p1.npz || echo $I/idm-s0-practice$(($1-1))/record_p$1.npz; }
train() { # <source run> <new run> <args...>
  local s=$1 n=$2; shift 2; [ -f $I/logs/$n.ok ] && return 0; mem 6; local t=$(date +%s)
  $PY -m jepa_research.sleep $O/$s sleep.mode=practice sleep.out_dir=$O loader.num_workers=3 "$@" > $I/logs/$n.log 2>&1 || { say "$n TRAINING FAILED: $(grep -E 'Error' $I/logs/$n.log | tail -1)"; return 1; }
  touch $I/logs/$n.ok; say "$n trained in $(( ($(date +%s)-t)/60 )) min: $(grep -E '^\[practice\] keeping' $I/logs/$n.log) share $(grep -A20 'practice:' $O/$n/config.yaml | grep share: | tr -d ' ') source $(grep source_run: $O/$n/config.yaml | tr -d ' ')"; }
score() { # <run>
  local n=$1 p; p=$(w $n); [ -n "$p" ] || { say "$n has no weights"; return 1; }
  if [ ! -f $I/plan/$n.ok ]; then mem 9; local t=$(date +%s); $PY scripts/diag/cost_weights_eval.py --policy $p --lo 144 --hi 168 --only-variants base --out $I/plan/$n > $I/logs/plan-$n.log 2>&1 && touch $I/plan/$n.ok; say "$n planned rc $? in $(( ($(date +%s)-t)/60 )) min: $(grep 'running success' $I/logs/plan-$n.log | tail -1)"; fi
  if [ ! -f $I/eval/$n.ok ]; then mem 6; $PY scripts/eval_run.py --run $O/$n --out $I/eval --skip-planning --probe-readers linear > $I/logs/eval-$n.log 2>&1 && touch $I/eval/$n.ok; say "$n drift rc $?: $(grep '\[eval\] drift' $I/logs/eval-$n.log | tail -1)"; fi
  if [ ! -f $I/grip/$n.json ]; then mem 6; $PY /scratch/gripper_probe_main.py $O/$n $I/grip/$n.json > $I/logs/grip-$n.log 2>&1; say "$n gripper rc $?: $(grep 'close in place' $I/logs/grip-$n.log | head -1)"; fi; }
record() { # <run> <round>
  local f; f=$(rec $2); [ -f $f ] && return 0; mem 9; local t=$(date +%s)
  $PY scripts/diag/reality_fitness.py record --policy $(w $1) --out $(dirname $f) --practice-round $2 --practice-rows 1200 > $I/logs/rec-p$2.log 2>&1; say "round $2 recorded rc $? in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $I/logs/rec-p$2.log)"; }
M=$B; C=$B; L=
for k in 1 2 3; do
  until [ -f $(rec $k) ]; do sleep 15; done
  if [ $k -gt 1 ]; then say "GATE $k: ready, waiting for go$k (40 min at most)"; for i in $(seq 160); do [ -f $I/go$k ] || [ -f $I/stop ] && break; sleep 15; done; fi
  [ -f $I/stop ] && { say "stopped before round $k"; exit; }
  L=${L:+$L,}$(rec $k); train $M $B-practice$k "sleep.practice.records=[$L]" sleep.practice.round=$k || exit 1
  M2=$B-practice$k; step=$($PY -c "import json; print(json.load(open('$O/$M2/practice.json'))['chosen_step'])") || exit 1
  [ $k -lt 3 ] && record $M2 $((k+1)) &
  ( train $C $B-practice${k}0 sleep.practice.share=0 sleep.practice.stop_at=$step sleep.practice.round=${k}0 && score $B-practice${k}0 ) &
  score $M2; wait; say "round $k DONE (chosen step $step)"; M=$M2; C=$B-practice${k}0
done
say "loop DONE"
