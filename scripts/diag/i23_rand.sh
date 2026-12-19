#!/bin/bash
# random practice (control R) on a replication box, after that box's own models are done (line "<wait> MODEL DONE" in i23_rep.log):
#   i23_rand.sh seed <model>     round 1 for another seed: record 1,200 rows with random plans | train from M0 | score
#   i23_rand.sh chain <wait>     rounds 2 and 3 on idm-s0: R2 from R on random rounds 1-2, R3 from R2 on random rounds 1-3 (mirrors the loop)
# A model whose chosen step is not 4,000 is also scored at step 4,000. Finished steps are skipped on a rerun.
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-main; cd $R; export PYTHONPATH=$R/src; O=/scratch/outputs; I=/scratch/i23; PY=.venv/bin/python; LOG=/scratch/i23_rand.log
mkdir -p $I/plan $I/eval $I/grip $I/near $I/logs
say() { echo "$(date -u +%H:%M) I23-R $*" >> $LOG; }
mem() { sleep $((RANDOM % 20)); until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
w() { ls $O/$1/checkpoints/weights_epoch_*.pt 2>/dev/null | sort -V | tail -1; }
rec() { local pol=$1 out=$2 k=$3 f=$2/record_p$3_random.npz l=$I/logs/rec-$(basename $2)-$3.log c t; [ -f $f.ok ] && return 0; mem 9; t=$(date +%s)
  $PY scripts/diag/reality_fitness.py record --policy $(w $pol) --out $out --practice-round $k --practice-rows 1200 --random-plans > $l 2>&1; c=$?; [ $c = 0 ] && touch $f.ok
  say "$(basename $out) round $k recorded rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $l | cut -c1-200)"; return $c; }
train() { local s=$1 n=$2 c t; shift 2; [ -f $I/logs/$n.ok ] && return 0; mem 6; t=$(date +%s); $PY -m jepa_research.sleep $O/$s sleep.mode=practice sleep.out_dir=$O loader.num_workers=3 "$@" > $I/logs/$n.log 2>&1; c=$?
  [ $c = 0 ] || { say "$n TRAINING FAILED rc $c: $(grep -E 'Error' $I/logs/$n.log | tail -1)"; return 1; }; touch $I/logs/$n.ok; say "$n trained in $(( ($(date +%s)-t)/60 )) min: $(grep -E '^\[practice\] keeping' $I/logs/$n.log)"; }
plan() { local n=$1 c t; [ -f $I/plan/$n.ok ] && return; mem 9; t=$(date +%s); $PY scripts/diag/cost_weights_eval.py --policy $(w $n) --lo 144 --hi 168 --only-variants base --out $I/plan/$n > $I/logs/plan-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/plan/$n.ok; say "$n planned rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep 'running success' $I/logs/plan-$n.log | tail -1)"; }
score() { local n=$1 c s; plan $n
  s=$($PY -c "import json; print(json.load(open('$O/$n/practice.json'))['chosen_step'])"); if [ "$s" != 4000 ]; then $PY /scratch/merge_step.py $O/$n 4000 $O/$n-step4000 > $I/logs/merge-$n.log 2>&1 && { say "$n chose step $s; step 4000 too: $(tail -1 $I/logs/merge-$n.log)"; plan $n-step4000; } || say "$n step 4000 merge FAILED"; fi
  [ -f $I/eval/$n.ok ] || { mem 6; $PY scripts/eval_run.py --run $O/$n --out $I/eval --skip-planning --probe-readers linear > $I/logs/eval-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/eval/$n.ok; say "$n drift rc $c: $(grep '\[eval\] drift' $I/logs/eval-$n.log | tail -1 | cut -c1-200)"; }
  [ -f $I/near/$n.json ] || { mem 6; $PY /scratch/near_probe.py $O/$n $I/near/$n.json > $I/logs/near-$n.log 2>&1; say "$n near probe rc $?"; }
  [ -f $I/grip/$n.json ] || { mem 6; $PY /scratch/gripper_probe_main.py $O/$n $I/grip/$n.json > $I/logs/grip-$n.log 2>&1; say "$n gripper rc $?: $(grep 'close in place' $I/logs/grip-$n.log | head -1 | cut -c1-200)"; }; }
until grep -q " $2 MODEL DONE" /scratch/i23_rep.log; do sleep 30; done; say "$1 $2 started"; F1=$I/idm-s0-random/record_p1_random.npz
if [ $1 = seed ]; then B=cube-sigreg-$2; D=$I/$2-random; rec $B $D 1 && train $B $B-practice41 "sleep.practice.records=[$D/record_p1_random.npz]" sleep.practice.round=41 && score $B-practice41
else B=cube-sigreg-idm-s0; D=$I/idm-s0-random; r() { echo $D/record_p$1_random.npz; }
  rec $B-practice41 $D 2 || exit 1; rec $B-practice41 $D 3 & p=$!
  train $B-practice41 $B-practice42 "sleep.practice.records=[$F1,$(r 2)]" sleep.practice.round=42 || exit 1
  score $B-practice42 & q=$!; wait $p || { say "chain FAILED at round 3's recording"; wait $q; exit 1; }
  train $B-practice42 $B-practice43 "sleep.practice.records=[$F1,$(r 2),$(r 3)]" sleep.practice.round=43 && score $B-practice43; wait; fi
say "$1 $2 ALL DONE"
