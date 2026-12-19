#!/bin/bash
# on the box: I23 control R (coverage): M1's recipe from M0, but round 1's plans are random first-round candidates (PR #108). Steps done are skipped.
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-r; cd $R; export PYTHONPATH=$R/src; O=/scratch/outputs; B=cube-sigreg-idm-s0; I=/scratch/i23; N=$B-practice41; PY=.venv/bin/python
say() { echo "$(date -u +%H:%M) I23-R $*"; }
mem() { sleep $((RANDOM % 20)); until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
F=$I/idm-s0-random/record_p1_random.npz; t=$(date +%s)
if [ ! -f $F ]; then mem 9; $PY scripts/diag/reality_fitness.py record --policy $O/$B/checkpoints/weights_epoch_5.pt --out $I/idm-s0-random --practice-round 1 --practice-rows 1200 --random-plans > $I/logs/rec-r.log 2>&1; c=$?; say "recorded rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $I/logs/rec-r.log)"; [ $c = 0 ] || exit 1; fi
if [ ! -f $I/logs/$N.ok ]; then mem 6; t=$(date +%s); $PY -m jepa_research.sleep $O/$B sleep.mode=practice sleep.out_dir=$O loader.num_workers=3 "sleep.practice.records=[$F]" sleep.practice.round=41 > $I/logs/$N.log 2>&1; c=$?; [ $c = 0 ] || { say "TRAINING FAILED: $(grep Error $I/logs/$N.log | tail -1)"; exit 1; }
  touch $I/logs/$N.ok; say "trained in $(( ($(date +%s)-t)/60 )) min: $(grep -E '^\[practice\] keeping' $I/logs/$N.log)"; fi
plan() { [ -f $I/plan/$2.ok ] && return; mem 9; $PY scripts/diag/cost_weights_eval.py --policy $1 --lo 144 --hi 168 --only-variants base --out $I/plan/$2 > $I/logs/plan-$2.log 2>&1; c=$?; [ $c = 0 ] && touch $I/plan/$2.ok; say "$2 planned rc $c: $(grep 'running success' $I/logs/plan-$2.log | tail -1)"; }
plan $O/$N/checkpoints/weights_epoch_1.pt $N
s=$($PY -c "import json; print(json.load(open('$O/$N/practice.json'))['chosen_step'])")
if [ "$s" != 4000 ]; then say "chosen step $s: also scoring step 4000"; plan $O/$N/checkpoints/practice_step_4000.pt $N-step4000; fi
[ -f $I/eval/$N.ok ] || { mem 6; $PY scripts/eval_run.py --run $O/$N --out $I/eval --skip-planning --probe-readers linear > $I/logs/eval-$N.log 2>&1 && touch $I/eval/$N.ok; say "drift: $(grep '\[eval\] drift' $I/logs/eval-$N.log | tail -1)"; }
[ -f $I/grip/$N.json ] || { mem 6; $PY /scratch/gripper_probe_main.py $O/$N $I/grip/$N.json > $I/logs/grip-$N.log 2>&1; say "gripper: $(grep 'close in place' $I/logs/grip-$N.log | head -1)"; }
say DONE
