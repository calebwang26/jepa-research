#!/bin/bash
# on a replication box: i23_rep.sh <model>...: round 1 of practice for each model (idm-s1, idm-s2, none-s0), the recipe of idm-s0's round 1:
# record 1,200 episodes with the model's own planner | train M1 | control 1 stopped at M1's chosen step | 200 rows, drift, gripper probes of both.
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-main; cd $R; export PYTHONPATH=$R/src; O=/scratch/outputs; I=/scratch/i23; PY=.venv/bin/python
mkdir -p $I/plan $I/eval $I/grip $I/near $I/logs /scratch/_swm_cache/datasets; [ -e /scratch/_swm_cache/datasets/cube_single_expert.h5 ] || ln -s /scratch/cube_single_expert.h5 /scratch/_swm_cache/datasets/
say() { echo "$(date -u +%H:%M) I23-rep $*"; }
mem() { sleep $((RANDOM % 20)); until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
w() { ls $O/$1/checkpoints/weights_epoch_*.pt 2>/dev/null | sort -V | tail -1; }
train() { local s=$1 n=$2 c t; shift 2; [ -f $I/logs/$n.ok ] && return 0; mem 6; t=$(date +%s)
  $PY -m jepa_research.sleep $O/$s sleep.mode=practice sleep.out_dir=$O loader.num_workers=3 "$@" > $I/logs/$n.log 2>&1; c=$?
  [ $c = 0 ] || { say "$n TRAINING FAILED rc $c: $(grep -E 'Error' $I/logs/$n.log | tail -1)"; return 1; }
  touch $I/logs/$n.ok; say "$n trained in $(( ($(date +%s)-t)/60 )) min: $(grep -E '^\[practice\] keeping' $I/logs/$n.log) $(grep -A20 'practice:' $O/$n/config.yaml | grep share: | tr -d ' ') $(grep source_run: $O/$n/config.yaml | tr -d ' ') last step $(tail -1 $O/$n/train.csv | cut -d, -f1)"; }
probe() { local n=$1 c; if [ ! -f $I/near/$n.json ]; then mem 6; $PY /scratch/near_probe.py $O/$n $I/near/$n.json > $I/logs/near-$n.log 2>&1; c=$?; say "$n near probe rc $c: $(grep '^\[near\]' $I/logs/near-$n.log | tail -1)"; fi
  if [ ! -f $I/grip/$n.json ]; then mem 6; $PY /scratch/gripper_probe_main.py $O/$n $I/grip/$n.json > $I/logs/grip-$n.log 2>&1; c=$?; say "$n gripper rc $c: $(grep 'close in place' $I/logs/grip-$n.log | head -1)"; fi; }
score() { local n=$1 c t; if [ ! -f $I/plan/$n.ok ]; then mem 9; t=$(date +%s); $PY scripts/diag/cost_weights_eval.py --policy $(w $n) --lo 144 --hi 168 --only-variants base --out $I/plan/$n > $I/logs/plan-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/plan/$n.ok; say "$n planned rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep 'running success' $I/logs/plan-$n.log | tail -1)"; fi
  if [ ! -f $I/eval/$n.ok ]; then mem 6; $PY scripts/eval_run.py --run $O/$n --out $I/eval --skip-planning --probe-readers linear > $I/logs/eval-$n.log 2>&1; c=$?; [ $c = 0 ] && touch $I/eval/$n.ok; say "$n drift rc $c: $(grep '\[eval\] drift' $I/logs/eval-$n.log | tail -1)"; fi; probe $n; }
for m in "$@"; do
  B=cube-sigreg-$m; F=$I/$m/record_p1.npz; until [ -n "$(w $B)" ]; do sleep 10; done
  probe $B &  # the starting model's own probes, beside the recording
  if [ ! -f $F ]; then mem 9; t=$(date +%s); $PY scripts/diag/reality_fitness.py record --policy $(w $B) --out $I/$m --practice-round 1 --practice-rows 1200 > $I/logs/rec-$m.log 2>&1; c=$?
    say "$m round 1 recorded rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $I/logs/rec-$m.log)"; [ $c = 0 ] || { say "$m FAILED at recording"; continue; }; fi
  wait; train $B $B-practice1 "sleep.practice.records=[$F]" sleep.practice.round=1 || continue
  step=$($PY -c "import json; print(json.load(open('$O/$B-practice1/practice.json'))['chosen_step'])")
  score $B-practice1 & ( train $B $B-practice10 sleep.practice.share=0 sleep.practice.stop_at=$step sleep.practice.round=10 && score $B-practice10 ) &
  wait; say "$m MODEL DONE"
done
say "ALL DONE"
