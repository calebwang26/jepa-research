#!/bin/bash
# sq_practice.sh <idm-ddrift-sN>: practice on a square-trained model, CLEAN frames throughout (its config's square is switched off here: the trainer would
# otherwise paint it on the expert clips). 1. probes of the unpractised model; 2. 1,200 practice rows with its own planner (round 1's start rows);
# 3. waits for /scratch/i23/form ("51 0.5" or "52 1.0", what I23b carries forward), then i23b_rep.sh: model, own control, every measurement.
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled; R=/scratch/repo-b; cd $R; export PYTHONPATH=$R/src; I=/scratch/i23; PY=.venv/bin/python; M=$1; B=cube-sigreg-$M; D=/scratch/outputs/$B
mkdir -p $I/{plan,eval,grip,near,logs,$M}; say() { echo "$(date -u +%H:%M) I23sq $*"; }; mem() { until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge $1 ]; do sleep 10; done; }
grep -A3 '^  distractor:' $D/config.yaml | grep -q 'mode: none' || { say "$M FAILED: the square is not switched off in config.yaml"; exit 1; }
( mem 6; [ -f $I/grip/$B.json ] || { $PY /scratch/gripper_probe_main.py $D $I/grip/$B.json > $I/logs/grip-$B.log 2>&1; c=$?; say "$M before practice, far probe rc $c: $(grep 'close in place' $I/logs/grip-$B.log | head -1 | cut -c1-230)"; }
  [ -f $I/near/$B.json ] || { $PY /scratch/near_probe.py $D $I/near/$B.json > $I/logs/near-$B.log 2>&1; c=$?; say "$M before practice, near probe rc $c: $(grep '^\[near\]' $I/logs/near-$B.log | cut -c1-300)"; } ) &
F=$I/$M/record_p1.npz; [ -f $F ] || { mem 10; t=$(date +%s); $PY scripts/diag/reality_fitness.py record --policy $D/checkpoints/weights_epoch_5.pt --out $I/$M --practice-round 1 --practice-rows 1200 > $I/logs/rec-$M.log 2>&1; c=$?
  say "$M recorded rc $c in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $I/logs/rec-$M.log | cut -c1-200)"; [ $c = 0 ] || exit 1; }
wait; say "$M ready for training"; until [ -s $I/form ]; do sleep 20; done; read r s < $I/form; bash /scratch/i23b_rep.sh $M $r $s
