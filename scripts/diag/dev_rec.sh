#!/bin/bash
# on eval-e, after the mechanism controls are measured: the 394 I22 dev rows (format 2, true labels) for five models, one after the other
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled PYTHONPATH=/scratch/repo-dev/src; cd /scratch/repo-dev; L=/scratch/dev_rec.log
until grep -q "idm-dflicker-s0 ALL DONE" /scratch/square_jobs.log && grep -q "idm-dfixed-s0 ALL DONE" /scratch/square_jobs.log; do sleep 60; done
for r in idm-s0 idm-ddrift-s1 idm-s1 idm-ddrift-s2 idm-s2; do n=cube-sigreg-$r; W=/scratch/outputs/$n/checkpoints/weights_epoch_5.pt; [ -f $W ] || W=/scratch/onenote-src/$n/checkpoints/weights_epoch_5.pt; O=/scratch/i22/$r; mkdir -p $O
  [ -f $O/ok ] && continue; until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge 10 ]; do sleep 20; done
  .venv/bin/python scripts/diag/reality_fitness.py record --policy $W --out $O > $O/rec.log 2>&1; c=$?; [ $c = 0 ] && touch $O/ok; echo "$(date -u +%H:%M) I23-dev $r rc $c$([ $c = 0 ] || echo " FAILED"): $(grep '^\[record\] wrote' $O/rec.log | cut -c1-200)" >> $L; done
echo "$(date -u +%H:%M) I23-dev ALL DONE" >> $L
