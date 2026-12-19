#!/bin/bash
# dev_rec2.sh <log> <run> [run ...]: the 394 dev rows for practised models and their controls, one after the other, after dev_rec.sh if that is running here. Rule: pass_mark.py --dev
unset LD_LIBRARY_PATH; export WANDB_MODE=disabled PYTHONPATH=/scratch/repo-dev/src; cd /scratch/repo-dev; L=$1; shift
while pgrep -f "^bash /scratch/dev_rec.sh" > /dev/null; do sleep 15; done
for r in "$@"; do W=/scratch/outputs/cube-sigreg-$r/checkpoints/weights_epoch_1.pt; O=/scratch/i22/$r; mkdir -p $O; [ -f $O/ok ] && continue
  until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge 10 ]; do sleep 20; done; t=$(date +%s)
  .venv/bin/python scripts/diag/reality_fitness.py record --policy $W --out $O > $O/rec.log 2>&1; c=$?; [ $c = 0 ] && touch $O/ok; echo "$(date -u +%H:%M) I23-dev2 $r rc $c$([ $c = 0 ] || echo " FAILED $(grep Error $O/rec.log | tail -1 | cut -c1-200)") in $(( ($(date +%s)-t)/60 )) min: $(grep '^\[record\] wrote' $O/rec.log | cut -c1-200)" >> $L; done
echo "$(date -u +%H:%M) I23-dev2 ALL DONE" >> $L
