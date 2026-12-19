#!/bin/bash
# on the box: square_job.sh <run without cube-sigreg-> [matched]. Every fixed measurement for a model trained with a square, except the
# clean planning score (the queue does that): clean-frame probes and drift, notes on the same 10,250 frames, colour swap, dreams, and with
# "matched" the 200 rows with a square in view. Lines go to /scratch/square_jobs.log. Finished steps are skipped on a rerun.
unset LD_LIBRARY_PATH; r=$1; O=/scratch/outputs; n=cube-sigreg-$r; S=$O/$n; cd /scratch/repo; J=/scratch/square/$r; mkdir -p $J /scratch/cleanread
SQ=$O/cube-sigreg-idm-ddrift-s0/config.yaml; H5=/scratch/cube_single_expert.h5; PY=.venv/bin/python
step() { local k=$1; shift; [ -f $J/$k.ok ] && return; until [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -ge 8 ]; do sleep 15; done
  "$@" > $J/$k.log 2>&1; local c=$?; [ $c = 0 ] && touch $J/$k.ok; echo "$(date -u +%H:%M) I23-square $r $k rc $c$([ $c = 0 ] || echo " FAILED $(grep -E Error $J/$k.log | tail -1)")" >> /scratch/square_jobs.log; }
[ -f $S/checkpoints/weights_epoch_5.pt ] || { echo "$r: no final weights"; exit 1; }
D=/scratch/clean-src/$n; mkdir -p $D/checkpoints; cp $S/checkpoints/config.json $D/checkpoints/; ln -sf $S/checkpoints/weights_epoch_5.pt $D/checkpoints/
sed -E '/^  distractor:/,/mode:/s/mode: (drift|fixed|flicker)/mode: none/' $S/config.yaml > $D/config.yaml
[ "$(diff $S/config.yaml $D/config.yaml | grep -c '^>')" = 1 ] || { echo "$r: the clean config differs in more than the square's mode"; exit 1; }
step cleanread $PY scripts/eval_run.py --run $D --out /scratch/cleanread --skip-planning
step notes $PY scripts/diag/ddrift_notes.py encode --runs $S --square-from $SQ --h5 $H5 --out $J/notes --stride 5
step swap $PY scripts/diag/ddrift_swap.py --runs $S --square-from $SQ --h5 $H5 --out $J/swap.json
# dream_offset needs code that only main has (precision.py): repo-n = origin/main
step dream bash -c "cd /scratch/repo-n && PYTHONPATH=src $PY /scratch/dream_offset_n.py dream --runs $S --h5 $H5 --out $J/dream"
[ "$2" = matched ] && step matched $PY scripts/diag/ddrift_matched_square.py --run $S --square-from $SQ --h5 $H5 --cache-dir /scratch/_swm_cache --out /scratch/matched-$r
echo "$(date -u +%H:%M) I23-square $r ALL DONE" >> /scratch/square_jobs.log
