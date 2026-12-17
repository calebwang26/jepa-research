#!/usr/bin/env bash
# Babysit training runs: every INTERVAL seconds, for each run named on the command line,
#   - box alive, training running  -> pull outputs (so a spot reclaim loses <= INTERVAL of work)
#   - box alive, training finished -> pull, terminate the box
#   - box alive, training crashed  -> pull, report, leave the box up for inspection (timer still ends it)
#   - no box, run not finished     -> relaunch (spot was reclaimed); the trainer resumes from resume.pt
# Launch arguments are read from outputs/<run>/launch.env, written by `train.sh launch`.
# Exits when every run is finished or crashed.
#   scripts/aws/watch.sh cube-sigreg-none-s0 cube-sigreg-idm-s0 ...
set -uo pipefail
REPO=$(git rev-parse --show-toplevel); T="$REPO/scripts/aws/train.sh"; INTERVAL=${INTERVAL:-600}
while :; do
  open=0
  for run in "$@"; do
    o="$REPO/outputs/$run"; { [ -f "$o/DONE" ] || [ -f "$o/CRASHED" ]; } && continue
    s=$("$T" state "$run" 2>/dev/null | tail -1)
    case $s in
      running)  "$T" pull "$run" >/dev/null 2>&1; open=1 ;;
      finished) "$T" finish "$run" >/dev/null 2>&1 && echo "$(date -u +%H:%M) $run DONE" ;;
      crashed)  "$T" pull "$run" >/dev/null 2>&1; touch "$o/CRASHED"; echo "$(date -u +%H:%M) $run CRASHED (box left up)" ;;
      setup)    open=1 ;;
      nobox)    if true; then echo "$(date -u +%H:%M) $run has no box: relaunching"; ( set -a; . "$REPO/outputs/$run/launch.env"; set +a; "$T" launch "$run" $ARGS >>"$REPO/outputs/$run/launch.log" 2>&1 ) & open=1; fi ;;
    esac
  done
  [ $open = 0 ] && break
  sleep "$INTERVAL"
done
echo "all runs settled: $(for r in "$@"; do [ -f "$REPO/outputs/$r/DONE" ] && printf '%s=done ' "$r" || printf '%s=crashed ' "$r"; done)"
