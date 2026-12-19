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
export AWS_PROFILE=${AWS_PROFILE:-jepa} AWS_REGION=${AWS_REGION:-us-west-2}
REPO=$(git rev-parse --show-toplevel); T="$REPO/scripts/aws/train.sh"; INTERVAL=${INTERVAL:-600}
seen=' '   # runs this process has seen alive, so their local copy is fresh
while :; do
  open=0
  for run in "$@"; do
    o="$REPO/outputs/$run"; { [ -f "$o/DONE" ] || [ -f "$o/CRASHED" ]; } && continue
    s=$("$T" state "$run" 2>/dev/null | tail -1)
    case $s in
      running)  "$T" pull "$run" >/dev/null 2>&1; seen="$seen$run "; open=1; rm -f "$o/.setup_passes" ;;
      finished) "$T" finish "$run" >/dev/null 2>&1 && echo "$(date -u +%H:%M) $run DONE" ;;
      crashed)  "$T" pull "$run" >/dev/null 2>&1; touch "$o/CRASHED"; echo "$(date -u +%H:%M) $run CRASHED (box left up)" ;;
      setup)    open=1
        # A box that stays in setup with no launcher working on it is stuck (2026-12-18: a relaunch
        # idled 1h45 after a failed disk attach). After 3 passes, re-run launch: it continues setup.
        n=$(( $(cat "$o/.setup_passes" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$o/.setup_passes"
        if [ "$n" -ge 3 ] && ! pgrep -f "train.sh launch $run " >/dev/null; then
          echo "$(date -u +%H:%M) $run stuck in setup: re-running launch"; rm -f "$o/.setup_passes"
          ( set -a; . "$o/launch.env"; set +a; "$T" launch "$run" $ARGS ) >>"$o/launch.log" 2>&1
        fi ;;
      nobox)
        # Stale local copy + a leftover disk = we were not watching when the box died. The disk may
        # hold a finished run, so never retrain over it blindly.
        keep=$(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$run" Name=status,Values=available --query 'Volumes[0].VolumeId' --output text)
        r="$o/checkpoints/resume.pt"
        if [[ $seen != *" $run "* ]] && [ -n "$keep" ] && [ "$keep" != None ] && { [ ! -f "$r" ] || [ -n "$(find "$r" -mmin +45)" ]; }; then
          touch "$o/CRASHED"; echo "$(date -u +%H:%M) $run NEEDS RECOVERY from $keep"
        else
          echo "$(date -u +%H:%M) $run has no box: relaunching"; open=1
          # subshell exits before the next pass could start a second launch of the same run
          ( set -a; . "$o/launch.env"; set +a; "$T" launch "$run" $ARGS ) >>"$o/launch.log" 2>&1
        fi ;;
      *)  # no answer: the AWS call or the network failed (train.sh exits without printing). Unknown is
          # not settled: keep watching. (2026-12-19: a 15-minute outage ended every watcher this way.)
        open=1; echo "$(date -u +%H:%M) $run state unknown ('$s'): will retry" ;;
    esac
  done
  [ $open = 0 ] && break
  sleep "$INTERVAL"
done
echo "all runs settled: $(for r in "$@"; do [ -f "$REPO/outputs/$r/DONE" ] && printf '%s=done ' "$r" || printf '%s=crashed ' "$r"; done)"
