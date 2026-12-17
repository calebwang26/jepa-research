#!/usr/bin/env bash
# One background supervisor per run, independent of the terminal that starts it:
# launch (retrying until there is GPU capacity), then scripts/aws/watch.sh until DONE.
#   SNAPSHOT=snap-... scripts/aws/supervise.sh <run> [overrides...]
# With no overrides, arguments come from outputs/<run>/launch.env. Safe to run again after a
# laptop reboot: it picks the run up in whatever state it is. Log: outputs/<run>/supervise.log
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"; run=${1:?run}; shift
o=outputs/$run; mkdir -p "$o"
if [ "${_BG:-}" != 1 ]; then
  if [ -f "$o/supervise.pid" ] && kill -0 "$(cat "$o/supervise.pid")" 2>/dev/null; then echo "$run already supervised"; exit 0; fi
  keep=(); command -v caffeinate >/dev/null && keep=(caffeinate -i)
  _BG=1 nohup ${keep[@]+"${keep[@]}"} bash "$0" "$run" "$@" >>"$o/supervise.log" 2>&1 </dev/null &
  echo $! > "$o/supervise.pid"; echo "$run supervised (pid $!)"; exit 0
fi
export SNAPSHOT MAX_HOURS=${MAX_HOURS:-20} MARKET=${MARKET:-spot}
if [ $# -gt 0 ]; then
  for n in $(seq 1 60); do
    out=$(scripts/aws/train.sh launch "$run" "$@" 2>&1); echo "$out" | tail -2
    case $out in *"launched $run"*|*"already training"*) break ;; esac
    sleep 60
  done
fi
exec scripts/aws/watch.sh "$run"
