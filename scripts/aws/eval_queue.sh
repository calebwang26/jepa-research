#!/usr/bin/env bash
# Score every run as soon as it finishes, on one eval box (scripts/aws/eval.sh setup <box>).
#
#   scripts/aws/eval_queue.sh <box> <runs.txt> <outputs dir>
#
# A run is finished when <outputs dir>/<run>/DONE exists (the training watcher writes it).
# For each finished run not yet scored: upload config.yaml + the final weights file,
# run eval_run.py (and eval_videos.py for seed 0), pull the results, rebuild
# results/phase3/eval/summary.md, commit and push. Exits when every run is scored or failed.
# A failed run is logged (results/phase3/eval/.failed-<run>, logs/<run>.log) and skipped;
# delete its .failed- marker to retry it. Run detached so it survives a session restart:
#   nohup caffeinate -is scripts/aws/eval_queue.sh eval-dev results/phase3/eval/runs.txt <outputs> > queue.log 2>&1 &
set -uo pipefail
box=${1:?box}; runs=${2:?runs.txt}; src=${3:?outputs dir}
export AWS_PROFILE=${AWS_PROFILE:-jepa} AWS_REGION=${AWS_REGION:-us-west-2}
REPO=$(git rev-parse --show-toplevel); cd "$REPO"
PY="${PY:-$REPO/.venv/bin/python}"
K=(-i "$HOME/.ssh/jepa-research.pem" -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=15)
OUT=results/phase3/eval

ip=$(aws ec2 describe-instances --filters "Name=tag:Run,Values=$box" "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[0].PublicIpAddress' --output text | awk '{print $1}')
H=ubuntu@$ip
r() { local i; for i in 1 2 3; do ssh "${K[@]}" "$H" "$@" </dev/null && return 0; sleep 10; done; return 1; }
log() { echo "$(date -u +%H:%M:%S) $*"; }

score() {  # $1 = run name
  local run=$1 d="$src/$1" w
  w=$(ls "$d"/checkpoints/weights_epoch_*.pt 2>/dev/null | sort -t_ -k3 -n | tail -1)
  [ -n "$w" ] || { log "$run: DONE but no weights file"; return 1; }
  log "$run: uploading $(basename "$w")"
  r "rm -rf /scratch/outputs/$run && mkdir -p /scratch/outputs/$run/checkpoints /scratch/jobs" || return 1
  scp -q "${K[@]}" "$d/config.yaml" "$H:/scratch/outputs/$run/" && \
    scp -q "${K[@]}" "$d/checkpoints/config.json" "$w" "$H:/scratch/outputs/$run/checkpoints/" || return 1
  local video=""
  [[ $run == *-s0 ]] && video="&& .venv/bin/python scripts/eval_videos.py --run /scratch/outputs/$run"
  r "cd /scratch/repo && rm -f /scratch/jobs/$run.exit && (nohup bash -c 'unset LD_LIBRARY_PATH; .venv/bin/python scripts/eval_run.py --run /scratch/outputs/$run --skip-planning && .venv/bin/python scripts/eval_run.py --run /scratch/outputs/$run --skip-probes --skip-drift $video; echo \$? > /scratch/jobs/$run.exit' > /scratch/jobs/$run.log 2>&1 &)" || return 1
  log "$run: evaluating"
  until r "test -f /scratch/jobs/$run.exit"; do sleep 60; done
  local code; code=$(r "cat /scratch/jobs/$run.exit")
  mkdir -p "$OUT/logs"
  scp -q "${K[@]}" "$H:/scratch/jobs/$run.log" "$OUT/logs/$run.log"
  [ "$code" = 0 ] || { log "$run: FAILED (exit $code), see $OUT/logs/$run.log"; return 1; }
  r "tar -C /scratch/repo/$OUT -czf - --exclude=_weights --exclude='_work_*' $run videos" | tar -C "$OUT" -xzf -
  log "$run: $(grep '\[eval\] planning' "$OUT/logs/$run.log" | tail -1)"
}

publish() {
  "$PY" scripts/eval_summary.py "$OUT" > "$OUT/summary.md"
  git add "$OUT" && git commit -q -m "Eval results: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q
}

while true; do
  r "sudo shutdown -c 2>/dev/null; sudo shutdown -h +600" >/dev/null 2>&1  # keep the box alive while we work
  left=0
  for run in $(cat "$runs"); do
    [ -f "$OUT/$run/metrics.json" ] && continue
    [ -f "$OUT/.failed-$run" ] && continue
    left=$((left + 1))
    [ -f "$src/$run/DONE" ] || continue
    if score "$run"; then publish "$run"; else touch "$OUT/.failed-$run"; log "$run: skipped after failure, continuing"; fi
  done
  [ "$left" = 0 ] && { log "all runs scored (failed: $(ls "$OUT"/.failed-* 2>/dev/null | sed 's/.*failed-//' | tr '\n' ' '))"; exit 0; }
  sleep 300
done
