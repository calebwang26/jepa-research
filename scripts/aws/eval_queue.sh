#!/usr/bin/env bash
# Score every run as soon as it finishes, on one eval box, and survive spot reclaims.
#
#   scripts/aws/eval_queue.sh <box> <runs.txt> <outputs dir>
#
# A run is finished when <outputs dir>/<run>/DONE exists (the training watcher writes it).
# For each finished run not yet scored, in runs.txt order (so put the most wanted runs first):
# upload config.yaml + the final weights file, run eval_run.py (and eval_videos.py for seed 0),
# pull the results, rebuild results/phase3/eval/summary.md, commit and push. After each scored
# run the scan restarts from the top, so a high-priority run that finished meanwhile goes next.
#
# Reclaim safety (2026-12-18: a spot reclaim left the old queue polling a dead IP for an hour):
# - every pass looks the box up again by its Run tag; if there is none it launches one
#   (scripts/aws/eval.sh setup: spot first, on-demand fallback) and sets it up (data, code, swap);
# - a run whose box dies mid-scoring is not marked failed: it is rescored on the next box;
# - scores are committed and pushed as soon as each run is done.
# - a restarted queue adopts a run that is still scoring on the box instead of starting it again,
#   so the queue can be stopped and restarted at any time;
# - between runs, the box's code is brought up to the local HEAD (sync_code).
# Budget guards (env): BOX_STOP_AT=<epoch seconds> keeps one fixed auto-terminate time instead of resetting it to
# 10 h on every pass; NO_LAUNCH=1 never launches a box (a reclaimed one is only logged).
# Two boxes: start a second queue with another box name on the same runs.txt. Runs are claimed
# (CLAIMS dir, one folder per run holding the claimer's pid), so the two never score the same run,
# and git commits are serialised by a lock.
# A failed run is logged (results/phase3/eval/.failed-<run>, logs/<run>.log) and skipped;
# delete its .failed- marker to retry it. Run detached so it survives a session restart:
#   nohup caffeinate -is scripts/aws/eval_queue.sh eval-dev results/phase3/eval/runs.txt <outputs> > queue.log 2>&1 &
set -uo pipefail
box=${1:?box}; runs=${2:?runs.txt}; src=${3:?outputs dir}
export AWS_PROFILE=${AWS_PROFILE:-jepa} AWS_REGION=${AWS_REGION:-us-west-2}
REPO=$(git rev-parse --show-toplevel); cd "$REPO"
PY="${PY:-$REPO/.venv/bin/python}"
SNAPSHOT=${SNAPSHOT:-snap-0561d09909842cfe2}
CLAIMS=${CLAIMS:-$HOME/jepa-eval-logs/claims}; mkdir -p "$CLAIMS"
K=(-i "$HOME/.ssh/jepa-research.pem" -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=15)
OUT=results/phase3/eval
H=""; ip=""

log() { echo "$(date -u +%H:%M:%S) [$box] $*"; }
q() { ssh "${K[@]}" "$H" "$@" </dev/null; }   # one try: for yes/no questions, where "no" is not a failure
r() { local i; for i in 1 2 3; do ssh "${K[@]}" "$H" "$@" </dev/null && return 0; sleep 10; done; return 1; }
running_ip() {
  aws ec2 describe-instances --filters "Name=tag:Run,Values=$box" "Name=tag:Project,Values=jepa-research" \
    "Name=instance-state-name,Values=running" --query 'Reservations[].Instances[].PublicIpAddress' --output text | awk '{print $1}'
}
reachable() { r true; }   # SSH answers; without it nothing can be concluded about the box or a run
alive() { local now; now=$(running_ip); [ -n "$now" ] && [ "$now" = "$ip" ]; }

# disks a reclaimed box left behind: its root disk (DeleteOnTermination=false in train.sh) and a half-copied
# data volume, which setup would otherwise try to reuse from the wrong zone. Only runs when no box is up.
drop_old_disks() {
  local v
  for v in $(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$box" "Name=tag:Project,Values=jepa-research" \
      "Name=status,Values=available" --query 'Volumes[].VolumeId' --output text); do
    aws ec2 delete-volume --volume-id "$v" && log "deleted leftover disk $v"
  done
}

# a running, set-up box in $H, or return 1 (try again next pass)
ensure_box() {
  ip=$(running_ip)
  if [ -z "$ip" ] || [ "$ip" = None ]; then
    [ "${NO_LAUNCH:-0}" = 1 ] && { log "no running box and NO_LAUNCH=1: not launching"; return 1; }
    drop_old_disks
    log "no running box: launching (${LAUNCH_ORDER:-g5 spot, g6 spot, g5 on-demand})"
    local ok=0 m
    # LAUNCH_ORDER: "type market" pairs separated by commas; leave on-demand out to stay off that quota
    local order; order=$(echo "${LAUNCH_ORDER:-g5.xlarge spot,g6.xlarge spot,g5.xlarge ondemand}" | tr ',' '\n')
    while read -r m; do
      [ -n "$m" ] || continue
      set -- $m
      INSTANCE=$1 MARKET=$2 SNAPSHOT=$SNAPSHOT MAX_HOURS=14 scripts/aws/eval.sh setup "$box" >> "$HOME/jepa-eval-logs/setup-$box.log" 2>&1 </dev/null && { ok=1; break; }
    done <<< "$order"
    [ $ok = 1 ] || { log "launch failed, see ~/jepa-eval-logs/setup-$box.log"; return 1; }
    ip=$(running_ip); [ -n "$ip" ] && [ "$ip" != None ] || return 1
    H=ubuntu@$ip; r "touch /scratch/READY" || return 1
    log "box up at $ip"
  fi
  H=ubuntu@$ip
  reachable || { log "box is running at $ip but SSH does not answer: waiting, changing nothing"; return 1; }
  if ! r "test -f /scratch/READY"; then   # half set up (or set up by hand): setup continues where it stopped
    log "finishing setup on $ip"
    SNAPSHOT=$SNAPSHOT MAX_HOURS=14 scripts/aws/eval.sh setup "$box" >> "$HOME/jepa-eval-logs/setup-$box.log" 2>&1 && r "touch /scratch/READY" || return 1
  fi
  local mins=600; [ -n "${BOX_STOP_AT:-}" ] && mins=$(( (BOX_STOP_AT - $(date +%s)) / 60 )); [ "$mins" -lt 1 ] && mins=1
  # 16 GB RAM is not enough when planning overlaps another job: keep 24 GB swap on the NVMe
  r "swapon --show | grep -q swapfile || { sudo fallocate -l 24G /opt/dlami/nvme/swapfile && sudo chmod 600 /opt/dlami/nvme/swapfile && sudo mkswap /opt/dlami/nvme/swapfile >/dev/null && sudo swapon /opt/dlami/nvme/swapfile; }
     mkdir -p /scratch/jobs /scratch/repo/$OUT/videos; sudo shutdown -c 2>/dev/null; sudo shutdown -h +$mins" >/dev/null 2>&1
}

# the box runs exactly the local HEAD: when HEAD's eval code changed and no job is running, push it
# (git archive of src scripts configs; uv sync only if pyproject.toml / uv.lock changed)
sync_code() {
  local rev; rev=$(git rev-parse HEAD:src)-$(git rev-parse HEAD:scripts)-$(git rev-parse HEAD:configs)
  [ "$(r "cat /scratch/repo/.code_rev 2>/dev/null")" = "$rev" ] && return 0
  q "pgrep -f 'scripts/[e]val_' >/dev/null" && return 0   # a job is running: next time
  local deps; deps=$(git rev-parse HEAD:pyproject.toml)-$(git rev-parse HEAD:uv.lock 2>/dev/null)
  git archive --format=tar.gz HEAD src scripts configs pyproject.toml $(git ls-files uv.lock) | \
    ssh "${K[@]}" "$H" "tar -C /scratch/repo -xzf -" || return 1
  r "cd /scratch/repo && [ \"\$(cat .deps_rev 2>/dev/null)\" = $deps ] || { export PATH=\$HOME/.local/bin:\$PATH; UV_CACHE_DIR=/scratch/uvcache uv sync -q && echo $deps > .deps_rev; }; echo $rev > .code_rev" || return 1
  log "box code now at $(git rev-parse --short HEAD)"
}

claim() {   # atomic: mkdir succeeds for one claimer only; a claim whose pid is gone is stale
  local c="$CLAIMS/$1"
  if mkdir "$c" 2>/dev/null; then echo "$$ $box" > "$c/by"; return 0; fi
  kill -0 "$(awk '{print $1}' "$c/by" 2>/dev/null)" 2>/dev/null && return 1
  rm -rf "$c"; mkdir "$c" 2>/dev/null && echo "$$ $box" > "$c/by"
}
unclaim() { rm -rf "$CLAIMS/$1"; }

# 0 scored, 1 failed (mark it), 2 box lost (rescore later)
score() {
  local run=$1 d="$src/$1" w
  w=$(ls "$d"/checkpoints/weights_epoch_*.pt 2>/dev/null | sort -t_ -k3 -n | tail -1)
  [ -n "$w" ] || { log "$run: DONE but no weights file"; return 1; }
  if q "test -f /scratch/jobs/$run.log && ! test -f /scratch/jobs/$run.exit && pgrep -f '[o]utputs/$run( |\$)' >/dev/null"; then
    log "$run: already scoring on the box (queue restarted), waiting for it"
  elif q "[ \"\$(cat /scratch/jobs/$run.exit 2>/dev/null)\" = 0 ] && test -f /scratch/repo/$OUT/$run/metrics.json"; then
    log "$run: finished on the box while the connection was down, collecting it"  # to force a rescore, delete its .exit on the box
  else
  log "$run: uploading $(basename "$w")"
  { r "rm -rf /scratch/outputs/$run && mkdir -p /scratch/outputs/$run/checkpoints /scratch/jobs" && \
    scp -q "${K[@]}" "$d/config.yaml" "$H:/scratch/outputs/$run/" && \
    scp -q "${K[@]}" "$d/checkpoints/config.json" "$w" "$H:/scratch/outputs/$run/checkpoints/"; } || { alive && reachable && return 1; return 2; }
  local video=""
  [[ $run == *-s0 ]] && video="&& .venv/bin/python scripts/eval_videos.py --run /scratch/outputs/$run"
  r "cd /scratch/repo && rm -f /scratch/jobs/$run.exit && (nohup bash -c 'unset LD_LIBRARY_PATH; .venv/bin/python scripts/eval_run.py --run /scratch/outputs/$run --skip-planning && .venv/bin/python scripts/eval_run.py --run /scratch/outputs/$run --skip-probes --skip-drift $video; echo \$? > /scratch/jobs/$run.exit' > /scratch/jobs/$run.log 2>&1 &)" || { alive && reachable && return 1; return 2; }
  log "$run: evaluating"
  fi
  until r "test -f /scratch/jobs/$run.exit"; do alive || { log "$run: box lost mid-scoring"; return 2; }; sleep 60; done
  local code; code=$(r "cat /scratch/jobs/$run.exit") || return 2
  mkdir -p "$OUT/logs"
  scp -q "${K[@]}" "$H:/scratch/jobs/$run.log" "$OUT/logs/$run.log" || return 2
  [ "$code" = 0 ] || { log "$run: FAILED (exit $code), see $OUT/logs/$run.log"; return 1; }
  local tmp; tmp=$(mktemp -d)
  r "tar -C /scratch/repo/$OUT -czf - --exclude=_weights --exclude='_work_*' $run videos" > "$tmp/res.tgz" || { rm -rf "$tmp"; return 2; }
  tar -C "$OUT" -xzf "$tmp/res.tgz"; rm -rf "$tmp"
  [ -f "$OUT/$run/metrics.json" ] || { log "$run: no metrics.json came back"; return 1; }
  log "$run: $(grep '\[eval\] planning' "$OUT/logs/$run.log" | tail -1)"
}

publish() {   # serialised with the other queue: one git commit at a time
  local lock="$CLAIMS/.gitlock" i
  for i in $(seq 1 60); do
    mkdir "$lock" 2>/dev/null && { echo $$ > "$lock/pid"; break; }
    kill -0 "$(cat "$lock/pid" 2>/dev/null)" 2>/dev/null || rm -rf "$lock"; sleep 5
  done
  "$PY" scripts/eval_summary.py "$OUT" > "$OUT/summary.md"
  git add "$OUT" && git commit -q -m "Eval results: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  for i in 1 2 3; do git push -q && break; sleep 20; done
  rm -rf "$lock"
}

while true; do
  ensure_box || { log "no usable box yet, retrying in 5 min"; sleep 300; continue; }
  sync_code || log "code sync failed, scoring with the box's current code"
  left=0; did=0
  for run in $(grep -v '^#' "$runs"); do
    [ -f "$OUT/$run/metrics.json" ] && continue
    [ -f "$OUT/.failed-$run" ] && continue
    left=$((left + 1))
    [ -f "$src/$run/DONE" ] || continue
    claim "$run" || continue
    score "$run"; rc=$?
    case $rc in
      0) publish "$run"; did=1 ;;
      1) touch "$OUT/.failed-$run"; log "$run: skipped after failure, continuing" ;;
      2) log "$run: will rescore on the next box"; did=1 ;;
    esac
    unclaim "$run"
    [ $rc = 1 ] && continue
    break   # rescan from the top: priority order, and a lost box gets replaced first
  done
  [ "$left" = 0 ] && { log "all runs scored (failed: $(ls "$OUT"/.failed-* 2>/dev/null | sed 's/.*failed-//' | tr '\n' ' '))"; exit 0; }
  [ $did = 1 ] || sleep 300
done
