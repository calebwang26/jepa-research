#!/usr/bin/env bash
# Evaluate runs on an AWS GPU box (scripts/eval_run.py). Same box, data and code setup as
# training (scripts/aws/train.sh with SETUP_ONLY=1), so the box reads the same rechunked file.
#
#   scripts/aws/eval.sh setup  <box>                     box + data + code (local git HEAD), no training
#   scripts/aws/eval.sh push   <box> <local run folder>  copy a run's config.yaml + checkpoints up
#   scripts/aws/eval.sh start  <box> <eval_run args...>  run eval_run.py in the background (log: /scratch/eval.log)
#   scripts/aws/eval.sh status <box>                     tail the log
#   scripts/aws/eval.sh pull   <box>                     copy results/phase3/eval/ back here
#   scripts/aws/eval.sh finish <box>                     pull, then terminate the box
#
# Paths on the box: data /scratch/cube_single_expert.h5, pushed runs /scratch/outputs/<run>.
# Example:
#   SNAPSHOT=snap-0561d09909842cfe2 scripts/aws/eval.sh setup eval-a
#   scripts/aws/eval.sh push eval-a outputs/cube-sigreg-none-s0
#   scripts/aws/eval.sh start eval-a --run /scratch/outputs/cube-sigreg-none-s0
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-jepa} AWS_REGION=${AWS_REGION:-us-west-2}
KEY=~/.ssh/jepa-research.pem
REPO=$(git rev-parse --show-toplevel)
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30)
cmd=${1:?command}; box=${2:?box name}; shift 2

ip() {
  local id; id=$(aws ec2 describe-instances --filters "Name=tag:Run,Values=$box" "Name=tag:Project,Values=jepa-research" \
    "Name=instance-state-name,Values=running" --query 'Reservations[].Instances[0].InstanceId' --output text | awk '{print $1}')
  [ -n "$id" ] && [ "$id" != None ] || { echo "no box $box" >&2; exit 1; }
  aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}

case $cmd in
setup) SETUP_ONLY=1 MAX_HOURS=${MAX_HOURS:-4} "$REPO/scripts/aws/train.sh" launch "$box" ;;
push)
  src=${1:?local run folder}; name=$(basename "$src"); host=ubuntu@$(ip)
  "${SSH[@]}" "$host" "mkdir -p /scratch/outputs/$name/checkpoints" </dev/null
  tar -C "$src" -czf - config.yaml checkpoints | "${SSH[@]}" "$host" "tar -C /scratch/outputs/$name -xzf -"
  echo "pushed $name"
  ;;
start)
  host=ubuntu@$(ip); args=$(printf '%q ' "$@")
  "${SSH[@]}" "$host" "cd /scratch/repo && rm -f /scratch/eval.exit && nohup bash -c 'unset LD_LIBRARY_PATH; .venv/bin/python scripts/eval_run.py $args; echo \$? > /scratch/eval.exit' >> /scratch/eval.log 2>&1 &
    echo started" </dev/null
  ;;
status) "${SSH[@]}" ubuntu@"$(ip)" 'tail -8 /scratch/eval.log; cat /scratch/eval.exit 2>/dev/null || echo RUNNING' </dev/null ;;
pull)
  mkdir -p "$REPO/results/phase3/eval"
  "${SSH[@]}" ubuntu@"$(ip)" 'tar -C /scratch/repo/results/phase3/eval -czf - --exclude=_weights .' </dev/null | tar -C "$REPO/results/phase3/eval" -xzf -
  "${SSH[@]}" ubuntu@"$(ip)" 'cat /scratch/eval.log' </dev/null > "$REPO/results/phase3/eval/$box.log"
  echo "pulled to results/phase3/eval/"
  ;;
finish)
  "$0" pull "$box"
  id=$(aws ec2 describe-instances --filters "Name=tag:Run,Values=$box" "Name=tag:Project,Values=jepa-research" \
    "Name=instance-state-name,Values=pending,running" --query 'Reservations[].Instances[0].InstanceId' --output text | awk '{print $1}')
  aws ec2 terminate-instances --instance-ids "$id" >/dev/null && echo "terminated $id"
  ;;
*) echo "unknown command $cmd"; exit 1 ;;
esac
