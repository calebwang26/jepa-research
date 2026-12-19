#!/usr/bin/env bash
# Run one training job on an AWS GPU box (spot first, on-demand fallback).
#
#   scripts/aws/train.sh launch <run_name> [key=value overrides...]   start (or resume) a run
#   scripts/aws/train.sh status <run_name>                           tail its log
#   scripts/aws/train.sh pull   <run_name>                           copy outputs/<run_name> back here
#   scripts/aws/train.sh finish <run_name>                           pull, then terminate the box
#   scripts/aws/train.sh state  <run_name>                           nobox | setup | running | finished | crashed
# scripts/aws/watch.sh babysits several runs: periodic pull, finish, relaunch after a spot reclaim.
#
# Why each piece:
# - Data comes from an EBS snapshot of the rechunked Cube file (made with scripts/rechunk_h5.py; snapshot id in the README decision log),
#   copied once to the box's local NVMe, then the volume is deleted. Minutes, not the
#   ~1 h re-download + extract from Hugging Face.
# - Code is pushed as a tarball of the local git HEAD, so the box runs exactly what's merged.
# - Spot boxes can vanish with 2 min notice. `pull` copies checkpoints back; `launch` on an
#   existing run name pushes resume.pt back up, and the trainer resumes from it.
# - Outputs live on the NVMe, which dies with the box, so the box itself copies them every
#   5 min to its root EBS disk (/home/ubuntu/keep), which is NOT deleted with the box. If the
#   laptop is off (2026-12-17: a reboot lost 14 runs), attach that volume to any box to recover.
#   `finish` deletes the disk once everything is pulled; otherwise it costs ~$0.30/day.
# - Safety: Project tag, SSH key + security group locked to Caleb's IP, a shutdown timer
#   (MAX_HOURS) that terminates the box even if nobody calls `finish`.
#
# Env: AWS_PROFILE=jepa (default), SNAPSHOT (required for launch), INSTANCE (g5.xlarge),
#      MAX_HOURS (24), CONFIG (configs/cube.yaml), MARKET (spot|ondemand, default spot), AZ (one zone, e.g. us-west-2a; default any),
#      SETUP_ONLY=1 (box, data and code only, no training: used by scripts/aws/eval.sh),
#      SLEEP_SOURCE=<finished run> (I13 S5: run `python -m jepa_research.sleep` on that run instead of
#      training; <run_name> must be the name sleep.py gives its output, <source>-sleep or <source>-nap;
#      overrides go to sleep.py, e.g. sleep.mode=nap).
set -euo pipefail

export AWS_PROFILE=${AWS_PROFILE:-jepa} AWS_REGION=${AWS_REGION:-us-west-2}
KEY=~/.ssh/jepa-research.pem
SG=sg-043513f9c251be339
INSTANCE=${INSTANCE:-g5.xlarge}
MAX_HOURS=${MAX_HOURS:-24}
CONFIG=${CONFIG:-configs/cube.yaml}
MARKET=${MARKET:-spot}
SLEEP_SOURCE=${SLEEP_SOURCE:-}
REPO=$(git rev-parse --show-toplevel)
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30)

cmd=${1:?command}; run=${2:?run_name}; shift 2

box_id() {
  aws ec2 describe-instances --filters "Name=tag:Run,Values=$run" "Name=tag:Project,Values=jepa-research" \
    "Name=instance-state-name,Values=pending,running" --query 'Reservations[].Instances[0].InstanceId' --output text | awk '{print $1}'
}
box_ip() { aws ec2 describe-instances --instance-ids "$1" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }

pull() {
  local id ip; id=$(box_id); [ -n "$id" ] && [ "$id" != None ] || { echo "no box for $run"; return 1; }
  ip=$(box_ip "$id"); mkdir -p "$REPO/outputs/$run"
  rsync -az -e "${SSH[*]}" "ubuntu@$ip:/scratch/outputs/$run/" "$REPO/outputs/$run/"
  echo "pulled to outputs/$run"
}

case $cmd in
launch)
  : "${SNAPSHOT:?set SNAPSHOT=snap-... (the rechunked Cube data)}"
  mkdir -p "$REPO/outputs/$run"
  if [ -n "$SLEEP_SOURCE" ]; then
    case $run in "$SLEEP_SOURCE"-sleep*|"$SLEEP_SOURCE"-nap*) ;; *) echo "SLEEP_SOURCE=$SLEEP_SOURCE: run name must be $SLEEP_SOURCE-sleep or $SLEEP_SOURCE-nap, got $run"; exit 1 ;; esac
    [ -f "$REPO/outputs/$SLEEP_SOURCE/config.yaml" ] || { echo "no finished run at outputs/$SLEEP_SOURCE"; exit 1; }
  fi
  printf 'SNAPSHOT=%q\nINSTANCE=%q\nMAX_HOURS=%q\nCONFIG=%q\nMARKET=%q\nSLEEP_SOURCE=%q\nARGS=%q\n' "$SNAPSHOT" "$INSTANCE" "$MAX_HOURS" "$CONFIG" "$MARKET" "$SLEEP_SOURCE" "$*" > "$REPO/outputs/$run/launch.env"
  # every step below checks whether it is already done, so re-running `launch` on a
  # half-set-up box just continues
  id=$(box_id)
  if [ -z "$id" ] || [ "$id" = None ]; then
    AMI=$(aws ec2 describe-images --owners amazon --filters \
      "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch * (Ubuntu 22.04)*" "Name=state,Values=available" \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
    ud=$(mktemp); printf '#!/bin/bash\nshutdown -h +%d\n' $((MAX_HOURS * 60)) > "$ud"
    market=(); [ "$MARKET" = spot ] && market=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    id=""
    for try in 1 2 3 4 5 6; do
      for sn in $(aws ec2 describe-subnets --filters Name=default-for-az,Values=true ${AZ:+Name=availability-zone,Values=$AZ} --query 'Subnets[].SubnetId' --output text); do
        id=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE" --key-name jepa-research \
          --security-group-ids $SG --subnet-id "$sn" ${market[@]+"${market[@]}"} --instance-initiated-shutdown-behavior terminate \
          --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":120,"VolumeType":"gp3","DeleteOnTermination":false}}]' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=jepa-research},{Key=Run,Value=$run},{Key=Name,Value=jepa-$run}]" \
            "ResourceType=volume,Tags=[{Key=Project,Value=jepa-research},{Key=Run,Value=$run}]" \
          --user-data "file://$ud" --query 'Instances[0].InstanceId' --output text 2>/dev/null) && break 2
      done
      echo "no $INSTANCE $MARKET capacity, retry $try"; sleep 30
    done
    [ -n "$id" ] || { echo "gave up"; exit 1; }
  fi
  az=$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].Placement.AvailabilityZone' --output text)
  echo "box $id ($INSTANCE, $az)"
  aws ec2 wait instance-running --instance-ids "$id"
  ip=$(box_ip "$id")
  until "${SSH[@]}" ubuntu@"$ip" true </dev/null 2>/dev/null; do sleep 5; done

  # scratch disk: the box's local NVMe. The Deep Learning AMI formats and mounts it itself
  # at /opt/dlami/nvme shortly after boot (LVM), so wait for that and point /scratch at it.
  "${SSH[@]}" ubuntu@"$ip" 'for i in $(seq 1 36); do mountpoint -q /opt/dlami/nvme && break; sleep 5; done
    mountpoint -q /opt/dlami/nvme || { echo "no local NVMe mount"; exit 1; }
    sudo chown ubuntu:ubuntu /opt/dlami/nvme && sudo ln -sfnT /opt/dlami/nvme /scratch && echo "scratch ok"' </dev/null

  # data: copy the rechunked file from a volume made from the snapshot, then drop the volume
  if ! "${SSH[@]}" ubuntu@"$ip" 'test -f /scratch/DATA_OK' </dev/null; then
    # A data volume left behind by a reclaimed box in ANOTHER zone can never attach here (2026-12-18:
    # a relaunch sat in setup for 1h45 on InvalidVolume.ZoneMismatch). Drop those; reuse only one in this zone.
    for stale in $(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$run" "Name=snapshot-id,Values=$SNAPSHOT" Name=status,Values=available \
        --query "Volumes[?AvailabilityZone!='$az'].VolumeId" --output text); do
      aws ec2 delete-volume --volume-id "$stale" >/dev/null 2>&1 && echo "deleted data volume $stale (other zone)"
    done
    vol=$(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$run" "Name=snapshot-id,Values=$SNAPSHOT" "Name=availability-zone,Values=$az" --query 'Volumes[0].VolumeId' --output text)
    if [ -z "$vol" ] || [ "$vol" = None ]; then
      vol=$(aws ec2 create-volume --snapshot-id "$SNAPSHOT" --availability-zone "$az" --volume-type gp3 --iops 16000 --throughput 1000 \
        --tag-specifications "ResourceType=volume,Tags=[{Key=Project,Value=jepa-research},{Key=Run,Value=$run}]" --query VolumeId --output text)
      aws ec2 wait volume-available --volume-ids "$vol"
    fi
    [ "$(aws ec2 describe-volumes --volume-ids "$vol" --query 'Volumes[0].State' --output text)" = in-use ] || \
      aws ec2 attach-volume --volume-id "$vol" --instance-id "$id" --device /dev/sdg >/dev/null
    # Copy in 16 parallel byte ranges. A volume fresh from a snapshot fetches each block from S3 on first
    # read, so one sequential cp is latency-bound: 10-15 MB/s on 2026-12-18 (74 GB = 100 min). 16 readers
    # ran at 260-390 MB/s on the same volumes. Safe to re-run: the mount is reused and the copy restarts.
    "${SSH[@]}" ubuntu@"$ip" 'set -e
      if ! mountpoint -q /mnt/cubesnap; then
        for i in $(seq 1 30); do
          d=$(lsblk -dno NAME,MODEL | awk "/Elastic Block Store/{print \"/dev/\"\$1}" | while read x; do [ -z "$(lsblk -no MOUNTPOINT $x | tr -d "[:space:]")" ] && echo $x; done | head -1)
          [ -n "$d" ] && break; sleep 2
        done
        sudo mkdir -p /mnt/cubesnap && sudo mount -o ro $d /mnt/cubesnap
      fi
      src=/mnt/cubesnap/cube_single_expert.h5; dst=/scratch/cube_single_expert.h5
      pkill -x dd || true; pkill -x cp || true
      size=$(stat -c %s $src); n=16; bs=$((4*1024*1024)); chunk=$(( ((size / n) / bs + 1) * bs ))
      rm -f $dst $dst.part; truncate -s $size $dst.part; pids=""
      for i in $(seq 0 $((n-1))); do
        dd if=$src of=$dst.part bs=4M iflag=skip_bytes,count_bytes skip=$((i*chunk)) count=$chunk oflag=seek_bytes seek=$((i*chunk)) conv=notrunc status=none & pids="$pids $!"
      done
      for p in $pids; do wait $p; done
      [ "$(stat -c %s $dst.part)" = "$size" ] && mv $dst.part $dst
      sudo umount /mnt/cubesnap && touch /scratch/DATA_OK && echo "data ok"' </dev/null
    aws ec2 detach-volume --volume-id "$vol" >/dev/null && aws ec2 wait volume-available --volume-ids "$vol" && aws ec2 delete-volume --volume-id "$vol"
  fi
  if "${SSH[@]}" ubuntu@"$ip" 'kill -0 $(cat /scratch/train.pid 2>/dev/null) 2>/dev/null' </dev/null; then
    echo "$run is already training on $id"; exit 0
  fi

  # code: exactly the local HEAD, plus the le-wm submodule
  tmp=$(mktemp -d)
  (cd "$REPO" && git archive --format=tar.gz -o "$tmp/code.tgz" HEAD \
    && cd third_party/le-wm && git archive --format=tar.gz --prefix=third_party/le-wm/ -o "$tmp/lewm.tgz" HEAD)
  "${SSH[@]}" ubuntu@"$ip" 'mkdir -p /scratch/repo' </dev/null
  scp -i "$KEY" -o StrictHostKeyChecking=no -q "$tmp/code.tgz" "$tmp/lewm.tgz" ubuntu@"$ip":/scratch/
  if [ -f "$REPO/outputs/$run/checkpoints/resume.pt" ]; then   # resuming after an interruption
    "${SSH[@]}" ubuntu@"$ip" "mkdir -p /scratch/outputs/$run" </dev/null
    rsync -az -e "${SSH[*]}" "$REPO/outputs/$run/" "ubuntu@$ip:/scratch/outputs/$run/"
    echo "pushed resume.pt"
  fi
  # what the box runs: training, or (SLEEP_SOURCE set) the sleep phase on a finished run
  pycmd="-m jepa_research.train $CONFIG run_name=$run output_dir=/scratch/outputs data.dataset.name=/scratch/cube_single_expert.h5 $*"
  if [ -n "$SLEEP_SOURCE" ]; then
    src="$REPO/outputs/$SLEEP_SOURCE"
    w=$(ls "$src"/checkpoints/weights_epoch_*.pt 2>/dev/null | awk -F'weights_epoch_' '{print $NF+0, $0}' | sort -n | tail -1 | cut -d' ' -f2-)
    [ -n "$w" ] || { echo "outputs/$SLEEP_SOURCE has no weights_epoch_*.pt"; exit 1; }
    "${SSH[@]}" ubuntu@"$ip" "mkdir -p /scratch/outputs/$SLEEP_SOURCE/checkpoints" </dev/null
    rsync -az -e "${SSH[*]}" "$src/config.yaml" "ubuntu@$ip:/scratch/outputs/$SLEEP_SOURCE/"
    rsync -az -e "${SSH[*]}" "$src/checkpoints/config.json" "$w" "ubuntu@$ip:/scratch/outputs/$SLEEP_SOURCE/checkpoints/"
    echo "pushed sleep source $SLEEP_SOURCE ($(basename "$w"))"
    pycmd="-m jepa_research.sleep /scratch/outputs/$SLEEP_SOURCE sleep.out_dir=/scratch/outputs data.dataset.name=/scratch/cube_single_expert.h5 $*"
  fi
  "${SSH[@]}" ubuntu@"$ip" "set -e; cd /scratch/repo && tar xzf ../code.tgz && tar xzf ../lewm.tgz
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=\$HOME/.local/bin:\$PATH
    UV_CACHE_DIR=/scratch/uvcache uv sync -q
    [ \"${SETUP_ONLY:-0}\" = 1 ] && { echo setup-only; exit 0; }
    # LD_LIBRARY_PATH unset: the AMI's own CUDA libs otherwise shadow torch's bundled cuDNN (load failure).
    # not via uv run: on a spot reclaim the shutdown sends SIGTERM to every process, the trainer
    # finishes its step, writes resume.pt and exits 143 (= resume me). Exit code lands in train.exit.
    rm -f /scratch/train.exit
    nohup bash -c 'cd /scratch/repo && unset LD_LIBRARY_PATH && .venv/bin/python $pycmd; echo \$? > /scratch/train.exit' > /scratch/train.log 2>&1 &
    echo \$! > /scratch/train.pid
    nohup bash -c 'mkdir -p /home/ubuntu/keep; while :; do s=0; [ -f /scratch/train.exit ] && s=1; rsync -a /scratch/outputs /scratch/train.log /home/ubuntu/keep/; [ \$s = 1 ] && cp /scratch/train.exit /home/ubuntu/keep/ && sync && break; sync; sleep 300; done' > /scratch/keep.log 2>&1 &
    echo started" </dev/null
  [ "${SETUP_ONLY:-0}" = 1 ] && { echo "box ready (no training): $id ($ip)"; exit 0; }
  echo "launched $run on $id ($ip). status: scripts/aws/train.sh status $run"
  ;;
status)
  id=$(box_id); [ -n "$id" ] && [ "$id" != None ] || { echo "no box for $run"; exit 1; }
  "${SSH[@]}" ubuntu@"$(box_ip "$id")" 'tail -5 /scratch/train.log; if kill -0 $(cat /scratch/train.pid) 2>/dev/null; then echo RUNNING; else echo STOPPED; fi; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader' </dev/null
  ;;
pull) pull ;;
state)   # one word: nobox | setup | running | finished | crashed
  id=$(box_id); [ -n "$id" ] && [ "$id" != None ] || { echo nobox; exit 0; }
  "${SSH[@]}" ubuntu@"$(box_ip "$id")" 'if [ ! -f /scratch/train.pid ]; then echo setup
    elif kill -0 $(cat /scratch/train.pid) 2>/dev/null; then echo running
    elif [ "$(cat /scratch/train.exit 2>/dev/null)" = 0 ]; then echo finished
    else echo crashed; fi' </dev/null 2>/dev/null || echo setup
  ;;
finish)
  pull; id=$(box_id); touch "$REPO/outputs/$run/DONE"
  # I19 consolidate: the slow-average models live in outputs/<run>/derived/<run>-cons*; copy each next to
  # its source (where the eval queue looks) and mark it DONE after the source (= consolidate.py export)
  for d in "$REPO/outputs/$run/derived/$run"-*/; do
    [ -d "$d" ] || continue; n=$(basename "$d")
    mkdir -p "$REPO/outputs/$n" && cp -R "$d". "$REPO/outputs/$n/" && touch "$REPO/outputs/$n/DONE" && echo "derived $n DONE"
  done
  aws ec2 terminate-instances --instance-ids "$id" >/dev/null; echo "terminated $id"
  aws ec2 wait instance-terminated --instance-ids "$id"
  for v in $(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$run" "Name=tag:Project,Values=jepa-research" Name=status,Values=available --query 'Volumes[].VolumeId' --output text); do
    aws ec2 delete-volume --volume-id "$v"; echo "deleted $v"   # results are pulled; disks of reclaimed boxes go too
  done
  ;;
*) echo "unknown command $cmd"; exit 1 ;;
esac
