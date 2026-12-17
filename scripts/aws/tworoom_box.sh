#!/usr/bin/env bash
# Runs ON a GPU box (detached): download + rechunk Two-Room, train sigreg+idm with evo measuring
# only, then the slot census. Everything that matters is copied to ~/keep (EBS, outlives the box).
set -euxo pipefail
run=tworoom-sigreg-idm-evo-s0; cd /scratch/repo; unset LD_LIBRARY_PATH
mkdir -p /scratch/tw ~/keep
[ -f /scratch/tw/tworoom.tar.zst ] || { curl -fsSL -o /scratch/tw/part https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/main/tworoom.tar.zst && mv /scratch/tw/part /scratch/tw/tworoom.tar.zst; }
command -v zstd >/dev/null || sudo apt-get install -y -q zstd
tar -I zstd -xf /scratch/tw/tworoom.tar.zst -C /scratch/tw
src=$(find /scratch/tw -name '*.h5' ! -name tworoom_f1.h5 | head -1)
.venv/bin/python scripts/rechunk_h5.py "$src" /scratch/tw/tworoom_f1.h5
.venv/bin/python -m jepa_research.train configs/tworoom.yaml aux_loss=idm evo.enabled=true evo.max_resets=0 trainer.epochs=2 seed=0 \
  run_name=$run output_dir=/scratch/outputs data.dataset.name=/scratch/tw/tworoom_f1.h5
.venv/bin/python scripts/slot_census.py /scratch/outputs/$run | tee /scratch/outputs/$run/census.txt
cp -r /scratch/outputs/$run ~/keep/; sync; echo ALL_DONE
