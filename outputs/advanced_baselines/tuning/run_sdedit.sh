#!/bin/bash
# Classic SDEdit baseline for FLUX.1 on the eval pairs (30), same seeds as run_eval.sh, so every image has a
# same-seed prompt-only and inject partner in eval/flux1. GPU $1. Waits for ~40 GB free (the GPUs are shared).
set -u
cd /home/ofir_abramovich/generative_baselines
T=outputs/advanced_baselines/tuning
export CUDA_VISIBLE_DEVICES=$1
while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 40000 ]; do sleep 60; done
python advanced_baselines/run_flux.py --pairs $(cat $T/pairs_eval.txt | tr '\n' ' ') --seed 1000 --skip_existing \
  --sdedit ${2:-0.5 0.6 0.7 0.8 0.85 0.9 0.93 0.95} --out_dir $T/eval/flux1 2>&1 | grep -i "traceback\|error"
echo "SDEDIT $1 DONE"
