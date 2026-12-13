#!/bin/bash
# FLUX.1-dev classic SDEdit (noised reference, --sdedit S) on the 200 A4K pairs, same prompts / references / seeds
# (7000 + pair id) as run_flux1_fair.sh (inject S=0.9) and full/flux1_po (prompt only). Output: full/flux1_sdedit/sdedit_s<S>/.
# Usage: run_sdedit_flux1.sh <gpu> <first half a|b>   Waits for ~40 GB free on the (shared) GPU; does the other half after.
set -u
cd /home/ofir_abramovich/generative_baselines
A=outputs/advanced_baselines/illustrations/a4k_models; D=data_release/images
export CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
other=$([ "$2" = a ] && echo b || echo a)
for half in $2 $other; do
  for try in 1 2 3 4 5 6; do
    while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 40000 ]; do sleep 60; done
    python advanced_baselines/run_flux.py --prompts $D/prompts.txt --ref_dir $D/originals --pairs $(cat $A/pairs_all_$half.txt) \
      --seed 7000 --skip_existing --sdedit 0.9 0.95 --out_dir $A/full/flux1_sdedit >> $A/full_flux1_sdedit_$half.log 2>&1
    n=$(ls $A/full/flux1_sdedit/sdedit_s0.9/*.png $A/full/flux1_sdedit/sdedit_s0.95/*.png 2>/dev/null | wc -l)
    [ "$n" -ge 400 ] && break
    # done with this half if all its images exist
    python - <<P
import os, sys
t = open("$A/pairs_all_$half.txt").read().split()
for s in ("0.9", "0.95"):
    d = "$A/full/flux1_sdedit/sdedit_s" + s
    have = set(os.listdir(d)) if os.path.isdir(d) else set()
    if any(not any(f.startswith("p%04d_r%04d_" % tuple(map(int, x.split(":")))) for f in have) for x in t):
        sys.exit(1)
P
    [ $? -eq 0 ] && break; sleep 60
  done
done
echo "$(date +%H:%M) gpu$1 flux1 sdedit done"
