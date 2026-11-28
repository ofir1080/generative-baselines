#!/bin/bash
# DDIM check of the start-amplitude explanation on MDM (x0 prediction, cosine schedule, 50 DDIM steps, eta=0).
# CPU is enough (about 4 minutes for everything). Run from ~/generative_baselines with the mdm2 conda env active:
#   bash run_mdm_amp_check.sh            # then the evaluation prints at the end
# Outputs go to outputs/mdm_amp_check/ (about 2 GB of trajectories; delete when done).
set -e
cd "$(dirname "$0")"
OUT=outputs/mdm_amp_check
mkdir -p $OUT
head -n 40 bones_seed-100.txt > $OUT/prompts40.txt
DEV=${DEV:-cpu}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
for c in 1.0 0.5 0.25 0.75 1.5 2.0; do   # phase from outputs/mdm, start amplitude c
  python run_mdm.py --device $DEV --prompts $OUT/prompts40.txt --ref_dir outputs/mdm --start_amp $c \
      --save_latents --out_dir $OUT/ref_amp$c > $OUT/ref_amp$c.log 2>&1 &
done
for c in 1.0 0.5; do                      # controls: plain noise, start amplitude c
  python run_mdm.py --device $DEV --prompts $OUT/prompts40.txt --start_amp $c \
      --save_latents --out_dir $OUT/noise_amp$c > $OUT/noise_amp$c.log 2>&1 &
done
wait
python phase_amp_connection/14_mdm_ddim_eval.py $OUT 40
