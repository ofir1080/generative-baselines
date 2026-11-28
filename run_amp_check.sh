#!/bin/bash
# Full-scale check of the start-amplitude explanation (see phase_amp_connection/why_amplitude_is_higher.md).
# Usage: bash run_amp_check.sh          (all runs, then the evaluation)
#        bash run_amp_check.sh quick    (only A at c=0.5 and the control B)
set -e
cd "$(dirname "$0")"
QUICK=${1:-}

run_a() {  # dose-response in the start amplitude c (prompt 10, seeds 52-55); c=1 exists as outputs/flux_ref_phase_sample10
  for c in "$@"; do
    python run_flux.py --prompt_index 10 --num_seeds 4 --start_amp "$c" --save_latents \
        --out_dir "outputs/flux_ref_phase_amp${c}_sample10"
  done
}

if [ "$QUICK" = "quick" ]; then
  run_a 0.5
else
  run_a 0.5 0.25 0.75 1.5 2.0
fi

# B. control: the same scaling on plain noise
python run_flux.py --prompt_index 10 --num_seeds 4 --no_phase --save_latents --out_dir outputs/flux_sample10
python run_flux.py --prompt_index 10 --num_seeds 4 --no_phase --start_amp 0.5 --save_latents --out_dir outputs/flux_amp0.5_sample10

# C. other prompts: c=0.5 on the first 30 prompts
if [ "$QUICK" != "quick" ]; then
  head -n 30 austhetic-4k-eval.txt > prompts30.txt
  python run_flux.py --prompts prompts30.txt --ref_dir outputs/flux --start_amp 0.5 --save_latents \
      --out_dir outputs/flux_ref_phase_amp0.5_first30
fi

# evaluation (CPU only)
E=phase_amp_connection/13_eval_runs.py
RUNS=""
for c in 0.25 0.5 0.75; do [ -d "outputs/flux_ref_phase_amp${c}_sample10/latents" ] && RUNS="$RUNS outputs/flux_ref_phase_amp${c}_sample10"; done
RUNS="$RUNS outputs/flux_ref_phase_sample10"
for c in 1.5 2.0; do [ -d "outputs/flux_ref_phase_amp${c}_sample10/latents" ] && RUNS="$RUNS outputs/flux_ref_phase_amp${c}_sample10"; done
echo; echo "=== A: dose-response (/vs = ratio to the c=1 run, same seeds) ==="
python $E --max_files 4 --natural outputs/flux_sample10_x0/latents/0000.pt --vs outputs/flux_ref_phase_sample10 $RUNS
echo; echo "=== B: plain noise scaled by 0.5 vs unscaled (same seeds) ==="
python $E --base_dir outputs/flux_sample10 outputs/flux_amp0.5_sample10
if [ "$QUICK" != "quick" ]; then
  echo; echo "=== C: 30 prompts, c=0.5 vs c=1 ==="
  python $E --max_files 30 --base_dir outputs/flux --vs outputs/flux_ref_phase outputs/flux_ref_phase outputs/flux_ref_phase_amp0.5_first30
fi
