"""Run HY-Motion-1.0-Lite (0.46B) text-to-motion on every prompt in a text file.

Same as run_hym.py (HY-Motion-1.0, 1.0B), with the Lite checkpoint and outputs/hyml as defaults.
See run_hym.py for the outputs, --save_latents and the reference-phase options.

Usage:
    python run_hyml.py --prompts prompts_motion.txt --out_dir outputs/hyml
    python run_hyml.py --prompts prompts_motion.txt --save_latents --num_frames 150
    python run_hyml.py --prompts prompts_motion.txt --ref_dir outputs/hyml/latents --out_dir outputs/hyml_ref_phase
"""

from run_hym import main

if __name__ == "__main__":
    main(default_model="HY-Motion-1.0-Lite", default_out_dir="outputs/hyml", description=__doc__)
