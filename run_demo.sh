#!/usr/bin/env bash
# SPARC infinite roaming demo. Every flag is forwarded to inference_roaming.py, e.g.
#
#   bash run_demo.sh \
#       --data_dir data/demo \
#       --scene_dir beautiful-ancient-chinese-architecture \
#       --max_chunk -1 \
#       --checkpoint_dir models_weight \
#       --output_dir outputs/demo/ \
#       --gpu_ids 0 1 2 3 4 5 6 7 \
#       --guidance_scale 5.0 \
#       --shift 5.0 \
#       --num_inference_steps 50 \
#       --use_dmd
#
# --use_dmd samples with the 4-step DMD student (no CFG; --guidance_scale / --num_inference_steps are ignored), without it
# the 50-step model with CFG. Pass --scene_dir "*" (quoted) to run every scene under --data_dir. Results land in
# {output_dir}/{scene}/; rerunning the same command resumes from the last finished chunk (--overwrite regenerates),
# --save_vis also saves the diagnostics (condition meshes, warp correspondences, DA3 point clouds).

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export TOKENIZERS_PARALLELISM=false

python -u inference_roaming.py "$@"
