#!/usr/bin/env bash
# Final recipe: BTX sparse MoE student (4 expert FFNs per layer, top-1 router) trained by multi-teacher
# knowledge distillation from the four domain experts (forward KL at tau 1; each sequence's teacher is
# its own domain's expert).
#
# From the provided files (models/, pool/, dev/) to the output directory, in one script.
# Reference run (g5.xlarge, NVIDIA A10G, torch 2.10.0+cu128, seed 0):
#   training 5960 s, whole recipe 5982 s = 1.66 h (limit 2 h)
#   295,325,952 parameters, about 131.2M active per token, causal yes
#   dev  math 2.8164 | code 2.8566 | medicine 2.7188 | history 3.3089 | mean 2.9252
#
# Usage, from the repo root or anywhere: bash scripts/final_recipe.sh [output directory, default runs/final]
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-runs/final}"
export PYTORCH_ALLOC_CONF=expandable_segments:True  # avoids CUDA memory fragmentation (OOM) with the teachers

T0=$(date +%s)
python3 src/moe/train_btx.py --out "$OUT" --steps 1600 --eval-every 200 --log-every 50 --save-every 0 \
    --kd-alpha 1 --kd-tau 1 --seed 0
T1=$(date +%s)
echo "RECIPE_WALLCLOCK $((T1 - T0)) s"

# Check the solution (parameters, causality, active parameters), score it on dev, write submission.log.
python3 code/create_submission.py "$OUT"
