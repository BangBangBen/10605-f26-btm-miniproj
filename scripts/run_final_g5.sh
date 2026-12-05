#!/usr/bin/env bash
# Full-budget run of the final recipe (about 1.8 A10G-hours), then dev score and bootstrap vs the generalist.
#     bash scripts/run_final_g5.sh runs/final2 2>&1 | tee runs/final2_g5.log
set -euo pipefail
mkdir -p runs
OUT=${1:-runs/final2}
start=$(date +%s)
python3 src/distill/final_recipe.py --out $OUT
echo "recipe wall time: $(( $(date +%s) - start )) s (limit 7200 s)"
python3 code/create_submission.py $OUT | tail -4
python3 scripts/eval_windows.py $OUT
python3 scripts/bootstrap.py runs/m_generalist/windows_dev.npz runs/final/windows_dev.npz $OUT/windows_dev.npz | tee $OUT/bootstrap.txt
echo "done"
