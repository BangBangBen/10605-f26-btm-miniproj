#!/usr/bin/env bash
# Full-budget run of the final recipe (about 1.7 A10G-hours), then dev score and bootstrap vs the generalist.
#     bash scripts/run_final_g5.sh 2>&1 | tee runs/final_g5.log
set -euo pipefail
mkdir -p runs
start=$(date +%s)
python3 src/distill/final_recipe.py --out runs/final
echo "recipe wall time: $(( $(date +%s) - start )) s (limit 7200 s)"
python3 code/create_submission.py runs/final | tail -4
python3 scripts/eval_windows.py runs/final
python3 scripts/bootstrap.py runs/m_generalist/windows_dev.npz runs/kd_a10/windows_dev.npz runs/final/windows_dev.npz | tee runs/final_bootstrap.txt
echo "done"
