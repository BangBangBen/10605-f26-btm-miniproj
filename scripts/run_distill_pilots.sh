#!/usr/bin/env bash
# Distillation pilots on a g5.xlarge (about 1 A10G-hour). Run from the repo root, in tmux:
#     tmux new -s kd
#     bash scripts/run_distill_pilots.sh 2>&1 | tee runs/distill_pilots.log
# Each pilot: 300 steps x 32 x 2,048 = 19.7M tokens from the generalist. A finished pilot is skipped on re-run.
set -euo pipefail
mkdir -p runs
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU'"
[ -f models/seed.bin ] || python3 code/download_data.py

pilot () {  # name, then distill.py arguments
  local name=$1; shift
  if [ -f runs/$name/model.bin ]; then echo "skip $name"; return; fi
  python3 src/distill/distill.py --out runs/$name --steps 300 "$@"
  python3 code/create_submission.py runs/$name | tail -3
  python3 scripts/eval_windows.py runs/$name
}

pilot kd_ce        --alpha 0.0                 # control: CE only, same tokens
pilot kd_a05       --alpha 0.5                 # CE + KL from the domain's expert
pilot kd_a10       --alpha 1.0                 # KL only
pilot kd_a05_lr1e4 --alpha 0.5 --lr 1e-4       # learning-rate sensitivity

# baseline for the bootstrap (the generalist, as in run_merge_g5.sh)
if [ ! -f runs/m_generalist/windows_dev.npz ]; then
  python3 src/merging/build.py --out runs/m_generalist --config '{"base": "generalist", "lam": 0.0}'
  python3 scripts/eval_windows.py runs/m_generalist
fi
python3 scripts/bootstrap.py runs/m_generalist/windows_dev.npz runs/kd_*/windows_dev.npz | tee runs/distill_bootstrap.txt
grep -h "tok/s" runs/kd_*/train.log | tail -4
echo "done. Send back runs/distill_pilots.log, runs/distill_bootstrap.txt, runs/kd_*/{train.log,curve.jsonl,submission.log}"
