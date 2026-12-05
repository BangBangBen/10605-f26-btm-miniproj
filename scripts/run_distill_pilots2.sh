#!/usr/bin/env bash
# Round 2 of distillation pilots (about 1.1 A10G-hours). Run from the repo root:
#     bash scripts/run_distill_pilots2.sh 2>&1 | tee runs/distill_pilots2.log
# 1. Re-measure every provided model per domain on a larger poolval sample (512 windows/domain) and on dev, to
#    check whether 64 contiguous poolval windows are representative.
# 2. Pilots, all alpha = 1, 300 steps, fused loss, exact domain proportions:
#    kd2_w1111 (speed + equivalence with kd_a10), and three domain mixes.
set -euo pipefail
mkdir -p runs
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU'"

[ -f runs/diagnose_pv512/diagnose.json ] || python3 scripts/diagnose.py --out runs/diagnose_pv512 --windows 512 --skip-interp
[ -f runs/diagnose_dev/diagnose.json ]   || python3 scripts/diagnose.py --out runs/diagnose_dev --split dev --windows 1000 --skip-interp

pilot () {  # name, domain weights math,code,medicine,history
  local name=$1 w=$2
  if [ -f runs/$name/model.bin ]; then echo "skip $name"; return; fi
  python3 src/distill/distill.py --out runs/$name --alpha 1.0 --steps 300 --loss-impl fused --schedule deficit \
      --domain-weights $w --final-eval-windows 256
  python3 code/create_submission.py runs/$name | tail -3
  python3 scripts/eval_windows.py runs/$name
}

pilot kd2_w1111   1,1,1,1
pilot kd2_w05111  0.5,1,1,1
pilot kd2_w11515  1,1,1.5,1.5
pilot kd2_w05125  0.5,1.25,1,1.25

python3 scripts/bootstrap.py runs/kd_a10/windows_dev.npz runs/kd2_*/windows_dev.npz | tee runs/distill_pilots2_bootstrap.txt
grep -h "tok/s" runs/kd2_*/train.log | grep "step 300" || true
echo "done"
