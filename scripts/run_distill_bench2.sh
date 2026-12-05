#!/usr/bin/env bash
# Throughput check for the fused loss with a larger micro-batch (about 6 A10G-minutes). Run from the repo root:
#     bash scripts/run_distill_bench2.sh 2>&1 | tee runs/distill_bench2.log
# The fused loss cut peak memory from 18.1 GB to 11.9 GB, so micro-batch 8 (4 accumulation steps) may now fit
# and run faster. Same global batch (32 sequences), alpha = 1, 40 steps each.
set -uo pipefail
mkdir -p runs
for mb in 4 8; do
  echo "=== bench fused micro-batch $mb"
  python3 src/distill/distill.py --out runs/bench2_mb$mb --alpha 1.0 --steps 40 --eval-every 1000 \
      --eval-windows 2 --final-eval-windows 2 --loss-impl fused --schedule deficit --micro-batch $mb \
      2>&1 | grep -E "^step (10|20|30|40)/|Error|error" || echo "FAILED: micro-batch $mb"
  rm -f runs/bench2_mb$mb/model.bin
done
echo "done. Send back runs/distill_bench2.log"
