#!/usr/bin/env bash
# Throughput benchmark for the full distillation run (about 10 A10G-minutes). Run from the repo root:
#     bash scripts/run_distill_bench.sh 2>&1 | tee runs/distill_bench.log
# Compares fp32 teachers / bf16 teachers / bf16 teachers + torch.compile, 40 steps each, alpha = 1.
set -uo pipefail
mkdir -p runs
for cfg in "fp32|" "bf16|--teacher-bf16" "bf16c|--teacher-bf16 --compile"; do
  name=${cfg%%|*}; flags=${cfg#*|}
  echo "=== bench $name ($flags)"
  python3 src/distill/distill.py --out runs/bench_$name --alpha 1.0 --steps 40 --eval-every 1000 \
      --eval-windows 2 --final-eval-windows 2 $flags 2>&1 | grep -E "^step (10|20|30|40)/|Error|error" || echo "FAILED: $name"
  rm -f runs/bench_$name/model.bin
done
echo "done. Send back runs/distill_bench.log"
