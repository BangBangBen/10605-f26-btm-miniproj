#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
TRAIN_SCRIPT="src/moe/train_btx.py"
SUBMISSION_SCRIPT="code/create_submission.py"
BOOTSTRAP_SCRIPT="scripts/bootstrap_eval.py"

# Common training defaults (overridable via environment variables; aligned with train_btx.py)
BATCH_SIZE="${BATCH_SIZE:-32}"
MICRO_BATCH="${MICRO_BATCH:-4}"
LR="${LR:-3e-4}"
ROUTER_LR_MULT="${ROUTER_LR_MULT:-2.0}"
WARMUP="${WARMUP:-50}"
Z_COEF="${Z_COEF:-1e-3}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LOG_EVERY="${LOG_EVERY:-25}"
SAVE_EVERY="${SAVE_EVERY:-250}"
FORCE="${FORCE:-0}"
SEED="${SEED:-0}"

banner() {
  printf '\n====================================================================\n'
  printf '  %s\n' "$1"
  printf '====================================================================\n'
}

usage() {
  cat <<'EOF'
Usage: scripts/run_moe_experiments.sh <stage>

Stages:
  m0          20-step smoke test + create_submission.py verification
              (parameters <= 300M, active <= 150M, causal: yes)
  m1          500-step Top-1 BTX baseline (avg shared init, aux=0.01, per-expert ln2)
              + create_submission.py
  m2_w1       Wave 1 ablations (500 steps each): m2_init + m2_top2
  m2_init     Shared-init ablation (500 steps each): avg (reuses m1_st) vs generalist
              + create_submission.py
  m2_router   Router stability ablations (500 steps each):
              router-warmup=100, aux=0.0, aux=0.05, shared-ln2
              + create_submission.py
  m2_top2     Routing capacity ablation (500 steps): top-2 on layers 8,9,10,11
              + create_submission.py (verify active <= 150M)
  m2_w3       Wave 3 ablations (500 steps each): top2_last5 (7,8,9,10,11) +
              peak LR sweep (1.5e-4, 6e-4) on top2_last4 + create_submission.py
  m3          Final full-budget runs (seed 0 and seed 1) + create_submission.py
              + paired bootstrap_eval.py
  help        Show this message

Environment overrides (optional):
  PYTHON, BATCH_SIZE, MICRO_BATCH, LR, ROUTER_LR_MULT, WARMUP, Z_COEF,
  EVAL_EVERY, LOG_EVERY, SEED
  SAVE_EVERY      (default: 250; checkpoint interval in steps, 0 disables; m0 uses 0)
  FORCE           (default: 0; when 0, skip completed runs & auto-resume checkpoints;
                   when 1, force re-running training and submission)
  M3_STEPS        (default: 1800)
  M3_SHARED_INIT  (default: avg)
  M3_EXTRA_ARGS   (default: empty, e.g. "--router-warmup-steps 100 --top2-layers 8,9,10,11")
  M3_BASELINE_DIR (default: runs/moe_m1_st; compared via bootstrap_eval.py if present)
EOF
}

is_run_complete() {
  local out_dir="$1"
  [[ "$FORCE" != "1" ]] \
    && [[ -f "${out_dir}/model.pt" ]] \
    && [[ -f "${out_dir}/model_def.py" ]] \
    && [[ -f "${out_dir}/submission.log" ]] \
    && grep -q '"valid": true' "${out_dir}/submission.log"
}

run_train() {
  local out_dir="$1"
  shift

  if is_run_complete "$out_dir"; then
    echo "Skipping training: ${out_dir} already completed (set FORCE=1 to re-run)"
    return 0
  fi

  if [[ "$FORCE" != "1" && -f "${out_dir}/model.pt" && -f "${out_dir}/model_def.py" && ! -f "${out_dir}/checkpoint_latest.pt" ]]; then
    echo "Skipping training: ${out_dir} already finished training (model.pt present, no pending checkpoint); proceeding to submission"
    return 0
  fi

  local -a resume_args=()
  if [[ "$FORCE" == "1" ]]; then
    # Clear stale completion/checkpoint artifacts so an interrupted FORCE=1 re-run can resume cleanly.
    rm -f "${out_dir}/submission.log" "${out_dir}/checkpoint_latest.pt"
    banner "Training (forced fresh run): ${out_dir}"
  elif [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    banner "Resuming training from checkpoint: ${out_dir}"
    resume_args+=(--resume)
  else
    banner "Training: ${out_dir}"
  fi

  "$PYTHON" "$TRAIN_SCRIPT" \
    --out "$out_dir" \
    --batch-size "$BATCH_SIZE" \
    --micro-batch "$MICRO_BATCH" \
    --lr "$LR" \
    --router-lr-mult "$ROUTER_LR_MULT" \
    --z-coef "$Z_COEF" \
    --save-every "$SAVE_EVERY" \
    ${resume_args[@]+"${resume_args[@]}"} \
    "$@"
}

run_submit() {
  local out_dir="$1"
  if is_run_complete "$out_dir"; then
    echo "Skipping submission: ${out_dir} already completed (set FORCE=1 to re-run)"
    return 0
  fi
  banner "Evaluating submission: ${out_dir}"
  "$PYTHON" "$SUBMISSION_SCRIPT" "$out_dir"
}

stage_m0() {
  banner "Stage M0: 20-step smoke test"
  run_train runs/moe_m0_smoke \
    --steps 20 \
    --warmup 5 \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --eval-every 20 \
    --log-every 5 \
    --save-every 0 \
    --seed "$SEED"
  run_submit runs/moe_m0_smoke
}

stage_m1() {
  banner "Stage M1: 500-step Top-1 BTX baseline"
  run_train runs/moe_m1_base \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m1_base
}

stage_m2_init() {
  banner "Stage M2 (init): Shared-init ablation (avg vs generalist)"

  if is_run_complete "runs/moe_m1_st"; then
    echo "Skipping avg init run: reusing completed M1-ST baseline at runs/moe_m1_st"
  else
    run_train runs/moe_m2_init_avg \
      --steps 500 \
      --warmup "$WARMUP" \
      --router-warmup-steps 0 \
      --aux-coef 0.01 \
      --shared-init avg \
      --per-expert-ln2 \
      --eval-every "$EVAL_EVERY" \
      --log-every "$LOG_EVERY" \
      --seed "$SEED"
    run_submit runs/moe_m2_init_avg
  fi

  run_train runs/moe_m2_init_gen \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init generalist \
    --per-expert-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_init_gen
}

stage_m2_router() {
  banner "Stage M2 (router): Router stability ablations"

  run_train runs/moe_m2_rw100 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 100 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_rw100

  run_train runs/moe_m2_aux0 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.0 \
    --shared-init avg \
    --per-expert-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_aux0

  run_train runs/moe_m2_aux005 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.05 \
    --shared-init avg \
    --per-expert-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_aux005

  run_train runs/moe_m2_shared_ln2 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --shared-ln2 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_shared_ln2
}

stage_m2_top2() {
  banner "Stage M2 (top2): Top-2 routing on last 4 layers (8,9,10,11)"
  run_train runs/moe_m2_top2_last4 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --top2-layers 8,9,10,11 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_top2_last4
}

stage_m2_w1() {
  stage_m2_init
  stage_m2_top2
}

stage_m2_w3() {
  banner "Stage M2 (W3): 5-layer Top-2 & Peak LR sweep on Top-2"

  run_train runs/moe_m2_top2_last5 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --top2-layers 7,8,9,10,11 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_top2_last5

  LR=1.5e-4 run_train runs/moe_m2_top2_lr15e4 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --top2-layers 8,9,10,11 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_top2_lr15e4

  LR=6e-4 run_train runs/moe_m2_top2_lr6e4 \
    --steps 500 \
    --warmup "$WARMUP" \
    --router-warmup-steps 0 \
    --aux-coef 0.01 \
    --shared-init avg \
    --per-expert-ln2 \
    --top2-layers 8,9,10,11 \
    --eval-every "$EVAL_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED"
  run_submit runs/moe_m2_top2_lr6e4
}

stage_m3() {
  local m3_steps="${M3_STEPS:-2200}"
  local m3_shared_init="${M3_SHARED_INIT:-avg}"
  local m3_baseline="${M3_BASELINE_DIR:-runs/moe_m1_st}"
  local -a extra_args=()

  if [[ -n "${M3_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "$M3_EXTRA_ARGS"
  fi

  banner "Stage M3: Final full-budget runs (${m3_steps} steps, shared-init=${m3_shared_init})"

  for s in 0 1; do
    local out_dir="runs/moe_m3_final_s${s}"
    # Note: per-expert ln_2 is the default in train_btx.py; pass --shared-ln2 via M3_EXTRA_ARGS if needed
    run_train "$out_dir" \
      --steps "$m3_steps" \
      --warmup "$WARMUP" \
      --aux-coef 0.01 \
      --shared-init "$m3_shared_init" \
      --eval-every "$EVAL_EVERY" \
      --log-every "$LOG_EVERY" \
      --seed "$s" \
      ${extra_args[@]+"${extra_args[@]}"}
    run_submit "$out_dir"
  done

  banner "Stage M3: Paired bootstrap evaluation (seed 0 vs seed 1)"
  "$PYTHON" "$BOOTSTRAP_SCRIPT" \
    runs/moe_m3_final_s0 \
    runs/moe_m3_final_s1 \
    --out-json runs/moe_m3_s0_vs_s1_bootstrap.json

  if [[ -f "${m3_baseline}/model_def.py" ]]; then
    banner "Stage M3: Paired bootstrap evaluation (${m3_baseline} vs runs/moe_m3_final_s0)"
    "$PYTHON" "$BOOTSTRAP_SCRIPT" \
      "$m3_baseline" \
      runs/moe_m3_final_s0 \
      --out-json runs/moe_m3_vs_baseline_bootstrap.json
  fi
}

STAGE="${1:-help}"

case "$STAGE" in
  m0)        stage_m0 ;;
  m1)        stage_m1 ;;
  m2_w1)     stage_m2_w1 ;;
  m2_init)   stage_m2_init ;;
  m2_router) stage_m2_router ;;
  m2_top2)   stage_m2_top2 ;;
  m2_w3)     stage_m2_w3 ;;
  m3)        stage_m3 ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Error: unknown stage '${STAGE}'" >&2
    echo >&2
    usage >&2
    exit 1
    ;;
esac
