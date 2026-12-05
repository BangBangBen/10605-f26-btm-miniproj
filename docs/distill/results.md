# Method 3: multi-teacher distillation (function-space merging)

Code: `src/distill/distill.py` (training), `src/distill/final_recipe.py` (final recipe),
`scripts/run_distill_pilots.sh`, `scripts/run_distill_bench.sh`, `scripts/run_final_g5.sh`.
Raw logs: `runs/g5_distill/` (pilots) and `runs/g5_final/` (full run). All runs used one A10G
(g5.xlarge) on 2026-12-05.

**Bottom line: distilling each domain's expert into the generalist gives dev 3.0264.** That is 0.129 below the
generalist and recovers 34% of the generalist-to-oracle gap (3.156 → 2.78). The full recipe takes 1.62 h,
within the 2 h limit. Weight-space merging recovered 0.2% of the gap ([../task_vector/results.md](../task_vector/results.md)).

## 1. Method

The weight-space merges failed because the experts are not linearly mode-connected. This method merges them
in function space instead. The student starts from the generalist and trains on `pool_train`, which excludes
poolval, the last 2M tokens of each pool. Each micro-batch is drawn from one domain, and that domain's
expert is the teacher:

    loss = (1 - α) · CE(student, next token) + α · T² · KL(p_teacher(·/T) ‖ p_student(·/T)),   T = 1

- α = 0 is the control: plain continued training on the same tokens, with no experts.
- Domains are balanced: 2 of the 8 micro-batches in each step come from each domain.
- The model is the same GPT-2 small (124M total, 123.5M active parameters), it is causal, and it is saved
  in the released muP format.
- Teacher forward passes are included in the compute numbers below.
- Throughput is 20.3k tokens/s with teachers, compared with 36.9k tokens/s for CE alone.
- Peak GPU memory is 18.1 GB.

## 2. Results on dev

Δ is the difference from the generalist, from a paired bootstrap over dev windows (10,000 resamples,
stratified by domain). Negative means better. "Gap rec." is the fraction of the generalist-to-oracle gap
recovered: (3.1555 − x) / (3.1555 − 2.78). "PPL" is perplexity, exp(mean loss).

| Run | Steps (tokens) | Train A10G-h | math | code | medicine | history | **dev mean** | PPL | Δ vs generalist [95% CI] | Gap rec. |
|---|---|---|---|---|---|---|---|---|---|---|
| generalist | – | 0 | 3.1415 | 3.1689 | 2.7868 | 3.5248 | 3.1555 | 23.47 | – | 0% |
| best weight merge (TA) | – | 0 | 3.1384 | 3.1682 | 2.7894 | 3.5233 | 3.1548 | 23.45 | −0.0007 [−0.0008, −0.0006] | 0.2% |
| CE only, α = 0 (control) | 300 (19.7M) | 0.148 | 3.0992 | 3.1326 | 2.8290 | 3.5388 | 3.1499 | 23.34 | −0.0056 [−0.0069, −0.0042] | 1.5% |
| KD α = 0.5 | 300 (19.7M) | 0.268 | 3.0605 | 3.0907 | 2.8035 | 3.4951 | 3.1124 | 22.48 | −0.0430 [−0.0447, −0.0414] | 11.5% |
| KD α = 0.5, lr 1e-4 | 300 (19.7M) | 0.268 | 3.0776 | 3.1083 | 2.7868 | 3.4954 | 3.1170 | 22.58 | −0.0385 [−0.0395, −0.0374] | 10.3% |
| KD α = 1.0 | 300 (19.7M) | 0.268 | 3.0450 | 3.0732 | 2.7962 | 3.4775 | 3.0980 | 22.15 | −0.0575 [−0.0596, −0.0556] | 15.3% |
| **KD α = 1.0, final recipe** | **1,800 (118M)** | **1.610** | **2.9459** | **2.9746** | **2.7746** | **3.4104** | **3.0264** | **20.62** | **−0.1291 [−0.1329, −0.1255]** | **34.4%** |

The final recipe used warmup 100 (30 in the pilots) and lr 3e-4 decaying linearly to 0. Its wall time from
start to finish was 5,835 s, against a limit of 7,200 s.

## 3. Findings

1. **The experts, not the extra data, account for the gain.** On the same 19.7M tokens, CE alone improves on
   the generalist by 0.006, while distilling from the experts improves it by 0.058, about 10 times as much.
   With CE alone, medicine gets *worse* (+0.042). Plain continued training at this learning rate first pushes
   the model away from its good general solution (the poolval loss rises at step 50), and 300 steps are not
   enough to recover.
2. **Pure distillation (α = 1) is best.** The expert's full next-token distribution carries far more signal
   per token than the one-hot target. Adding CE (α = 0.5) only dilutes it.
3. **lr 3e-4 beats 1e-4** (3.1124 vs 3.1170 at α = 0.5), even though 3e-4 causes the early loss bump.
4. **More compute keeps helping.** The poolval curve (16 windows/domain) of the final run falls steadily:
   3.129 at step 0 (a small bump to 3.142 at step 100), then 3.093 at step 500, 3.058 at step 1000 and
   3.017 at step 1700. It drops about 0.005 per 100 steps right up to the end, so the 2 h budget is the
   binding constraint.
5. **Domains benefit unevenly.** Compared with the generalist, the final model improves math and code by about
   0.195, history by 0.114, and medicine by only 0.012. Yet on poolval the medicine expert is 0.20 better
   than the generalist on its own domain, and the history expert is 0.41 better. Medicine and history are where
   the most headroom is left.
6. **torch.compile and bf16 teachers did not pay off.** bf16 teacher weights gave 20.38k vs 20.32k tokens/s.
   Compile gave about 21.8k tokens/s once warm (+7%), but took about 60 s to compile and adds a reproducibility
   risk, so the final recipe uses neither. The bottleneck is the fp32 softmax and KL over the 50,257-token
   vocabulary, not the matrix multiplications.

## 4. Loss vs training compute (poolval mean, 16 windows/domain)

| A10G-h | 0 | 0.09 | 0.18 | 0.27 | 0.36 | 0.45 | 0.54 | 0.63 | 0.72 | 0.81 | 0.90 | 0.98 | 1.07 | 1.16 | 1.25 | 1.34 | 1.43 | 1.52 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final KD α = 1 | 3.129 | 3.142 | 3.137 | 3.118 | 3.107 | 3.093 | 3.084 | 3.077 | 3.070 | 3.063 | 3.058 | 3.047 | 3.043 | 3.037 | 3.031 | 3.027 | 3.022 | 3.017 |

The per-step points of the pilots are in `runs/g5_distill/*/curve.jsonl` (the `a10g_hours` field) and can go
in the same plot.

## 5. Limitations and next steps

- **One seed per configuration.** Run-to-run noise is about 0.001 (README), far smaller than every gap
  reported here.
- **Hyperparameters were chosen on short runs.** α, lr and T were chosen at 300 steps and then scaled to
  1,800, so the long run may want different values. T was never varied.
- **The student cannot exceed its teachers.** The teachers' own losses bound it from below (the oracle,
  2.78 on dev), and a single 124M dense model has to hold all four experts.
- Possible improvements, roughly in order of expected value:
  1. **A faster KL.** For example, a chunked or fused log-softmax, or a cheaper bf16 path. Every 10% of speed
     buys about 12M more tokens within the budget.
  2. **Domain weights.** Sample medicine and history more often, since that is where the headroom is.
  3. **Temperature and a CE term late in training.**
  4. **Distillation into the BTX/MoE student** (teammate's branch `moe`). It has more capacity, so it can
     absorb more of the experts.
- The report also needs a same-budget CE-only control (the dashed line in the loss-vs-compute plot). It is
  not yet run and costs about 1.6 A10G-h.
