# Methods 1 & 2: Task Arithmetic, TIES, DARE

Code: `src/merging/merge.py` (merge math), `src/merging/search.py` (search on poolval),
`src/merging/build.py` (one merge -> submission dir), `scripts/diagnose.py`, `scripts/eval_windows.py`,
`scripts/bootstrap.py`, shared evaluation in `src/common/evalkit.py`. One-shot run: `scripts/run_merge_g5.sh`.

## Merge

    tau_i = theta_expert_i - theta_ref                 ref  in {seed, generalist}
    theta = theta_base + lam * combine(w_i * sparsify(tau_i))   base in {seed, generalist}

- `ta`: combine = sum. base=seed, lam=0.25 is the uniform average baseline (3.516 on dev).
- `ties`: per-tensor trim to the top `density` fraction by magnitude, elect sign by the sum, disjoint mean.
- DARE (`dare_p`): random drop with rescale 1/(1-p), before TA or TIES (seeded, deterministic).
- `kind_scale` per tensor kind (emb/attn/mlp/norm, 0 = keep base), `include_generalist` adds tau_g as a 5th vector,
  `ties_scope=matrices` applies TIES only to matrices.

## Validation split

All tuning uses **poolval** = the last 2,000,000 tokens of each `pool/<domain>.bin` (`evalkit.POOL_VAL_TOKENS`).
**Every training method must train only on `evalkit.pool_train(domain)`** (the rest) so poolval stays clean.
dev/ is only used to score a few finished candidates (create_submission.py, eval_windows.py, bootstrap.py).

## Search stages (search.py)

| stage  | grid | evals |
|---|---|---|
| ref    | 6 provided models | 6 |
| ta     | (base, ref) in {(seed,seed), (gen,seed), (gen,gen)} x lam in 10 values | 30 |
| ties   | (base, ref) x density {0.1,0.2,0.4,0.7,1} x lam {0.4..1.5} | 90 |
| dare   | best (base, ref) x p {0.5,0.7,0.9} x (TA 6 lams + TIES 6 lams) | 36 |
| refine | coordinate descent on 4 expert weights and lam, <= 2 rounds | <= 40 |
| ablate | best merge without emb / norm / attn / mlp task vectors, +generalist, TIES on matrices only | 5-6 |

64 windows/domain (524k tokens) per evaluation. Results are appended to `results.jsonl` and the run resumes.

## Final recipe

Paste the chosen config into `FINAL_CONFIG` in `build.py` and run it with no `--config`. It only reads
models/ and takes well under a minute; no training, 0 A10G-hours beyond loading.
Note: the search scores fp32 merged weights; `build.py` writes bf16 (like the released checkpoints), so the
dev score can differ in the 4th decimal.
