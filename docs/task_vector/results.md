# Methods 1 & 2 results: Task Arithmetic, TIES, DARE

Run on one A10G (g5.xlarge) with `scripts/run_merge_g5.sh`, 2026-12-05. Raw files are in `runs/g5_merge/`
(`diagnose.txt`, `summary.txt`, `results.jsonl`, `best*.json`, `merge_bootstrap.txt`, `merge_g5.log`).
Method details and the search grid are in [merging.md](merging.md).

**Bottom line: training-free weight merging does not beat the generalist.** The best merge is the generalist
plus about 1% of the experts' task vectors, and it improves dev loss by only 0.0007.

## 1. Dev results

Tuning was done on poolval (the last 2M tokens of each pool file, 64 windows per domain). Dev was used only to
score the final candidates. Differences are against the generalist, using a paired bootstrap over dev windows
(10,000 resamples, stratified by domain). Negative means better than the generalist.

| Method | Best config (chosen on poolval) | math | code | medicine | history | **dev mean** | Δ vs generalist [95% CI] |
|---|---|---|---|---|---|---|---|
| Generalist (baseline) | – | 3.1415 | 3.1689 | 2.7868 | 3.5248 | **3.1555** | – |
| Uniform average (baseline) | TA, base = seed, λ = 0.25 | 3.3127 | 3.4552 | 3.3928 | 3.9025 | 3.5158 | +0.360 [+0.356, +0.365] |
| **Task Arithmetic** | base = ref = generalist, λ = 0.0625, w = (0.14, 0.14, 0.14, 0.19), norms not merged | 3.1384 | 3.1682 | 2.7894 | 3.5233 | **3.1548** | **−0.0007 [−0.0008, −0.0006]** |
| TIES | base = ref = generalist, λ = 0.4, density k = 1 | 3.2191 | 3.3057 | 3.0706 | 3.7038 | 3.3248 | +0.169 [+0.167, +0.171] |
| DARE + TA | base = ref = generalist, λ = 0.2, p = 0.5 | 3.3917 | 3.5111 | 3.3950 | 3.9589 | 3.5642 | +0.409 [+0.405, +0.412] |

Our two baseline scores match the README (3.156 and 3.516), which confirms the evaluation pipeline.

All merges have 124M parameters, the same number of active parameters, and use 0 training A10G-hours. The whole
search (207 merges × about 5 s each) plus diagnostics took about 0.4 A10G-hours. Building one merge takes under
a minute.

## 2. Diagnostics: why merging fails

### 2.1 Loss table on poolval

| model | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| seed | 3.4730 | 3.5547 | 3.1022 | 3.8614 | 3.4979 |
| generalist | 3.1801 | 3.2242 | 2.8105 | 3.5402 | 3.1888 |
| expert_math | **3.1574** | 3.3144 | 3.4552 | 3.9940 | 3.4803 |
| expert_code | 3.4907 | **2.7558** | 3.8838 | 4.3448 | 3.6188 |
| expert_medicine | 3.4212 | 3.8746 | **2.6127** | 3.9038 | 3.4531 |
| expert_history | 3.2819 | 3.8043 | 3.3393 | **3.1334** | 3.3897 |
| oracle (each domain scored by its own expert) | | | | | 2.9149 |

Poolval is harder than dev (oracle 2.915 vs 2.78), so we compare methods by their differences, not by absolute
values. The math expert is barely better than the generalist on its own domain (3.157 vs 3.180), so most of
the oracle gap comes from code, medicine and history.

### 2.2 Task vectors (τ = model − seed)

- **Large.** ‖τ‖ / ‖seed‖ is 0.47–0.52 for the experts and 0.41 for the generalist. Embeddings move the most
  (0.73–0.85) and LayerNorms the least (about 0.23).
- **Mostly shared.** The cosine similarity between experts is 0.64–0.77, and between each expert and the
  generalist it is 0.70–0.79. LayerNorm task vectors are almost identical (cosine 0.99+). Most of each expert's
  update is the same "continue pre-training" direction. The domain-specific part is a minority.
- **Per layer.** The mean pairwise cosine between experts is lowest in the first and last blocks
  (L0 0.72, L11 0.71) and highest in L1 (0.97). The middle layers are 0.79–0.89. Domain specialisation is
  concentrated at the input and output ends.

### 2.3 Loss along merge directions (poolval mean)

Task Arithmetic with uniform weights, as a function of λ:

| λ | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| base = seed, ref = seed | 3.439 | 3.452 | 3.488 | 3.555 | 3.795 | 12.88 | 9.35 | 12.15 | 12.78 | 19.56 |
| base = generalist, ref = seed | 5.362 | 12.25 | 11.66 | 9.64 | 11.98 | 13.20 | 13.13 | 13.58 | 17.40 | 25.98 |
| base = ref = generalist | 3.274 | 3.361 | 3.459 | 3.555 | 3.636 | 3.775 | 4.032 | 4.701 | 7.56 | 9.52 |

- From the generalist, any step toward the experts raises the loss monotonically (λ = 0 gives 3.189). The
  search's coordinate descent therefore shrank the effective scale to about 0.01.
- From the seed, the loss **collapses** (9–20) once the four task vectors sum to more than about 1.2 times one
  vector. The uniform average (λ = 0.25, 3.555) is worse than the seed (3.498) and than every expert.
- Adding the experts' seed-relative vectors on top of the generalist double-counts the shared direction and
  fails right away.
- By contrast, interpolating from the seed to any single model is smooth. Seed → generalist goes
  3.498 → 3.425 → 3.353 → 3.266 → 3.189. There is no barrier along a single model's path. The barrier only
  appears when experts are **combined**.

**Interpretation.** The experts share a seed, but each continued it far enough (τ is about 50% of the weight
norm) to end up in a different basin. They are not linearly mode-connected. Their linear combinations leave the
low-loss region, so weight-space merging has nothing to gain over the generalist.

### 2.4 TIES and DARE

- **TIES** gets worse as more is trimmed. For base = ref = generalist at λ = 0.4, the loss by density k is
  k = 1.0: 3.363, k = 0.7: 3.416, k = 0.4: 3.471, k = 0.2: 3.483, k = 0.1: 3.452. With seed-relative vectors
  (ref = seed) it is worse again: 3.47–3.78 with base = seed, and 6–8 with base = generalist.
  Sign conflicts are rare because the task vectors agree in direction. What trimming mostly removes is the
  large shared component, which the model needs.
- **DARE** (random drop with rescaling) hurts the most: +0.41 on dev. DARE assumes small, redundant
  fine-tuning deltas. Here the deltas are about 50% of the weights, so dropping and rescaling them amounts to
  injecting large noise.

### 2.5 Ablations of the best TA merge (poolval mean; the best TA merge is 3.1884)

| change | mean | Δ |
|---|---|---|
| norms not merged (selected) | 3.1883 | −0.0001 |
| attention not merged | 3.1884 | 0.0000 |
| + generalist as a fifth vector | 3.1884 | 0.0000 |
| embeddings not merged | 3.1885 | +0.0001 |
| MLP not merged | 3.1894 | +0.0010 |

All of these changes are within noise. The only measurable signal is in the MLPs, which is consistent with
MLPs holding domain knowledge. It is also the motivation for keeping all four experts' MLPs in BTX.

## 3. Hypotheses vs outcome

| Proposal hypothesis | Outcome |
|---|---|
| H1: TA and TIES clearly beat uniform averaging; TIES beats TA without training | **Partly.** Both beat averaging (3.155 and 3.325 vs 3.516), but TIES is **worse** than TA. Neither meaningfully beats the generalist. |
| H2: a merged initialisation helps later fine-tuning | **Unlikely to matter.** The best merge is about the generalist, so merge-then-heal reduces to fine-tuning the generalist. |
| H4: TIES dominates the zero-compute frontier | **No.** At zero training compute, the generalist itself is the frontier. |

## 4. Limitations

- The TIES λ grid started at 0.4, and every density chose λ = 0.4 (a grid boundary). Smaller λ would move
  TIES toward the generalist, just as for TA, so it is unlikely to win. It should still be extended for
  completeness (a few minutes).
- Hyper-parameters were tuned on 64 poolval windows per domain (524k tokens in total). The TA refinement
  tuned 5 continuous values. Its gain (−0.0005 on poolval, −0.0007 on dev) is the same size as the tuning
  noise, so it should not be read as a real effect.
- We tested linear merges only. Permutation alignment is not relevant here because of the shared seed.
  Learned per-layer coefficients (AdaMerging-style) were not tried. Given the monotone curves above, we expect
  little from them.

## 5. Next steps

Combining the experts needs training. The plan, in order:

1. **Multi-teacher distillation.** Start from the generalist and train on `pool_train`. Each domain's batches
   use that domain's expert as the teacher, with loss CE + KL(expert ‖ student). The control is the same
   budget with CE only. This merges in function space instead of weight space.
2. **BTX / MoE** (teammate, branch `moe`). Keeping the four experts' MLPs avoids parameter averaging entirely.
   The MLP ablation above suggests the MLPs are where the domain knowledge sits.
3. The **final recipe** for this method family stays `src/merging/build.py` with the best TA config. It is a
   valid zero-training entry at dev 3.1548.
