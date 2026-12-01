# 10-605 Mini-Project Proposal: One Model from Four Experts

**Group Members:** `<Member 1>`, `<Member 2>`, `<Member 3>`  
**Target Hardware:** AWS `g5.xlarge` (1× NVIDIA A10G, 24 GB VRAM)

---

## 1. Problem & Goal

We are given six GPT-2 small (124M, muP, context 2,048) checkpoints—a shared `seed`, a `generalist` (dev loss **3.156**), and four domain experts (`math`, `code`, `medicine`, `history`; best single expert **3.331**, uniform average **3.516**, per-domain oracle **2.78**)—along with 240M unseen training tokens (`pool/`, 60M per domain). Our goal is to build a single causal language model that minimizes mean next-token cross-entropy across all four domains under the course constraints (**≤ 300M** total parameters, **≤ 150M** active parameters/token, strict causality, **≤ 2 hours** end-to-end on one A10G).

---

## 2. Proposed Methods (3 Distinct Approaches)

### Method 1: Task Vector Merging (Task Arithmetic)
```mermaid
flowchart LR
    A["Seed & 4 Experts"] --> B["Task Vectors (τ_i = θ_i - θ_seed)"]
    B --> C["Weighted Sum (θ_base + Σ λ_i τ_i)"]
    C --> D["Merged 124M Model"]
    D -.-> E["Optional Short FT (pool/)"]
```
- **Idea:** Compute domain task vectors $\tau_i = \theta_i - \theta_{\text{seed}}$ and merge via weighted linear combination $\theta_{\text{merged}} = \theta_{\text{base}} + \sum_{i=1}^{4} \lambda_i \tau_i$, where uniform averaging ($\lambda_i = 0.25$, $\theta_{\text{base}} = \theta_{\text{seed}}$) is a special case. We will explore both $\theta_{\text{seed}}$ and $\theta_{\text{generalist}}$ as $\theta_{\text{base}}$ (and layer/module-level weighting).
- **Use of Experts & Pool:** Merges experts in parameter space; optimizes $\lambda_i$ on an internal validation split carved from `pool/` (never `dev/`). We will evaluate both training-free merging and short post-merge fine-tuning ("healing") on `pool/`.
- **Constraints:** 125M total / 123.5M active parameters; strictly causal.

### Method 2: TIES-Merging
```mermaid
flowchart LR
    A["Task Vectors (τ_1 ... τ_4)"] --> B["1. Trim (Per-Tensor Top-k%)"]
    B --> C["2. Elect Sign"]
    C --> D["3. Disjoint Merge"]
    D --> E["Merged 124M Model"]
    E -.-> F["Optional Short FT (pool/)"]
```
- **Idea:** Mitigate cross-domain parameter interference in $\tau_i = \theta_i - \theta_{\text{seed}}$ via three steps: (1) **Trim** low-magnitude updates per tensor (keeping top-$k\%$ to respect muP scale differences), (2) **Elect Sign** by aggregate magnitude across experts, and (3) **Disjoint Merge** of sign-aligned updates scaled by $\lambda$.
- **Use of Experts & Pool:** Applies TIES to expert linear weights (ablating treatment of embeddings and LayerNorms), tuning $(k, \lambda)$ on the internal `pool/` validation split, followed by optional light fine-tuning on `pool/`.
- **Constraints:** 125M total / 123.5M active parameters; strictly causal.

### Method 3: Branch-Train-Mix (BTX / Sparse MoE)
```mermaid
flowchart LR
    A["4 Experts + Generalist"] --> B["Shared Backbone (Emb + Attn)"]
    A --> C["4 Independent FFN Experts"]
    B --> D["Per-Layer Top-1 Router"]
    C --> D
    D --> E["Sparse MoE (295M Total / 124M Active)"]
    E --> F["Fine-Tune on pool/ (L_CE + L_aux)"]
```
- **Idea:** Preserve all four experts' FFN (`mlp`) modules as independent MoE experts in each of the 12 transformer blocks, share the remaining layers (embeddings, attention, LayerNorms—initialized from averaged, generalist, or TIES-merged weights), and insert a per-layer token-level router (`Linear(768, 4)`). Fine-tune end-to-end on `pool/` with next-token CE + load-balancing auxiliary loss.
- **Use of Experts & Pool:** Directly retains specialized FFN capacity from all four experts and uses `pool/` to train routing and align representations.
- **Constraints:** **295.3M** total parameters (≤ 300M); **Top-1** dropless sparse token dispatch yields **~123.6M** active parameters/token (≤ 150M) and preserves strict causality. (Optional ablation: Hybrid Top-2 on ≤ 5 layers → ≤ 147.1M active parameters.)

---

## 3. Hypotheses

1. **H1 (Interference Reduction):** Both Task Vector tuning and TIES-Merging will significantly outperform uniform averaging (3.516) with near-zero compute, and TIES-Merging will outperform plain Task Vectors in the training-free regime by resolving sign conflicts.
2. **H2 (Merge-then-Heal):** Initializing short fine-tuning from a TIES-merged or Task-Vector-merged checkpoint will converge faster and achieve lower dev loss than fine-tuning from uniform average or `generalist` alone at equal compute.
3. **H3 (Capacity & Specialization via BTX):** BTX (MoE) will achieve the lowest overall dev loss—substantially beating `generalist` (3.156) and closing a large fraction of the gap to the 2.78 oracle—because retaining 4× FFN capacity eliminates the primary bottleneck of dense parameter merging while staying within the 150M active-parameter budget.
4. **H4 (Quality–Cost Tradeoff):** The three methods will form a clear Pareto frontier across compute: TIES-Merging dominates at ~0 A10G-hours, merged + fine-tuned dense models provide a strong mid-compute option, and BTX dominates at 1–2 A10G-hours.

---

## 4. Experiment Plan & Compute Budget

All hyperparameter selection uses a held-out internal split of `pool/` (e.g., 1M tokens/domain) so `dev/` is used strictly for final evaluation and paired bootstrap comparisons.

| Phase | Method / Experiment | Key Runs & Ablations | Est. A10G-Hours |
| :--- | :--- | :--- | ---: |
| **0. Setup** | Baselines & Eval Pipeline | Verify `seed`, `generalist`, 4 experts, `average_experts`, `short_training` | 0.5 h |
| **1. Method 1** | Task Vector | Grid/coordinate search over $\lambda_i$ & $\theta_{\text{base}}$ (`seed` vs `generalist`) + post-merge FT (500–1500 steps) | 2.5 h |
| **2. Method 2** | TIES-Merging | Sweep density $k$ & scale $\lambda$, per-tensor vs global trim, LN/emb handling + post-merge FT | 3.0 h |
| **3. Method 3** | Branch-Train-Mix (MoE) | Smoke test & compliance check; Top-1 BTX baseline; ablations (shared init, router warmup, aux loss, per-expert `ln_2`, Hybrid Top-2); final full-budget run (≤ 2h) | 12.0 h |
| **4. Final** | Reproducibility & Analysis | Re-run final single-script recipe from scratch (≤ 2h), verify ≤ 0.005 variance, paired bootstrap CIs | 2.5 h |
| **Total** | | | **~20.5 A10G-hours** |

---

## 5. Directory Structure

- `docs/task_vector/` — Design notes and experiment logs for Method 1 (Task Vector).
- `docs/ties_merging/` — Design notes and experiment logs for Method 2 (TIES-Merging).
- `docs/moe/` — Design doc (`design_doc.md`) and experiment logs for Method 3 (Branch-Train-Mix / MoE).
