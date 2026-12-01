# Design Doc: Branch-Train-Mix (BTX / Sparse MoE)

**Owner:** MoE Experiment Lead  
**Status:** Draft  
**Target:** Beat `generalist` (**3.156**) significantly and approach per-domain oracle (**2.78**) within all course rules.

---

## 1. Scope & Hard Constraints

All numbers are derived from the released GPT-2 small architecture (`L=12`, `C=768`, `H=12`, `V=50257`, `T=2048`, muP) in `code/gpt.py` and the evaluator in `code/create_submission.py`.

| Constraint | Limit | Our BTX Design | Status |
| :--- | :--- | :--- | :---: |
| Total Parameters | ≤ 300,000,000 | **~295.3M** (4 FFN experts/layer) | ✅ (~4.7M margin) |
| Active Parameters / Token | ≤ 150,000,000 | **~123.6M** (Top-1) / **≤ 147.1M** (Hybrid Top-2, ≤ 5 layers) | ✅ |
| Causality | Max diff ≤ 1e-3 before cut | Token-level, **dropless** sparse dispatch | ✅ |
| Compute Time (Final Script) | ≤ 2.0 hours on 1× A10G | Target **1.3–1.7 hours** (~1,500–2,500 steps) | ✅ |
| Reproducibility | Dev diff ≤ 0.005 on re-run | Fixed seeds (`torch`, `numpy`), deterministic sampling | ✅ |

> **Hard Red Lines:**
> 1. **Do NOT add a 5th FFN expert** (e.g., `generalist` FFN adds +56.67M → ~352M > 300M).
> 2. **Do NOT use full-layer Top-2 (~180.2M) or dense soft-mixing (~293.4M)** — both violate the 150M active-parameter limit.
> 3. **Do NOT run all experts then mask** — `create_submission.py` uses `FlopCounterMode` on `aten.mm`/`aten.addmm`, which would count all 4 experts' FLOPs (~293M). Must use true sparse token dispatch.
> 4. **Do NOT use sequence-level routing or capacity-factor token dropping** — both break strict token-level causality.

---

## 2. Model Architecture (`BTXModel`)

![BTX Sparse MoE Architecture](./btx_architecture.svg)

### 2.1 Component & Parameter Breakdown

| Layer Name | Component | Shared / Expert | Parameters | Notes |
| :--- | :--- | :--- | ---: | :--- |
| Token Embedding & Output Head | `wte` (tied with `lm_head`) | Shared | 38,597,376 | Loaded from averaged/generalist/TIES |
| Positional Embedding | `wpe` | Shared | 1,572,864 | Context 2,048 |
| Pre-Attention & Final LayerNorm | `ln_1` (×12) + `ln_f` | Shared | 19,968 | LayerNorms |
| Causal Multi-Head Self-Attention | `attn` (`c_attn`, `c_proj`, ×12) | Shared | 28,348,416 | Keeps muP `scale = attn_mult / head_dim` |
| Pre-FFN LayerNorm | `ln_2` (×12) | Shared or Per-Expert (×4) | 18,432 or 73,728 | Per-expert `ln_2` adds only +55K params |
| Feed-Forward Network (MoE Experts) | `mlp` (`c_fc`, `c_proj`, ×12 × 4) | **4 Independent Experts** | 226,676,736 | Directly initialized from 4 expert checkpoints |
| Token-Level Router (Gate) | `router` (`Linear(768, 4, bias=False)`, ×12) | Per-layer Router | 36,864 | Produces routing logits `[B, T, 4]` |
| **Total** | | | **~295.27M – 295.33M** | **≤ 300M** |

**Active Parameters per Token (Matmuls only, as counted by `FlopCounterMode`):**
- `lm_head`: 38.60M
- `12 × attn`: 28.31M
- `12 × router`: 0.04M
- `12 × 1 active mlp` (Top-1): 56.62M
- **Total Active (Top-1):** **~123.57M** (≤ 150M)
- **Optional Hybrid Top-2:** Each Top-2 layer adds +4.72M active parameters; up to **5 layers** can use Top-2 (`123.57M + 5 × 4.72M = 147.17M ≤ 150M`).

### 2.2 Sparse Token Dispatch (Top-1 & Causal)

For each transformer block's MoE-FFN layer given input `x` of shape `[B, T, C]`:

1. Flatten tokens: `x_flat = x.reshape(N, C)` where `N = B * T`.
2. Compute router logits in `float32` for numerical stability:
   ```python
   router_logits = self.router(x_flat.float())           # [N, 4]
   router_probs = F.softmax(router_logits, dim=-1)       # [N, 4]
   top1_prob, top1_idx = router_probs.max(dim=-1)        # [N], [N]
   ```
3. **Dropless Sparse Dispatch** (executes matmul only on tokens assigned to each expert):
   ```python
   out = torch.empty_like(x_flat)
   for e in range(4):
       mask = (top1_idx == e)
       if mask.any():
           x_e = x_flat[mask]
           # Optional per-expert ln_2: x_e = self.ln_2_experts[e](x_e)
           y_e = self.experts[e](x_e)
           out[mask] = y_e * top1_prob[mask].to(y_e.dtype).unsqueeze(-1)
   ```
4. Reshape back to `[B, T, C]` and add residual connection.

**Why this works cleanly:**
- **True sparse FLOPs:** Each token passes through exactly 1 expert's `c_fc` and `c_proj`, so `FlopCounterMode` measures ~123.6M active params.
- **Gradient flow to router:** Multiplying `y_e` by `top1_prob` passes gradients back into `self.router` (Switch Transformer formulation).
- **Strict causality:** Every token's routing decision and FFN output depends solely on its own `x_t`. No cross-token batch stats, no capacity dropping.
- **muP preservation:** Keep `config.width_mult` and `config.attn_mult` from the released header; divide final `ln_f(x)` by `width_mult` before `lm_head`.

---

## 3. Initialization Strategy

1. **Expert FFNs (`experts[0..3]`):** Copied directly from `expert_math.bin`, `expert_code.bin`, `expert_medicine.bin`, `expert_history.bin` (and optionally their corresponding `ln_2`).
2. **Shared Layers (`wte`, `wpe`, `attn`, `ln_1`, `ln_f`):**
   - **Baseline:** Uniform average of the 4 experts (standard BTX).
   - **Ablation A:** Initialize shared layers from `models/generalist.bin` (avoids the initial averaging loss barrier of 3.516).
   - **Ablation B:** Initialize shared layers from the best Method 2 (**TIES-Merged**) checkpoint.
3. **Routers:** Small Gaussian initialization (`std=0.02`, bias-free) so initial routing probabilities are near-uniform (~0.25 each).

---

## 4. Training Recipe

### 4.1 Data Pipeline & Internal Validation
- **Training pools:** `pool/{math,code,medicine,history}.bin` (60M tokens each = 240M total).
- **Internal validation split (`val_pool`):** Reserve the **last 1M tokens** of each domain's `pool/<domain>.bin` for hyperparameter/ablation selection; train only on the first 59M tokens per domain. Keep `dev/` strictly untouched during tuning.
- **Sampling:** Uniform 25% per domain (equal-mix baseline), fixed `np.random.default_rng(seed)`. Optional ablation: slight upweighting of harder domains (e.g., math/code) if loss curves diverge.

### 4.2 Loss Function
$$\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \cdot \mathcal{L}_{\text{aux}} + \beta \cdot \mathcal{L}_{z}$$

* **Next-token Cross-Entropy ($\mathcal{L}_{\text{CE}}$):** Standard language modeling loss in `float32` over logits.
* **Load-Balancing Auxiliary Loss ($\mathcal{L}_{\text{aux}}$, Switch Transformer):** Averaged across all 12 layers:
  $$\mathcal{L}_{\text{aux}}^{(\ell)} = E \sum_{e=1}^{E} f_e^{(\ell)} \cdot P_e^{(\ell)}, \quad E = 4$$
  where $f_e$ is the fraction of tokens routed to expert $e$ and $P_e$ is the mean router probability assigned to expert $e$. Prevents router collapse onto 1–2 experts. Default $\alpha = 0.01$ (sweep $\{0.0, 0.005, 0.01, 0.05\}$).
* **Router Z-Loss ($\mathcal{L}_z$, ST-MoE, optional):**
  $$\mathcal{L}_z^{(\ell)} = \frac{1}{N} \sum_{n=1}^{N} \left(\log \sum_{e=1}^{E} \exp(z_{n,e}^{(\ell)})\right)^2$$
  Stabilizes bf16 router logits. Default $\beta = 0.001$ (or `0.0` if stable without it).

### 4.3 Optimizer, muP Groups & Schedule
- **Optimizer:** `AdamW(fused=True, betas=(0.9, 0.95), eps=1e-8)`, gradient clipping `max_norm=1.0`.
- **Parameter groups** (extending `gpt.optimizer_groups`):
  - Pretrained hidden matrices (`attn`, `experts.*.c_fc`, `experts.*.c_proj`): `lr / width_mult`, `weight_decay = 0.3816 * width_mult`.
  - Embeddings (`wte`, `wpe`): `lr`, `weight_decay = 0.3816`.
  - Vectors (LayerNorms, biases): `lr`, `weight_decay = 0.0`.
  - **Routers (`router.weight`)**: separate group with `lr_mult = router_lr_mult` (e.g., `1.0`–`5.0`), `weight_decay = 0.0` (or `0.01`).
- **Two-Stage vs. End-to-End Schedule (Ablation):**
  - **Stage 1 (Optional Router Warmup):** Freeze all pretrained weights for 50–150 steps and train only the routers (plus optionally `ln_2`), preventing noisy early router gradients from damaging specialized expert FFNs.
  - **Stage 2 (Joint Fine-Tuning):** Unfreeze all parameters; linear warmup (e.g., 5% of steps) followed by cosine or linear decay to `0.1 * lr` (or `0`).

### 4.4 Compute, VRAM & Throughput Plan (1× A10G, 24 GB)
- **Static VRAM (295M params, fp32 master + grad + AdamW m/v):** ~4.72 GB.
- **Activations (`bf16` autocast, `T=2048`):** With `micro_batch=4` (or `2` if tight), fits comfortably within 24 GB VRAM without needing activation checkpointing.
- **Batch Size:** Effective `batch_size=32` sequences (`65,536` tokens/step), `accum = batch_size // micro_batch`.
- **Expected Speed:** Reference dense 124M (`short_training.py`) runs at ~1.8s/step (~6 min / 200 steps). With sparse MoE dispatch overhead (~1.3–1.8×), expect ~2.4–3.2s/step → **~1,500–2,200 steps (~100M–145M tokens) in 1.2–1.6 hours**, safely under the 2-hour hard cap.
- **Optimization:** Profile `torch.compile` and sorted-index dispatch; ensure compile overhead + training stays well below 2 hours on a fresh `g5.xlarge`.

---

## 5. Code & Submission Architecture

Implemented files:
- `src/moe/btx_model_def.py`: Self-contained `BTXConfig`, `MoEMLP`, `BTXBlock`, `BTXGPT`, and `load_model(directory, device)` (copied into `<out>/model_def.py` on save).
- `src/moe/train_btx.py`: Single self-contained training script accepting CLI args (`--out`, `--steps`, `--shared-init`, `--aux-coef`, `--router-warmup-steps`, `--top2-layers`, `--seed`, etc.), logging loss, per-layer expert load fractions, throughput, and writing `model.pt`, `model_def.py`, and `train.log`.
- `scripts/run_moe_experiments.sh`: Staged AWS `g5.xlarge` experiment runner (`m0`, `m1`, `m2_init`, `m2_router`, `m2_top2`, `m3`).
- `scripts/bootstrap_eval.py`: General-purpose paired bootstrap evaluation utility over `dev/` windows.

**Mandatory Verification Gate (before any full run):**
```bash
python3 code/create_submission.py runs/btx_smoke
```
Verify in `submission.log`:
1. `parameters <= 300,000,000`
2. `active <= 150.0M`
3. `causal: yes`
4. `valid`

---

## 6. Phased Experiment & Ablation Roadmap

| Milestone | Experiment | Steps / Est. Time | Goal / Decision Criteria |
| :--- | :--- | :--- | :--- |
| **M0: Smoke & Compliance** | 20-step Top-1 BTX + `create_submission.py` | 20 steps (~2 min) | Confirm params ~295.3M, active ~123.6M, `causal: yes`, zero NaNs |
| **M1: Baseline BTX** | Top-1 BTX, avg shared init, $\alpha=0.01$, joint FT | 500 steps (~25 min) | Establish BTX learning curve & router load balance; verify > `generalist` (3.156) |
| **M2a: Shared Init Ablation** | Compare shared init: `avg` vs `generalist` vs `TIES` | 3 × 500 steps (~1.3 h) | Pick best shared initialization on `val_pool` |
| **M2b: Router & Stability** | Router warmup (0 vs 100 steps), $\alpha \in \{0, 0.01, 0.05\}$, per-expert `ln_2` | 4 × 500 steps (~1.8 h) | Prevent router collapse; maximize routing specialization |
| **M2c: Routing Capacity** | Top-1 (all 12 layers) vs Hybrid Top-2 (last 4–5 layers, ~147M active) | 2 × 500 steps (~1.0 h) | Check if extra active capacity on top layers improves `val_pool` loss |
| **M3: Scaling & Final Run** | Best config scaled to ~1.5–1.7h budget + seed reproducibility check | 2 × ~2,000 steps (~3.5 h) | Final leaderboard submission; verify re-run variance ≤ 0.005 |

---

## 7. Risks & Mitigations

| Risk | Symptom | Mitigation |
| :--- | :--- | :--- |
| **Router Collapse** | >80% tokens routed to 1 expert; loss stalls | Monitor per-layer expert fractions in `train.log`; tune $\alpha$ (`L_aux`), add router z-loss, try router warmup |
| **Active Param Violation** | `create_submission.py` reports >150M | Use true sparse token indexing (`x_flat[mask]`); keep Top-2 to ≤ 5 layers |
| **Causality Violation** | `causal: NO` | Keep dispatch strictly token-wise and dropless; never use sequence pooling or token dropping |
| **2-Hour Timeout on Fresh Instance** | Staff re-run exceeds 2h | Benchmark wall-clock from scratch including data loading & `torch.compile`; leave ≥ 15–20 min safety buffer |
| **Dev Set Overfitting** | Good dev, worse hidden test | Tune all hyperparams on `val_pool` (from `pool/`); evaluate on `dev/` only at milestone checkpoints |
