"""
Branch-Train-Mix (BTX) Sparse Mixture-of-Experts GPT-2 model definition.

This module defines a dropless sparse MoE GPT-2 architecture with full muP fidelity
matching ``code/gpt.py``:
- Attention scores scaled by ``attn_mult / head_dim`` (via ``gpt.Attention``).
- Final hidden state divided by ``width_mult`` before the tied ``lm_head``.
- True dropless sparse token dispatch (only active expert matmuls are executed,
  so ``FlopCounterMode`` counts ~123.6M active params/token for Top-1 and
  <=147.2M for up to 5 Top-2 layers).
- Strict token-level causality (no sequence pooling, no capacity dropping).

``create_submission.py`` loads this file as ``model_def.py`` and calls
``load_model(directory, device)``.
"""

from dataclasses import dataclass
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import gpt  # code/gpt.py; on sys.path when loaded by create_submission.py or train_btx.py


@dataclass
class BTXConfig(gpt.Config):
    """Configuration for ``BTXGPT``, extending ``gpt.Config`` with MoE settings.

    Attributes:
        n_experts: Number of independent FFN experts per transformer block (default: 4).
        per_expert_ln2: If True, each expert keeps its own pre-FFN LayerNorm (``ln_2``)
            to preserve its original input distribution; if False, a single ``ln_2`` is shared.
        top2_layers: Layer indices (0-based) that use Top-2 routing instead of Top-1.
            Capped at 5 layers to stay strictly under the 150M active-parameter limit.
        dispatch_chunk: Each expert processes its tokens in zero-padded blocks of exactly this many
            rows (0: one block of whatever size). A GEMM's kernel, and so its rounding, depends on
            the number of rows; with variable-size blocks, changing later tokens perturbs earlier
            tokens' hidden states by ~1e-6, which flips any token whose top-2 router probabilities
            are tied and fails create_submission's causality check. Fixed-size blocks make every
            token's result independent of the other tokens (applied in eval mode only, where the
            model is scored and checked; training is unchanged). Padding costs at most
            n_experts * (dispatch_chunk - 1) rows per layer: with 128, at most +14M of the estimated
            active parameters on a 2,048-token window (about 138M worst case, under 150M).
    """

    n_experts: int = 4
    per_expert_ln2: bool = True
    top2_layers: tuple[int, ...] = ()
    dispatch_chunk: int = 128

    def __post_init__(self) -> None:
        """Normalize ``top2_layers`` and validate MoE parameter-budget constraints."""
        self.top2_layers = tuple(int(i) for i in self.top2_layers)
        if self.n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self.n_experts}")
        # Each Top-2 layer activates 1 extra FFN (~4.72M params): 123.6M + 5 * 4.72M = 147.2M <= 150M.
        if len(self.top2_layers) > 5:
            raise ValueError(
                f"At most 5 Top-2 layers are allowed to stay within the 150M active "
                f"parameter budget, got {len(self.top2_layers)}: {self.top2_layers}"
            )
        if len(set(self.top2_layers)) != len(self.top2_layers):
            raise ValueError(f"Duplicate layer indices in top2_layers: {self.top2_layers}")
        for i in self.top2_layers:
            if not (0 <= i < self.n_layer):
                raise ValueError(
                    f"top2_layers index {i} out of range [0, {self.n_layer})"
                )
        if self.top2_layers and self.n_experts < 2:
            raise ValueError(
                f"top2_layers requires n_experts >= 2, got n_experts={self.n_experts}"
            )


class MoEMLP(nn.Module):
    """Dropless sparse Mixture-of-Experts FFN with an fp32 router and optional per-expert LN2.

    Each token is independently routed to its top-k (k=1 or k=2) expert MLPs via boolean-mask
    gathering. Because only assigned tokens are fed to each expert, matrix-multiply FLOPs scale
    strictly with ``top_k`` rather than ``n_experts``, and token-level causality is preserved.
    """

    def __init__(self, config: BTXConfig, top_k: int = 1) -> None:
        """Initialize the router, expert MLPs, and pre-FFN LayerNorm(s).

        Args:
            config: Model configuration specifying embedding width and expert count.
            top_k: Number of experts activated per token (1 or 2).
        """
        super().__init__()
        if top_k not in (1, 2):
            raise ValueError(f"top_k must be 1 or 2, got {top_k}")
        if top_k > config.n_experts:
            raise ValueError(f"top_k ({top_k}) cannot exceed n_experts ({config.n_experts})")

        self.n_experts = config.n_experts
        self.top_k = top_k
        self.per_expert_ln2 = config.per_expert_ln2
        self.dispatch_chunk = config.dispatch_chunk

        # Bias-free linear gate initialized near zero so initial routing is approximately uniform.
        self.router = nn.Linear(config.n_embd, config.n_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        self.experts = nn.ModuleList([gpt.MLP(config) for _ in range(config.n_experts)])
        if config.per_expert_ln2:
            self.ln_2_experts = nn.ModuleList(
                [nn.LayerNorm(config.n_embd) for _ in range(config.n_experts)]
            )
        else:
            self.ln_2 = nn.LayerNorm(config.n_embd)

    def _apply_expert(self, expert_idx: int, x_e: torch.Tensor) -> torch.Tensor:
        """Apply the appropriate pre-FFN LayerNorm and the selected expert MLP to a token slice.

        Args:
            expert_idx: Index of the target expert in ``[0, n_experts)``.
            x_e: Token hidden states routed to this expert, shape ``[N_e, C]``.

        Returns:
            Expert MLP output of shape ``[N_e, C]``.
        """
        if self.per_expert_ln2:
            x_e = self.ln_2_experts[expert_idx](x_e)
        else:
            x_e = self.ln_2(x_e)
        return self.experts[expert_idx](x_e)

    def _apply_expert_rows(self, expert_idx: int, x_e: torch.Tensor) -> torch.Tensor:
        """``_apply_expert`` in zero-padded blocks of exactly ``dispatch_chunk`` rows, so each row's
        result does not depend on how many other tokens were routed to the expert (see BTXConfig).
        Only in eval mode, where the model is scored and checked for causality: training computes the
        same function in one block per expert, without the padding's memory and time."""
        chunk = self.dispatch_chunk
        n = x_e.shape[0]
        if chunk <= 0 or self.training:
            return self._apply_expert(expert_idx, x_e)
        pad = (-n) % chunk
        if pad:
            x_e = torch.cat([x_e, x_e.new_zeros(pad, x_e.shape[1])])
        blocks = [self._apply_expert(expert_idx, x_e[i : i + chunk]) for i in range(0, n + pad, chunk)]
        return torch.cat(blocks)[:n]

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        """Route tokens sparsely through top-k experts and optionally compute MoE auxiliary losses.

        Args:
            x: Input hidden states of shape ``[B, T, C]``.
            return_aux: If True, also return load-balancing ``aux_loss``, router ``z_loss``,
                and detached per-expert token dispatch fractions.

        Returns:
            If ``return_aux`` is False: output tensor of shape ``[B, T, C]``.
            If ``return_aux`` is True: tuple ``(out, aux_loss, z_loss, frac)``.
        """
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)  # [N, C] where N = B * T

        # Keep router matmul and softmax in fp32 even inside bf16 autocast for numerical stability.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            router_logits = F.linear(x_flat.float(), self.router.weight.float())
            router_probs = F.softmax(router_logits, dim=-1)

        if self.top_k == 1:
            top1_prob, top1_idx = router_probs.max(dim=-1)  # [N], [N]
            # Straight-through normalization: forward scale is 1.0 (preserving pretrained FFN
            # residual magnitude at step 0), while gradients still flow through top1_prob to router.
            top1_scale = 1.0 + top1_prob - top1_prob.detach()
            out = torch.empty_like(x_flat)
            for e in range(self.n_experts):
                mask = top1_idx == e
                if mask.any():
                    # Sparse gather: only tokens routed to expert `e` execute its MLP matmuls.
                    x_e = x_flat[mask]
                    y_e = self._apply_expert_rows(e, x_e)
                    out[mask] = (y_e * top1_scale[mask].to(y_e.dtype).unsqueeze(-1)).to(out.dtype)
        else:
            top2_probs, top2_idx = router_probs.topk(2, dim=-1)  # [N, 2], [N, 2]
            # Renormalize selected top-2 probabilities so their weights sum to 1 per token.
            top2_weights = top2_probs / top2_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            out = torch.zeros_like(x_flat)
            for k in range(2):
                for e in range(self.n_experts):
                    mask = top2_idx[:, k] == e
                    if mask.any():
                        x_e = x_flat[mask]
                        y_e = self._apply_expert_rows(e, x_e)
                        out[mask] = out[mask] + (
                            y_e * top2_weights[mask, k].to(y_e.dtype).unsqueeze(-1)
                        ).to(out.dtype)

        out = out.reshape(B, T, C)
        if not return_aux:
            return out

        # Switch Transformer load-balancing loss: E * sum_e (f_e * P_e); equals 1.0 when balanced.
        if self.top_k == 1:
            f = torch.stack([(top1_idx == e).float().mean() for e in range(self.n_experts)])
        else:
            f = torch.stack([(top2_idx == e).float().mean() for e in range(self.n_experts)])

        P = router_probs.mean(dim=0)
        aux_loss = self.n_experts * (f * P).sum()
        # ST-MoE router z-loss penalizes large router logits to prevent softmax saturation in bf16.
        z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()
        return out, aux_loss, z_loss, f.detach()


class BTXBlock(nn.Module):
    """Transformer block with shared muP causal self-attention and a sparse MoE FFN."""

    def __init__(self, config: BTXConfig, layer_idx: int) -> None:
        """Build one BTX transformer block.

        Args:
            config: Model configuration.
            layer_idx: Zero-based layer index used to decide Top-1 vs Top-2 routing.
        """
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = gpt.Attention(config)
        self.moe = MoEMLP(config, top_k=2 if layer_idx in config.top2_layers else 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        """Run pre-LN causal self-attention followed by the residual MoE FFN.

        Args:
            x: Input hidden states of shape ``[B, T, C]``.
            return_aux: Whether to propagate auxiliary MoE losses and load fractions.

        Returns:
            Output tensor ``[B, T, C]``, or ``(out, aux_loss, z_loss, frac)`` if ``return_aux``.
        """
        x = x + self.attn(self.ln_1(x))
        if not return_aux:
            return x + self.moe(x, return_aux=False)
        moe_out, aux_loss, z_loss, frac = self.moe(x, return_aux=True)
        return x + moe_out, aux_loss, z_loss, frac


class BTXGPT(nn.Module):
    """Sparse MoE GPT-2 with muP scaling and tied input/output token embeddings."""

    def __init__(self, config: BTXConfig) -> None:
        """Initialize embeddings, ``n_layer`` BTX blocks, final LayerNorm, and tied LM head.

        Args:
            config: ``BTXConfig`` describing architecture and muP scaling factors.
        """
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                h=nn.ModuleList([BTXBlock(config, i) for i in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # weight tying (counted once in state_dict)

    def forward(self, idx: torch.Tensor, return_aux: bool = False):
        """Compute next-token logits for a batch of token IDs.

        Args:
            idx: Token ID tensor of shape ``[B, T]`` (``int64``), with ``T <= config.block_size``.
            return_aux: If True, also return layer-averaged ``aux_loss`` and ``z_loss``, plus
                per-layer expert load fractions of shape ``[n_layer, n_experts]``.

        Returns:
            Logits tensor of shape ``[B, T, vocab_size]``, or
            ``(logits, mean_aux_loss, mean_z_loss, expert_fracs)`` when ``return_aux=True``.
        """
        t = self.transformer
        x = t.wte(idx) + t.wpe(torch.arange(idx.shape[1], device=idx.device))

        if not return_aux:
            for block in t.h:
                x = block(x, return_aux=False)
            # muP output scaling: divide final hidden states by width_mult before lm_head.
            return self.lm_head(t.ln_f(x) / self.config.width_mult)

        aux_losses = []
        z_losses = []
        fracs = []
        for block in t.h:
            x, aux_loss, z_loss, frac = block(x, return_aux=True)
            aux_losses.append(aux_loss)
            z_losses.append(z_loss)
            fracs.append(frac)

        logits = self.lm_head(t.ln_f(x) / self.config.width_mult)
        mean_aux_loss = torch.stack(aux_losses).mean()
        mean_z_loss = torch.stack(z_losses).mean()
        return logits, mean_aux_loss, mean_z_loss, torch.stack(fracs, dim=0)


def load_model(directory: str, device) -> BTXGPT:
    """Load a saved ``BTXGPT`` checkpoint from ``<directory>/model.pt`` in eval mode.

    Required entry point for ``code/create_submission.py`` and ``scripts/bootstrap_eval.py``.

    Args:
        directory: Solution output directory containing ``model.pt``.
        device: Target PyTorch device (e.g., ``"cuda"`` or ``"cpu"``).

    Returns:
        ``BTXGPT`` module moved to ``device`` in evaluation mode.
    """
    saved = torch.load(
        os.path.join(directory, "model.pt"), map_location="cpu", weights_only=True
    )
    cfg = BTXConfig(**saved["config"])
    model = BTXGPT(cfg)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
