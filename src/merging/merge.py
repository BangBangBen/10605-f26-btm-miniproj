"""
Weight-space merging of the four experts (Method 1: Task Arithmetic, Method 2: TIES, plus DARE).

All experts continue the same seed, so parameters are aligned one-to-one and each expert is a task vector
    tau_i = theta_expert_i - theta_ref        (ref = seed by default, or the generalist).
A merge is
    theta = theta_base + lam * combine({w_i * sparsify(tau_i)})
with
    base     : "seed" or "generalist"
    combine  : "ta"   -> sum_i                       (Task Arithmetic; base=seed, lam=0.25 = uniform average)
               "ties" -> elect sign by sum, mean over the vectors that agree with it (disjoint mean)
    sparsify : TIES trim (keep the top `density` fraction by magnitude, per tensor) and/or
               DARE (drop each entry with prob `dare_p`, rescale the rest by 1/(1-dare_p))
    w_i      : per-expert weights (default 1)
    kind_scale: extra multiplier per tensor kind (emb / attn / mlp / norm); 0 keeps the base's weights.
Optionally the generalist's own task vector is added as a fifth vector (include_generalist).

All math is float32, tensor by tensor, on whatever device the parameters live on.
"""

import json
import math
from dataclasses import asdict, dataclass, field

import torch

DOMAINS = ["math", "code", "medicine", "history"]
KINDS = ["emb", "attn", "mlp", "norm"]


@dataclass
class MergeConfig:
    method: str = "ta"             # "ta" | "ties"
    base: str = "seed"             # "seed" | "generalist": the weights the task vectors are added to
    ref: str = "seed"              # "seed" | "generalist": tau_i = expert_i - ref
    lam: float = 0.25              # global scale on the combined task vector
    weights: dict = field(default_factory=lambda: {d: 1.0 for d in DOMAINS})
    density: float = 1.0           # TIES trim: fraction of entries kept per tensor (1.0 = no trim)
    dare_p: float = 0.0            # DARE drop probability (0 = off)
    ties_scope: str = "all"        # "all" | "matrices": vectors (biases, LayerNorm) then use plain TA mean
    kind_scale: dict = field(default_factory=lambda: {k: 1.0 for k in KINDS})
    include_generalist: bool = False
    seed: int = 0                  # DARE randomness

    def key(self):
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_dict(d):
        cfg = MergeConfig()
        for k, v in d.items():
            if k in ("weights", "kind_scale"):
                getattr(cfg, k).update(v)
            else:
                setattr(cfg, k, v)
        return cfg

    def short(self):
        s = f"{self.method} base={self.base} ref={self.ref} lam={self.lam:g}"
        if self.method == "ties" or self.density < 1:
            s += f" k={self.density:g}"
        if self.dare_p:
            s += f" dare={self.dare_p:g}"
        if any(abs(v - 1) > 1e-9 for v in self.weights.values()):
            s += " w=" + ",".join(f"{self.weights[d]:g}" for d in DOMAINS)
        if any(abs(v - 1) > 1e-9 for v in self.kind_scale.values()):
            s += " kind=" + ",".join(f"{k}:{v:g}" for k, v in self.kind_scale.items() if abs(v - 1) > 1e-9)
        if self.ties_scope != "all":
            s += f" scope={self.ties_scope}"
        if self.include_generalist:
            s += " +gen"
        return s


def param_kind(name):
    if name.startswith(("transformer.wte", "transformer.wpe")):
        return "emb"
    if ".attn." in name:
        return "attn"
    if ".mlp." in name:
        return "mlp"
    return "norm"  # ln_1, ln_2, ln_f


def trim_top(t, density):
    """Zero all but the `density` fraction of entries with the largest magnitude."""
    if density >= 1:
        return t
    n = t.numel()
    keep = max(1, int(math.ceil(density * n)))
    thresh = t.abs().flatten().kthvalue(n - keep + 1).values
    return torch.where(t.abs() >= thresh, t, torch.zeros_like(t))


def dare(t, p, generator):
    if p <= 0:
        return t
    mask = torch.rand(t.shape, generator=generator, device=t.device) >= p
    return t * mask / (1 - p)


def ties_combine(stack):
    """stack [n, ...] of (sparsified) task vectors -> disjoint mean over the vectors agreeing with the elected sign."""
    elected = torch.sign(stack.sum(0))
    agree = (torch.sign(stack) == elected) & (stack != 0)
    total = (stack * agree).sum(0)
    count = agree.sum(0).clamp(min=1)
    return total / count


@torch.no_grad()
def merge(cfg, seed, generalist, experts):
    """seed, generalist: {name: tensor}; experts: {domain: {name: tensor}} -> merged {name: tensor}."""
    base = seed if cfg.base == "seed" else generalist
    ref = seed if cfg.ref == "seed" else generalist
    sources = [(experts[d], cfg.weights.get(d, 1.0)) for d in DOMAINS]
    if cfg.include_generalist:
        sources.append((generalist, 1.0))
    device = next(iter(seed.values())).device
    gen = torch.Generator(device=device)
    out = {}
    for idx, name in enumerate(seed):
        scale = cfg.lam * cfg.kind_scale.get(param_kind(name), 1.0)
        if scale == 0:
            out[name] = base[name].clone()
            continue
        use_ties = cfg.method == "ties" and not (cfg.ties_scope == "matrices" and seed[name].dim() <= 1)
        taus = []
        for j, (params, w) in enumerate(sources):
            tau = params[name].float() - ref[name].float()
            if cfg.dare_p > 0:
                gen.manual_seed(cfg.seed * 1_000_003 + idx * 101 + j)
                tau = dare(tau, cfg.dare_p, gen)
            if use_ties:
                tau = trim_top(tau, cfg.density)
            taus.append(w * tau)
        stack = torch.stack(taus)
        if use_ties:
            combined = ties_combine(stack)
        elif cfg.method == "ties":  # vectors outside the TIES scope: plain mean, same scale convention as TIES
            combined = stack.mean(0)
        else:
            combined = stack.sum(0)
        out[name] = base[name].float() + scale * combined
    return out
