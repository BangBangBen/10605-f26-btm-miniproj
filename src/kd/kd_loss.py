"""
Knowledge-distillation interface: frozen domain-expert teachers and the distillation loss, for any student.

Any training script can switch from next-token cross-entropy to distillation with three calls, as long as it
knows which domain each training sequence came from (the pool file it was drawn from):

    teachers = DomainTeachers(models_dir, device)               # the four experts, frozen, on the GPU
    logp_t = teachers.logprobs(x, domains)                      # domains: an index into DOMAINS per sequence
    loss, stats = distill_loss(logits.float().flatten(0, 1), y.reshape(-1), logp_t, alpha=1.0, tau=1.0)

    loss = alpha * tau^2 * KL(teacher_tau || student_tau) + (1 - alpha) * CE(student, next token)

The teacher of a sequence is its domain's expert, optionally mixed in probability space with the generalist
(generalist_weight). A batch may mix domains: each expert then scores only its own sequences, so the teacher
cost per sequence is one expert forward pass whatever the mix. mince_logprobs instead picks, per sequence, the
expert with the lowest next-token loss (FuseLLM's MinCE), at the cost of running all four experts.

Used by src/kd/train_kd.py (dense student) and src/moe/train_btx.py --kd-alpha (BTX MoE student).
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "code"))
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]


class DomainTeachers:
    """The frozen teachers: expert_<domain>.bin for each domain, plus the generalist when it is mixed in."""

    def __init__(self, models_dir, device, tau=1.0, generalist_weight=0.0, compile=False):
        assert tau > 0 and 0.0 <= generalist_weight <= 1.0
        self.device, self.tau, self.w_gen = device, tau, generalist_weight
        names = ([f"expert_{d}" for d in DOMAINS] if generalist_weight < 1 else []) + \
                (["generalist"] if generalist_weight > 0 else [])
        self.models = {}
        for name in names:
            model = gpt.load(os.path.join(models_dir, f"{name}.bin"), device).eval()
            model.requires_grad_(False)
            self.models[name] = torch.compile(model) if compile else model

    def describe(self):
        return f"teachers: {sorted(self.models)} (generalist weight {self.w_gen}, tau {self.tau})"

    def _logprobs(self, name, x):
        """log p(. | context) of one model at temperature tau, [batch * length, vocab] in float32."""
        with torch.autocast(self.device, dtype=torch.bfloat16):
            logits = self.models[name](x)
        return F.log_softmax(logits.float().flatten(0, 1) / self.tau, dim=-1)

    @torch.no_grad()  # not inference_mode: the targets are saved for the student's backward pass
    def domain_logprobs(self, domain, x):
        """Teacher log probs for sequences that all come from `domain` (a name in DOMAINS)."""
        parts = []
        if self.w_gen < 1:
            parts.append((1 - self.w_gen, f"expert_{domain}"))
        if self.w_gen > 0:
            parts.append((self.w_gen, "generalist"))
        logp = None
        for weight, name in parts:
            lp = self._logprobs(name, x)
            lp = lp + math.log(weight) if weight < 1 else lp
            logp = lp if logp is None else torch.logaddexp(logp, lp)
        return logp

    @torch.no_grad()
    def logprobs(self, x, domains):
        """Teacher log probs [batch * length, vocab] for x [batch, length], where domains[b] is the index into
        DOMAINS of sequence b's domain. Sequences of one domain are scored together."""
        domains = [int(d) for d in domains]
        assert len(domains) == x.shape[0], "one domain per sequence"
        if len(set(domains)) == 1:
            return self.domain_logprobs(DOMAINS[domains[0]], x)
        batch, length = x.shape
        out = None
        for i in sorted(set(domains)):
            rows = [b for b, d in enumerate(domains) if d == i]
            lp = self.domain_logprobs(DOMAINS[i], x[rows]).view(len(rows), length, -1)
            if out is None:
                out = torch.empty(batch, length, lp.size(-1), device=lp.device, dtype=lp.dtype)
            out[rows] = lp
            del lp
        return out.flatten(0, 1)

    @torch.no_grad()
    def mince_logprobs(self, x, y):
        """Per sequence, the expert with the lowest next-token loss on it (FuseLLM's MinCE): (log probs
        [batch * length, vocab] at temperature tau, index into DOMAINS of each sequence's chosen expert)."""
        assert self.w_gen == 0, "MinCE picks among the experts only"
        best_logp = best_ce = choice = None
        for i, d in enumerate(DOMAINS):
            with torch.autocast(self.device, dtype=torch.bfloat16):
                logits = self.models[f"expert_{d}"](x)
            lp = F.log_softmax(logits.float() / self.tau, dim=-1)  # [batch, length, vocab]
            if self.tau == 1:
                ce = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1).mean(1)
            else:
                ce = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none").mean(1)
            del logits
            if best_logp is None:
                best_logp, best_ce, choice = lp, ce, torch.zeros_like(y[:, 0])
                continue
            for b in (ce < best_ce).nonzero().flatten().tolist():  # row by row: no second full-size buffer
                best_logp[b].copy_(lp[b])
                best_ce[b], choice[b] = ce[b], i
            del lp
        return best_logp.flatten(0, 1), choice


def distill_loss(student_logits, targets, teacher_logp, alpha=1.0, tau=1.0):
    """The training loss and its parts.

    student_logits: [N, vocab] float32, with grad; targets: [N] next-token ids; teacher_logp: [N, vocab] from
    DomainTeachers at the same tau, or None for plain cross-entropy. Returns (loss, stats), where stats holds
    floats: "ce" (the student's next-token loss, always), "kd" and, at tau 1, "teacher_ce" (with a teacher).
    """
    use_teacher = teacher_logp is not None
    logp_s = F.log_softmax(student_logits / tau, dim=-1) if use_teacher else None
    loss, stats = 0.0, {}
    if use_teacher:
        kd = F.kl_div(logp_s, teacher_logp, log_target=True, reduction="batchmean") * tau ** 2
        loss = loss + alpha * kd
        stats["kd"] = kd.item()
    if alpha < 1 or not use_teacher:
        ce = F.nll_loss(logp_s, targets) if (use_teacher and tau == 1) else F.cross_entropy(student_logits, targets)
        loss = loss + ((1 - alpha) if use_teacher else 1.0) * ce
        stats["ce"] = ce.item()
    else:  # pure distillation: still report the student's next-token loss
        with torch.no_grad():
            lp = logp_s if tau == 1 else F.log_softmax(student_logits, dim=-1)
            stats["ce"] = F.nll_loss(lp, targets).item()
    if use_teacher and tau == 1:
        stats["teacher_ce"] = F.nll_loss(teacher_logp, targets).item()
    return loss, stats
