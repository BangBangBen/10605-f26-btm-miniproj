"""
Fused, chunked CE + KL distillation loss over the vocabulary.

    loss = (1 - alpha) * CE(s, y) + alpha * T^2 * KL(softmax(t / T) || softmax(s / T)),   averaged over rows

The autograd version keeps several fp32 [rows, 50257] tensors alive (float logits, both log-softmaxes, the KL
terms) and runs the softmax backward separately. Here the gradient w.r.t. the student logits is computed in the
forward pass, chunk by chunk, in closed form:

    d/ds [CE]         = softmax(s) - onehot(y)
    d/ds [T^2 * KL]   = T * (softmax(s / T) - softmax(t / T))

and stored in the logits' dtype (bf16), exactly what autograd would pass back through the bf16 logits.
Peak extra memory is a few [chunk, V] fp32 buffers instead of several [rows, V] ones.
"""

import torch


class _FusedDistill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_logits, t_logits, targets, alpha, temp, chunk):
        n, _ = s_logits.shape
        grad = torch.empty_like(s_logits)
        ce_sum = torch.zeros((), device=s_logits.device, dtype=torch.float64)
        kl_sum = torch.zeros((), device=s_logits.device, dtype=torch.float64)
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            s = s_logits[i:j].float()
            y = targets[i:j]
            g = torch.zeros_like(s)
            lse = torch.logsumexp(s, dim=-1, keepdim=True)
            ce_sum += (lse.squeeze(-1) - s.gather(-1, y[:, None]).squeeze(-1)).double().sum()
            if alpha < 1:
                g += (1 - alpha) * torch.exp(s - lse)
                g.scatter_add_(-1, y[:, None], torch.full((j - i, 1), -(1 - alpha), device=s.device))
            if alpha > 0:
                logp_t = torch.log_softmax(t_logits[i:j].float() / temp, dim=-1)
                logp_s = torch.log_softmax(s / temp, dim=-1) if temp != 1 else s - lse
                p_t = torch.exp(logp_t)
                kl_sum += (p_t * (logp_t - logp_s)).sum(dtype=torch.float64) * temp ** 2
                g += alpha * temp * (torch.exp(logp_s) - p_t)
                del logp_t, logp_s, p_t
            grad[i:j] = (g / n).to(grad.dtype)
            del s, g, lse
        ce = (ce_sum / n).float()
        kl = (kl_sum / n).float()
        loss = (1 - alpha) * ce + alpha * kl
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(ce, kl)
        return loss, ce, kl

    @staticmethod
    def backward(ctx, g_loss, g_ce, g_kl):
        (grad,) = ctx.saved_tensors
        return grad * g_loss.to(grad.dtype), None, None, None, None, None


def fused_distill_loss(s_logits, t_logits, targets, alpha=1.0, temp=1.0, chunk=2048):
    """s_logits [N, V] (requires grad, any float dtype), t_logits [N, V] or None (alpha must be 0),
    targets [N] int64. Returns (loss, ce, kl): loss differentiable, ce and kl for logging."""
    if t_logits is None:
        assert alpha == 0
        t_logits = s_logits.detach()  # unused
    return _FusedDistill.apply(s_logits, t_logits.detach(), targets, float(alpha), float(temp), int(chunk))
