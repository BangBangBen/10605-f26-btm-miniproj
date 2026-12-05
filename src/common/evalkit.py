"""
Shared evaluation helpers for every method (merging, MoE, ...).

Validation split (used for ALL tuning, never dev/):
    the last POOL_VAL_TOKENS tokens of each pool/<domain>.bin form "poolval".
    Training code must only use pool[:-POOL_VAL_TOKENS]  (see pool_train()).

Scoring matches code/create_submission.py exactly: non-overlapping 2,048-token windows, next-token
cross-entropy in nats under bf16 autocast, mean over windows, then mean over the four domains.
window_losses() returns the per-window means, which paired bootstrap needs.

Set BTM_DATA_ROOT to read models/ pool/ dev/ from somewhere other than the repository root.
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.environ.get("BTM_DATA_ROOT", REPO)
sys.path.insert(0, os.path.join(REPO, "code"))
import data  # noqa: E402
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
MODELS = ["seed", "generalist"] + [f"expert_{d}" for d in DOMAINS]
T = 2048
VOCAB = 50257
POOL_VAL_TOKENS = 2_000_000  # held out from the end of every pool file (~976 windows per domain)


def model_path(name):
    return os.path.join(DATA_ROOT, "models", f"{name}.bin")


def pool_train(domain):
    """Training tokens: the pool without its held-out tail."""
    return data.read_tokens(os.path.join(DATA_ROOT, "pool", f"{domain}.bin"))[:-POOL_VAL_TOKENS]


def split_tokens(split, domain):
    """Token array of one domain for split 'poolval' or 'dev'."""
    if split == "poolval":
        return data.read_tokens(os.path.join(DATA_ROOT, "pool", f"{domain}.bin"))[-POOL_VAL_TOKENS:]
    if split == "dev":
        return data.read_tokens(os.path.join(DATA_ROOT, "dev", f"{domain}.bin"))
    raise ValueError(f"unknown split {split!r}")


def load_windows(split, max_windows=None, device="cpu"):
    """{domain: int64 tensor [n, T + 1]}: the first n non-overlapping windows, as create_submission cuts them."""
    out = {}
    for d in DOMAINS:
        tokens = split_tokens(split, d)
        n = (len(tokens) - 1) // T
        if max_windows:
            n = min(n, max_windows)
        flat = torch.from_numpy(tokens[:n * T + 1].astype(np.int64))
        # window i is flat[i*T : (i+1)*T + 1] (inputs and shifted targets)
        out[d] = torch.stack([flat[i * T:(i + 1) * T + 1] for i in range(n)]).to(device)
    return out


@torch.no_grad()
def window_losses(model, windows, batch=8):
    """Per-window mean next-token CE (float64 numpy array), bf16 autocast as in create_submission."""
    device = windows.device.type
    losses = []
    for s in range(0, len(windows), batch):
        chunk = windows[s:s + batch]
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x)
        ce = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="none")
        losses.append(ce.view(len(chunk), -1).double().mean(1).cpu())
    return torch.cat(losses).numpy()


def evaluate(model, windows_by_domain, batch=8):
    """({domain: per-window array}, {domain: mean}, overall mean over domains)."""
    per = {d: window_losses(model, w, batch) for d, w in windows_by_domain.items()}
    means = {d: float(v.mean()) for d, v in per.items()}
    return per, means, float(np.mean(list(means.values())))


def load_all_params(device="cpu", names=MODELS):
    """(header of the seed, {model name: {tensor name: float32 tensor on device}})."""
    params = {}
    header = None
    for name in names:
        h, p = gpt.read_checkpoint(model_path(name))
        header = h if header is None else header
        params[name] = {k: v.to(device) for k, v in p.items()}
    return header, params


def empty_model(header, device):
    """A gpt.GPT module with the released config (muP fields from the header), weights to be loaded."""
    return gpt.GPT(gpt.config_from_header(header)).to(device).eval()


@torch.no_grad()
def load_params_into(model, params):
    """Copy a {name: tensor} dict (gpt.read_checkpoint format, padded wte allowed) into a gpt.GPT module."""
    for name, p in model.named_parameters():
        p.copy_(params[name][:p.shape[0]])
    return model


def format_losses(means, mean):
    return " | ".join(f"{d} {means[d]:.4f}" for d in DOMAINS) + f" | mean {mean:.4f}"
