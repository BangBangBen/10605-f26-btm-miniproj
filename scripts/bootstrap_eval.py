#!/usr/bin/env python3
"""
Paired bootstrap evaluation for any two solution directories.

Matches code/create_submission.py's exact evaluation protocol:
  - non-overlapping 2,048-token windows per domain (math, code, medicine, history)
  - bf16 autocast forward pass
  - fp32 next-token cross-entropy over the first 50,257 logits
  - overall score = unweighted mean of the 4 domain means

Each model is loaded via importlib with a unique module name (preventing sys.modules
collisions across different model_def.py files) and evaluated sequentially so two
models never occupy GPU VRAM simultaneously.

Usage:
    python3 scripts/bootstrap_eval.py <dir_a> <dir_b> \
        [--data dev] [--batch 4] [--n-boot 10000] [--seed 0] [--out-json out.json]
"""

import argparse
import gc
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(REPO_ROOT, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
import data  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
T = 2048
VOCAB = 50257


def logits_of(model, x):
    """Run ``model(x)`` and validate output tensor shape against ``create_submission.py`` rules.

    Args:
        model: Loaded solution ``nn.Module`` in eval mode.
        x: Input token IDs of shape ``[batch, length]``.

    Returns:
        Logits tensor of shape ``[batch, length, >= VOCAB]``.
    """
    out = model(x)
    if not torch.is_tensor(out) or out.shape[:2] != x.shape or out.shape[-1] < VOCAB:
        got = tuple(out.shape) if torch.is_tensor(out) else type(out).__name__
        raise SystemExit(
            f"load_model's module must return logits [batch, length, >= {VOCAB}] for every position; "
            f"for input {tuple(x.shape)} it returned {got}"
        )
    return out


@torch.no_grad()
def per_window_losses(model, tokens, batch, device):
    """Compute per-window mean next-token cross-entropy (nats) over non-overlapping ``T``-token windows.

    Args:
        model: Loaded solution ``nn.Module`` in eval mode.
        tokens: 1D uint16 numpy array of token IDs from a domain ``.bin`` file.
        batch: Number of windows per forward pass.
        device: Target CUDA device string.

    Returns:
        1D ``float64`` numpy array of length ``n_windows`` containing each window's mean CE loss.
    """
    n = (len(tokens) - 1) // T
    if n == 0:
        raise SystemExit(f"Token array too short ({len(tokens)} tokens) for window length {T}")
    tokens_t = torch.from_numpy(tokens[: n * T + 1].astype("int64")).to(device)
    losses = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = tokens_t[start * T : (start + b) * T + 1]
        x, y = chunk[:-1].view(b, T), chunk[1:].view(b, T)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = logits_of(model, x)
        # Compute per-token CE in fp32 over the first VOCAB logits, then average within each window.
        tok_loss = F.cross_entropy(
            logits[..., :VOCAB].float().reshape(-1, VOCAB),
            y.reshape(-1),
            reduction="none",
        ).view(b, T)
        losses[start : start + b] = tok_loss.mean(dim=1).cpu().numpy()
    return losses


def evaluate_solution_dir(sol_dir, module_name, domain_tokens, batch, device):
    """Load a solution's ``model_def.py`` in isolation, score all domains, and free GPU VRAM.

    Uses a unique ``module_name`` via ``importlib`` and cleans up solution-local imports on exit
    so two different solutions can be evaluated back-to-back without ``sys.modules`` collisions
    or holding both models in VRAM simultaneously.

    Args:
        sol_dir: Path to solution directory containing ``model_def.py`` and weights.
        module_name: Unique synthetic module name (e.g. ``"model_def_a"``).
        domain_tokens: Dict mapping each domain name to its token array.
        batch: Windows per forward pass.
        device: Target CUDA device string.

    Returns:
        Dict mapping each domain name to its 1D per-window loss array.
    """
    sol_dir_abs = os.path.abspath(sol_dir)
    model_def_path = os.path.join(sol_dir_abs, "model_def.py")
    if not os.path.isfile(model_def_path):
        raise SystemExit(f"Missing model_def.py in {sol_dir_abs}")

    pre_modules = set(sys.modules.keys())
    added_sys_path = sol_dir_abs not in sys.path
    if added_sys_path:
        sys.path.insert(0, sol_dir_abs)

    model = None
    try:
        spec = importlib.util.spec_from_file_location(module_name, model_def_path)
        if spec is None or spec.loader is None:
            raise SystemExit(f"Could not create module spec for {model_def_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)

        model = mod.load_model(sol_dir, device).eval()
        results = {}
        for d in DOMAINS:
            results[d] = per_window_losses(model, domain_tokens[d], batch, device)
        return results
    finally:
        if model is not None:
            del model
        if added_sys_path and sol_dir_abs in sys.path:
            sys.path.remove(sol_dir_abs)
        # Clean up solution-local modules so the second solution cannot collide with helper imports.
        for name in list(sys.modules.keys()):
            if name == module_name:
                sys.modules.pop(name, None)
            elif name not in pre_modules:
                m = sys.modules.get(name)
                m_file = getattr(m, "__file__", None)
                if m_file and os.path.abspath(m_file).startswith(sol_dir_abs + os.sep):
                    sys.modules.pop(name, None)
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def bootstrap_diff_stats(vals_a, vals_b, n_boot, rng, chunk_size=2000):
    """Run paired bootstrap resampling of ``mean(B - A)`` over aligned evaluation windows.

    Args:
        vals_a: Per-window losses for baseline Model A.
        vals_b: Per-window losses for candidate Model B (same window order as ``vals_a``).
        n_boot: Number of bootstrap resamples.
        rng: NumPy ``Generator`` instance for deterministic resampling.
        chunk_size: Number of resamples vectorized per batch to cap peak host RAM.

    Returns:
        Tuple ``(stats_dict, boot_means)`` where ``stats_dict`` contains means, point diff,
        95% percentile CI, and two-sided bootstrap p-value, and ``boot_means`` is the 1D array
        of bootstrap mean differences (used to aggregate the overall 4-domain bootstrap).
    """
    diff = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    n = diff.shape[0]
    boot_means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        m = min(chunk_size, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[start : start + m] = diff[idx].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # +1 smoothing avoids exact 0.0 p-values for finite bootstrap sample sizes.
    p_le = (np.sum(boot_means <= 0.0) + 1) / (n_boot + 1)
    p_ge = (np.sum(boot_means >= 0.0) + 1) / (n_boot + 1)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "n_windows": int(n),
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "diff": float(np.mean(diff)),
        "ci_95": [float(lo), float(hi)],
        "p_value": p_val,
    }, boot_means


def format_p(p):
    """Format a p-value in fixed-point or scientific notation for Markdown tables."""
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main():
    """CLI entry point: evaluate two solution directories and print paired bootstrap statistics."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir_a", help="Solution directory A (baseline / reference)")
    parser.add_argument("dir_b", help="Solution directory B (candidate)")
    parser.add_argument(
        "--data",
        default=os.path.join(REPO_ROOT, "dev"),
        help="Directory of <domain>.bin files (default: dev)",
    )
    parser.add_argument("--batch", type=int, default=4, help="Windows per forward pass (default: 4)")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap iterations (default: 10000)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for bootstrap (default: 0)")
    parser.add_argument("--out-json", default=None, help="Optional path to write JSON summary")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi and your torch installation")
    device = "cuda"

    data_dir = os.path.abspath(args.data)
    domain_tokens = {}
    for d in DOMAINS:
        path = os.path.join(data_dir, f"{d}.bin")
        if not os.path.isfile(path):
            raise SystemExit(f"Missing domain file: {path}")
        domain_tokens[d] = data.read_tokens(path)

    print(f"Evaluating Model A: {args.dir_a}", flush=True)
    losses_a = evaluate_solution_dir(args.dir_a, "model_def_a", domain_tokens, args.batch, device)

    print(f"Evaluating Model B: {args.dir_b}", flush=True)
    losses_b = evaluate_solution_dir(args.dir_b, "model_def_b", domain_tokens, args.batch, device)

    rng = np.random.default_rng(args.seed)
    domain_stats = {}
    boot_by_domain = []
    for d in DOMAINS:
        stats, boot_means = bootstrap_diff_stats(losses_a[d], losses_b[d], args.n_boot, rng)
        domain_stats[d] = stats
        boot_by_domain.append(boot_means)

    # Overall score = unweighted mean of the 4 domain means (matches create_submission.py)
    overall_boot = np.mean(np.stack(boot_by_domain, axis=0), axis=0)
    ov_lo, ov_hi = np.percentile(overall_boot, [2.5, 97.5])
    ov_p_le = (np.sum(overall_boot <= 0.0) + 1) / (args.n_boot + 1)
    ov_p_ge = (np.sum(overall_boot >= 0.0) + 1) / (args.n_boot + 1)
    ov_p = float(min(1.0, 2.0 * min(ov_p_le, ov_p_ge)))

    ov_mean_a = float(np.mean([domain_stats[d]["mean_a"] for d in DOMAINS]))
    ov_mean_b = float(np.mean([domain_stats[d]["mean_b"] for d in DOMAINS]))
    overall_stats = {
        "n_windows": int(sum(domain_stats[d]["n_windows"] for d in DOMAINS)),
        "mean_a": ov_mean_a,
        "mean_b": ov_mean_b,
        "diff": ov_mean_b - ov_mean_a,
        "ci_95": [float(ov_lo), float(ov_hi)],
        "p_value": ov_p,
    }

    print()
    print(f"Paired Bootstrap Evaluation (n_boot={args.n_boot}, seed={args.seed}, data={os.path.basename(data_dir)})")
    print(f"  Model A: {args.dir_a}")
    print(f"  Model B: {args.dir_b}")
    print("  Note: negative Diff (B - A) indicates Model B has lower loss (better).")
    print()
    print("| Domain | Windows | Mean A | Mean B | Diff (B - A) | 95% CI | p-value |")
    print("|---|---:|---:|---:|---:|---|---:|")
    for d in DOMAINS:
        s = domain_stats[d]
        ci_str = f"[{s['ci_95'][0]:+.4f}, {s['ci_95'][1]:+.4f}]"
        print(
            f"| {d} | {s['n_windows']} | {s['mean_a']:.4f} | {s['mean_b']:.4f} "
            f"| {s['diff']:+.4f} | {ci_str} | {format_p(s['p_value'])} |"
        )
    s = overall_stats
    ci_str = f"[{s['ci_95'][0]:+.4f}, {s['ci_95'][1]:+.4f}]"
    print(
        f"| **overall** | **{s['n_windows']}** | **{s['mean_a']:.4f}** | **{s['mean_b']:.4f}** "
        f"| **{s['diff']:+.4f}** | **{ci_str}** | **{format_p(s['p_value'])}** |"
    )

    if args.out_json:
        out_path = os.path.abspath(args.out_json)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        payload = {
            "dir_a": args.dir_a,
            "dir_b": args.dir_b,
            "data": os.path.basename(data_dir),
            "window_length": T,
            "vocab": VOCAB,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "domains": domain_stats,
            "overall": overall_stats,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
