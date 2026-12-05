"""
Paired bootstrap confidence intervals for dev-loss differences, over dev windows.

Every model is scored on the same windows (scripts/window_losses.py), so the difference between two models is
taken window by window, and windows are resampled with replacement within each domain (the score weights the
four domains equally). The interval is the percentile interval of the resampled score differences.

    python3 scripts/window_losses.py models/generalist.bin --out runs/generalist
    python3 scripts/window_losses.py runs/kd2000
    python3 scripts/bootstrap.py runs/generalist runs/ce800 runs/kd500 runs/kd2000

The first argument is the reference; each later one is compared against it (difference = model - reference,
negative = better). Arguments are run directories holding windows_<data>.json, or the JSON files themselves.
"""

import argparse
import json
import os

import numpy as np


def load(path, data):
    if os.path.isdir(path):
        path = os.path.join(path, f"windows_{data}.json")
    with open(path) as f:
        losses = json.load(f)["losses"]
    return {d: np.asarray(v, dtype=np.float64) for d, v in losses.items()}


def score(losses):
    """The leaderboard score: mean over domains of the mean window loss."""
    return float(np.mean([v.mean() for v in losses.values()]))


def paired_bootstrap(ref, other, n, rng, level):
    """(point difference, low, high, share of resamples where other is better) for score(other) - score(ref),
    plus the same per domain."""
    domains = list(ref)
    assert list(other) == domains and all(len(ref[d]) == len(other[d]) for d in domains), "different windows"
    alpha = (1 - level) / 2
    per_domain, resampled = {}, np.zeros(n)
    for d in domains:
        diff = other[d] - ref[d]
        idx = rng.integers(0, len(diff), size=(n, len(diff)))
        means = diff[idx].mean(axis=1)  # one resampled mean difference per bootstrap draw
        resampled += means / len(domains)
        per_domain[d] = (float(diff.mean()), *np.quantile(means, [alpha, 1 - alpha]).tolist())
    point = score(other) - score(ref)
    low, high = np.quantile(resampled, [alpha, 1 - alpha]).tolist()
    return (point, low, high, float((resampled < 0).mean())), per_domain


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", help="the model every other one is compared against")
    parser.add_argument("models", nargs="+", help="models to compare with the reference")
    parser.add_argument("--data", default="dev", help="which windows_<data>.json to read")
    parser.add_argument("--n", type=int, default=10_000, help="bootstrap resamples")
    parser.add_argument("--level", type=float, default=0.95, help="confidence level")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ref = load(args.reference, args.data)
    pct = f"{args.level:.0%}"
    print(f"reference {args.reference}: score {score(ref):.4f} "
          f"({', '.join(f'{d} {len(v)}' for d, v in ref.items())} windows); {args.n:,} paired resamples\n")
    print(f"| model | score | diff vs ref | {pct} CI | P(better) | "
          + " | ".join(f"{d} diff [{pct} CI]" for d in ref) + " |")
    print("|---|---|---|---|---|" + "---|" * len(ref))
    for path in args.models:
        other = load(path, args.data)
        rng = np.random.default_rng(args.seed)  # the same resamples for every model
        (point, low, high, better), per_domain = paired_bootstrap(ref, other, args.n, rng, args.level)
        cells = " | ".join(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]" for m, lo, hi in per_domain.values())
        print(f"| {path} | {score(other):.4f} | {point:+.4f} | [{low:+.4f}, {high:+.4f}] | {better:.3f} | {cells} |")


if __name__ == "__main__":
    main()
