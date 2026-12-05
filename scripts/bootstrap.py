"""
Paired bootstrap over dev windows for the loss difference B - A (negative = B is better).

    python3 scripts/bootstrap.py runs/generalist/windows_dev.npz runs/ta_best/windows_dev.npz
    python3 scripts/bootstrap.py A.npz B.npz C.npz ...      # every file against the first

Windows are resampled with replacement within each domain (stratified), the same indices for both models,
and the score is the mean over domains of the per-domain window mean, as on the leaderboard.
Prints the observed difference and the 95% percentile interval, overall and per domain.
"""

import argparse

import numpy as np

DOMAINS = ["math", "code", "medicine", "history"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    base = np.load(args.files[0])
    for path in args.files[1:]:
        other = np.load(path)
        rng = np.random.default_rng(args.seed)
        per_domain, boot_total = {}, np.zeros(args.n)
        for d in DOMAINS:
            diff = other[d] - base[d]
            assert diff.shape == base[d].shape, f"{d}: window counts differ"
            idx = rng.integers(0, len(diff), size=(args.n, len(diff)))
            boot = diff[idx].mean(1)
            per_domain[d] = (diff.mean(), *np.percentile(boot, [2.5, 97.5]))
            boot_total += boot / len(DOMAINS)
        obs = np.mean([v[0] for v in per_domain.values()])
        lo, hi = np.percentile(boot_total, [2.5, 97.5])
        print(f"{path}  minus  {args.files[0]}")
        print(f"  mean     {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
        for d, (m, a, b) in per_domain.items():
            print(f"  {d:<8} {m:+.4f}  95% CI [{a:+.4f}, {b:+.4f}]")


if __name__ == "__main__":
    main()
