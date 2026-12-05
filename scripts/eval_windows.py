"""
Per-window losses of a solution directory, for paired bootstrap (scripts/bootstrap.py).
Same windows, dtype and loss as code/create_submission.py; works for any method's model_def.py.

    python3 scripts/eval_windows.py runs/ta_best                 # dev  -> runs/ta_best/windows_dev.npz
    python3 scripts/eval_windows.py runs/ta_best --split poolval # poolval -> windows_poolval.npz
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "common"))
import evalkit  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("--split", default="dev", choices=["dev", "poolval"])
    parser.add_argument("--windows", type=int, default=None, help="limit windows per domain (default: all)")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, os.path.abspath(args.directory))
    import model_def  # noqa: E402
    model = model_def.load_model(args.directory, device).eval()
    windows = evalkit.load_windows(args.split, args.windows, device)
    per, means, mean = evalkit.evaluate(model, windows, args.batch)
    out = os.path.join(args.directory, f"windows_{args.split}.npz")
    np.savez(out, **per)
    print(f"{args.split}: {evalkit.format_losses(means, mean)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
