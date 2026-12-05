"""
Per-window dev losses of one model, for paired bootstrap comparisons (scripts/bootstrap.py).

Scores exactly like code/create_submission.py (non-overlapping 2,048-token windows, bf16 autocast, the first
50,257 logits), but keeps the mean loss of every window instead of only the file mean. The mean over windows
equals create_submission's domain loss, since every window has the same number of tokens.

    python3 scripts/window_losses.py runs/kd2000                                  # a solution directory
    python3 scripts/window_losses.py models/generalist.bin --out runs/generalist  # a provided checkpoint

Writes <directory>/windows_<data>.json: {"source", "data", "losses": {domain: [per-window loss, ...]}, "mean"}.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import data  # noqa: E402
import gpt  # noqa: E402
from create_submission import DOMAINS, T, VOCAB, logits_of  # noqa: E402


@torch.no_grad()
def window_losses(model, tokens, batch, device):
    """Mean next-token cross-entropy of each non-overlapping T-token window of the file."""
    n = (len(tokens) - 1) // T
    tokens = torch.from_numpy(tokens[:n * T + 1].astype("int64")).to(device)
    out = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = tokens[start * T:(start + b) * T + 1]
        x, y = chunk[:-1].view(b, T), chunk[1:].view(b, T)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = logits_of(model, x)
        loss = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="none")
        out.extend(loss.view(b, T).mean(1).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="a solution directory (with model_def.py) or a released-format .bin checkpoint")
    parser.add_argument("--out", help="directory to write into (default: the solution directory)")
    parser.add_argument("--data", default=os.path.join(ROOT, "dev"), help="directory of <domain>.bin files")
    parser.add_argument("--batch", type=int, default=4, help="windows per forward pass")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.source.endswith(".bin"):
        model = gpt.load(args.source, args.device)
        out_dir = args.out or os.path.splitext(args.source)[0]
    else:
        sys.path.insert(0, os.path.abspath(args.source))
        import model_def  # the solution's own model definition
        model = model_def.load_model(args.source, args.device)
        out_dir = args.out or args.source
    model.eval()

    name = os.path.basename(os.path.abspath(args.data))
    losses = {d: window_losses(model, data.read_tokens(os.path.join(args.data, f"{d}.bin")), args.batch, args.device)
              for d in DOMAINS}
    means = {d: sum(v) / len(v) for d, v in losses.items()}
    mean = sum(means.values()) / len(means)
    print(" | ".join(f"{d} {v:.4f} ({len(losses[d])} windows)" for d, v in means.items()) + f" | mean {mean:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"windows_{name}.json")
    with open(path, "w") as f:
        json.dump({"source": args.source, "data": name, "losses": losses, "mean": mean}, f)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
