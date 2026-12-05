"""
Final recipe: multi-teacher distillation (alpha = 1) from the four experts into the generalist.
One script from the provided files to the output directory; must finish in 2 hours on a g5.xlarge.

    python3 src/distill/final_recipe.py --out runs/final
    python3 code/create_submission.py runs/final

Settings were chosen from the 300-step pilots and the throughput benchmark (docs/distill/results.md):
alpha 1.0 beat 0.5 and CE-only; lr 3e-4 beat 1e-4; ~20.3k tokens/s on an A10G without torch.compile,
so 1,800 steps x 32 x 2,048 = 118M tokens is about 1.61 h of training plus ~3 min of loading and evaluation.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import distill  # noqa: E402

FINAL = ["--init", "generalist", "--alpha", "1.0", "--temp", "1.0", "--steps", "1800", "--batch-size", "32",
         "--micro-batch", "4", "--lr", "3e-4", "--warmup", "100", "--min-lr-frac", "0.0",
         "--domain-weights", "1,1,1,1", "--eval-every", "100", "--eval-windows", "16", "--seed", "0"]

if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + FINAL + sys.argv[1:]  # e.g. --out runs/final
    distill.main()
