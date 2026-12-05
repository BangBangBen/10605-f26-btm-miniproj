"""
Diagnostics for merging: how far apart are the experts, and what does shrinking a task vector cost?

    python3 scripts/diagnose.py --out runs/diagnose            # poolval, ~10 A10G-minutes
    python3 scripts/diagnose.py --out runs/diagnose_dev --split dev --skip-interp

Writes <out>/diagnose.json and <out>/diagnose.txt with
  1. loss table: 6 provided models x 4 domains
  2. task vectors tau_i = model_i - seed: norm per tensor kind, relative norm |tau| / |seed|,
     pairwise cosine similarity (whole model and per tensor kind) and per-layer cosine
  3. interpolation seed -> model at alpha in {0.25, 0.5, 0.75} on every domain
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src", "common"), os.path.join(ROOT, "src", "merging")]
import evalkit  # noqa: E402
from merge import KINDS, param_kind  # noqa: E402

VEC = ["generalist", "expert_math", "expert_code", "expert_medicine", "expert_history"]


def layer_of(name):
    parts = name.split(".")
    return int(parts[2]) if len(parts) > 2 and parts[1] == "h" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="poolval", choices=["poolval", "dev"])
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--skip-interp", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    lines, result = [], {}

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    header, P = evalkit.load_all_params(device)
    model = evalkit.empty_model(header, device)
    windows = evalkit.load_windows(args.split, args.windows, device)
    seed = P["seed"]

    # 1. loss table
    log(f"== 1. losses on {args.split} ({args.windows} windows/domain)")
    result["losses"] = {}
    for name in evalkit.MODELS:
        evalkit.load_params_into(model, P[name])
        _, means, mean = evalkit.evaluate(model, windows, args.batch)
        result["losses"][name] = {**means, "mean": mean}
        log(f"  {name:<17} {evalkit.format_losses(means, mean)}")
    oracle = sum(result["losses"][f"expert_{d}"][d] for d in evalkit.DOMAINS) / 4
    result["oracle"] = oracle
    log(f"  {'oracle':<17} each domain scored by its own expert: mean {oracle:.4f}")

    # 2. task vector geometry
    log("\n== 2. task vectors tau = model - seed")
    with torch.no_grad():
        tau = {m: {k: (P[m][k] - seed[k]).flatten() for k in seed} for m in VEC}

        def dot(a, b, pred):
            return sum(float((tau[a][k] * tau[b][k]).sum()) for k in seed if pred(k))

        stats = {}
        log("  relative norm |tau| / |seed| per kind:")
        log("  " + " " * 17 + "".join(f"{k:>9}" for k in KINDS + ["all"]))
        for m in VEC:
            row = {}
            for kind in KINDS + ["all"]:
                pred = (lambda k: True) if kind == "all" else (lambda k, kind=kind: param_kind(k) == kind)
                tn = dot(m, m, pred) ** 0.5
                sn = sum(float((seed[k].flatten() ** 2).sum()) for k in seed if pred(k)) ** 0.5
                row[kind] = {"norm": tn, "relative": tn / max(sn, 1e-12)}
            stats[m] = row
            log(f"  {m:<17}" + "".join(f"{row[k]['relative']:>9.4f}" for k in KINDS + ["all"]))
        result["norms"] = stats

        cos = {}
        log("\n  cosine(tau_a, tau_b) on all / emb / attn / mlp / norm:")
        for i, a in enumerate(VEC):
            for b in VEC[i + 1:]:
                row = {}
                for kind in ["all"] + KINDS:
                    pred = (lambda k: True) if kind == "all" else (lambda k, kind=kind: param_kind(k) == kind)
                    row[kind] = dot(a, b, pred) / max((dot(a, a, pred) * dot(b, b, pred)) ** 0.5, 1e-12)
                cos[f"{a}|{b}"] = row
                log(f"  {a:>15} vs {b:<17}" + " ".join(f"{row[k]:>7.3f}" for k in ["all"] + KINDS))
        result["cosine"] = cos

        n_layer = model.config.n_layer
        experts = [m for m in VEC if m.startswith("expert")]
        log("\n  mean pairwise cosine between the 4 experts, per layer:")
        per_layer = []
        for layer in range(n_layer):
            vals = []
            for i, a in enumerate(experts):
                for b in experts[i + 1:]:
                    pred = lambda k, layer=layer: layer_of(k) == layer
                    vals.append(dot(a, b, pred) / max((dot(a, a, pred) * dot(b, b, pred)) ** 0.5, 1e-12))
            per_layer.append(sum(vals) / len(vals))
        log("  " + " ".join(f"L{i}:{v:.3f}" for i, v in enumerate(per_layer)))
        result["expert_cosine_per_layer"] = per_layer
        del tau

    # 3. interpolation
    if not args.skip_interp:
        log("\n== 3. interpolation seed + alpha * tau_m")
        result["interp"] = {}
        for m in VEC:
            result["interp"][m] = {}
            for alpha in [0.25, 0.5, 0.75]:
                params = {k: seed[k] + alpha * (P[m][k] - seed[k]) for k in seed}
                evalkit.load_params_into(model, params)
                del params
                _, means, mean = evalkit.evaluate(model, windows, args.batch)
                result["interp"][m][str(alpha)] = {**means, "mean": mean}
                log(f"  {m:<17} a={alpha:<4} {evalkit.format_losses(means, mean)}")

    log(f"\ntotal {time.time() - t0:.0f}s on {device}")
    json.dump(result, open(os.path.join(args.out, "diagnose.json"), "w"), indent=2)
    open(os.path.join(args.out, "diagnose.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
