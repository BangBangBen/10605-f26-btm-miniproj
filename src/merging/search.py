"""
Hyper-parameter search for Task Arithmetic / TIES / DARE merges, scored on the held-out pool split
("poolval", the last 2M tokens of each pool file; never dev/).

    python3 src/merging/search.py --out runs/merge_search                  # all stages, ~1 A10G-hour
    python3 src/merging/search.py --out runs/merge_search --stages ref,ta  # just some stages
    python3 src/merging/search.py --out runs/merge_search --windows 32     # faster, noisier

Every evaluation is appended to <out>/results.jsonl as soon as it finishes; re-running the same command
skips what is already there, so an interrupted search resumes. At the end it writes <out>/summary.txt and
<out>/best.json (the best merge config, to pass to build.py).

Stages (in order; later ones start from the best result so far):
    ref     seed, generalist, the four experts
    ta      Task Arithmetic: (base, task-vector reference) x lam
    ties    TIES: (base, reference) x density x lam
    dare    DARE drop on top of TA and TIES, for the best (base, reference)
    refine  coordinate descent on per-expert weights and lam around the best merge
    ablate  the best merge with parts switched off (embeddings, norms, attention, MLP, TIES scope, +generalist)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "common")]
import evalkit  # noqa: E402
from merge import DOMAINS, MergeConfig, merge  # noqa: E402

BASES = [("seed", "seed"), ("generalist", "seed"), ("generalist", "generalist")]  # (base, tv reference)
TA_LAMS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TIES_DENSITIES = [0.1, 0.2, 0.4, 0.7, 1.0]
TIES_LAMS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
DARE_PS = [0.5, 0.7, 0.9]
DARE_TA_LAMS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stages", default="ref,ta,ties,dare,refine,ablate")
    parser.add_argument("--split", default="poolval", choices=["poolval", "dev"],
                        help="poolval for tuning; dev only to compare a few finished candidates")
    parser.add_argument("--windows", type=int, default=64, help="windows per domain (2,048 tokens each)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--refine-rounds", type=int, default=2)
    args = parser.parse_args()
    if args.split == "dev":
        print("WARNING: searching on dev is tuning on dev; use poolval for the search.", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "results.jsonl")
    log_file = open(os.path.join(args.out, "search.log"), "a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    # ---- load everything once --------------------------------------------------------------------------
    t0 = time.time()
    header, P = evalkit.load_all_params(device)
    experts = {d: P[f"expert_{d}"] for d in DOMAINS}
    model = evalkit.empty_model(header, device)
    windows = evalkit.load_windows(args.split, args.windows, device)
    log(f"loaded 6 models and {args.split} ({args.windows} windows/domain) on {device} in {time.time() - t0:.0f}s")

    done = {}
    if os.path.exists(results_path):
        for line in open(results_path):
            r = json.loads(line)
            if r["split"] == args.split and r["windows"] == args.windows:
                done[r["key"]] = r
        log(f"resuming: {len(done)} results already in {results_path}")

    def record(key, label, kind, cfg_dict, fn):
        if key in done:
            return done[key]
        start = time.time()
        params = fn()
        evalkit.load_params_into(model, params)
        del params
        _, means, mean = evalkit.evaluate(model, windows, args.batch)
        r = {"key": key, "label": label, "kind": kind, "config": cfg_dict, "split": args.split,
             "windows": args.windows, "losses": means, "mean": mean, "seconds": round(time.time() - start, 1)}
        with open(results_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[key] = r
        log(f"{label:<55} {evalkit.format_losses(means, mean)}  ({r['seconds']}s)")
        return r

    def run_ref(name):
        return record(f"ref:{name}", name, "ref", None, lambda: P[name])

    def run(cfg):
        return record(cfg.key(), cfg.short(), "merge", json.loads(cfg.key()),
                      lambda: merge(cfg, P["seed"], P["generalist"], experts))

    def best_merge(pred=lambda r: True):
        cands = [r for r in done.values() if r["kind"] == "merge" and pred(r)]
        return min(cands, key=lambda r: r["mean"]) if cands else None

    stages = args.stages.split(",")

    if "ref" in stages:
        log("== ref")
        for name in evalkit.MODELS:
            run_ref(name)

    if "ta" in stages:
        log("== ta")
        for base, ref in BASES:
            for lam in TA_LAMS:
                run(MergeConfig(method="ta", base=base, ref=ref, lam=lam))

    if "ties" in stages:
        log("== ties")
        for base, ref in BASES:
            for k in TIES_DENSITIES:
                for lam in TIES_LAMS:
                    run(MergeConfig(method="ties", base=base, ref=ref, density=k, lam=lam))

    if "dare" in stages:
        log("== dare")
        b = best_merge()
        base, ref = b["config"]["base"], b["config"]["ref"]
        for p in DARE_PS:
            for lam in DARE_TA_LAMS:
                run(MergeConfig(method="ta", base=base, ref=ref, dare_p=p, lam=lam))
            for lam in TIES_LAMS:
                run(MergeConfig(method="ties", base=base, ref=ref, dare_p=p, density=1.0, lam=lam))

    if "refine" in stages:
        log("== refine")
        cur = MergeConfig.from_dict(best_merge()["config"])
        cur_mean = done[cur.key()]["mean"]
        for _ in range(args.refine_rounds):
            improved = False
            for d in DOMAINS + ["lam"]:
                factors = [0.85, 0.93, 1.07, 1.15] if d == "lam" else [0.5, 0.75, 1.25, 1.5]
                for f in factors:
                    cand = MergeConfig.from_dict(json.loads(cur.key()))
                    if d == "lam":
                        cand.lam = round(cur.lam * f, 4)
                    else:
                        cand.weights[d] = round(cur.weights[d] * f, 4)
                    r = run(cand)
                    if r["mean"] < cur_mean - 1e-4:
                        cur, cur_mean, improved = cand, r["mean"], True
            if not improved:
                break

    if "ablate" in stages:
        log("== ablate")
        best = best_merge(lambda r: not r["config"].get("include_generalist")
                          and all(v == 1.0 for v in r["config"]["kind_scale"].values())
                          and r["config"].get("ties_scope", "all") == "all")
        for kind in ["emb", "norm", "attn", "mlp"]:
            cand = MergeConfig.from_dict(best["config"])
            cand.kind_scale[kind] = 0.0
            run(cand)
        cand = MergeConfig.from_dict(best["config"])
        cand.include_generalist = True
        run(cand)
        if best["config"]["method"] == "ties":
            cand = MergeConfig.from_dict(best["config"])
            cand.ties_scope = "matrices"
            run(cand)

    # ---- summary ----------------------------------------------------------------------------------------
    rows = sorted(done.values(), key=lambda r: r["mean"])
    lines = [f"split={args.split} windows/domain={args.windows}  ({len(rows)} evaluations)", ""]
    lines.append("references:")
    lines += [f"  {r['label']:<55} {evalkit.format_losses(r['losses'], r['mean'])}" for r in rows if r["kind"] == "ref"]
    lines.append("")
    lines.append("best per family:")
    for name, pred in [("ta", lambda c: c["method"] == "ta" and not c["dare_p"]),
                       ("ties", lambda c: c["method"] == "ties" and not c["dare_p"]),
                       ("dare+ta", lambda c: c["method"] == "ta" and c["dare_p"]),
                       ("dare+ties", lambda c: c["method"] == "ties" and c["dare_p"])]:
        b = best_merge(lambda r: pred(r["config"]))
        if b:
            lines.append(f"  {name:<10} {b['label']:<55} {evalkit.format_losses(b['losses'], b['mean'])}")
    lines.append("")
    lines.append("top 30 merges:")
    lines += [f"  {r['label']:<55} {evalkit.format_losses(r['losses'], r['mean'])}"
              for r in [r for r in rows if r["kind"] == "merge"][:30]]
    text = "\n".join(lines)
    open(os.path.join(args.out, "summary.txt"), "w").write(text + "\n")
    log("\n" + text)
    best = best_merge()
    if best:
        json.dump(best, open(os.path.join(args.out, "best.json"), "w"), indent=2)
        log(f"\nbest: {best['label']}  mean {best['mean']:.4f}  -> {args.out}/best.json")
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
