"""
Method: multi-teacher distillation from the four experts into one GPT-2 small (function-space merging).

Weight-space merges fail (docs/task_vector/results.md): the experts sit in different basins. Instead the
student (initialised from the generalist, or from a merge) is trained on pool_train with, per domain batch,
that domain's expert as teacher:

    loss = (1 - alpha) * CE(student, next token) + alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T))

alpha = 0 is the control: plain continued training on the same tokens.

    python3 src/distill/distill.py --out runs/kd_a05 --alpha 0.5 --steps 300           # pilot, ~12 min
    python3 src/distill/distill.py --out runs/kd_ce  --alpha 0.0 --steps 300           # control
    python3 code/create_submission.py runs/kd_a05

Every micro-batch comes from one domain (round robin), so one teacher forward per micro-batch.
Writes model.bin (released format), model_def.py, train.log and curve.jsonl (poolval loss vs tokens and
GPU-seconds, for the loss-vs-compute plot).
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "common"), os.path.join(os.path.dirname(HERE), "merging")]
import evalkit  # noqa: E402
import gpt  # noqa: E402
from merge import MergeConfig, merge  # noqa: E402
sys.path.insert(0, HERE)
from fused_loss import fused_distill_loss  # noqa: E402

DOMAINS = evalkit.DOMAINS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="generalist",
                   help="generalist | seed | expert_<d> | a MergeConfig JSON (merge as initialisation)")
    p.add_argument("--alpha", type=float, default=0.5, help="weight of the KL term (0 = CE only)")
    p.add_argument("--temp", type=float, default=1.0, help="distillation temperature")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.0, help="final lr as a fraction of peak")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--weight-decay", type=float, default=0.3816)
    p.add_argument("--domain-weights", default="1,1,1,1", help="sampling weights math,code,medicine,history")
    p.add_argument("--eval-every", type=int, default=50, help="steps between poolval evaluations")
    p.add_argument("--eval-windows", type=int, default=16, help="poolval windows/domain for the curve")
    p.add_argument("--final-eval-windows", type=int, default=64)
    p.add_argument("--compile", action="store_true", help="torch.compile the student and the teachers")
    p.add_argument("--loss-impl", default="autograd", choices=["autograd", "fused"],
                   help="fused: chunked closed-form CE+KL gradient (src/distill/fused_loss.py), faster")
    p.add_argument("--schedule", default="round", choices=["round", "deficit"],
                   help="micro-batch domains: round = per-step rounding (ignores small weight differences), "
                        "deficit = exact long-run proportions")
    p.add_argument("--teacher-bf16", action="store_true", help="store teacher weights in bf16 (faster, less memory)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    assert args.batch_size % args.micro_batch == 0
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cpu only for smoke tests
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    wall0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")
    curve_file = open(os.path.join(args.out, "curve.jsonl"), "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- models ------------------------------------------------------------------------------------------
    header, P = evalkit.load_all_params("cpu")
    if args.init in P:
        init_params = P[args.init]
    else:
        cfg = MergeConfig.from_dict(json.loads(args.init))
        init_params = merge(cfg, P["seed"], P["generalist"], {d: P[f"expert_{d}"] for d in DOMAINS})
    student = evalkit.load_params_into(evalkit.empty_model(header, "cpu"), init_params).to(device).train()
    teachers = {}
    if args.alpha > 0:
        for d in DOMAINS:
            t = evalkit.load_params_into(evalkit.empty_model(header, "cpu"), P[f"expert_{d}"])
            t = t.to(device).eval().requires_grad_(False)  # fp32 weights, bf16 autocast
            if args.teacher_bf16:
                t = t.to(torch.bfloat16)
            teachers[d] = torch.compile(t) if args.compile else t
    del P, init_params
    fwd = torch.compile(student) if args.compile else student
    log(f"student init={args.init}, {sum(p.numel() for p in student.parameters()):,} params; "
        f"{len(teachers)} teachers")

    # ---- data --------------------------------------------------------------------------------------------
    pools = {d: evalkit.pool_train(d) for d in DOMAINS}
    rng = np.random.default_rng(args.seed)
    T = evalkit.T
    dw = np.array([float(x) for x in args.domain_weights.split(",")])
    dw = dw / dw.sum()
    accum = args.batch_size // args.micro_batch

    seen = np.zeros(len(DOMAINS))

    def domain_schedule():
        """Domains of the accum micro-batches of one step."""
        if args.schedule == "deficit":  # pick the domain furthest below its target share, every micro-batch
            doms = []
            for _ in range(accum):
                i = int(np.argmax(dw * (seen.sum() + 1) - seen))
                seen[i] += 1
                doms.append(DOMAINS[i])
            return doms
        counts = np.floor(dw * accum).astype(int)
        for i in np.argsort(-(dw * accum - counts))[:accum - counts.sum()]:
            counts[i] += 1
        doms = [DOMAINS[i] for i, c in enumerate(counts) for _ in range(c)]
        rng.shuffle(doms)
        return doms

    def get_batch(domain, n):
        pool = pools[domain]
        starts = rng.integers(0, len(pool) - T - 1, size=n)
        xy = torch.from_numpy(np.stack([pool[s:s + T + 1] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
        return xy[:, :-1], xy[:, 1:]

    eval_windows = evalkit.load_windows("poolval", args.eval_windows, device)

    # ---- optimizer ---------------------------------------------------------------------------------------
    opt = torch.optim.AdamW(gpt.optimizer_groups(student, args.weight_decay), lr=args.lr, betas=(0.9, 0.95),
                            eps=1e-8, fused=device == "cuda")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * (1 - frac))

    def evaluate(step, tokens, train_seconds, windows=eval_windows, tag="curve"):
        student.eval()
        _, means, mean = evalkit.evaluate(student, windows, batch=8)
        student.train()
        rec = {"step": step, "tokens": tokens, "train_seconds": round(train_seconds, 1),
               "a10g_hours": round(train_seconds / 3600, 4), "poolval": means, "mean": mean, "tag": tag}
        curve_file.write(json.dumps(rec) + "\n")
        curve_file.flush()
        log(f"[eval {tag}] step {step} | {evalkit.format_losses(means, mean)}")
        return mean

    # ---- train -------------------------------------------------------------------------------------------
    setup_seconds = time.time() - wall0
    log(f"setup {setup_seconds:.0f}s")
    train_seconds, tokens = 0.0, 0
    evaluate(0, 0, 0.0)
    dom_kl = {d: 0.0 for d in DOMAINS}
    dom_n = {d: 0 for d in DOMAINS}
    for step in range(args.steps):
        sync()
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["lr_mult"]
        stats = {"ce": 0.0, "kl": 0.0}
        for d in domain_schedule():
            x, y = get_batch(d, args.micro_batch)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = fwd(x)
            if args.loss_impl == "fused":
                t_logits = None
                if args.alpha > 0:
                    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                        t_logits = teachers[d](x)
                    t_logits = t_logits.view(-1, t_logits.size(-1))
                loss, ce, kl = fused_distill_loss(logits.view(-1, logits.size(-1)), t_logits, y.reshape(-1),
                                                  args.alpha, args.temp)
                (loss / accum).backward()
                stats["ce"] += ce.detach() / accum
                stats["kl"] += kl.detach() / accum
                dom_kl[d] += kl.detach()
                dom_n[d] += 1
                del logits, t_logits
                continue
            logits = logits.float().view(-1, logits.size(-1))
            ce = F.cross_entropy(logits, y.reshape(-1))
            loss = (1 - args.alpha) * ce
            if args.alpha > 0:
                with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                    t_logits = teachers[d](x)
                t_logp = F.log_softmax(t_logits.float().view(-1, t_logits.size(-1)) / args.temp, -1)
                s_logp = F.log_softmax(logits / args.temp, -1)
                kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") * args.temp ** 2
                loss = loss + args.alpha * kl
                stats["kl"] += kl.item() / accum
                dom_kl[d] += kl.item()
                dom_n[d] += 1
                del t_logits, t_logp, s_logp
            (loss / accum).backward()
            stats["ce"] += ce.item() / accum
            del logits
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync()
        train_seconds += time.time() - t0
        tokens += args.batch_size * T
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            stats = {k: float(v) for k, v in stats.items()}
            if args.alpha > 0:
                log("  kl by domain: " + " ".join(f"{d} {float(dom_kl[d]) / max(dom_n[d], 1):.3f}" for d in DOMAINS)
                    + " | micro-batches " + " ".join(str(dom_n[d]) for d in DOMAINS))
                dom_kl = {d: 0.0 for d in DOMAINS}
                dom_n = {d: 0 for d in DOMAINS}
            log(f"step {step + 1}/{args.steps} | ce {stats['ce']:.4f} | kl {stats['kl']:.4f} | lr {lr_at(step):.2e} "
                f"| {tokens / 1e6:.1f}M tok | {tokens / max(train_seconds, 1e-9):,.0f} tok/s "
                f"| mem {(torch.cuda.max_memory_allocated() if device == 'cuda' else 0) / 2**30:.1f}GB | wall {time.time() - wall0:.0f}s")
        if (step + 1) % args.eval_every == 0 and step + 1 < args.steps:
            evaluate(step + 1, tokens, train_seconds)

    # ---- final eval and save -----------------------------------------------------------------------------
    final_windows = evalkit.load_windows("poolval", args.final_eval_windows, device)
    evaluate(args.steps, tokens, train_seconds, windows=final_windows, tag="final")
    gpt.save(student, os.path.join(args.out, "model.bin"), header)
    shutil.copy(os.path.join(evalkit.REPO, "solutions", "gpt_model_def.py"), os.path.join(args.out, "model_def.py"))
    total = time.time() - wall0
    log(f"saved {args.out}/model.bin | train {train_seconds:.0f}s ({train_seconds / 3600:.3f} A10G-h) "
        f"| total wall {total:.0f}s ({total / 3600:.3f} h) | {tokens / 1e6:.1f}M tokens")


if __name__ == "__main__":
    main()
