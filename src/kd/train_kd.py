"""
Multi-teacher knowledge distillation (KD): one dense student learns all four domains from the four experts.

Every micro-batch is drawn from a single domain's pool, so its teacher is known: that domain's expert
(optionally mixed with the generalist). The teacher scores the batch under no_grad and the student trains on

    loss = alpha * tau^2 * KL(teacher_tau || student_tau) + (1 - alpha) * CE(student, next token)

alpha = 0 is plain next-token fine-tuning on the same data mix (the CE baseline: no teacher forward is run),
alpha = 1 is pure distillation; --alpha-end anneals alpha linearly over the run (BAM's teacher annealing), and
--teacher-select mince picks, per sequence, whichever expert predicts it best (FuseLLM's MinCE). The student starts from the generalist (or the seed) and keeps the provided
architecture, so it is saved as model.bin in the released format and loaded by solutions/gpt_model_def.py.

The last --val-tokens of every pool file are held out (never trained on) as an internal validation split for
choosing settings; the dev set is only scored when --dev-every is set (for loss-vs-compute curves, never for
training or for the final recipe).

    python3 src/kd/train_kd.py --out runs/kd_smoke --steps 20 --val-every 10 --log-every 1   # smoke test
    python3 src/kd/train_kd.py --out runs/kd                                                 # full run
    python3 src/kd/train_kd.py --out runs/ce --alpha 0                                       # CE baseline
    python3 code/create_submission.py runs/kd

Writes <out>/model.bin, model_def.py, train.log and metrics.jsonl (one JSON line per evaluation, with
elapsed wall-clock time from the start of the script, for plotting loss against A10G-hours).
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

START = time.time()  # the 2-hour limit counts everything, model loading included

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
import data  # noqa: E402
import gpt  # noqa: E402
from create_submission import file_loss  # noqa: E402  the leaderboard's own metric

DOMAINS = ["math", "code", "medicine", "history"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--models", default=os.path.join(ROOT, "models"), help="directory of the provided checkpoints")
    p.add_argument("--pool", default=os.path.join(ROOT, "pool"), help="directory of the training pools")
    p.add_argument("--dev", default=os.path.join(ROOT, "dev"), help="directory of the dev set (only with --dev-every)")
    # optimisation
    p.add_argument("--steps", type=int, default=2000, help="optimizer steps")
    p.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass (lower it if out of memory)")
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=100, help="steps of linear warmup, then linear decay to zero")
    p.add_argument("--weight-decay", type=float, default=0.3816, help="the provided models' own weight decay")
    # distillation
    p.add_argument("--alpha", type=float, default=1.0, help="weight of the KD loss; 1 - alpha goes to next-token CE")
    p.add_argument("--alpha-end", type=float, default=None,
                   help="teacher annealing (BAM): alpha moves linearly from --alpha to this by the last step")
    p.add_argument("--teacher-select", choices=["domain", "mince"], default="domain",
                   help="domain: the batch's own expert; mince: per sequence, the expert with the lowest "
                        "next-token loss (FuseLLM's MinCE), which runs all four experts (about 2x slower)")
    p.add_argument("--tau", type=float, default=1.0, help="distillation temperature")
    p.add_argument("--generalist-weight", type=float, default=0.0,
                   help="teacher = (1 - w) * domain expert + w * generalist, mixed in probability space")
    p.add_argument("--init", default="generalist",
                   help="student initialisation: 'generalist', 'seed', or a path to a released-format checkpoint")
    # evaluation and logging
    p.add_argument("--val-tokens", type=int, default=1_000_000, help="tokens held out from the end of each pool")
    p.add_argument("--val-eval-tokens", type=int, default=262_144,
                   help="held-out tokens per domain scored at each periodic evaluation (and all at the end)")
    p.add_argument("--val-every", type=int, default=250, help="steps between held-out evaluations (0: only at the end)")
    p.add_argument("--dev-every", type=int, default=0,
                   help="steps between dev-set evaluations, for loss-vs-compute curves (0: never)")
    p.add_argument("--eval-batch", type=int, default=4, help="windows per forward pass when evaluating")
    p.add_argument("--log-every", type=int, default=10, help="steps between log lines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="torch.compile the student and the teachers")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    # ---- 1. Settings ---------------------------------------------------------------------------------
    args = parse_args()
    assert args.batch_size % args.micro_batch == 0, "--batch-size must be a multiple of --micro-batch"
    if args.alpha_end is None:
        args.alpha_end = args.alpha
    assert 0.0 <= args.alpha <= 1.0 and 0.0 <= args.alpha_end <= 1.0 and args.tau > 0
    assert 0.0 <= args.generalist_weight <= 1.0
    assert args.teacher_select == "domain" or args.generalist_weight == 0, "mince picks among the experts only"
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi, and install torch==2.10.0 as in the README")
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")
    metrics_file = open(os.path.join(args.out, "metrics.jsonl"), "w")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- 2. Models: the student, and the frozen teachers --------------------------------------------
    def checkpoint(name):
        return os.path.join(args.models, f"{name}.bin")

    init_path = checkpoint(args.init) if args.init in ("generalist", "seed") else args.init
    header = gpt.read_header(init_path)  # keeps the muP fields when the student is saved
    model = gpt.load(init_path, device).train()
    seq_len = model.config.block_size
    log(f"student: {sum(p.numel() for p in model.parameters()):,} parameters from {init_path}")

    use_teacher = max(args.alpha, args.alpha_end) > 0
    w_gen = args.generalist_weight
    teachers = {}
    if use_teacher:
        if w_gen < 1:
            teachers.update({d: gpt.load(checkpoint(f"expert_{d}"), device).eval() for d in DOMAINS})
        if w_gen > 0:
            teachers["generalist"] = gpt.load(checkpoint("generalist"), device).eval()
        for t in teachers.values():
            t.requires_grad_(False)
        log(f"teachers: {sorted(teachers)} (generalist weight {w_gen})")

    train_model = torch.compile(model) if args.compile else model  # evaluation uses the uncompiled module
    run_teacher = {k: (torch.compile(t) if args.compile else t) for k, t in teachers.items()}

    # ---- 3. Data: the pools, minus a held-out tail per domain ---------------------------------------
    train_pools, val_pools = {}, {}
    for d in DOMAINS:
        tokens = data.read_tokens(os.path.join(args.pool, f"{d}.bin"))
        assert len(tokens) > args.val_tokens + 10 * seq_len, f"pool/{d}.bin is too small for --val-tokens"
        train_pools[d], val_pools[d] = tokens[:-args.val_tokens], tokens[-args.val_tokens:]
    dev_sets = ({d: data.read_tokens(os.path.join(args.dev, f"{d}.bin")) for d in DOMAINS}
                if args.dev_every > 0 else {})
    log("data: " + ", ".join(f"{d} {len(train_pools[d]):,} train / {len(val_pools[d]):,} held out" for d in DOMAINS))

    def get_batch(d, n):
        """n random windows of seq_len + 1 tokens from domain d's training part: inputs and targets."""
        pool = train_pools[d]
        starts = rng.integers(len(pool) - seq_len - 1, size=n)
        xy = torch.from_numpy(np.stack([pool[s:s + seq_len + 1] for s in starts]).astype(np.int64)).to(device)
        return xy[:, :-1], xy[:, 1:]

    accum = args.batch_size // args.micro_batch  # forward passes per step

    def domain_order():
        """The domain of each micro-batch in one step: exactly balanced when accum is a multiple of 4."""
        if accum % len(DOMAINS) == 0:
            order = np.repeat(np.arange(len(DOMAINS)), accum // len(DOMAINS))
            rng.shuffle(order)
            return [DOMAINS[i] for i in order]
        return [DOMAINS[i] for i in rng.integers(len(DOMAINS), size=accum)]

    # ---- 4. Teacher targets ---------------------------------------------------------------------------
    @torch.no_grad()  # not inference_mode: the targets are saved for the student's backward pass
    def teacher_logprobs(d, x):
        """log p_teacher(. | context) at temperature tau, [batch * length, vocab] in float32."""
        parts = []
        if w_gen < 1:
            parts.append((1 - w_gen, run_teacher[d]))
        if w_gen > 0:
            parts.append((w_gen, run_teacher["generalist"]))
        logp = None
        for weight, teacher in parts:
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = teacher(x)
            lp = F.log_softmax(logits.float().flatten(0, 1) / args.tau, dim=-1)
            del logits
            lp = lp + math.log(weight) if weight < 1 else lp
            logp = lp if logp is None else torch.logaddexp(logp, lp)
        return logp

    @torch.no_grad()
    def mince_logprobs(x, y):
        """Per sequence, the expert with the lowest next-token loss on it: (log probs [batch * length, vocab]
        at temperature tau, index into DOMAINS of each sequence's chosen expert)."""
        best_logp = best_ce = choice = None
        for i, e in enumerate(DOMAINS):
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = run_teacher[e](x)
            lp = F.log_softmax(logits.float() / args.tau, dim=-1)  # [batch, length, vocab]
            if args.tau == 1:
                ce = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1).mean(1)
            else:
                ce = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none").mean(1)
            del logits
            if best_logp is None:
                best_logp, best_ce, choice = lp, ce, torch.zeros_like(y[:, 0])
                continue
            for b in (ce < best_ce).nonzero().flatten().tolist():  # row by row: no second full-size buffer
                best_logp[b].copy_(lp[b])
                best_ce[b], choice[b] = ce[b], i
            del lp
        return best_logp.flatten(0, 1), choice

    # ---- 5. Optimizer: AdamW with the muP groups, linear warmup then linear decay to zero -------------
    optimizer = torch.optim.AdamW(gpt.optimizer_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95),
                                  eps=1e-8, fused=device == "cuda")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * (1 - (step - args.warmup) / max(1, args.steps - args.warmup))

    def alpha_at(step):
        return args.alpha + (args.alpha_end - args.alpha) * step / max(1, args.steps - 1)

    # ---- 6. Evaluation: the leaderboard's metric on held-out pool tokens (and optionally dev) ---------
    tokens_seen = 0
    eval_seconds = [0.0]  # time spent evaluating, left out of the per-step timing

    def evaluate(step, split, sets, max_tokens=None):
        eval_start = time.time()
        model.eval()
        losses = {d: file_loss(model, toks if max_tokens is None else toks[:max_tokens + 1], args.eval_batch, device)
                  for d, toks in sets.items()}
        model.train()
        eval_seconds[0] += time.time() - eval_start
        mean = sum(losses.values()) / len(losses)
        elapsed = time.time() - START
        log(f"eval {split:<5} step {step} | " + " | ".join(f"{d} {v:.4f}" for d, v in losses.items())
            + f" | mean {mean:.4f} | {elapsed:.0f}s")
        metrics_file.write(json.dumps({"step": step, "tokens": tokens_seen, "elapsed_s": round(elapsed, 1),
                                       "a10g_hours": round(elapsed / 3600, 4), "split": split, "losses": losses,
                                       "mean": mean}) + "\n")
        metrics_file.flush()

    # ---- 7. Train loop ----------------------------------------------------------------------------------
    log(f"setup done in {time.time() - START:.0f}s; {accum} micro-batches of {args.micro_batch} per step")
    train_start = time.time()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step) * group["lr_mult"]  # muP: hidden matrices get lr / width_mult
        alpha = alpha_at(step)
        stats = {"loss": 0.0, "kd": 0.0, "ce": 0.0, "teacher_ce": 0.0, "own_teacher": 0.0}
        for d in domain_order():
            x, y = get_batch(d, args.micro_batch)
            target = y.reshape(-1)
            logp_t = None
            if use_teacher and args.teacher_select == "mince":
                logp_t, choice = mince_logprobs(x, y)
                stats["own_teacher"] += (choice == DOMAINS.index(d)).float().mean().item() / accum
            elif use_teacher:
                logp_t = teacher_logprobs(d, x)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = train_model(x)
            logits = logits.float().flatten(0, 1)
            logp_s = F.log_softmax(logits / args.tau, dim=-1) if use_teacher else None
            loss = 0.0
            if use_teacher:
                kd = F.kl_div(logp_s, logp_t, log_target=True, reduction="batchmean") * args.tau ** 2
                loss = loss + alpha * kd
                stats["kd"] += kd.item() / accum
            if alpha < 1 or not use_teacher:
                ce = F.nll_loss(logp_s, target) if (use_teacher and args.tau == 1) else F.cross_entropy(logits, target)
                loss = loss + (1 - alpha) * ce
                stats["ce"] += ce.item() / accum
            else:  # pure KD: still report the student's next-token loss on this batch
                with torch.no_grad():
                    lp = logp_s if args.tau == 1 else F.log_softmax(logits, dim=-1)
                    stats["ce"] += F.nll_loss(lp, target).item() / accum
            if use_teacher and args.tau == 1:
                stats["teacher_ce"] += F.nll_loss(logp_t, target).item() / accum
            (loss / accum).backward()
            stats["loss"] += loss.item() / accum
            del logits, logp_s, logp_t, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens_seen += args.batch_size * seq_len

        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            per_step = (time.time() - train_start - eval_seconds[0]) / done
            eta = per_step * (args.steps - done)
            line = f"step {done}/{args.steps} | loss {stats['loss']:.4f} | ce {stats['ce']:.4f}"
            if use_teacher:
                line += f" | kd {stats['kd']:.4f}"
                if args.tau == 1:
                    line += f" | teacher_ce {stats['teacher_ce']:.4f}"
                if args.alpha_end != args.alpha:
                    line += f" | alpha {alpha:.3f}"
                if args.teacher_select == "mince":
                    line += f" | own_teacher {stats['own_teacher']:.2f}"
            log(line + f" | lr {lr_at(step):.2e} | {per_step:.2f}s/step | elapsed {time.time() - START:.0f}s"
                + f" | eta {eta:.0f}s")
        if args.val_every and done % args.val_every == 0 and done < args.steps:
            evaluate(done, "val", val_pools, args.val_eval_tokens)
        if args.dev_every and done % args.dev_every == 0 and done < args.steps:
            evaluate(done, "dev", dev_sets)

    # ---- 8. Save: the weights in the released format, and the model definition --------------------------
    gpt.write_checkpoint(os.path.join(args.out, "model.bin"), header, dict(model.named_parameters()),
                         dtype=torch.float32)
    shutil.copy(os.path.join(ROOT, "solutions", "gpt_model_def.py"), os.path.join(args.out, "model_def.py"))
    log(f"saved {args.out}/model.bin and model_def.py | total {time.time() - START:.0f}s "
        f"({(time.time() - START) / 3600:.3f} A10G-hours)")
    # after saving, so the recipe's output exists even if this is cut short; "val" is the same subset as the
    # periodic evaluations (comparable along the run), "val_full" all held-out tokens
    evaluate(args.steps, "val", val_pools, args.val_eval_tokens)
    evaluate(args.steps, "val_full", val_pools)
    if args.dev_every:
        evaluate(args.steps, "dev", dev_sets)


if __name__ == "__main__":
    main()
