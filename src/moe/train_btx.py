"""
Branch-Train-Mix (BTX) Sparse MoE training script for CMU 10-605 GPT-2 mini-project.

Initializes a 4-expert Sparse MoE GPT-2 (BTXGPT) from the four released domain experts
(math, code, medicine, history) plus a configurable shared-layer initialization
("avg", "generalist", or "ckpt:<path>"), and trains with muP-aware AdamW, cosine LR decay,
optional Two-Stage router warmup, load-balancing auxiliary loss, and router z-loss.

Example:
    python3 src/moe/train_btx.py --out runs/btx_base --steps 500
    python3 src/moe/train_btx.py --out runs/btx_top2 --top2-layers 8,9,10,11 --router-warmup-steps 50
    python3 src/moe/train_btx.py --out runs/btx_kd --kd-alpha 1.0   # distill from the domain experts

With --kd-alpha > 0 the language-modelling loss is knowledge distillation (src/kd/kd_loss.py): each sequence's
domain expert is its teacher, and the loss is kd_alpha * KL(teacher || student) + (1 - kd_alpha) * CE; the
router's auxiliary and z losses are added as before.
"""

import argparse
import math
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict

# The distillation loss allocates several vocabulary-sized float32 buffers per micro-batch; with the default
# allocator they fragment the A10G's memory and can run out near its limit. Must be set before CUDA starts.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "code"), os.path.join(ROOT, "src", "moe"), os.path.join(ROOT, "src", "kd")]
import data  # noqa: E402
import gpt  # noqa: E402
from btx_model_def import BTXConfig, BTXGPT  # noqa: E402
from kd_loss import DomainTeachers, distill_loss  # noqa: E402  knowledge-distillation interface

DOMAINS = ["math", "code", "medicine", "history"]


def parse_args():
    """Parse command-line arguments for BTX MoE training and ablation runs."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--steps", type=int, default=500, help="optimizer steps")
    parser.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="minimum LR as a fraction of peak LR")
    parser.add_argument("--router-lr-mult", type=float, default=2.0, help="LR multiplier for router weights")
    parser.add_argument("--warmup", type=int, default=50, help="linear warmup steps before cosine decay")
    parser.add_argument(
        "--router-warmup-steps",
        type=int,
        default=0,
        help="Stage 1 steps where only router parameters train before unfreezing all weights",
    )
    parser.add_argument("--weight-decay", type=float, default=0.3816, help="base weight decay (muP-scaled)")
    parser.add_argument("--aux-coef", type=float, default=0.01, help="load-balancing auxiliary loss coefficient")
    parser.add_argument("--z-coef", type=float, default=0.001, help="router z-loss coefficient")
    parser.add_argument(
        "--shared-init",
        type=str,
        default="avg",
        help="shared layer init: 'avg', 'generalist', or 'ckpt:<path>'",
    )
    ln2_group = parser.add_mutually_exclusive_group()
    ln2_group.add_argument(
        "--per-expert-ln2",
        dest="per_expert_ln2",
        action="store_true",
        help="use dedicated ln_2 per expert (default)",
    )
    ln2_group.add_argument(
        "--shared-ln2",
        dest="per_expert_ln2",
        action="store_false",
        help="use a single shared ln_2 before MoE routing",
    )
    parser.set_defaults(per_expert_ln2=True)
    parser.add_argument(
        "--top2-layers",
        type=str,
        default="",
        help="comma-separated layer indices using top-2 routing, e.g. '8,9,10,11'",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=1_000_000,
        help="tokens reserved from the end of each pool/<domain>.bin for internal validation",
    )
    parser.add_argument("--eval-every", type=int, default=100, help="steps between internal validation evals")
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=16,
        help="number of micro_batch windows per domain evaluated on val_pool",
    )
    parser.add_argument("--log-every", type=int, default=10, help="steps between training log lines")
    parser.add_argument(
        "--save-every",
        type=int,
        default=250,
        help="steps between rolling checkpoint saves; 0 disables intermediate checkpoints",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from <out>/checkpoint_latest.pt if it exists",
    )
    parser.add_argument(
        "--keep-ckpt",
        action="store_true",
        help="keep checkpoint_latest.pt after clean training completion",
    )
    parser.add_argument(
        "--balanced-microbatch",
        action="store_true",
        help="sample equal sequences from each domain per micro-batch (requires micro_batch %% 4 == 0)",
    )
    parser.add_argument("--compile", action="store_true", help="wrap model with torch.compile")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--kd-alpha",
        type=float,
        default=0.0,
        help="knowledge distillation weight: loss = a * KL(domain expert || student) + (1 - a) * CE; 0 disables",
    )
    parser.add_argument("--kd-tau", type=float, default=1.0, help="distillation temperature")
    parser.add_argument(
        "--kd-generalist-weight",
        type=float,
        default=0.0,
        help="teacher = (1 - w) * domain expert + w * generalist, mixed in probability space",
    )
    return parser.parse_args()


def parse_top2_layers(spec, n_layer):
    """Parse a comma-separated layer index string (e.g. ``'8,9,10,11'``) into a sorted tuple.

    Args:
        spec: Comma-separated layer indices, or empty string for pure Top-1 routing.
        n_layer: Total number of transformer layers for bounds validation.

    Returns:
        Sorted tuple of unique 0-based layer indices.
    """
    if not spec or not spec.strip():
        return ()
    layers = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok)
        if not (0 <= idx < n_layer):
            raise ValueError(f"top2 layer index {idx} out of range [0, {n_layer - 1}]")
        layers.append(idx)
    return tuple(sorted(set(layers)))


def _resolve_ckpt_path(raw_path, root=ROOT):
    """Resolve an absolute or repo-relative checkpoint path."""
    if os.path.exists(raw_path):
        return raw_path
    candidate = os.path.join(root, raw_path)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(f"Checkpoint not found: {raw_path!r} (also checked {candidate!r})")


def init_btx_from_experts(shared_init="avg", per_expert_ln2=True, top2_layers=(), root=ROOT):
    """Build a ``BTXGPT`` initialized from the four released domain experts + shared-layer source.

    Expert slots follow ``DOMAINS`` order: 0=math, 1=code, 2=medicine, 3=history. Every
    non-router parameter is verified to be copied with exact shape matching; routers keep
    their small random initialization from ``MoEMLP.__init__``.

    Args:
        shared_init: Source for shared weights (embeddings, attention, ln_1, ln_f, and
            optional shared ln_2): ``"avg"``, ``"generalist"``, or ``"ckpt:<path>"``.
        per_expert_ln2: Whether each expert keeps its own ``ln_2`` parameters.
        top2_layers: Layer indices (tuple or comma-separated string) using Top-2 routing.
        root: Repository root directory containing ``models/``.

    Returns:
        Initialized ``BTXGPT`` module on CPU.
    """
    expert_headers = []
    expert_params = []
    for d in DOMAINS:
        ckpt_path = os.path.join(root, "models", f"expert_{d}.bin")
        header, params = gpt.read_checkpoint(ckpt_path)
        expert_headers.append(header)
        expert_params.append(params)

    # All four expert checkpoints must share identical architecture and muP hyperparameters.
    base_cfg = gpt.config_from_header(expert_headers[0])
    for d, hdr in zip(DOMAINS[1:], expert_headers[1:]):
        cfg_i = gpt.config_from_header(hdr)
        assert cfg_i == base_cfg, f"Expert {d} config {cfg_i} != math expert config {base_cfg}"

    if isinstance(top2_layers, str):
        top2_layers = parse_top2_layers(top2_layers, base_cfg.n_layer)
    else:
        top2_layers = tuple(sorted(set(int(i) for i in top2_layers)))
        for idx in top2_layers:
            assert 0 <= idx < base_cfg.n_layer, f"top2 layer index {idx} out of range [0, {base_cfg.n_layer - 1}]"

    # Build the source dict for shared layers (embeddings, attention, ln_1, ln_f).
    if shared_init == "avg":
        shared_params = {
            k: sum(ep[k] for ep in expert_params) / len(expert_params)
            for k in expert_params[0]
        }
    elif shared_init == "generalist":
        gen_hdr, shared_params = gpt.read_checkpoint(os.path.join(root, "models", "generalist.bin"))
        assert gpt.config_from_header(gen_hdr) == base_cfg, "Generalist config mismatch with experts"
    elif shared_init.startswith("ckpt:"):
        ckpt_path = _resolve_ckpt_path(shared_init[len("ckpt:"):], root=root)
        ckpt_hdr, shared_params = gpt.read_checkpoint(ckpt_path)
        assert gpt.config_from_header(ckpt_hdr) == base_cfg, f"Shared ckpt {ckpt_path} config mismatch"
    else:
        raise ValueError(f"Unknown --shared-init {shared_init!r}; expected 'avg', 'generalist', or 'ckpt:<path>'")

    btx_cfg = BTXConfig(
        block_size=base_cfg.block_size,
        vocab_size=base_cfg.vocab_size,
        n_layer=base_cfg.n_layer,
        n_head=base_cfg.n_head,
        n_embd=base_cfg.n_embd,
        width_mult=base_cfg.width_mult,
        attn_mult=base_cfg.attn_mult,
        n_experts=len(DOMAINS),
        per_expert_ln2=per_expert_ln2,
        top2_layers=top2_layers,
    )
    model = BTXGPT(btx_cfg)
    named_params = dict(model.named_parameters())
    loaded = set()

    def copy_param(dst_name, src_tensor, allow_row_slice=False):
        """Copy one tensor into ``model`` with strict shape and no-duplicate checks."""
        assert dst_name in named_params, f"Missing target parameter {dst_name} in BTXGPT"
        assert dst_name not in loaded, f"Duplicate initialization for parameter {dst_name}"
        p = named_params[dst_name]
        if allow_row_slice:
            # Released checkpoints pad wte rows to header[7] (e.g. 50304); slice to 50257.
            assert src_tensor.ndim == p.ndim == 2, f"{dst_name}: expected 2D tensor"
            assert src_tensor.shape[0] >= p.shape[0] and src_tensor.shape[1] == p.shape[1], (
                f"{dst_name}: source shape {tuple(src_tensor.shape)} incompatible with {tuple(p.shape)}"
            )
            src_tensor = src_tensor[:p.shape[0]]
        else:
            assert tuple(src_tensor.shape) == tuple(p.shape), (
                f"{dst_name}: source shape {tuple(src_tensor.shape)} != target shape {tuple(p.shape)}"
            )
        p.copy_(src_tensor)
        loaded.add(dst_name)

    with torch.no_grad():
        copy_param("transformer.wte.weight", shared_params["transformer.wte.weight"], allow_row_slice=True)
        copy_param("transformer.wpe.weight", shared_params["transformer.wpe.weight"])
        copy_param("transformer.ln_f.weight", shared_params["transformer.ln_f.weight"])
        copy_param("transformer.ln_f.bias", shared_params["transformer.ln_f.bias"])

        for i in range(btx_cfg.n_layer):
            prefix = f"transformer.h.{i}"
            # Shared pre-attention LayerNorm and self-attention projections.
            for suffix in (
                "ln_1.weight",
                "ln_1.bias",
                "attn.c_attn.weight",
                "attn.c_attn.bias",
                "attn.c_proj.weight",
                "attn.c_proj.bias",
            ):
                copy_param(f"{prefix}.{suffix}", shared_params[f"{prefix}.{suffix}"])

            # Per-expert FFN weights (and optional per-expert ln_2) copied directly from each domain expert.
            for e in range(len(DOMAINS)):
                ep = expert_params[e]
                copy_param(f"{prefix}.moe.experts.{e}.c_fc.weight", ep[f"{prefix}.mlp.c_fc.weight"])
                copy_param(f"{prefix}.moe.experts.{e}.c_fc.bias", ep[f"{prefix}.mlp.c_fc.bias"])
                copy_param(f"{prefix}.moe.experts.{e}.c_proj.weight", ep[f"{prefix}.mlp.c_proj.weight"])
                copy_param(f"{prefix}.moe.experts.{e}.c_proj.bias", ep[f"{prefix}.mlp.c_proj.bias"])
                if per_expert_ln2:
                    copy_param(f"{prefix}.moe.ln_2_experts.{e}.weight", ep[f"{prefix}.ln_2.weight"])
                    copy_param(f"{prefix}.moe.ln_2_experts.{e}.bias", ep[f"{prefix}.ln_2.bias"])

            if not per_expert_ln2:
                copy_param(f"{prefix}.moe.ln_2.weight", shared_params[f"{prefix}.ln_2.weight"])
                copy_param(f"{prefix}.moe.ln_2.bias", shared_params[f"{prefix}.ln_2.bias"])

    # Sanity check: only the newly added router weights should remain randomly initialized.
    uninitialized = set(named_params.keys()) - loaded
    expected_uninit = {f"transformer.h.{i}.moe.router.weight" for i in range(btx_cfg.n_layer)}
    assert uninitialized == expected_uninit, (
        f"Unexpected uninitialized params: extra={sorted(uninitialized - expected_uninit)}, "
        f"missing={sorted(expected_uninit - uninitialized)}"
    )
    return model


def btx_optimizer_groups(model, weight_decay, router_lr_mult=2.0):
    """Build muP-aware AdamW parameter groups with a dedicated router LR multiplier.

    Matches ``gpt.optimizer_groups`` for pretrained weights (hidden matrices get
    ``lr / width_mult`` and ``weight_decay * width_mult``; embeddings get plain ``lr`` and
    ``weight_decay``; 1D vectors/biases get no decay) and isolates router weights with
    ``router_lr_mult`` and zero weight decay.

    Args:
        model: ``BTXGPT`` instance.
        weight_decay: Base weight decay (default 0.3816 for released checkpoints).
        router_lr_mult: Learning-rate multiplier applied to ``moe.router.weight``.

    Returns:
        List of AdamW param-group dicts, each carrying ``name``, ``params``, ``lr_mult``,
        and ``weight_decay``.
    """
    w = model.config.width_mult
    groups = {
        "router": ([], router_lr_mult, 0.0),
        "vector": ([], 1.0, 0.0),
        "embedding": ([], 1.0, weight_decay),
        "hidden": ([], 1.0 / w, weight_decay * w),
    }
    for name, p in model.named_parameters():
        if name.endswith("moe.router.weight"):
            kind = "router"
        elif p.dim() < 2:
            kind = "vector"
        elif name.startswith(("transformer.wte", "transformer.wpe")):
            kind = "embedding"
        else:
            kind = "hidden"
        groups[kind][0].append(p)
    return [
        {"name": kind, "params": ps, "lr_mult": m, "weight_decay": wd}
        for kind, (ps, m, wd) in groups.items()
        if ps
    ]


def _normalize_fracs(fracs):
    """Normalize per-layer expert load fractions into a detached 2D fp32 tensor ``[L, E]``."""
    if isinstance(fracs, (list, tuple)):
        t = torch.stack([f.detach().float() for f in fracs], dim=0)
    else:
        t = fracs.detach().float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    return t


@torch.no_grad()
def evaluate_val_pool(model, val_pools, seq_len, micro_batch, eval_batches, device):
    """Evaluate deterministic non-overlapping window CE loss per domain on internal ``val_pool``.

    Args:
        model: ``BTXGPT`` (or compiled wrapper) to evaluate.
        val_pools: Dict mapping each domain name to its held-out ``pool/`` token array.
        seq_len: Context window length (2,048).
        micro_batch: Sequences per forward pass.
        eval_batches: Maximum number of ``micro_batch`` batches evaluated per domain.
        device: CUDA device string.

    Returns:
        Tuple ``(mean_loss, domain_losses)`` where ``mean_loss`` is the unweighted mean
        across the four domains.
    """
    was_training = model.training
    model.eval()
    domain_losses = {}
    try:
        for d in DOMAINS:
            toks = val_pools[d]
            n_avail = (len(toks) - 1) // seq_len
            n_windows = min(n_avail, eval_batches * micro_batch)
            assert n_windows > 0, f"val_pool[{d!r}] has too few tokens ({len(toks)}) for seq_len={seq_len}"
            total_loss = 0.0
            total_tokens = 0
            for start_w in range(0, n_windows, micro_batch):
                end_w = min(start_w + micro_batch, n_windows)
                rows = [
                    toks[w * seq_len : w * seq_len + seq_len + 1]
                    for w in range(start_w, end_w)
                ]
                xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
                x, y = xy[:, :-1], xy[:, 1:]
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits = model(x)
                loss_sum = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="sum",
                )
                total_loss += loss_sum.item()
                total_tokens += y.numel()
            domain_losses[d] = total_loss / total_tokens
    finally:
        if was_training:
            model.train()
    mean_loss = sum(domain_losses.values()) / len(domain_losses)
    return mean_loss, domain_losses


def _config_to_dict(cfg):
    """Serialize a ``BTXConfig`` into a plain dict with ``top2_layers`` as a list."""
    return {**asdict(cfg), "top2_layers": list(cfg.top2_layers)}


def _atomic_torch_save(payload, dst_path):
    """Atomically write a PyTorch payload to ``dst_path`` via a PID-scoped temp file.

    Args:
        payload: Serializable object passed to ``torch.save``.
        dst_path: Final destination file path.
    """
    tmp_path = f"{dst_path}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dst_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def save_resume_checkpoint(ckpt_path, next_step, raw_model, optimizer, rng, elapsed_s):
    """Save a full resumable training checkpoint atomically.

    Includes model weights, optimizer state, CPU/CUDA/NumPy RNG states, and cumulative
    wall-clock time so resumed runs reproduce the exact data order and optimizer trajectory.

    Args:
        ckpt_path: Destination path (typically ``<out>/checkpoint_latest.pt``).
        next_step: 0-based index of the next optimizer step to execute upon resume.
        raw_model: Uncompiled ``BTXGPT`` module.
        optimizer: Active ``AdamW`` optimizer instance.
        rng: ``numpy.random.Generator`` used for data sampling.
        elapsed_s: Cumulative elapsed training time in seconds.
    """
    payload = {
        "next_step": int(next_step),
        "config": _config_to_dict(raw_model.config),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "numpy_rng_state": rng.bit_generator.state,
        "elapsed_s": float(elapsed_s),
    }
    _atomic_torch_save(payload, ckpt_path)


def load_resume_checkpoint(ckpt_path, raw_model, optimizer, rng):
    """Restore model, optimizer, and RNG states from a rolling training checkpoint.

    Args:
        ckpt_path: Path to ``checkpoint_latest.pt``.
        raw_model: Uncompiled ``BTXGPT`` module whose architecture must match the checkpoint.
        optimizer: ``AdamW`` optimizer instance to restore state into.
        rng: ``numpy.random.Generator`` whose bit generator state will be restored.

    Returns:
        Tuple ``(start_step, prev_elapsed)`` with the next step index and prior elapsed seconds.

    Raises:
        ValueError: If the checkpoint architecture config disagrees with CLI flags.
    """
    # weights_only=False is required here because the checkpoint stores optimizer state
    # and the NumPy bit_generator dict; exported model.pt remains weights_only=True compatible.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    expected_config = _config_to_dict(raw_model.config)
    saved_config = ckpt.get("config")
    if saved_config != expected_config:
        raise ValueError(
            f"Resume checkpoint config mismatch for {ckpt_path}: "
            f"checkpoint has {saved_config}, but current CLI flags built {expected_config}"
        )
    raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    torch.set_rng_state(ckpt["torch_rng_state"])
    torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])
    rng.bit_generator.state = ckpt["numpy_rng_state"]
    start_step = int(ckpt["next_step"])
    prev_elapsed = float(ckpt.get("elapsed_s", 0.0))
    return start_step, prev_elapsed


def main():
    """Run end-to-end BTX MoE initialization, training, internal validation, and checkpoint export."""
    # ---- 1. Settings & logging -----------------------------------------------------------------------
    args = parse_args()
    assert args.batch_size % args.micro_batch == 0, "--batch-size must be a multiple of --micro-batch"
    if args.balanced_microbatch:
        assert args.micro_batch % len(DOMAINS) == 0, (
            f"--balanced-microbatch requires --micro-batch ({args.micro_batch}) "
            f"to be a multiple of {len(DOMAINS)}"
        )
    assert args.steps > 0, "--steps must be positive"
    assert args.val_tokens >= 0, "--val-tokens must be >= 0"
    assert args.save_every >= 0, "--save-every must be >= 0"
    assert 0.0 <= args.min_lr_ratio <= 1.0, "--min-lr-ratio must be in [0, 1]"
    assert 0.0 <= args.kd_alpha <= 1.0, "--kd-alpha must be in [0, 1]"
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi, and install torch==2.10.0 as in the README")

    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "checkpoint_latest.pt")
    resuming = args.resume and os.path.exists(ckpt_path)
    # Remove any stale resume checkpoint on a fresh run so a crash cannot later auto-resume old state.
    if not resuming and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    log_path = os.path.join(args.out, "train.log")
    log_file = open(log_path, "a" if resuming else "w")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    stop_requested = False
    stop_signal = None

    def _handle_stop_signal(signum, _frame):
        nonlocal stop_requested, stop_signal
        stop_requested = True
        stop_signal = signum

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    try:
        log(f"settings: {vars(args)}")

        # Deterministic seeding
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)

        # ---- 2. Model initialization from the 4 experts ----------------------------------------------
        raw_model = init_btx_from_experts(
            shared_init=args.shared_init,
            per_expert_ln2=args.per_expert_ln2,
            top2_layers=args.top2_layers,
            root=ROOT,
        )
        raw_model = raw_model.to(device).train()
        seq_len = raw_model.config.block_size
        total_params = sum(p.numel() for p in raw_model.parameters())
        log(
            f"model: {total_params:,} parameters on {device} | "
            f"shared_init={args.shared_init} | per_expert_ln2={raw_model.config.per_expert_ln2} | "
            f"top2_layers={raw_model.config.top2_layers}"
        )

        # Optional knowledge distillation: the four experts as frozen teachers
        teachers = None
        if args.kd_alpha > 0:
            teachers = DomainTeachers(
                os.path.join(ROOT, "models"),
                device,
                tau=args.kd_tau,
                generalist_weight=args.kd_generalist_weight,
            )
            log(f"kd: alpha={args.kd_alpha} | {teachers.describe()}")

        # ---- 3. Data: internal train/val split from pool/<domain>.bin (never touch dev/) -------------
        if args.val_tokens > 0:
            assert args.val_tokens > seq_len, (
                f"--val-tokens ({args.val_tokens}) must be 0 or > seq_len ({seq_len})"
            )
            if args.eval_every > 0:
                assert args.eval_batches > 0, "--eval-batches must be > 0 when internal validation is enabled"
        train_pools = {}
        val_pools = {}
        for d in DOMAINS:
            toks = data.read_tokens(os.path.join(ROOT, "pool", f"{d}.bin"))
            if args.val_tokens > 0:
                assert len(toks) > args.val_tokens + seq_len + 1, (
                    f"pool/{d}.bin has {len(toks)} tokens; cannot reserve {args.val_tokens} for val"
                )
                train_pools[d] = toks[:-args.val_tokens]
                val_pools[d] = toks[-args.val_tokens:]
            else:
                train_pools[d] = toks
                val_pools[d] = None
        train_pool_list = [train_pools[d] for d in DOMAINS]
        log(
            "data: "
            + ", ".join(
                f"{d}(train={len(train_pools[d]):,}, val={len(val_pools[d]) if val_pools[d] is not None else 0:,})"
                for d in DOMAINS
            )
        )

        rng = np.random.default_rng(args.seed)

        def get_batch(n):
            """n training windows: inputs, next-token targets, and each window's domain index (for KD)."""
            rows, doms = [], []
            if args.balanced_microbatch:
                per_domain = n // len(train_pool_list)
                for i, pool in enumerate(train_pool_list):
                    for _ in range(per_domain):
                        start = rng.integers(len(pool) - seq_len - 1)
                        rows.append(pool[start : start + seq_len + 1])
                        doms.append(i)
            else:
                for _ in range(n):
                    i = rng.integers(len(train_pool_list))
                    pool = train_pool_list[i]
                    start = rng.integers(len(pool) - seq_len - 1)
                    rows.append(pool[start : start + seq_len + 1])
                    doms.append(int(i))
            xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            return xy[:, :-1], xy[:, 1:], doms

        # ---- 4. Optimizer (muP groups + router LR mult) & cosine LR schedule -------------------------
        param_groups = btx_optimizer_groups(
            raw_model,
            weight_decay=args.weight_decay,
            router_lr_mult=args.router_lr_mult,
        )
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=True,
        )

        def _cosine_schedule(local_step, total_local_steps, warmup_steps):
            if warmup_steps > 0 and local_step < warmup_steps:
                return args.lr * (local_step + 1) / warmup_steps
            progress = (local_step - warmup_steps) / max(1, total_local_steps - warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)

        def router_lr_at(step):
            return _cosine_schedule(step, args.steps, args.warmup)

        def backbone_lr_at(step):
            if args.router_warmup_steps <= 0:
                return router_lr_at(step)
            if step < args.router_warmup_steps:
                return 0.0
            s2_step = step - args.router_warmup_steps
            s2_total = max(1, args.steps - args.router_warmup_steps)
            s2_warmup = min(args.warmup, s2_total)
            return _cosine_schedule(s2_step, s2_total, s2_warmup)

        # Optional checkpoint resumption (restores weights, optimizer, and CPU/CUDA/NumPy RNGs)
        start_step = 0
        prev_elapsed = 0.0
        if resuming:
            start_step, prev_elapsed = load_resume_checkpoint(ckpt_path, raw_model, optimizer, rng)
            log(
                f"resumed from checkpoint_latest.pt at step {start_step}/{args.steps} "
                f"(prev_elapsed={prev_elapsed:.0f}s)"
            )

        # Optional Two-Stage router warmup: freeze non-router weights while in Stage 1
        if args.router_warmup_steps > 0 and start_step < args.router_warmup_steps:
            trainable = 0
            for name, p in raw_model.named_parameters():
                is_router = name.endswith("moe.router.weight")
                p.requires_grad = is_router
                if is_router:
                    trainable += p.numel()
            log(
                f"stage 1 (router warmup): steps {start_step}..{args.router_warmup_steps - 1}, "
                f"training {trainable:,} / {total_params:,} router parameters"
            )
            # Defer torch.compile until Stage 2 unfreeze to avoid AOTAutograd requires_grad mutation issues
            model = raw_model
        else:
            for p in raw_model.parameters():
                p.requires_grad = True
            model = torch.compile(raw_model) if args.compile else raw_model

        # ---- 5. Initial internal validation (step 0) -------------------------------------------------
        do_val = args.val_tokens > 0 and args.eval_every > 0
        if do_val and start_step == 0:
            val_mean, val_per_dom = evaluate_val_pool(
                model, val_pools, seq_len, args.micro_batch, args.eval_batches, device
            )
            dom_str = " | ".join(f"{d} {val_per_dom[d]:.4f}" for d in DOMAINS)
            log(f"val step 0/{args.steps} | mean {val_mean:.4f} | {dom_str}")

        # ---- 6. Training loop ------------------------------------------------------------------------
        accum = args.batch_size // args.micro_batch
        torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        for step in range(start_step, args.steps):
            if args.router_warmup_steps > 0 and step == args.router_warmup_steps:
                for p in raw_model.parameters():
                    p.requires_grad = True
                optimizer.zero_grad(set_to_none=True)
                if args.compile:
                    model = torch.compile(raw_model)
                log(
                    f"stage 2 (full fine-tuning): step {step}/{args.steps}, "
                    f"unfroze all {total_params:,} parameters (shifted warmup={args.warmup})"
                )

            r_lr = router_lr_at(step)
            b_lr = backbone_lr_at(step)
            cur_lr = b_lr if step >= args.router_warmup_steps else r_lr
            for group in optimizer.param_groups:
                base = r_lr if group["name"] == "router" else b_lr
                group["lr"] = base * group["lr_mult"]

            step_ce = 0.0
            step_kd = 0.0
            step_aux = 0.0
            step_z = 0.0
            step_fracs = None

            for _ in range(accum):
                x, y, doms = get_batch(args.micro_batch)
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits, aux_loss, z_loss, fracs = model(x, return_aux=True)
                logits_flat = logits.float().view(-1, logits.size(-1))
                if teachers is not None:
                    lm_loss, kd_parts = distill_loss(
                        logits_flat, y.reshape(-1), teachers.logprobs(x, doms), alpha=args.kd_alpha, tau=args.kd_tau
                    )
                    ce_val = kd_parts["ce"]
                    step_kd += kd_parts["kd"] / accum
                else:
                    lm_loss = F.cross_entropy(logits_flat, y.reshape(-1))
                    ce_val = lm_loss.item()
                del logits_flat
                aux_loss_f = aux_loss.float()
                z_loss_f = z_loss.float()
                loss = lm_loss + args.aux_coef * aux_loss_f + args.z_coef * z_loss_f
                if not torch.isfinite(loss):
                    err_msg = (
                        f"Non-finite loss at step {step + 1}/{args.steps}: "
                        f"loss={loss.item()} (ce={ce_val}, "
                        f"aux={aux_loss_f.item()}, z={z_loss_f.item()})"
                    )
                    log(f"ERROR: {err_msg}")
                    raise RuntimeError(err_msg)
                (loss / accum).backward()

                step_ce += ce_val / accum
                step_aux += aux_loss_f.item() / accum
                step_z += z_loss_f.item() / accum
                f_tensor = _normalize_fracs(fracs)
                if step_fracs is None:
                    step_fracs = f_tensor / accum
                else:
                    step_fracs = step_fracs + f_tensor / accum

            trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if not torch.isfinite(grad_norm):
                err_msg = (
                    f"Non-finite grad_norm={grad_norm.item()} at step {step + 1}/{args.steps}; "
                    f"aborting before optimizer.step() without overwriting checkpoints"
                )
                log(f"ERROR: {err_msg}")
                raise RuntimeError(err_msg)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step_num = step + 1
            elapsed = prev_elapsed + (time.time() - start_time)

            if stop_requested:
                save_resume_checkpoint(ckpt_path, step_num, raw_model, optimizer, rng, elapsed)
                sig_name = signal.Signals(stop_signal).name if stop_signal is not None else "SIGNAL"
                exit_code = 128 + int(stop_signal) if stop_signal is not None else 130
                log(
                    f"received {sig_name}: saved {ckpt_path} at step {step_num}/{args.steps} "
                    f"(elapsed={elapsed:.0f}s); exiting cleanly"
                )
                sys.exit(exit_code)

            if step_num % args.log_every == 0 or step_num == args.steps:
                mean_fracs = step_fracs.mean(dim=0).cpu().tolist()
                min_frac = step_fracs.min().item()
                max_frac = step_fracs.max().item()
                frac_str = "[" + ", ".join(f"{v:.3f}" for v in mean_fracs) + "]"
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                log(
                    f"step {step_num}/{args.steps} | ce {step_ce:.4f} | "
                    + (f"kd {step_kd:.4f} | " if teachers is not None else "")
                    + f"aux {step_aux:.4f} | "
                    f"z {step_z:.4f} | lr {cur_lr:.2e} | load {frac_str} "
                    f"(min {min_frac:.3f}, max {max_frac:.3f}) | {elapsed:.0f}s | vram {peak_gb:.2f}GiB"
                )

            if do_val and (step_num % args.eval_every == 0 or step_num == args.steps):
                val_mean, val_per_dom = evaluate_val_pool(
                    model, val_pools, seq_len, args.micro_batch, args.eval_batches, device
                )
                dom_str = " | ".join(f"{d} {val_per_dom[d]:.4f}" for d in DOMAINS)
                log(f"val step {step_num}/{args.steps} | mean {val_mean:.4f} | {dom_str}")

            if args.save_every > 0 and step_num % args.save_every == 0 and step_num < args.steps:
                save_resume_checkpoint(
                    ckpt_path,
                    step_num,
                    raw_model,
                    optimizer,
                    rng,
                    prev_elapsed + (time.time() - start_time),
                )
                log(f"checkpoint: saved {ckpt_path} at step {step_num}/{args.steps}")

        # ---- 7. Save model.pt & model_def.py ---------------------------------------------------------
        model_to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
        cfg_dict = _config_to_dict(model_to_save.config)
        _atomic_torch_save(
            {"config": cfg_dict, "state_dict": model_to_save.state_dict()},
            os.path.join(args.out, "model.pt"),
        )
        shutil.copy(
            os.path.join(ROOT, "src", "moe", "btx_model_def.py"),
            os.path.join(args.out, "model_def.py"),
        )
        if not args.keep_ckpt and os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        total_elapsed = prev_elapsed + (time.time() - start_time)
        log(
            f"saved {args.out}/model.pt and {args.out}/model_def.py "
            f"({total_elapsed:.0f}s of training)"
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        log_file.close()


if __name__ == "__main__":
    main()
