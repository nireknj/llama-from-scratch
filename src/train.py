from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.data import DatasetSplit, get_batch, load_tiny_shakespeare
from src.model import LlamaTransformer, ModelConfig
from src.optim import AdamW, CosineWarmupScheduler, build_param_groups


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for language model training."""

    batch_size: int = 32
    seq_len: int = 128
    max_steps: int = 400
    eval_interval: int = 50
    eval_iters: int = 10
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 40
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cpu"
    out_dir: str = "checkpoints/baseline"


@dataclass
class TrainHistoryPoint:
    step: int
    train_loss: float
    val_loss: float
    val_ppl: float
    lr: float
    elapsed_sec: float


@dataclass
class TrainResult:
    name: str
    model_config: dict[str, object]
    train_config: dict[str, object]
    num_params: int
    flops_per_token: int
    final_train_loss: float
    final_val_loss: float
    final_val_ppl: float
    best_val_loss: float
    tokens_per_sec: float
    elapsed_sec: float
    history: list[TrainHistoryPoint]
    checkpoint_path: str | None = None


def clip_grad_norm(parameters, max_norm: float) -> float:
    """Global L2 gradient norm clipping implemented from scratch."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = sum(g.detach().float().pow(2).sum() for g in grads)
    total_norm = float(torch.sqrt(total_sq).item())
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total_norm


@torch.no_grad()
def evaluate_loss(
    model: LlamaTransformer,
    split: DatasetSplit,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: str,
    seed: int = 1337,
) -> tuple[float, float]:
    """Evaluate average train and validation cross-entropy loss deterministically."""
    was_training = model.training
    model.eval()
    eval_gen = torch.Generator().manual_seed(seed)

    losses: list[float] = []
    for data in (split.train_ids, split.val_ids):
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, seq_len, generator=eval_gen, device=device)
            _, loss = model(x, targets=y)
            assert loss is not None
            total += float(loss.item())
        losses.append(total / eval_iters)

    if was_training:
        model.train()
    return losses[0], losses[1]


def save_checkpoint(
    path: Path,
    model: LlamaTransformer,
    optimizer: AdamW,
    step: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": asdict(model.config),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[LlamaTransformer, dict[str, object]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = LlamaTransformer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train_model(
    name: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    split: DatasetSplit,
    save_artifacts: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Train a LlamaTransformer end-to-end and return metrics + history."""
    torch.manual_seed(train_cfg.seed)
    train_gen = torch.Generator().manual_seed(train_cfg.seed)

    model = LlamaTransformer(model_cfg).to(train_cfg.device)
    param_groups = build_param_groups(model, weight_decay=train_cfg.weight_decay)
    optimizer = AdamW(
        param_groups,
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps,
        max_steps=train_cfg.max_steps,
        max_lr=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
    )

    num_params = model.count_parameters(unique_only=True)
    flops_per_token = model.estimate_flops_per_token(train_cfg.seq_len)
    tokens_per_step = train_cfg.batch_size * train_cfg.seq_len

    history: list[TrainHistoryPoint] = []
    best_val_loss = float("inf")
    ckpt_path: Path | None = (
        Path(train_cfg.out_dir) / "checkpoint.pt" if save_artifacts else None
    )

    start_time = time.perf_counter()
    model.train()

    for step in range(train_cfg.max_steps):
        lr = scheduler.step(step)
        x, y = get_batch(
            split.train_ids,
            train_cfg.batch_size,
            train_cfg.seq_len,
            generator=train_gen,
            device=train_cfg.device,
        )

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        clip_grad_norm(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        is_eval_step = (
            step == 0
            or (step + 1) % train_cfg.eval_interval == 0
            or step == train_cfg.max_steps - 1
        )
        if is_eval_step:
            tr_loss, val_loss = evaluate_loss(
                model,
                split,
                train_cfg.batch_size,
                train_cfg.seq_len,
                train_cfg.eval_iters,
                train_cfg.device,
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            elapsed = time.perf_counter() - start_time
            history.append(
                TrainHistoryPoint(
                    step=step + 1,
                    train_loss=tr_loss,
                    val_loss=val_loss,
                    val_ppl=val_ppl,
                    lr=lr,
                    elapsed_sec=elapsed,
                )
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if ckpt_path is not None:
                    save_checkpoint(ckpt_path, model, optimizer, step + 1, best_val_loss)
            if verbose:
                print(
                    f"[{name}] step {step + 1:4d}/{train_cfg.max_steps} | "
                    f"train {tr_loss:.4f} | val {val_loss:.4f} | ppl {val_ppl:6.2f} | "
                    f"lr {lr:.2e} | {elapsed:.1f}s"
                )

    total_elapsed = time.perf_counter() - start_time
    total_tokens = train_cfg.max_steps * tokens_per_step
    tokens_per_sec = total_tokens / max(total_elapsed, 1e-6)
    last_point = history[-1]

    if save_artifacts:
        out_path = Path(train_cfg.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        split.tokenizer.save(out_path / "tokenizer.json")
        (out_path / "metrics.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "num_params": num_params,
                    "flops_per_token": flops_per_token,
                    "final_train_loss": last_point.train_loss,
                    "final_val_loss": last_point.val_loss,
                    "final_val_ppl": last_point.val_ppl,
                    "best_val_loss": best_val_loss,
                    "tokens_per_sec": tokens_per_sec,
                    "elapsed_sec": total_elapsed,
                    "history": [asdict(pt) for pt in history],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return TrainResult(
        name=name,
        model_config=asdict(model_cfg),
        train_config=asdict(train_cfg),
        num_params=num_params,
        flops_per_token=flops_per_token,
        final_train_loss=last_point.train_loss,
        final_val_loss=last_point.val_loss,
        final_val_ppl=last_point.val_ppl,
        best_val_loss=best_val_loss,
        tokens_per_sec=tokens_per_sec,
        elapsed_sec=total_elapsed,
        history=history,
        checkpoint_path=str(ckpt_path) if ckpt_path is not None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LLaMA-style Transformer from scratch")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--norm-type", choices=["rmsnorm", "layernorm"], default="rmsnorm")
    parser.add_argument("--mlp-type", choices=["swiglu", "gelu"], default="swiglu")
    parser.add_argument("--pos-encoding", choices=["rope", "learned"], default="rope")
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--out-dir", type=str, default="checkpoints/baseline")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split = load_tiny_shakespeare(tokenizer_type=args.tokenizer)
    model_cfg = ModelConfig(
        vocab_size=split.tokenizer.vocab_size,
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        max_seq_len=max(256, args.seq_len),
        norm_type=args.norm_type,
        mlp_type=args.mlp_type,
        pos_encoding=args.pos_encoding,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    result = train_model("llama-baseline", model_cfg, train_cfg, split)
    print(
        f"\nDone: {result.num_params:,} params | best val loss {result.best_val_loss:.4f} | "
        f"ppl {result.final_val_ppl:.2f} | {result.tokens_per_sec:,.0f} tok/s"
    )


if __name__ == "__main__":
    main()
