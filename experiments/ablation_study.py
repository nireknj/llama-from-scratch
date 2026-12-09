from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt

from src.data import load_tiny_shakespeare
from src.generate import generate_with_cache
from src.model import ModelConfig
from src.train import TrainConfig, TrainResult, load_checkpoint, train_model
import torch


def build_ablation_configs(vocab_size: int, max_seq_len: int) -> dict[str, ModelConfig]:
    """Create controlled architectural variants sharing identical dim/depth/heads."""
    base = dict(
        vocab_size=vocab_size,
        dim=96,
        n_layers=4,
        n_heads=4,
        max_seq_len=max(256, max_seq_len),
        dropout=0.05,
    )
    return {
        "LLaMA Baseline (RMSNorm+RoPE+SwiGLU+GQA-2)": ModelConfig(
            **base, n_kv_heads=2, norm_type="rmsnorm", mlp_type="swiglu", pos_encoding="rope"
        ),
        "GPT-Style (LayerNorm+RoPE+GELU+GQA-2)": ModelConfig(
            **base, n_kv_heads=2, norm_type="layernorm", mlp_type="gelu", pos_encoding="rope"
        ),
        "Learned PosEmb (RMSNorm+Learned+SwiGLU+GQA-2)": ModelConfig(
            **base, n_kv_heads=2, norm_type="rmsnorm", mlp_type="swiglu", pos_encoding="learned"
        ),
        "Full MHA (RMSNorm+RoPE+SwiGLU+MHA-4)": ModelConfig(
            **base, n_kv_heads=4, norm_type="rmsnorm", mlp_type="swiglu", pos_encoding="rope"
        ),
        "Multi-Query MQA (RMSNorm+RoPE+SwiGLU+MQA-1)": ModelConfig(
            **base, n_kv_heads=1, norm_type="rmsnorm", mlp_type="swiglu", pos_encoding="rope"
        ),
    }


def plot_ablation_results(results: list[TrainResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for res in results:
        steps = [pt.step for pt in res.history]
        val_losses = [pt.val_loss for pt in res.history]
        short_name = res.name.split(" (")[0]
        ax1.plot(steps, val_losses, marker="o", markersize=3, linewidth=2, label=short_name)

    ax1.set_title("Validation Loss Across Architectural Ablations")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    names = [r.name.split(" (")[0] for r in results]
    ppls = [r.final_val_ppl for r in results]
    colors = ["#2563eb", "#7c3aed", "#d97706", "#059669", "#dc2626"][: len(results)]
    bars = ax2.bar(range(len(names)), ppls, color=colors, alpha=0.9)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax2.set_title("Final Validation Perplexity (Lower is Better)")
    ax2.set_ylabel("Perplexity")
    ax2.grid(True, axis="y", alpha=0.3)

    for bar, ppl in zip(bars, ppls):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.1,
            f"{ppl:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def run_ablations(max_steps: int = 300, batch_size: int = 24, seq_len: int = 96) -> None:
    split = load_tiny_shakespeare(tokenizer_type="char")
    configs = build_ablation_configs(split.tokenizer.vocab_size, max_seq_len=256)

    results: list[TrainResult] = []
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    for idx, (name, model_cfg) in enumerate(configs.items()):
        slug = f"ablation_{idx}"
        train_cfg = TrainConfig(
            batch_size=batch_size,
            seq_len=seq_len,
            max_steps=max_steps,
            eval_interval=50,
            eval_iters=10,
            learning_rate=1.5e-3,
            min_lr=1.5e-4,
            warmup_steps=max(10, max_steps // 10),
            weight_decay=0.1,
            grad_clip=1.0,
            seed=42,
            out_dir=f"checkpoints/{slug}",
        )
        print(f"\n=== Running {name} ===")
        res = train_model(name, model_cfg, train_cfg, split, save_artifacts=True, verbose=True)
        results.append(res)

    plot_ablation_results(results, results_dir / "ablation_curves.png")

    # Sample text from the baseline checkpoint
    baseline_ckpt = results[0].checkpoint_path
    sample_text = ""
    if baseline_ckpt:
        model, _ = load_checkpoint(baseline_ckpt)
        prompt = torch.tensor([split.tokenizer.encode("ROMEO:\n")], dtype=torch.long)
        gen = torch.Generator().manual_seed(42)
        out_ids = generate_with_cache(
            model, prompt, max_new_tokens=160, temperature=0.8, top_k=40, top_p=0.9, generator=gen
        )
        sample_text = split.tokenizer.decode(out_ids[0].tolist())
        (results_dir / "sample_generation.txt").write_text(sample_text, encoding="utf-8")

    summary = [
        {
            "name": r.name,
            "num_params": r.num_params,
            "flops_per_token": r.flops_per_token,
            "final_train_loss": round(r.final_train_loss, 4),
            "final_val_loss": round(r.final_val_loss, 4),
            "best_val_loss": round(r.best_val_loss, 4),
            "final_val_ppl": round(r.final_val_ppl, 2),
            "tokens_per_sec": round(r.tokens_per_sec, 1),
            "elapsed_sec": round(r.elapsed_sec, 2),
            "history": [asdict(h) for h in r.history],
        }
        for r in results
    ]
    (results_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Ablation Summary ===")
    print(f"{'Variant':<46} | {'Params':>9} | {'Best Val':>8} | {'Val PPL':>7} | {'Tok/s':>8}")
    print("-" * 90)
    for row in summary:
        print(
            f"{row['name']:<46} | {row['num_params']:>9,} | "
            f"{row['best_val_loss']:>8.4f} | {row['final_val_ppl']:>7.2f} | {row['tokens_per_sec']:>8,.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled LLaMA architectural ablations")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seq-len", type=int, default=96)
    args = parser.parse_args()
    run_ablations(max_steps=args.max_steps, batch_size=args.batch_size, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
