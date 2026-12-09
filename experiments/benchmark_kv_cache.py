from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.generate import generate_uncached, generate_with_cache
from src.model import LlamaTransformer, ModelConfig


def benchmark_kv_cache() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=65,
        dim=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=256,
    )
    model = LlamaTransformer(cfg)
    model.eval()

    prompt = torch.randint(0, 65, (1, 16))
    gen_lengths = [32, 64, 128, 192]

    # Warmup
    _ = generate_with_cache(model, prompt, max_new_tokens=8, temperature=0.0)
    _ = generate_uncached(model, prompt, max_new_tokens=8, temperature=0.0)

    records = []
    for n_tokens in gen_lengths:
        t0 = time.perf_counter()
        out_cached = generate_with_cache(model, prompt, max_new_tokens=n_tokens, temperature=0.0)
        cached_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out_uncached = generate_uncached(model, prompt, max_new_tokens=n_tokens, temperature=0.0)
        uncached_ms = (time.perf_counter() - t0) * 1000.0

        assert torch.equal(out_cached, out_uncached), "Cached vs uncached greedy mismatch!"
        speedup = uncached_ms / max(cached_ms, 1e-6)
        records.append(
            {
                "new_tokens": n_tokens,
                "cached_ms": round(cached_ms, 2),
                "uncached_ms": round(uncached_ms, 2),
                "speedup": round(speedup, 2),
            }
        )

    # Compare KV cache memory across MHA, GQA, and MQA at max_seq_len=2048
    kv_memory_kb = {}
    for label, kv_heads in [("MHA (4 kv)", 4), ("GQA (2 kv)", 2), ("MQA (1 kv)", 1)]:
        c = ModelConfig(
            vocab_size=65, dim=128, n_layers=4, n_heads=4, n_kv_heads=kv_heads, max_seq_len=2048
        )
        m = LlamaTransformer(c)
        kv_memory_kb[label] = round(m.create_kv_cache(batch_size=1).memory_bytes / 1024.0, 1)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {"latency_scaling": records, "kv_memory_kb_at_2048": kv_memory_kb}
    (results_dir / "kv_cache_benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = [r["new_tokens"] for r in records]
    ax1.plot(xs, [r["uncached_ms"] for r in records], "o-", linewidth=2, label="Uncached O(T^2)", color="#dc2626")
    ax1.plot(xs, [r["cached_ms"] for r in records], "s-", linewidth=2, label="KV-Cached O(T)", color="#2563eb")
    ax1.set_title("Autoregressive Decoding Latency")
    ax1.set_xlabel("Generated Tokens")
    ax1.set_ylabel("Total Latency (ms)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    labels = list(kv_memory_kb.keys())
    vals = list(kv_memory_kb.values())
    bars = ax2.bar(labels, vals, color=["#64748b", "#2563eb", "#059669"])
    ax2.set_title("KV-Cache Memory Footprint (seq_len=2048)")
    ax2.set_ylabel("Memory (KB)")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v:.0f} KB", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(results_dir / "kv_cache_benchmark.png", dpi=160)
    plt.close(fig)

    print("=== KV-Cache Speedup Benchmark ===")
    for r in records:
        print(
            f"tokens={r['new_tokens']:>3d} | uncached={r['uncached_ms']:>7.1f} ms | "
            f"cached={r['cached_ms']:>7.1f} ms | speedup={r['speedup']:.2f}x"
        )
    print("KV memory @ 2048:", kv_memory_kb)


if __name__ == "__main__":
    benchmark_kv_cache()
