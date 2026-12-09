# LLaMA-Style Transformer From Scratch

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-18%20passed-brightgreen.svg)](#1-run-verification-tests-18-tests)

A clean, modular, from-scratch PyTorch implementation of a modern decoder-only Transformer architecture (**RoPE + RMSNorm + SwiGLU + Grouped-Query Attention + KV-Cache**), paired with a custom **AdamW** optimizer, **Byte-Pair Encoding (BPE)** & character tokenizers, **numerical unit tests**, and **controlled architectural ablation studies** on TinyShakespeare.

> **No high-level building blocks**: every core primitive—`Linear`, `Embedding`, `RMSNorm`, `LayerNorm`, `Dropout`, `RotaryEmbedding`, `SwiGLU`, `GELUMLP`, `GroupedQueryAttention`, `KVCache`, `stable_softmax`, `cross_entropy_loss`, `clip_grad_norm`, and `AdamW`—is implemented directly with `nn.Parameter` and raw PyTorch tensor operations (no `nn.Transformer`, `nn.MultiheadAttention`, `nn.Linear`, `nn.LayerNorm`, `F.scaled_dot_product_attention`, or `torch.optim.AdamW`).

---

## Architecture Overview

```mermaid
flowchart TD
    X["Token IDs (B, T)"] --> Emb["Token Embedding"]
    Emb --> B0["Transformer Block × L"]
    subgraph Block["Pre-Norm Transformer Block"]
        direction TB
        N1["RMSNorm / LayerNorm"] --> QKV["Q, K, V Projections"]
        QKV --> RoPE["Rotary Position Embedding (RoPE)"]
        RoPE --> Cache["KV-Cache Update (n_kv_heads)"]
        Cache --> GQA["Grouped-Query Causal Attention"]
        GQA --> R1["+ Residual"]
        R1 --> N2["RMSNorm / LayerNorm"]
        N2 --> FFN["SwiGLU / GELU MLP"]
        FFN --> R2["+ Residual"]
    end
    B0 --> NF["Final RMSNorm / LayerNorm"]
    NF --> Head["LM Head (Weight-Tied)"]
    Head --> Logits["Logits (B, T, V)"]
```

### Implemented Components & Mathematics

1. **RMSNorm** (`src/model/layers.py`):
   $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$
   Accumulates in `float32` for numerical stability without mean-centering.

2. **Rotary Position Embeddings (RoPE)** (`src/model/layers.py`):
   Rotates 2D subspaces of queries and keys by $m \theta_i$ ($\theta_i = 10000^{-2i/d_{\text{head}}}$) so $\langle R_m q, R_n k \rangle$ depends strictly on relative displacement $(m - n)$ while preserving vector norms.

3. **SwiGLU Feed-Forward Network** (`src/model/layers.py`):
   $$\text{FFN}_{\text{SwiGLU}}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$
   Uses the standard $\frac{2}{3} \cdot 4d$ inner dimension rounded to hardware-aligned multiples (`multiple_of=32`) to parameter-match a standard $4d$ MLP.

4. **Grouped-Query Attention (GQA) & KV-Cache** (`src/model/layers.py`, `src/model/kv_cache.py`):
   Generalizes Multi-Head Attention (`n_kv_heads == n_heads`), GQA (`1 < n_kv_heads < n_heads`), and Multi-Query Attention (`n_kv_heads == 1`). Keys and values are cached **prior to head expansion**, cutting KV-cache memory proportionally to `n_kv_heads / n_heads`.

5. **Optimizer, Tokenizer & Decoding** (`src/optim/adamw.py`, `src/data/tokenizer.py`, `src/generate.py`):
   - **Decoupled `AdamW`** with parameter grouping (no weight decay on 1D norm/bias tensors) and **Cosine Warmup LR Scheduler**.
   - **CharTokenizer** and **byte-level BPE Tokenizer** trained from scratch.
   - Autoregressive generation supporting **KV-cached prefill + incremental decode**, **temperature**, **top-$k$**, and **top-$p$ (nucleus)** sampling.

---

## Repository Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions CI (pytest on Python 3.10 & 3.11)
├── src/
│   ├── model/
│   │   ├── config.py          # ModelConfig dataclass & ablation switches
│   │   ├── kv_cache.py        # Pre-allocated per-layer KV-cache
│   │   ├── layers.py          # Linear, Embedding, RMSNorm, LayerNorm, RoPE, SwiGLU, GQA, Block
│   │   └── transformer.py     # LlamaTransformer & numerically stable cross_entropy_loss
│   ├── optim/
│   │   └── adamw.py           # From-scratch AdamW & CosineWarmupScheduler
│   ├── data/
│   │   ├── tokenizer.py       # CharTokenizer & from-scratch BPETokenizer
│   │   └── dataset.py         # TinyShakespeare loader & deterministic batch sampler
│   ├── train.py               # Training loop, grad clipping, checkpointing, CLI
│   └── generate.py            # Cached & uncached autoregressive sampling CLI
├── experiments/
│   ├── ablation_study.py      # Controlled 5-variant architectural ablation suite
│   └── benchmark_kv_cache.py  # KV-cache latency scaling & memory footprint benchmark
├── tests/                     # 18 unit & numerical parity tests (pytest)
├── results/                   # Generated ablation plots, metrics JSON, and samples
├── LICENSE                    # MIT License
├── pyproject.toml             # Package & pytest configuration
└── requirements.txt           # Pip dependencies
```

---

## Empirical Results (CPU Benchmarks)

### 1. Controlled Architectural Ablation Study (TinyShakespeare)

All 5 variants share identical depth (`n_layers=4`), width (`dim=96`), query heads (`n_heads=4`), context window (`seq_len=96`), batch size (`24`), optimizer (`AdamW`), and training budget (`300 steps`, `seed=42`):

| Variant | Parameters | Best Val Loss | Final Val PPL | Throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| **Full MHA** (`RMSNorm + RoPE + SwiGLU + MHA-4`) | 449,472 | **2.0235** | **7.56** | 7,088 |
| **LLaMA Baseline** (`RMSNorm + RoPE + SwiGLU + GQA-2`) | 412,608 | 2.0441 | 7.72 | 6,759 |
| **Multi-Query MQA** (`RMSNorm + RoPE + SwiGLU + MQA-1`) | 394,176 | 2.0747 | 7.96 | 7,546 |
| **GPT-Style** (`LayerNorm + RoPE + GELU + GQA-2`) | 413,472 | 2.1227 | 8.35 | 5,984 |
| **Learned PosEmb** (`RMSNorm + Learned + SwiGLU + GQA-2`) | 437,184 | 2.4052 | 11.08 | 8,058 |

**Key Takeaways:**
- **RoPE vs. Learned Absolute PE**: Replacing RoPE with learned positional embeddings degrades validation perplexity from **7.72 → 11.08** (+3.36 PPL) despite adding +24.5K parameters.
- **RMSNorm + SwiGLU vs. LayerNorm + GELU**: At matched parameter count (~413K), RMSNorm + SwiGLU outperforms LayerNorm + GELU on both perplexity (**7.72 vs. 8.35**) and CPU throughput (**6,759 vs. 5,984 tok/s**).
- **GQA Tradeoff**: GQA-2 cuts KV-cache footprint by **50%** vs. MHA-4 with only **+0.16** perplexity cost (`7.72` vs. `7.56`).

![Architectural Ablation Curves](results/ablation_curves.png)

### 2. KV-Cache Latency & Memory Benchmark

Verified bit-for-bit greedy decoding equivalence (`torch.equal`) between cached and uncached forward passes across sequence lengths (`dim=128`, `n_layers=4`, `n_heads=4`, `n_kv_heads=2`, prompt length `16`):

| Generated Tokens | Uncached $O(T^2)$ (ms) | KV-Cached $O(T)$ (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 253.2 | 216.2 | **1.17×** |
| 64 | 542.2 | 370.1 | **1.46×** |
| 128 | 1,382.4 | 791.1 | **1.75×** |
| 192 | 3,100.3 | 1,242.9 | **2.49×** |

KV-Cache memory footprint at `max_seq_len=2048` (`batch_size=1`, `fp32`):
- **MHA (`4 kv heads`)**: `8,192.0 KB`
- **GQA (`2 kv heads`)**: `4,096.0 KB` (**50% reduction**)
- **MQA (`1 kv head`)**: `2,048.0 KB` (**75% reduction**)

![KV-Cache Benchmark](results/kv_cache_benchmark.png)

---

## Quickstart

### 0. Installation
```bash
git clone https://github.com/nireknj/llama-from-scratch.git
cd llama-from-scratch
pip install -r requirements.txt
```

### 1. Run Verification Tests (18 tests)
```bash
python -m pytest -v
```
Tests verify:
- `RMSNorm` & `LayerNorm` exact numerical parity against analytical / PyTorch formulas
- `RoPE` norm preservation and strict relative-position dot-product invariance
- Causal mask non-leakage under future-token perturbation
- Exact logit equivalence (`atol=1e-5`) between full-sequence forward and prefill + step-by-step `KVCache` across `MHA`, `GQA`, `MQA`, `rope`, and `learned`
- Custom `AdamW` trajectory parity with `torch.optim.AdamW` (`atol=1e-6`)
- Lossless `CharTokenizer` & `BPETokenizer` roundtrips and single-batch overfit convergence

### 2. Train a Model
```bash
python -m src.train --dim 128 --n-layers 4 --n-heads 4 --n-kv-heads 2 --max-steps 500
```

### 3. Generate Text with KV-Cache
```bash
python -m src.generate --checkpoint checkpoints/baseline/checkpoint.pt --tokenizer checkpoints/baseline/tokenizer.json --prompt "ROMEO:\n" --max-new-tokens 200
```

### 4. Reproduce Ablations & KV-Cache Benchmarks
```bash
python -m experiments.benchmark_kv_cache
python -m experiments.ablation_study --max-steps 300 --batch-size 24 --seq-len 96
```

Sample output from the 412K-parameter LLaMA baseline after 300 CPU steps (`results/sample_generation.txt`):
```text
ROMEO:
I he dend to the fill, me your hall seas blows a gearther and and
That he prown as dall sill there of lest.

MODINT:
Will thendes mided athand, pe brethe tof di
```

---

## References

- **LLaMA / LLaMA 2**: Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models* & *LLaMA 2: Open Foundation and Fine-Tuned Chat Models*
- **RMSNorm**: Zhang & Sennrich (2019), *Root Mean Square Layer Normalization*
- **RoPE**: Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*
- **SwiGLU**: Shazeer (2020), *GLU Variants Improve Transformer*
- **Grouped-Query Attention (GQA)**: Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*
- **LayerNorm & GELU (Baselines)**: Ba et al. (2016), *Layer Normalization*; Hendrycks & Gimpel (2016), *Gaussian Error Linear Units (GELUs)*
- **AdamW**: Loshchilov & Hutter (2017), *Decoupled Weight Decay Regularization*
- **Byte-Pair Encoding (BPE)**: Sennrich et al. (2016), *Neural Machine Translation of Rare Words with Subword Units*; Radford et al. (2019), *Language Models are Unsupervised Multitask Learners*

## License

Released under the [MIT License](LICENSE).
