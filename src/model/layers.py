from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import ModelConfig
from .kv_cache import KVCache


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax implemented from raw tensor operations."""
    x_fp32 = x.float()
    max_vals = x_fp32.max(dim=dim, keepdim=True).values
    shifted = x_fp32 - max_vals
    exp_x = torch.exp(shifted)
    probs = exp_x / exp_x.sum(dim=dim, keepdim=True)
    return probs.to(x.dtype)


class Dropout(nn.Module):
    """Inverted dropout implemented from scratch using Bernoulli masks."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = (torch.rand_like(x) >= self.p).to(x.dtype)
        return (x * mask) / keep_prob


class Linear(nn.Module):
    """Affine linear transformation y = xW^T + b implemented via raw nn.Parameter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        std = init_std if init_std is not None else (1.0 / math.sqrt(in_features))
        nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(nn.Module):
    """Token or position lookup table implemented via raw nn.Parameter."""

    def __init__(
        self, num_embeddings: int, embedding_dim: int, init_std: float = 0.02
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight, mean=0.0, std=init_std)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.weight[indices]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Normalizes activations purely by their root-mean-square magnitude without
    mean-centering, reducing memory bandwidth and overhead compared to LayerNorm.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms_inv).to(x.dtype)
        return normed * self.weight


class LayerNorm(nn.Module):
    """Standard Layer Normalization (Ba et al., 2016) implemented from scratch."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        mean = x_fp32.mean(dim=-1, keepdim=True)
        var = (x_fp32 - mean).pow(2).mean(dim=-1, keepdim=True)
        normed = ((x_fp32 - mean) * torch.rsqrt(var + self.eps)).to(x.dtype)
        return normed * self.weight + self.bias


def make_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.dim, eps=config.norm_eps)
    return LayerNorm(config.dim, eps=config.norm_eps)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (Su et al., 2021).

    Encodes absolute position m by rotating consecutive 2D subspaces of queries
    and keys by angle m * theta_i, so their dot product q_m^T k_n depends solely
    on the relative displacement (m - n).
    """

    def __init__(
        self, head_dim: int, max_seq_len: int, theta: float = 10000.0
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)

        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embeddings to q and k of shape (B, n_heads, T, head_dim)."""
        seq_len = q.shape[2]
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence position {end_pos} exceeds max_seq_len ({self.max_seq_len})"
            )

        cos = self.cos_cached[start_pos:end_pos].view(1, 1, seq_len, -1)
        sin = self.sin_cached[start_pos:end_pos].view(1, 1, seq_len, -1)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)

    @staticmethod
    def _rotate(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        x_fp32_1, x_fp32_2 = x1.float(), x2.float()
        out1 = x_fp32_1 * cos - x_fp32_2 * sin
        out2 = x_fp32_1 * sin + x_fp32_2 * cos
        return torch.cat([out1, out2], dim=-1).to(x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer, 2020; LLaMA).

    FFN_SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down
    where SiLU(z) = z * sigmoid(z).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.resolved_hidden_dim
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        self.w_gate = Linear(config.dim, hidden_dim, bias=False, init_std=0.02)
        self.w_up = Linear(config.dim, hidden_dim, bias=False, init_std=0.02)
        self.w_down = Linear(
            hidden_dim, config.dim, bias=False, init_std=residual_std
        )
        self.dropout = Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w_gate(x)
        silu_gate = gate * torch.sigmoid(gate)
        up = self.w_up(x)
        return self.dropout(self.w_down(silu_gate * up))


class GELUMLP(nn.Module):
    """Standard Transformer MLP with Hendrycks & Gimpel tanh-GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.resolved_hidden_dim
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        self.w_up = Linear(config.dim, hidden_dim, bias=False, init_std=0.02)
        self.w_down = Linear(
            hidden_dim, config.dim, bias=False, init_std=residual_std
        )
        self.dropout = Dropout(config.dropout)

    @staticmethod
    def _gelu(z: torch.Tensor) -> torch.Tensor:
        sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
        return 0.5 * z * (1.0 + torch.tanh(sqrt_2_over_pi * (z + 0.044715 * z.pow(3))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(self._gelu(self.w_up(x))))


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (Ainslie et al., 2023) with explicit KV-cache.

    Generalizes Multi-Head Attention (n_kv_heads == n_heads) and Multi-Query
    Attention (n_kv_heads == 1). KV heads are cached prior to repetition so
    inference KV memory scales with `n_kv_heads` rather than `n_heads`.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        self.w_q = Linear(
            config.dim, self.n_heads * self.head_dim, bias=False, init_std=0.02
        )
        self.w_k = Linear(
            config.dim, self.n_kv_heads * self.head_dim, bias=False, init_std=0.02
        )
        self.w_v = Linear(
            config.dim, self.n_kv_heads * self.head_dim, bias=False, init_std=0.02
        )
        self.w_o = Linear(
            self.n_heads * self.head_dim, config.dim, bias=False, init_std=residual_std
        )
        self.attn_dropout = Dropout(config.dropout)
        self.resid_dropout = Dropout(config.dropout)

    @staticmethod
    def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Expand KV tensor from (B, n_kv_heads, T, head_dim) to (B, n_heads, T, head_dim)."""
        if n_rep == 1:
            return x
        bsz, n_kv_heads, seq_len, head_dim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: RotaryEmbedding | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # Project and reshape into (B, n_heads, T, head_dim)
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.w_k(x)
            .view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.w_v(x)
            .view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        if rotary_emb is not None:
            q, k = rotary_emb(q, k, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos=start_pos)

        k_rep = self._repeat_kv(k, self.n_rep)
        v_rep = self._repeat_kv(v, self.n_rep)

        # Scaled dot-product attention in float32 for numerical stability
        scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * self.scale

        t_q = q.shape[2]
        t_k = k_rep.shape[2]
        if t_q > 1 or t_k != start_pos + 1:
            # Query at offset start_pos + i can attend to keys j <= start_pos + i
            q_pos = torch.arange(start_pos, start_pos + t_q, device=x.device).unsqueeze(1)
            k_pos = torch.arange(t_k, device=x.device).unsqueeze(0)
            causal_mask = k_pos > q_pos
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_probs = self.attn_dropout(stable_softmax(scores, dim=-1).to(x.dtype))
        out = torch.matmul(attn_probs, v_rep)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_dropout(self.w_o(out))


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block: Norm -> GQA -> Residual -> Norm -> FFN -> Residual."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = make_norm(config)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = make_norm(config)
        self.ffn: nn.Module = (
            SwiGLU(config) if config.mlp_type == "swiglu" else GELUMLP(config)
        )

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: RotaryEmbedding | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            rotary_emb=rotary_emb,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x
