from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class ModelConfig:
    """Configuration for the from-scratch LLaMA-style Transformer."""

    vocab_size: int = 65
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    hidden_dim: int | None = None
    multiple_of: int = 32
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_weights: bool = True

    # Controlled architectural ablation switches
    norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm"
    mlp_type: Literal["swiglu", "gelu"] = "swiglu"
    pos_encoding: Literal["rope", "learned"] = "rope"

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE rotation pairs"
            )
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")
        if self.mlp_type not in ("swiglu", "gelu"):
            raise ValueError(f"Unsupported mlp_type: {self.mlp_type}")
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def resolved_hidden_dim(self) -> int:
        """Compute feed-forward inner dimension.

        For SwiGLU (which uses 3 projection matrices instead of 2), LLaMA scales
        4 * dim by 2/3 to match parameter count with a standard 4x MLP, then
        rounds up to a multiple of `multiple_of` for hardware alignment.
        """
        if self.hidden_dim is not None:
            return self.hidden_dim
        if self.mlp_type == "swiglu":
            raw = int(2 * (4 * self.dim) / 3)
            return ((raw + self.multiple_of - 1) // self.multiple_of) * self.multiple_of
        return 4 * self.dim
