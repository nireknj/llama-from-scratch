from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig
from .kv_cache import KVCache
from .layers import (
    Dropout,
    Embedding,
    Linear,
    RotaryEmbedding,
    TransformerBlock,
    make_norm,
)


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Numerically stable cross-entropy loss implemented via log-sum-exp.

    Args:
        logits: Unnormalized log-probabilities of shape (..., vocab_size).
        targets: Ground-truth token IDs of shape (...).
    """
    logits_fp32 = logits.float().view(-1, logits.shape[-1])
    targets_flat = targets.view(-1)

    max_logits = logits_fp32.max(dim=-1, keepdim=True).values
    shifted = logits_fp32 - max_logits
    log_sum_exp = max_logits + torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_probs = logits_fp32 - log_sum_exp

    nll = -log_probs.gather(dim=-1, index=targets_flat.unsqueeze(-1)).squeeze(-1)
    return nll.mean()


class LlamaTransformer(nn.Module):
    """Decoder-only LLaMA-style causal language model implemented from scratch."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = Embedding(config.vocab_size, config.dim, init_std=0.02)
        self.emb_dropout = Dropout(config.dropout)

        self.pos_emb: Embedding | None = (
            Embedding(config.max_seq_len, config.dim, init_std=0.02)
            if config.pos_encoding == "learned"
            else None
        )
        self.rotary_emb: RotaryEmbedding | None = (
            RotaryEmbedding(config.head_dim, config.max_seq_len, theta=config.rope_theta)
            if config.pos_encoding == "rope"
            else None
        )

        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm_f = make_norm(config)
        self.lm_head = Linear(config.dim, config.vocab_size, bias=False, init_std=0.02)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass supporting training (with targets) and cached inference.

        Args:
            input_ids: Token indices of shape (B, T).
            targets: Optional target token indices of shape (B, T).
            kv_cache: Optional KVCache for incremental autoregressive decoding.
            start_pos: Absolute sequence start index when decoding incrementally.

        Returns:
            Tuple of (logits, loss) where logits has shape (B, T, vocab_size)
            during training/prefill, or (B, T, vocab_size) for the input chunk.
        """
        _, seq_len = input_ids.shape
        if start_pos + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {start_pos + seq_len} exceeds max_seq_len "
                f"({self.config.max_seq_len})"
            )

        h = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(
                start_pos, start_pos + seq_len, device=input_ids.device
            )
            h = h + self.pos_emb(positions).unsqueeze(0)
        h = self.emb_dropout(h)

        for block in self.blocks:
            h = block(
                h,
                rotary_emb=self.rotary_emb,
                kv_cache=kv_cache,
                start_pos=start_pos,
            )

        h = self.norm_f(h)
        logits = self.lm_head(h)

        loss = cross_entropy_loss(logits, targets) if targets is not None else None
        return logits, loss

    def create_kv_cache(
        self, batch_size: int = 1, device: torch.device | str | None = None
    ) -> KVCache:
        target_device = device or self.tok_emb.weight.device
        return KVCache(
            n_layers=self.config.n_layers,
            batch_size=batch_size,
            max_seq_len=self.config.max_seq_len,
            n_kv_heads=self.config.n_kv_heads,
            head_dim=self.config.head_dim,
            dtype=self.tok_emb.weight.dtype,
            device=target_device,
        )

    def count_parameters(self, unique_only: bool = True) -> int:
        if not unique_only:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        return total

    def estimate_flops_per_token(self, seq_len: int) -> int:
        """Estimate forward-pass MACs*2 FLOPs per token for a given context length."""
        cfg = self.config
        n_params_no_emb = self.count_parameters(unique_only=True) - self.tok_emb.weight.numel()
        # Each non-embedding weight participates in ~2 FLOPs per token, plus attention QK^T & AV
        attn_flops = 2 * cfg.n_layers * 2 * cfg.n_heads * cfg.head_dim * seq_len
        return 2 * n_params_no_emb + attn_flops
