from __future__ import annotations

import torch


class KVCache:
    """Pre-allocated per-layer Key-Value cache for autoregressive decoding.

    Stores only `n_kv_heads` (rather than `n_heads`), realizing the memory
    reduction of Grouped-Query Attention (GQA) during incremental inference.
    """

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.seq_len = 0

        cache_shape = (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(cache_shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros(cache_shape, dtype=dtype, device=device)

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Insert new keys/values at [start_pos : start_pos + seq_len] and return full prefix.

        Args:
            layer_idx: Transformer layer index.
            k: New key tensor of shape (B, n_kv_heads, T_new, head_dim).
            v: New value tensor of shape (B, n_kv_heads, T_new, head_dim).
            start_pos: Starting sequence position for this chunk.

        Returns:
            Tuple (k_all, v_all) each of shape (B, n_kv_heads, start_pos + T_new, head_dim).
        """
        t_new = k.shape[2]
        end_pos = start_pos + t_new
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow: end_pos ({end_pos}) exceeds max_seq_len ({self.max_seq_len})"
            )

        self.k_cache[layer_idx, :, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx, :, :, start_pos:end_pos, :] = v

        # Advance logical sequence length once all layers or the last layer writes,
        # or track max end_pos observed.
        if end_pos > self.seq_len:
            self.seq_len = end_pos

        return (
            self.k_cache[layer_idx, :, :, :end_pos, :],
            self.v_cache[layer_idx, :, :, :end_pos, :],
        )

    def reset(self) -> None:
        self.seq_len = 0
        self.k_cache.zero_()
        self.v_cache.zero_()

    @property
    def memory_bytes(self) -> int:
        return (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )
