from __future__ import annotations

import pytest
import torch

from src.generate import generate_uncached, generate_with_cache
from src.model import LlamaTransformer, ModelConfig


@pytest.mark.parametrize("pos_encoding", ["rope", "learned"])
@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_kv_cache_matches_full_forward_logits(
    pos_encoding: str, n_kv_heads: int
) -> None:
    torch.manual_seed(10)
    cfg = ModelConfig(
        vocab_size=48,
        dim=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        max_seq_len=32,
        pos_encoding=pos_encoding,
    )
    model = LlamaTransformer(cfg)
    model.eval()

    tokens = torch.randint(0, 48, (2, 14))
    with torch.no_grad():
        full_logits, _ = model(tokens)

        cache = model.create_kv_cache(batch_size=2)
        prefill_len = 6
        prefill_logits, _ = model(tokens[:, :prefill_len], kv_cache=cache, start_pos=0)
        assert torch.allclose(prefill_logits, full_logits[:, :prefill_len, :], atol=1e-5)

        step_logits_list = []
        for pos in range(prefill_len, tokens.shape[1]):
            step_logits, _ = model(
                tokens[:, pos : pos + 1], kv_cache=cache, start_pos=pos
            )
            step_logits_list.append(step_logits)
        cached_tail = torch.cat(step_logits_list, dim=1)

    assert torch.allclose(cached_tail, full_logits[:, prefill_len:, :], atol=1e-5)


def test_greedy_generation_cached_equals_uncached() -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=32,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=40,
    )
    model = LlamaTransformer(cfg)
    model.eval()

    prompt = torch.randint(0, 32, (1, 5))
    out_cached = generate_with_cache(model, prompt, max_new_tokens=15, temperature=0.0)
    out_uncached = generate_uncached(model, prompt, max_new_tokens=15, temperature=0.0)

    assert torch.equal(out_cached, out_uncached)
