from __future__ import annotations

import torch
import torch.nn.functional as F

from src.model import (
    GELUMLP,
    GroupedQueryAttention,
    LayerNorm,
    LlamaTransformer,
    ModelConfig,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    cross_entropy_loss,
)
from src.model.layers import stable_softmax


def test_rmsnorm_matches_analytic_formula() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16, requires_grad=True)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)

    out = norm(x)
    ref = (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * norm.weight
    assert torch.allclose(out, ref, atol=1e-6)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_layernorm_matches_pytorch_reference() -> None:
    torch.manual_seed(1)
    x = torch.randn(3, 7, 32)
    ln = LayerNorm(32, eps=1e-5)
    with torch.no_grad():
        ln.weight.normal_(1.0, 0.2)
        ln.bias.normal_(0.0, 0.2)

    out = ln(x)
    ref = F.layer_norm(x, (32,), weight=ln.weight, bias=ln.bias, eps=1e-5)
    assert torch.allclose(out, ref, atol=1e-5)


def test_stable_softmax_and_cross_entropy_match_pytorch() -> None:
    torch.manual_seed(2)
    logits = torch.tensor([[1000.0, 999.0, -1000.0], [-50.0, 0.0, 50.0]])
    assert torch.allclose(stable_softmax(logits, dim=-1), torch.softmax(logits, dim=-1), atol=1e-6)

    rand_logits = torch.randn(4, 12, 65, requires_grad=True)
    targets = torch.randint(0, 65, (4, 12))
    loss = cross_entropy_loss(rand_logits, targets)
    ref = F.cross_entropy(rand_logits.view(-1, 65), targets.view(-1))
    assert torch.allclose(loss, ref, atol=1e-5)


def test_rope_norm_preservation_and_relative_position_invariance() -> None:
    torch.manual_seed(3)
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64, theta=10000.0)
    q = torch.randn(1, 2, 1, 16)
    k = torch.randn(1, 2, 1, 16)

    q_rot_m, k_rot_n = rope(q, k, start_pos=0)
    assert torch.allclose(q_rot_m.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    # Dot product <R_m q, R_n k> must depend only on relative offset (m - n)
    q_m1, _ = rope(q, k, start_pos=5)
    _, k_n1 = rope(q, k, start_pos=2)
    dot1 = (q_m1 * k_n1).sum(dim=-1)

    q_m2, _ = rope(q, k, start_pos=17)
    _, k_n2 = rope(q, k, start_pos=14)
    dot2 = (q_m2 * k_n2).sum(dim=-1)

    assert torch.allclose(dot1, dot2, atol=1e-5)


def test_causal_mask_blocks_future_tokens() -> None:
    torch.manual_seed(4)
    cfg = ModelConfig(vocab_size=32, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
    model = LlamaTransformer(cfg)
    model.eval()

    x = torch.randint(0, 32, (2, 10))
    x_perturbed = x.clone()
    x_perturbed[:, 7:] = (x_perturbed[:, 7:] + 1) % 32

    with torch.no_grad():
        logits_a, _ = model(x)
        logits_b, _ = model(x_perturbed)

    # Positions 0..6 must be strictly unaffected by changes at positions >= 7
    assert torch.allclose(logits_a[:, :7, :], logits_b[:, :7, :], atol=1e-6)
    assert not torch.allclose(logits_a[:, 7:, :], logits_b[:, 7:, :], atol=1e-4)


def test_gqa_reduces_kv_parameters_and_cache_memory() -> None:
    cfg_mha = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=4)
    cfg_gqa = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=1)

    mha = LlamaTransformer(cfg_mha)
    gqa = LlamaTransformer(cfg_gqa)

    assert gqa.count_parameters() < mha.count_parameters()
    assert gqa.create_kv_cache().memory_bytes * 4 == mha.create_kv_cache().memory_bytes


def test_swiglu_and_gelu_mlp_shapes_and_gradients() -> None:
    cfg_swiglu = ModelConfig(dim=32, n_heads=4, n_kv_heads=2, mlp_type="swiglu")
    cfg_gelu = ModelConfig(dim=32, n_heads=4, n_kv_heads=2, mlp_type="gelu")

    x = torch.randn(2, 6, 32, requires_grad=True)
    out_s = SwiGLU(cfg_swiglu)(x)
    out_g = GELUMLP(cfg_gelu)(x)
    assert out_s.shape == (2, 6, 32)
    assert out_g.shape == (2, 6, 32)
    (out_s.sum() + out_g.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
