from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.data.tokenizer import BPETokenizer, CharTokenizer
from src.optim import AdamW, CosineWarmupScheduler


def test_custom_adamw_matches_pytorch_reference() -> None:
    torch.manual_seed(20)
    w_custom = nn.Parameter(torch.randn(8, 8))
    w_ref = nn.Parameter(w_custom.detach().clone())

    opt_custom = AdamW([w_custom], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    opt_ref = torch.optim.AdamW(
        [w_ref], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
    )

    for step in range(10):
        grad = torch.randn(8, 8)
        opt_custom.zero_grad()
        opt_ref.zero_grad()
        w_custom.grad = grad.clone()
        w_ref.grad = grad.clone()
        opt_custom.step()
        opt_ref.step()
        assert torch.allclose(w_custom, w_ref, atol=1e-6), f"Mismatch at step {step}"


def test_cosine_warmup_scheduler_profile() -> None:
    p = nn.Parameter(torch.zeros(2))
    opt = AdamW([p], lr=1e-3)
    sched = CosineWarmupScheduler(
        opt, warmup_steps=4, max_steps=14, max_lr=1e-3, min_lr=1e-4
    )
    lrs = [sched.step(s) for s in range(15)]
    assert abs(lrs[0] - 2.5e-4) < 1e-9
    assert abs(lrs[3] - 1e-3) < 1e-9
    assert lrs[4] <= lrs[3]
    assert abs(lrs[14] - 1e-4) < 1e-9


def test_char_and_bpe_tokenizers_roundtrip(tmp_path: Path) -> None:
    corpus = "To be, or not to be, that is the question.\nWhether 'tis nobler in the mind."
    char_tok = CharTokenizer.from_text(corpus)
    assert char_tok.decode(char_tok.encode(corpus)) == corpus
    char_path = tmp_path / "char.json"
    char_tok.save(char_path)
    assert CharTokenizer.load(char_path).encode(corpus) == char_tok.encode(corpus)

    bpe_tok = BPETokenizer.train(corpus, vocab_size=280)
    assert bpe_tok.vocab_size <= 280
    assert len(bpe_tok.encode(corpus)) < len(corpus.encode("utf-8"))
    assert bpe_tok.decode(bpe_tok.encode(corpus)) == corpus
    bpe_path = tmp_path / "bpe.json"
    bpe_tok.save(bpe_path)
    assert BPETokenizer.load(bpe_path).encode(corpus) == bpe_tok.encode(corpus)
