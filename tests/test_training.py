from __future__ import annotations

from pathlib import Path

import torch

from src.model import LlamaTransformer, ModelConfig
from src.optim import AdamW, CosineWarmupScheduler, build_param_groups
from src.train import clip_grad_norm, load_checkpoint, save_checkpoint


def test_single_batch_overfit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(30)
    cfg = ModelConfig(
        vocab_size=24,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        dropout=0.0,
    )
    model = LlamaTransformer(cfg)
    optimizer = AdamW(build_param_groups(model, weight_decay=0.01), lr=8e-3)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=10, max_steps=150, max_lr=8e-3, min_lr=1e-3
    )

    x = torch.randint(0, 24, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    model.train()
    initial_loss = None
    final_loss = None
    for step in range(150):
        scheduler.step(step)
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        assert loss is not None
        if initial_loss is None:
            initial_loss = float(loss.item())
        loss.backward()
        clip_grad_norm(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert initial_loss > 2.5
    assert final_loss < 0.05

    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(ckpt_path, model, optimizer, step=150, best_val_loss=final_loss)
    reloaded, ckpt = load_checkpoint(ckpt_path)
    assert ckpt["step"] == 150

    model.eval()
    with torch.no_grad():
        logits_orig, _ = model(x)
        logits_reloaded, _ = reloaded(x)
    assert torch.allclose(logits_orig, logits_reloaded, atol=1e-6)
