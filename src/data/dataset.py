from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import requests
import torch

from .tokenizer import BPETokenizer, CharTokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


@dataclass
class DatasetSplit:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    tokenizer: CharTokenizer | BPETokenizer
    raw_text: str


def download_tiny_shakespeare(
    cache_path: str | Path = "data/tinyshakespeare.txt",
    retries: int = 3,
    timeout: int = 60,
) -> str:
    path = Path(cache_path)
    if path.exists():
        return path.read_text(encoding="utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(TINY_SHAKESPEARE_URL, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            path.write_text(text, encoding="utf-8")
            return text
        except requests.RequestException as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download TinyShakespeare after {retries} attempts") from last_err


def load_tiny_shakespeare(
    cache_path: str | Path = "data/tinyshakespeare.txt",
    tokenizer_type: str = "char",
    bpe_vocab_size: int = 512,
    val_fraction: float = 0.1,
) -> DatasetSplit:
    """Load TinyShakespeare, tokenize, and split chronologically into train/val."""
    text = download_tiny_shakespeare(cache_path)
    split_idx = int(len(text) * (1.0 - val_fraction))
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    if tokenizer_type == "char":
        tokenizer: CharTokenizer | BPETokenizer = CharTokenizer.from_text(text)
    elif tokenizer_type == "bpe":
        tokenizer = BPETokenizer.train(train_text, vocab_size=bpe_vocab_size)
    else:
        raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")

    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    return DatasetSplit(
        train_ids=train_ids,
        val_ids=val_ids,
        tokenizer=tokenizer,
        raw_text=text,
    )


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) next-token prediction windows."""
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset length ({len(data)}) too small for seq_len ({seq_len})"
        )
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    x = data[idx].to(device)
    y = data[idx + 1].to(device)
    return x, y
