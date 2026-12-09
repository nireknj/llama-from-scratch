from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class CharTokenizer:
    """Deterministic character-level tokenizer."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(list(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"type": "char", "chars": self.chars}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["chars"])


class BPETokenizer:
    """Byte-level Byte-Pair Encoding (BPE) tokenizer implemented from scratch."""

    def __init__(self, merges: dict[tuple[int, int], int] | None = None) -> None:
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @staticmethod
    def _count_pairs(ids: list[int]) -> Counter[tuple[int, int]]:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}")
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256
        merges: dict[tuple[int, int], int] = {}

        for step in range(num_merges):
            counts = cls._count_pairs(ids)
            if not counts:
                break
            top_pair = max(counts, key=counts.__getitem__)
            if counts[top_pair] < 2:
                break
            new_id = 256 + step
            ids = cls._merge_pair(ids, top_pair, new_id)
            merges[top_pair] = new_id

        return cls(merges=merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = self._count_pairs(ids)
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[idx] for idx in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        serializable = [[p0, p1, idx] for (p0, p1), idx in self.merges.items()]
        Path(path).write_text(
            json.dumps({"type": "bpe", "merges": serializable}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(p0, p1): idx for p0, p1, idx in payload["merges"]}
        return cls(merges=merges)
