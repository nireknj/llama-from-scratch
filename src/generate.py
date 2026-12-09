from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.tokenizer import BPETokenizer, CharTokenizer
from src.model import LlamaTransformer
from src.model.layers import stable_softmax
from src.train import load_checkpoint


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample next token IDs of shape (B, 1) from logits of shape (B, vocab_size)."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature

    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = stable_softmax(scaled, dim=-1)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep at least the highest-probability token
        remove_mask = (cumulative_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(dim=-1, index=sampled_sorted)

    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_with_cache(
    model: LlamaTransformer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Autoregressive decoding using pre-allocated KV-cache (O(T) total attention work)."""
    was_training = model.training
    model.eval()
    if max_new_tokens <= 0:
        if was_training:
            model.train()
        return prompt_ids.clone()
    bsz, prompt_len = prompt_ids.shape
    total_len = prompt_len + max_new_tokens
    if total_len > model.config.max_seq_len:
        raise ValueError(
            f"Requested total length {total_len} exceeds max_seq_len ({model.config.max_seq_len})"
        )

    kv_cache = model.create_kv_cache(batch_size=bsz, device=prompt_ids.device)

    # Prefill entire prompt in one forward pass
    logits, _ = model(prompt_ids, kv_cache=kv_cache, start_pos=0)
    next_token = sample_next_token(
        logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
    )

    generated = [prompt_ids, next_token]
    for step in range(1, max_new_tokens):
        cur_pos = prompt_len + step - 1
        step_logits, _ = model(next_token, kv_cache=kv_cache, start_pos=cur_pos)
        next_token = sample_next_token(
            step_logits[:, -1, :],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        generated.append(next_token)

    if was_training:
        model.train()
    return torch.cat(generated, dim=1)


@torch.no_grad()
def generate_uncached(
    model: LlamaTransformer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Reference uncached decoding (recomputes full prefix each step)."""
    was_training = model.training
    model.eval()
    tokens = prompt_ids.clone()
    for _ in range(max_new_tokens):
        window = tokens[:, -model.config.max_seq_len :]
        logits, _ = model(window)
        next_token = sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
        )
        tokens = torch.cat([tokens, next_token], dim=1)
    if was_training:
        model.train()
    return tokens


def load_tokenizer_auto(path: str | Path) -> CharTokenizer | BPETokenizer:
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("type") == "bpe":
        return BPETokenizer.load(path)
    return CharTokenizer.load(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text using trained LLaMA checkpoint")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/baseline/checkpoint.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/baseline/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="ROMEO:\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, _ = load_checkpoint(args.checkpoint)
    tokenizer = load_tokenizer_auto(args.tokenizer)
    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    gen = torch.Generator().manual_seed(args.seed)
    out_ids = generate_with_cache(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        generator=gen,
    )
    print(tokenizer.decode(out_ids[0].tolist()))


if __name__ == "__main__":
    main()
