"""Phase 5: Pure PyTorch inference script for TinyLLM (no external API).

Supports:
- temperature scaling (0.0 for greedy decoding)
- top-k filtering
- top-p (nucleus) filtering
- token-by-token streaming output (safe for multi-byte UTF-8 like Telugu)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator

import torch

from model import ModelConfig, TinyLLM
from tokenizer import decode_tokens, encode_text, load_tokenizer


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Filter a (B, vocab_size) logit tensor using top-k and nucleus (top-p) sampling."""
    filtered = logits.clone()
    vocab_size = filtered.size(-1)

    if top_k > 0 and top_k < vocab_size:
        kth_vals, _ = torch.topk(filtered, top_k, dim=-1)
        min_keep = kth_vals[:, -1].unsqueeze(-1)
        filtered = torch.where(filtered < min_keep, torch.full_like(filtered, float("-inf")), filtered)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above top_p (always keep at least the top token)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False

        remove_mask = torch.zeros_like(filtered, dtype=torch.bool)
        remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove_mask, float("-inf"))

    return filtered


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
) -> torch.Tensor:
    """Sample next token ID of shape (B, 1) from (B, vocab_size) logits."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / temperature
    filtered = apply_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
    probs = torch.softmax(filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def stream_generate(
    model: TinyLLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 20,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    device: torch.device | None = None,
) -> Iterator[str]:
    """Yield newly decoded text chunks token-by-token."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    prompt_ids = encode_text(tokenizer, prompt)
    if not prompt_ids:
        bos = tokenizer.token_to_id("<bos>")
        prompt_ids = [bos if bos is not None else 0]

    # Truncate prompt if it leaves no room in context window
    max_prompt_len = max(1, model.cfg.context_length - 1)
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _, kvs = model(x, use_cache=True)

    generated_ids: list[int] = []
    printed_len = 0
    eos_id = tokenizer.token_to_id("<eos>")

    for _ in range(max_new_tokens):
        next_id = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)
        tok_id = int(next_id.item())
        if eos_id is not None and tok_id == eos_id:
            break

        generated_ids.append(tok_id)
        full_text = decode_tokens(tokenizer, generated_ids, skip_special_tokens=True)
        # Hold incomplete trailing UTF-8 replacement characters until completed by next byte token
        safe_end = len(full_text)
        while safe_end > printed_len and full_text[safe_end - 1] == "\ufffd":
            safe_end -= 1
        if safe_end > printed_len:
            chunk = full_text[printed_len:safe_end]
            printed_len = safe_end
            yield chunk

        if len(prompt_ids) + len(generated_ids) >= model.cfg.context_length:
            break
        logits, _, kvs = model(next_id, past_kvs=kvs, use_cache=True)

    # Flush any remaining characters
    if generated_ids:
        full_text = decode_tokens(tokenizer, generated_ids, skip_special_tokens=True)
        if len(full_text) > printed_len:
            yield full_text[printed_len:]


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | None = None,
) -> tuple[TinyLLM, dict]:
    """Load TinyLLM weights and config from a saved training checkpoint."""
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]["model"]
    model_cfg = ModelConfig(
        vocab_size=int(cfg_dict["vocab_size"]),
        n_layers=int(cfg_dict["n_layers"]),
        d_model=int(cfg_dict["d_model"]),
        n_heads=int(cfg_dict["n_heads"]),
        d_ff=int(cfg_dict["d_ff"]),
        context_length=int(cfg_dict["context_length"]),
        dropout=0.0,
        rope_theta=float(cfg_dict.get("rope_theta", 10000.0)),
        norm_eps=float(cfg_dict.get("norm_eps", 1e-5)),
        tie_weights=bool(cfg_dict.get("tie_weights", True)),
    )
    model = TinyLLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def generate_text(
    ckpt_path: str | Path,
    tokenizer_path: str | Path = "tokenizer.json",
    prompt: str = "The king went to the",
    max_new_tokens: int = 20,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    stream: bool = True,
    seed: int | None = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    device = torch.device("cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, device=device)
    tok = load_tokenizer(tokenizer_path)

    chunks: list[str] = []
    if stream:
        sys.stdout.write(prompt)
        sys.stdout.flush()
    for chunk in stream_generate(
        model,
        tok,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        device=device,
    ):
        chunks.append(chunk)
        if stream:
            sys.stdout.write(chunk)
            sys.stdout.flush()
    if stream:
        sys.stdout.write("\n")
        sys.stdout.flush()
    return "".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pure PyTorch inference for TinyLLM (no API)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ckpt_best.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json")
    parser.add_argument("--prompt", type=str, default="The king went to the")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        fallback = Path("checkpoints/ckpt_latest.pt")
        if fallback.is_file():
            ckpt = fallback
        else:
            raise FileNotFoundError(
                f"Checkpoint not found at {args.checkpoint} (or {fallback}). Run train.py first."
            )

    out = generate_text(
        ckpt_path=ckpt,
        tokenizer_path=args.tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        stream=not args.no_stream,
        seed=args.seed,
    )
    if args.no_stream:
        print(f"{args.prompt}{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
