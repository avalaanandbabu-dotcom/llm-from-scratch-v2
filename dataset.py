"""Phase 2: Dataset preparation and PyTorch DataLoader for TinyShakespeare.

Downloads TinyShakespeare (~1.1 MB) only (no other dataset without explicit
user permission), trains/loads the Byte-Level BPE tokenizer (vocab=8000),
reports license, token count, and creates a strict 90/10 train/val split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import requests

from tokenizer import load_tokenizer, train_tokenizer, verify_english_and_telugu


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINY_SHAKESPEARE_LICENSE = (
    "Public Domain (William Shakespeare's works); "
    "dataset packaging from karpathy/char-rnn (MIT License)"
)
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024  # Strict <500 MB rule


def download_tiny_shakespeare(raw_path: Path) -> Path:
    """Download TinyShakespeare (~1.1 MB) if not already cached locally."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.is_file() and raw_path.stat().st_size > 100_000:
        return raw_path

    resp = requests.get(TINY_SHAKESPEARE_URL, timeout=30)
    resp.raise_for_status()
    content_bytes = resp.content
    if len(content_bytes) > MAX_DOWNLOAD_BYTES:
        raise RuntimeError(f"Download exceeds 500 MB safety cap: {len(content_bytes)} bytes")

    raw_path.write_bytes(content_bytes)
    return raw_path


def prepare_dataset(
    data_dir: str | Path = "data",
    tokenizer_path: str | Path = "tokenizer.json",
    vocab_size: int = 8000,
    train_ratio: float = 0.9,
) -> dict:
    """Download TinyShakespeare, train tokenizer.json, and save 90/10 uint16 token splits."""
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    raw_path = download_tiny_shakespeare(data_root / "tinyshakespeare.txt")

    text = raw_path.read_text(encoding="utf-8")
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))

    # 90/10 split at character boundary (clean newline alignment near 90%)
    split_idx = int(n_chars * train_ratio)
    nl_pos = text.find("\n", split_idx)
    if nl_pos != -1 and nl_pos - split_idx < 500:
        split_idx = nl_pos + 1

    train_text = text[:split_idx]
    val_text = text[split_idx:]

    # Write temporary train_text file to train Byte-Level BPE strictly on train split
    train_txt_path = data_root / "train_raw.txt"
    train_txt_path.write_text(train_text, encoding="utf-8")

    tok_file = Path(tokenizer_path)
    tok = train_tokenizer(
        input_files=[train_txt_path],
        output_path=tok_file,
        vocab_size=vocab_size,
    )
    verify_english_and_telugu(tok)
    train_txt_path.unlink(missing_ok=True)

    train_ids = tok.encode(train_text).ids
    val_ids = tok.encode(val_text).ids
    total_tokens = len(train_ids) + len(val_ids)

    dtype = np.uint16 if tok.get_vocab_size() <= 65535 else np.uint32
    np.array(train_ids, dtype=dtype).tofile(data_root / "train.bin")
    np.array(val_ids, dtype=dtype).tofile(data_root / "val.bin")

    meta = {
        "dataset": "TinyShakespeare",
        "source_url": TINY_SHAKESPEARE_URL,
        "license": TINY_SHAKESPEARE_LICENSE,
        "raw_bytes": n_bytes,
        "raw_chars": n_chars,
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "total_tokens": total_tokens,
        "train_ratio": round(len(train_ids) / total_tokens, 4),
        "val_ratio": round(len(val_ids) / total_tokens, 4),
        "dtype": str(dtype.__name__),
    }
    (data_root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_token_array(bin_path: str | Path, dtype: str = "uint16") -> np.ndarray:
    """Memory-map a tokenized .bin split for low-RAM access."""
    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    return np.memmap(str(bin_path), dtype=np_dtype, mode="r")


class TokenBlockDataset:
    """PyTorch-compatible sequential/strided token block dataset."""

    def __init__(self, bin_path: str | Path, context_length: int, dtype: str = "uint16"):
        import torch  # Lazy import so data prep works even before torch finishes installing

        self._torch = torch
        self.data = load_token_array(bin_path, dtype=dtype)
        self.context_length = context_length
        if len(self.data) <= context_length + 1:
            raise ValueError(
                f"Dataset too small ({len(self.data)} tokens) for context_length={context_length}"
            )

    def __len__(self) -> int:
        return len(self.data) - self.context_length - 1

    def __getitem__(self, idx: int):
        chunk = self.data[idx : idx + self.context_length + 1].astype(np.int64)
        x = self._torch.from_numpy(chunk[:-1])
        y = self._torch.from_numpy(chunk[1:])
        return x, y


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare TinyShakespeare dataset & tokenizer.json")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args()

    meta = prepare_dataset(
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer,
        vocab_size=args.vocab_size,
    )
    print("=" * 68)
    print("DATASET PREPARED: TinyShakespeare")
    print("=" * 68)
    print(f"License      : {meta['license']}")
    print(f"Raw Size     : {meta['raw_bytes']:,} bytes ({meta['raw_bytes'] / (1024*1024):.2f} MB)")
    print(f"Vocab Size   : {meta['vocab_size']:,} (Byte-Level BPE, saved to {args.tokenizer})")
    print(f"Total Tokens : {meta['total_tokens']:,}")
    print(f"Train Split  : {meta['train_tokens']:,} tokens ({meta['train_ratio']*100:.2f}%)")
    print(f"Val Split    : {meta['val_tokens']:,} tokens ({meta['val_ratio']*100:.2f}%)")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
