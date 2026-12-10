"""Phase 1: Byte-Level BPE Tokenizer trained from scratch.

Supports English and Telugu (Unicode U+0C00..U+0C7F) losslessly by decomposing
all UTF-8 strings into the 256-byte ByteLevel alphabet before BPE merging.
Saves and loads standard HuggingFace `tokenizer.json` format.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


DEFAULT_SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def build_empty_byte_level_bpe() -> Tokenizer:
    """Create an untrained Byte-Level BPE tokenizer with byte-level pre-tokenization and decoding."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_tokenizer(
    input_files: Iterable[str | Path],
    output_path: str | Path = "tokenizer.json",
    vocab_size: int = 8000,
    min_frequency: int = 2,
    special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer from scratch on local text files and save as tokenizer.json."""
    files = [str(Path(f)) for f in input_files]
    if not files:
        raise ValueError("At least one input file is required to train the tokenizer.")
    for f in files:
        if not Path(f).is_file():
            raise FileNotFoundError(f"Training text file not found: {f}")

    if special_tokens is None:
        special_tokens = list(DEFAULT_SPECIAL_TOKENS)

    tokenizer = build_empty_byte_level_bpe()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train(files=files, trainer=trainer)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    return tokenizer


def train_tokenizer_from_iterator(
    texts: Iterable[str],
    output_path: str | Path = "tokenizer.json",
    vocab_size: int = 8000,
    min_frequency: int = 2,
    special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer from an in-memory text iterator."""
    if special_tokens is None:
        special_tokens = list(DEFAULT_SPECIAL_TOKENS)

    tokenizer = build_empty_byte_level_bpe()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    return tokenizer


def load_tokenizer(path: str | Path = "tokenizer.json") -> Tokenizer:
    """Load a trained tokenizer.json file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {p}")
    return Tokenizer.from_file(str(p))


def encode_text(tokenizer: Tokenizer, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    """Encode string into token IDs, optionally wrapping with <bos> and <eos>."""
    ids = tokenizer.encode(text).ids
    if add_bos:
        bos_id = tokenizer.token_to_id("<bos>")
        if bos_id is not None:
            ids = [bos_id] + ids
    if add_eos:
        eos_id = tokenizer.token_to_id("<eos>")
        if eos_id is not None:
            ids = ids + [eos_id]
    return ids


def decode_tokens(tokenizer: Tokenizer, ids: list[int], skip_special_tokens: bool = True) -> str:
    """Decode token IDs back into a Unicode string."""
    return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def verify_english_and_telugu(tokenizer: Tokenizer) -> None:
    """Verify lossless round-trip encoding/decoding for English and Telugu Unicode."""
    samples = [
        "The king went to the castle at dawn.",
        "తెలుగు భాష చాలా అందమైనది. రాజు కోటకు వెళ్ళాడు.",
        "Mixed English + Telugu: Hello ప్రపంచం! 12345.",
    ]
    unk_id = tokenizer.token_to_id("<unk>")
    for sample in samples:
        enc = tokenizer.encode(sample)
        if unk_id is not None and unk_id in enc.ids:
            raise AssertionError(f"Unexpected <unk> token in Byte-Level BPE for: {sample!r}")
        decoded = tokenizer.decode(enc.ids, skip_special_tokens=True)
        if decoded != sample:
            raise AssertionError(f"Round-trip mismatch: {sample!r} != {decoded!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or test Byte-Level BPE tokenizer.")
    parser.add_argument("--input", type=str, nargs="*", help="Input text files for training.")
    parser.add_argument("--output", type=str, default="tokenizer.json", help="Output tokenizer.json path.")
    parser.add_argument("--vocab-size", type=int, default=8000, help="Target vocabulary size.")
    parser.add_argument("--self-test", action="store_true", help="Run quick in-memory self-test.")
    args = parser.parse_args()

    if args.self_test or not args.input:
        # Quick self-test using temporary in-memory English + Telugu lines (does not overwrite tokenizer.json)
        sample_corpus = [
            "The king went to the palace and spoke to the guard.",
            "To be, or not to be, that is the question.",
            "తెలుగు ఒక ద్రావిడ భాష. రాజు రాజ్యాన్ని పాలించాడు.",
        ] * 20
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_tok_path = Path(tmpdir) / "test_tokenizer.json"
            tok = train_tokenizer_from_iterator(sample_corpus, output_path=tmp_tok_path, vocab_size=512)
            loaded = load_tokenizer(tmp_tok_path)
            verify_english_and_telugu(loaded)
            print(
                f"Self-test PASSED: vocab_size={loaded.get_vocab_size()}, "
                "English + Telugu lossless round-trip verified."
            )
        return 0

    tok = train_tokenizer(args.input, output_path=args.output, vocab_size=args.vocab_size)
    verify_english_and_telugu(tok)
    print(
        f"Trained tokenizer saved to {args.output} | "
        f"vocab_size={tok.get_vocab_size()} | English + Telugu round-trip verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
