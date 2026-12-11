import json
from pathlib import Path
import pytest

from dataset import load_token_array, prepare_dataset
from tokenizer import load_tokenizer, verify_english_and_telugu


def test_unauthorized_dataset_rejected() -> None:
    with pytest.raises(ValueError, match="Unauthorized dataset"):
        prepare_dataset(dataset_name="openwebtext")


def test_prepared_tinyshakespeare_artifacts() -> None:
    data_dir = Path("data")
    assert (data_dir / "tinyshakespeare.txt").is_file()
    assert (data_dir / "train.bin").is_file()
    assert (data_dir / "val.bin").is_file()
    assert (data_dir / "meta.json").is_file()
    assert Path("tokenizer.json").is_file()

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] == 8000
    assert abs(meta["train_ratio"] - 0.9) < 0.02
    assert abs(meta["val_ratio"] - 0.1) < 0.02

    train_arr = load_token_array(data_dir / "train.bin", dtype=meta["dtype"])
    val_arr = load_token_array(data_dir / "val.bin", dtype=meta["dtype"])
    assert len(train_arr) == meta["train_tokens"]
    assert len(val_arr) == meta["val_tokens"]
    assert int(train_arr.max()) < meta["vocab_size"]
    assert int(val_arr.max()) < meta["vocab_size"]

    tok = load_tokenizer("tokenizer.json")
    assert tok.get_vocab_size() == 8000
    verify_english_and_telugu(tok)
