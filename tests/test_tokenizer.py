from pathlib import Path

from tokenizer import (
    decode_tokens,
    encode_text,
    load_tokenizer,
    train_tokenizer_from_iterator,
    verify_english_and_telugu,
)


def test_byte_level_bpe_english_and_telugu_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "The king went to the castle and spoke to the guard.",
        "Friends, Romans, countrymen, lend me your ears.",
        "తెలుగు భాష మరియు సాహిత్యం.",
    ] * 15
    tok_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer_from_iterator(corpus, output_path=tok_path, vocab_size=600)
    assert tok_path.is_file()

    loaded = load_tokenizer(tok_path)
    verify_english_and_telugu(loaded)

    text = "The king went to the కోట (fort)!"
    ids = encode_text(loaded, text, add_bos=True, add_eos=True)
    assert ids[0] == loaded.token_to_id("<bos>")
    assert ids[-1] == loaded.token_to_id("<eos>")
    assert decode_tokens(loaded, ids, skip_special_tokens=True) == text
