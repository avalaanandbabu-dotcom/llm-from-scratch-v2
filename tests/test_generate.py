import torch

from generate import apply_top_k_top_p, sample_next_token, stream_generate
from model import ModelConfig, TinyLLM
from tokenizer import load_tokenizer


def test_top_k_and_top_p_filtering() -> None:
    logits = torch.tensor([[10.0, 5.0, 1.0, 0.1, -5.0]])
    k_filtered = apply_top_k_top_p(logits, top_k=2, top_p=1.0)
    assert torch.isfinite(k_filtered[0, :2]).all()
    assert torch.isinf(k_filtered[0, 2:]).all()

    p_filtered = apply_top_k_top_p(logits, top_k=0, top_p=0.5)
    assert torch.isfinite(p_filtered[0, 0])

    greedy = sample_next_token(logits, temperature=0.0)
    assert int(greedy.item()) == 0


def test_stream_generate_produces_tokens() -> None:
    torch.manual_seed(7)
    tok = load_tokenizer("tokenizer.json")
    cfg = ModelConfig(
        vocab_size=tok.get_vocab_size(),
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_ff=192,
        context_length=64,
    )
    model = TinyLLM(cfg)
    chunks = list(
        stream_generate(
            model,
            tok,
            prompt="The king went to the",
            max_new_tokens=10,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
        )
    )
    assert len("".join(chunks)) > 0
