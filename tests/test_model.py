import math
import torch

from model import ModelConfig, TinyLLM


def test_model_param_count_and_weight_tying() -> None:
    cfg = ModelConfig(
        vocab_size=8000,
        n_layers=4,
        d_model=256,
        n_heads=4,
        d_ff=768,
        context_length=256,
        tie_weights=True,
    )
    model = TinyLLM(cfg)
    assert model.tok_emb.weight is model.lm_head.weight
    assert model.num_parameters() == 5_458_176


def test_causal_mask_and_kv_cache_equivalence() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=128, n_layers=2, d_model=64, n_heads=4, d_ff=192, context_length=32)
    model = TinyLLM(cfg)
    model.eval()

    x = torch.randint(0, 128, (1, 10))
    # Verify causal property: modifying future token 9 must not change logits at positions 0..8
    x_mod = x.clone()
    x_mod[0, 9] = (x_mod[0, 9] + 1) % 128

    with torch.no_grad():
        logits_a, _, _ = model(x)
        logits_b, _, _ = model(x_mod)
        assert torch.allclose(logits_a[:, :9, :], logits_b[:, :9, :], atol=1e-5)

        # Verify KV cache produces identical logits step-by-step
        logits_prefill, _, kvs = model(x[:, :7], use_cache=True)
        step_logits = [logits_prefill]
        for t in range(7, 10):
            lt, _, kvs = model(x[:, t : t + 1], past_kvs=kvs, use_cache=True)
            step_logits.append(lt)
        logits_cached = torch.cat(step_logits, dim=1)
        assert torch.allclose(logits_a, logits_cached, atol=1e-5)


def test_initial_loss_and_backward_gradients() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(vocab_size=8000, n_layers=2, d_model=128, n_heads=4, d_ff=384, context_length=64)
    model = TinyLLM(cfg)
    x = torch.randint(0, 8000, (2, 16))
    y = torch.randint(0, 8000, (2, 16))
    _, loss, _ = model(x, targets=y)
    assert loss is not None
    # Random init cross-entropy should be close to ln(vocab_size) ~= 8.99
    assert abs(loss.item() - math.log(8000)) < 0.5
    loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all()
