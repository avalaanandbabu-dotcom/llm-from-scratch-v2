# Build My Own LLM From Scratch (v2)

A small, real decoder-only Transformer LLM built and trained from scratch (random initialization only — no pretrained weights, no external APIs) under strict laptop hardware limits (`<= 10 GB` RAM, `<= 5 GB` disk, pausable `< 10 min` training blocks).

## Architecture (`TinyLLM`)
- **RoPE (Rotary Position Embeddings):** Encodes relative token positions by rotating Q/K vectors, avoiding learned position table parameters and improving length generalization.
- **RMSNorm:** Normalizes activations via root-mean-square scaling without mean subtraction or bias, matching LayerNorm stability with less compute.
- **Pre-Norm:** Places normalization before each attention and MLP block so the residual stream stays clean and gradients flow stably.
- **SwiGLU:** Replaces standard FFN with a SiLU-gated linear unit (`SiLU(xW_gate) * xW_up`), improving representation power per parameter.
- **Weight Tying:** Shares weights between the input token embedding and output LM head, saving millions of parameters and aligning token geometry.

## Active CPU-Only Config (`config_tiny.yaml`)
- **Parameters:** `5,458,176` (`5.46M`)
- **Dimensions:** `4` layers, `d_model=256`, `4` heads (`head_dim=64`), `d_ff=768`, `context_length=256`, `vocab_size=8000`
- **Tokenizer:** Byte-Level BPE trained from scratch (`tokenizer.json`) with verified lossless English + Telugu Unicode (`U+0C00..U+0C7F`) round-trip.
- **Dataset:** TinyShakespeare (`1,115,394` bytes / `1.06 MB`, Public Domain / `karpathy/char-rnn` MIT), `319,621` tokens split `89.03%` train (`284,551`) / `10.97%` val (`35,070`).

## Real Observed Training Results (CPU-Only)
- **Step 0 (Untrained):** `train_loss=9.0121`, `val_loss=8.9955`
- **Step 200:** `train_loss=4.5051`, `val_loss=4.8822`
- **Step 400:** `train_loss=4.0941`, `val_loss=4.6678`
- **Step 600 (Final):** `train_loss=3.9099`, `val_loss=4.6006`

Sample streaming generation (`python generate.py --prompt "The king went to the" --max-new-tokens 20 --seed 42`):
```text
The king went to the crown,
As he hath been a woman to be a man,
The king hath been so
```

## Quickstart
```bash
python hardware_check.py
python dataset.py
python train.py --config config_tiny.yaml
python generate.py --prompt "The king went to the" --max-new-tokens 20
python -m pytest -v
```
