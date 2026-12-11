# Project Status — Build My Own LLM From Scratch (v2)

**GitHub Repository:** https://github.com/avalaanandbabu-dotcom/llm-from-scratch-v2  
**Workspace:** `c:\Users\avala\Downloads\01`  
**Total Local Disk Used:** `1,678.38 MB` (~`1.64 GB`, cap: `<= 5 GB`)

## Completed Stages (CPU-Only `5.46M` Config)
- **Phase 0 (`hardware_check.py`, `config_tiny.yaml`):** Verified Windows 11, Python `3.12.10`, Intel `i5-12450H` (12 logical cores), `15.70 GB` RAM, and `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`nvidia-smi` detected; `torch-2.6.0+cpu` active since CUDA PyTorch `~2.4 GB` requires user permission over the `500 MB` download limit).
- **Phase 1 (`tokenizer.py`, `tokenizer.json`, `tokenizer_tinystories.json`):** Trained Byte-Level BPE (`vocab=8000`) from scratch; verified lossless English + Telugu Unicode (`U+0C00..U+0C7F`) round-trip.
- **Phase 2 (`dataset.py`, `data/`, `data_tinystories/`):**
  - TinyShakespeare (`1.06 MB`, Public Domain / MIT `karpathy/char-rnn`): `319,621` tokens (`284,551` train / `35,070` val).
  - TinyStories (`50.00 MiB` Range download, `CDLA-Sharing-1.0`): `12,903,846` tokens (`11,611,838` train / `1,292,008` val = `89.99% / 10.01%`).
- **Phase 3 (`model.py`):** `TinyLLM` decoder-only Transformer with RoPE, RMSNorm, Pre-Norm, SwiGLU, Weight Tying, and KV-cache (`5,458,176` params).
- **Phase 4 (`train.py`):**
  - TinyShakespeare (`600` steps across 2 `<10 min` sessions): `val_loss` `8.9955 -> 4.6006`.
  - TinyStories (`562` steps across 2 `<10 min` sessions): `val_loss` `9.0157 -> 2.6450` (still decreasing; resumable from `checkpoints_tinystories/ckpt_latest.pt`).
- **Phase 5 (`generate.py`):** Pure PyTorch streaming inference (`temperature`, `top_k`, `top_p`):
  - `"The king went to the"` -> `"The king went to the pond to see the big fish. The fish was happy that he wanted to find the fish."`
- **Tests (`tests/`):** `10 passed in 10.67s` (`.\.venv\Scripts\python.exe -m pytest -v`).

## Optional Next Steps (Awaiting User Direction)
1. **Continue TinyStories Training:** Resume `checkpoints_tinystories/ckpt_latest.pt` (`step 562 -> 1000`, ~`15 mins` across 2 blocks) to push `val_loss` even closer to `2.0`.
2. **GPU `~35M` Target (`6L / 512d / 8H / 512ctx`):** Approve downloading CUDA PyTorch (`~2.4 GB`, `>500 MB` limit) to run on the RTX 3050 6GB GPU.
