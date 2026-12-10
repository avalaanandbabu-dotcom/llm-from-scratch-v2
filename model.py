"""Phase 3: Decoder-only Transformer built from scratch in pure PyTorch.

Random initialization only (no pretrained weights).
Required architectural features and 1-line explanations:
1. RoPE (Rotary Position Embeddings): Encodes relative token positions by rotating Q/K vectors, avoiding learned position table parameters and improving length generalization.
2. RMSNorm: Normalizes activations via root-mean-square scaling without mean subtraction or bias, matching LayerNorm stability with less compute.
3. Pre-Norm: Places normalization before each attention and MLP block so the residual stream stays clean and gradients flow stably.
4. SwiGLU: Replaces standard FFN with a SiLU-gated linear unit (SiLU(xW_gate) * xW_up), improving representation power per parameter.
5. Weight Tying: Shares weights between the input token embedding and output LM head, saving millions of parameters and aligning token geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


ARCHITECTURE_EXPLANATIONS = {
    "RoPE": "Encodes relative token positions by rotating Q/K vectors, avoiding learned position table parameters and improving length generalization.",
    "RMSNorm": "Normalizes activations via root-mean-square scaling without mean subtraction or bias, matching LayerNorm stability with less compute.",
    "Pre-Norm": "Places normalization before each attention and MLP block so the residual stream stays clean and gradients flow stably.",
    "SwiGLU": "Replaces standard FFN with a SiLU-gated linear unit (SiLU(xW_gate) * xW_up), improving representation power per parameter.",
    "Weight Tying": "Shares weights between the input token embedding and output LM head, saving millions of parameters and aligning token geometry.",
}


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 768
    context_length: int = 256
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        dim = self.d_model // self.n_heads
        if dim % 2 != 0:
            raise ValueError(f"head_dim ({dim}) must be even for RoPE")
        return dim


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables of shape (max_seq_len, head_dim // 2) for RoPE."""
    half_dim = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half_dim, dtype=torch.float32, device=device) * 2.0 / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, freqs)  # (max_seq_len, half_dim)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embeddings to x of shape (B, n_heads, T, head_dim)."""
    # Split head_dim into pairs (even/odd halves)
    x1, x2 = x.chunk(2, dim=-1)
    # Broadcast cos/sin from (T, half_dim) -> (1, 1, T, half_dim)
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    rotated = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return rotated


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and optional KV cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            prev_k, prev_v = past_kv
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        present_kv = (k, v)

        drop_p = self.dropout if self.training else 0.0
        # When decoding 1 token with past_kv, all cached keys are strictly in the past (no causal mask needed).
        use_causal = (past_kv is None) and (seq_len > 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=use_causal)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.w_o(out), present_kv


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Pre-Norm residual connections
        attn_out, present_kv = self.attn(self.attn_norm(x), cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ffn_norm(x))
        return x, present_kv


class TinyLLM(nn.Module):
    """Decoder-only Transformer LLM trained from random initialization."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.context_length, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layers) for stable deep init
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, deduplicate_tied: bool = True) -> int:
        if not deduplicate_tied:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = p.data_ptr()
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        bsz, seq_len = input_ids.shape
        start_pos = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        end_pos = start_pos + seq_len
        if end_pos > self.cfg.context_length:
            raise ValueError(
                f"Sequence position {end_pos} exceeds context_length={self.cfg.context_length}"
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = self.emb_drop(self.tok_emb(input_ids))
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(x, cos, sin, past_kv=layer_past)
            if new_kvs is not None:
                new_kvs.append(present_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, new_kvs


def main() -> int:
    cfg = ModelConfig()
    model = TinyLLM(cfg)
    print("=" * 68)
    print("PHASE 3: MODEL ARCHITECTURE SUMMARY (Random Init)")
    print("=" * 68)
    print(f"Params (unique): {model.num_parameters():,} ({model.num_parameters()/1e6:.2f}M)")
    print(f"Weight Tying   : {model.tok_emb.weight is model.lm_head.weight}")
    print("-" * 68)
    for k, v in ARCHITECTURE_EXPLANATIONS.items():
        print(f"  - {k:<12}: {v}")

    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss, _ = model(x, targets=y)
    print("-" * 68)
    print(f"Forward check  : logits={tuple(logits.shape)}, init_loss={loss.item():.4f} (expected ~ln(8000)={math.log(8000):.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
