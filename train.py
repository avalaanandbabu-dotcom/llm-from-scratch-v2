"""Phase 4: Real PyTorch training loop for TinyLLM.

Features:
- AdamW optimizer (weight decay on >=2D matrices only), Cosine LR with linear warmup, Cross-Entropy loss.
- Logs REAL training loss every 10 steps and evaluates validation split periodically.
- Samples initial gibberish before step 1 and shows progress honestly.
- Automatic stall detection: stops after 200 steps if loss has not decreased.
- Pausable within 10 minutes (--max-minutes 10, Ctrl+C safe checkpointing, --resume).
"""

from __future__ import annotations

import argparse
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset import load_token_array
from hardware_check import get_memory_info
from model import ModelConfig, TinyLLM
from tokenizer import decode_tokens, encode_text, load_tokenizer


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine annealing decay."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    decay_ratio = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def sample_batch(
    data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) token sequences from a memmapped token array."""
    max_start = len(data) - context_length - 1
    if max_start <= 0:
        raise ValueError(f"Token split too short ({len(data)}) for context_length={context_length}")
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([data[s : s + context_length] for s in starts]).astype(np.int64)
    y_np = np.stack([data[s + 1 : s + 1 + context_length] for s in starts]).astype(np.int64)
    return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


@torch.no_grad()
def evaluate_loss(
    model: TinyLLM,
    train_data: np.ndarray,
    val_data: np.ndarray,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute real average cross-entropy loss on train and val splits."""
    model.eval()
    eval_rng = np.random.default_rng(12345)
    results: dict[str, float] = {}
    for name, arr in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            xb, yb = sample_batch(arr, batch_size, context_length, device, eval_rng)
            _, loss, _ = model(xb, targets=yb)
            losses.append(float(loss.item()))
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


@torch.no_grad()
def quick_sample(
    model: TinyLLM,
    tokenizer_path: str | Path,
    prompt: str = "The king went to the",
    max_new_tokens: int = 20,
    device: torch.device | None = None,
) -> str:
    """Generate a short completion to inspect real model output (gibberish early on)."""
    if device is None:
        device = next(model.parameters()).device
    tok = load_tokenizer(tokenizer_path)
    ids = encode_text(tok, prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    generated: list[int] = []
    logits, _, kvs = model(x, use_cache=True)
    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :] / 0.8
        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        tok_id = int(next_id.item())
        generated.append(tok_id)
        if len(ids) + len(generated) >= model.cfg.context_length:
            break
        logits, _, kvs = model(next_id, past_kvs=kvs, use_cache=True)

    if was_training:
        model.train()
    return decode_tokens(tok, generated, skip_special_tokens=True)


def build_optimizer(model: TinyLLM, lr: float, weight_decay: float, betas: tuple[float, float]) -> torch.optim.AdamW:
    """Create AdamW optimizer with weight decay applied only to >=2D parameter tensors."""
    decay_params = []
    nodecay_params = []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def save_checkpoint(
    path: Path,
    model: TinyLLM,
    optimizer: torch.optim.AdamW,
    step: int,
    best_val_loss: float,
    cfg: dict,
    train_losses: list[tuple[int, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "train_losses": train_losses,
        },
        path,
    )


def train(
    config_path: str | Path = "config_tiny.yaml",
    resume_path: str | Path | None = None,
    max_steps_override: int | None = None,
    max_minutes_override: float | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    lr_override: float | None = None,
) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    seed = int(cfg["project"].get("seed", 42))
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    hw = cfg["hardware"]
    req_device = hw.get("device", "cpu")
    if req_device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested in config, but torch.cuda.is_available() is False. Falling back to CPU.")
        req_device = "cpu"
    device = torch.device(req_device)
    if device.type == "cpu" and "num_threads" in hw:
        torch.set_num_threads(int(hw["num_threads"]))

    m_cfg_dict = cfg["model"]
    model_cfg = ModelConfig(
        vocab_size=int(m_cfg_dict["vocab_size"]),
        n_layers=int(m_cfg_dict["n_layers"]),
        d_model=int(m_cfg_dict["d_model"]),
        n_heads=int(m_cfg_dict["n_heads"]),
        d_ff=int(m_cfg_dict["d_ff"]),
        context_length=int(m_cfg_dict["context_length"]),
        dropout=float(m_cfg_dict.get("dropout", 0.0)),
        rope_theta=float(m_cfg_dict.get("rope_theta", 10000.0)),
        norm_eps=float(m_cfg_dict.get("norm_eps", 1e-5)),
        tie_weights=bool(m_cfg_dict.get("tie_weights", True)),
    )
    model = TinyLLM(model_cfg).to(device)

    t_cfg = cfg["training"]
    max_lr = float(lr_override if lr_override is not None else t_cfg["learning_rate"])
    min_lr = float(t_cfg["min_lr"])
    warmup_steps = int(t_cfg["warmup_steps"])
    weight_decay = float(t_cfg["weight_decay"])
    betas = (float(t_cfg["betas"][0]), float(t_cfg["betas"][1]))
    grad_clip = float(t_cfg["grad_clip"])
    batch_size = int(batch_size_override if batch_size_override is not None else t_cfg["batch_size"])
    grad_accum = int(grad_accum_override if grad_accum_override is not None else t_cfg["grad_accum_steps"])
    max_steps = int(max_steps_override if max_steps_override is not None else t_cfg["max_steps"])
    log_interval = int(t_cfg.get("log_interval", 10))
    eval_interval = int(t_cfg.get("eval_interval", 100))
    eval_iters = int(t_cfg.get("eval_iters", 20))
    ckpt_dir = Path(t_cfg.get("checkpoint_dir", "checkpoints"))
    ckpt_interval = int(t_cfg.get("checkpoint_interval", 100))
    max_minutes = float(max_minutes_override if max_minutes_override is not None else t_cfg.get("max_session_minutes", 10))
    stall_check_steps = int(t_cfg.get("stall_check_steps", 200))

    optimizer = build_optimizer(model, lr=max_lr, weight_decay=weight_decay, betas=betas)

    data_dir = Path(cfg["dataset"]["data_dir"])
    train_data = load_token_array(data_dir / "train.bin")
    val_data = load_token_array(data_dir / "val.bin")
    tokenizer_path = cfg["tokenizer"]["tokenizer_path"]

    start_step = 0
    best_val_loss = float("inf")
    train_losses: list[tuple[int, float]] = []

    if resume_path is not None:
        ckpt = torch.load(Path(resume_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt["best_val_loss"])
        train_losses = list(ckpt.get("train_losses", []))
        print(f"Resumed from {resume_path} at step={start_step}, best_val_loss={best_val_loss:.4f}")

    stop_requested = False

    def handle_sigint(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[PAUSE] Ctrl+C received; finishing current step and saving checkpoint...")

    prev_handler = signal.signal(signal.SIGINT, handle_sigint)

    print("=" * 68)
    print(f"TRAINING START | device={device} | params={model.num_parameters():,} ({model.num_parameters()/1e6:.2f}M)")
    print(f"batch_size={batch_size} x grad_accum={grad_accum} x ctx={model_cfg.context_length} = {batch_size*grad_accum*model_cfg.context_length:,} tok/step")
    print(f"max_steps={max_steps}, max_session_minutes={max_minutes:.1f}, log_interval={log_interval}")
    print("=" * 68)

    if start_step == 0:
        init_eval = evaluate_loss(model, train_data, val_data, batch_size, model_cfg.context_length, min(10, eval_iters), device)
        init_gen = quick_sample(model, tokenizer_path, "The king went to the", max_new_tokens=20, device=device)
        print(f"[Step 0 / Untrained] train_loss={init_eval['train']:.4f} | val_loss={init_eval['val']:.4f}")
        print(f"[Step 0 / Untrained sample] 'The king went to the' -> {init_gen!r}")

    session_start = time.perf_counter()
    step = start_step
    last_val_loss = best_val_loss
    stalled = False

    try:
        model.train()
        while step < max_steps:
            elapsed_min = (time.perf_counter() - session_start) / 60.0
            if elapsed_min >= max_minutes:
                print(f"\n[TIME CAP] Reached max_session_minutes={max_minutes:.1f}. Pausing cleanly at step {step}.")
                break
            if stop_requested:
                break

            step_t0 = time.perf_counter()
            lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                xb, yb = sample_batch(train_data, batch_size, model_cfg.context_length, device, np_rng)
                _, loss, _ = model(xb, targets=yb)
                scaled_loss = loss / grad_accum
                scaled_loss.backward()
                accum_loss += float(scaled_loss.item())

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite loss detected at step {step}: {accum_loss}")

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step += 1

            train_losses.append((step, accum_loss))
            step_dt = time.perf_counter() - step_t0
            tok_per_s = (batch_size * grad_accum * model_cfg.context_length) / max(step_dt, 1e-6)

            if step % log_interval == 0 or step == start_step + 1:
                ppl = math.exp(min(accum_loss, 20.0))
                mem = get_memory_info()
                print(
                    f"step {step:4d}/{max_steps} | loss={accum_loss:.4f} | ppl={ppl:7.2f} | "
                    f"lr={lr:.2e} | {tok_per_s:6.0f} tok/s | {step_dt:.2f}s/step | "
                    f"sys_free_ram={mem.available_gb:.2f}GB"
                )

            # Stall detection after stall_check_steps (default 200)
            if step == stall_check_steps and len(train_losses) >= 20:
                early_avg = sum(l for _, l in train_losses[:10]) / 10.0
                recent_avg = sum(l for _, l in train_losses[-10:]) / 10.0
                if recent_avg >= early_avg - 0.05:
                    stalled = True
                    print(
                        f"\n[STALL DETECTED at step {step}] early_avg={early_avg:.4f}, "
                        f"recent_avg={recent_avg:.4f}. Stopping to debug!"
                    )
                    break

            if step % eval_interval == 0 or step == max_steps:
                ev = evaluate_loss(model, train_data, val_data, batch_size, model_cfg.context_length, eval_iters, device)
                last_val_loss = ev["val"]
                gen = quick_sample(model, tokenizer_path, "The king went to the", max_new_tokens=20, device=device)
                print(
                    f"  [EVAL step {step}] train_loss={ev['train']:.4f} | val_loss={ev['val']:.4f} | "
                    f"sample: 'The king went to the' -> {gen!r}"
                )
                if ev["val"] < best_val_loss:
                    best_val_loss = ev["val"]
                    save_checkpoint(ckpt_dir / "ckpt_best.pt", model, optimizer, step, best_val_loss, cfg, train_losses)

            if step % ckpt_interval == 0:
                save_checkpoint(ckpt_dir / "ckpt_latest.pt", model, optimizer, step, best_val_loss, cfg, train_losses)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        save_checkpoint(ckpt_dir / "ckpt_latest.pt", model, optimizer, step, best_val_loss, cfg, train_losses)

    total_min = (time.perf_counter() - session_start) / 60.0
    print("=" * 68)
    print(
        f"SESSION END | step={step}/{max_steps} | elapsed={total_min:.2f}m | "
        f"best_val_loss={best_val_loss:.4f} | stalled={stalled}"
    )
    print(f"Latest checkpoint: {ckpt_dir / 'ckpt_latest.pt'}")
    print("=" * 68)
    return {
        "step": step,
        "best_val_loss": best_val_loss,
        "last_val_loss": last_val_loss,
        "last_train_loss": train_losses[-1][1] if train_losses else None,
        "stalled": stalled,
        "elapsed_minutes": total_min,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train TinyLLM from scratch in PyTorch")
    parser.add_argument("--config", type=str, default="config_tiny.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    res = train(
        config_path=args.config,
        resume_path=args.resume,
        max_steps_override=args.max_steps,
        max_minutes_override=args.max_minutes,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        lr_override=args.lr,
    )
    return 1 if res["stalled"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
