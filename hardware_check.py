"""Phase 0: Hardware capability check and realistic LLM sizing estimator.

Inspects CPU, RAM, disk, and GPU/CUDA availability without assuming a GPU
or requiring PyTorch to be pre-installed. Reports safe model sizes within
the project's strict hardware caps (<=10 GB RAM, <=5 GB disk).
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass


PROJECT_MAX_RAM_GB = 10.0
PROJECT_MAX_DISK_GB = 5.0


@dataclass
class MemoryInfo:
    total_gb: float
    available_gb: float
    used_percent: int


@dataclass
class GPUInfo:
    detected_by_driver: bool
    name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    driver_version: str | None = None
    torch_installed: bool = False
    torch_version: str | None = None
    torch_cuda_available: bool = False
    torch_cuda_version: str | None = None


def get_memory_info() -> MemoryInfo:
    """Read physical RAM stats via Windows API (no external dependencies)."""
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            gib = 1024 ** 3
            return MemoryInfo(
                total_gb=stat.ullTotalPhys / gib,
                available_gb=stat.ullAvailPhys / gib,
                used_percent=int(stat.dwMemoryLoad),
            )

    # Fallback if psutil is installed on non-Windows
    if importlib.util.find_spec("psutil") is not None:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        gib = 1024 ** 3
        return MemoryInfo(
            total_gb=vm.total / gib,
            available_gb=vm.available / gib,
            used_percent=int(vm.percent),
        )

    return MemoryInfo(total_gb=0.0, available_gb=0.0, used_percent=0)


def get_cpu_name() -> str:
    """Return human-readable CPU name on Windows or generic processor string."""
    if platform.system() == "Windows":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            name = res.stdout.strip()
            if name:
                return name
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def get_gpu_info() -> GPUInfo:
    """Probe physical NVIDIA GPU via nvidia-smi and PyTorch CUDA status."""
    info = GPUInfo(detected_by_driver=False)

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            res = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                first_line = res.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    info.detected_by_driver = True
                    info.name = parts[0]
                    info.vram_total_mb = int(float(parts[1]))
                    info.vram_free_mb = int(float(parts[2]))
                    info.driver_version = parts[3]
        except Exception:
            pass

    if importlib.util.find_spec("torch") is not None:
        import torch  # type: ignore

        info.torch_installed = True
        info.torch_version = torch.__version__
        info.torch_cuda_available = bool(torch.cuda.is_available())
        info.torch_cuda_version = getattr(torch.version, "cuda", None)
        if info.torch_cuda_available and not info.name:
            info.name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info.vram_total_mb = int(props.total_memory / (1024 ** 2))

    return info


def estimate_transformer_params(
    vocab_size: int,
    n_layers: int,
    d_model: int,
    d_ff: int,
    tie_weights: bool = True,
) -> int:
    """Exact parameter count for RoPE + RMSNorm + Pre-Norm + SwiGLU decoder."""
    embed_params = vocab_size * d_model
    lm_head_params = 0 if tie_weights else vocab_size * d_model
    # Attention: W_q, W_k, W_v, W_o (no bias)
    attn_per_layer = 4 * d_model * d_model
    # SwiGLU MLP: W_gate, W_up, W_down (no bias)
    mlp_per_layer = 3 * d_model * d_ff
    # 2 RMSNorm layers per block (attn norm + ffn norm)
    norm_per_layer = 2 * d_model
    final_norm = d_model
    return (
        embed_params
        + lm_head_params
        + n_layers * (attn_per_layer + mlp_per_layer + norm_per_layer)
        + final_norm
    )


def estimate_training_memory_gb(
    num_params: int,
    batch_size: int,
    seq_len: int,
    n_layers: int,
    d_model: int,
    n_heads: int,
    vocab_size: int,
    mixed_precision: bool = False,
) -> float:
    """Rough but realistic training RAM/VRAM estimate (weights + grads + AdamW + activations)."""
    # AdamW keeps fp32 master weights (4B), grads (4B or 2B), m (4B), v (4B) = ~16 B/param fp32, ~18 B/param amp
    bytes_per_param = 18 if mixed_precision else 16
    model_state_bytes = num_params * bytes_per_param

    # Activations per layer (attention scores + QKV + MLP intermediates + norms)
    act_dtype_bytes = 2 if mixed_precision else 4
    attn_scores = batch_size * n_heads * seq_len * seq_len
    hidden_acts = batch_size * seq_len * d_model * 10
    logits_bytes = batch_size * seq_len * vocab_size * 4  # cross-entropy logits in fp32
    activation_bytes = n_layers * (attn_scores + hidden_acts) * act_dtype_bytes + logits_bytes

    # Add 25% allocator/framework overhead
    total_bytes = (model_state_bytes + activation_bytes) * 1.25
    return total_bytes / (1024 ** 3)


def check_dependencies() -> dict[str, bool]:
    """Check presence of key Python packages without importing heavy modules unnecessarily."""
    pkgs = ["torch", "yaml", "tokenizers", "pytest", "numpy", "tqdm", "requests"]
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in pkgs}


def main() -> int:
    print("=" * 68)
    print("PHASE 0: HARDWARE & ENVIRONMENT CHECK")
    print("=" * 68)

    # 1. OS & Python
    print(f"OS             : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python         : {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10):
        print("  [WARN] Python 3.10+ recommended (target: Python 3.12).")

    # 2. CPU
    cpu_name = get_cpu_name()
    logical_cores = os.cpu_count() or 1
    print(f"CPU            : {cpu_name}")
    print(f"Logical Cores  : {logical_cores}")

    # 3. RAM
    mem = get_memory_info()
    print(
        f"System RAM     : {mem.total_gb:.2f} GB total | "
        f"{mem.available_gb:.2f} GB available ({mem.used_percent}% used)"
    )
    if mem.available_gb < 4.0:
        print("  [WARN] Less than 4 GB RAM currently free. Close heavy apps before training.")
    print(f"Project Cap    : <= {PROJECT_MAX_RAM_GB:.1f} GB RAM (strict limit)")

    # 4. Disk
    disk = shutil.disk_usage(os.getcwd())
    gib = 1024 ** 3
    disk_total_gb = disk.total / gib
    disk_free_gb = disk.free / gib
    print(f"Disk (cwd)     : {disk_free_gb:.2f} GB free / {disk_total_gb:.2f} GB total")
    print(f"Project Cap    : <= {PROJECT_MAX_DISK_GB:.1f} GB disk (strict limit)")

    # 5. GPU / CUDA
    gpu = get_gpu_info()
    print("-" * 68)
    print("GPU / CUDA STATUS (no assumptions made)")
    if gpu.detected_by_driver:
        print(
            f"Physical GPU   : {gpu.name} | VRAM: {gpu.vram_total_mb} MiB total, "
            f"{gpu.vram_free_mb} MiB free | Driver: {gpu.driver_version}"
        )
    else:
        print("Physical GPU   : No NVIDIA GPU detected via nvidia-smi")

    if gpu.torch_installed:
        print(
            f"PyTorch        : {gpu.torch_version} | CUDA available: {gpu.torch_cuda_available} "
            f"(torch CUDA: {gpu.torch_cuda_version})"
        )
    else:
        print("PyTorch        : NOT INSTALLED (torch.cuda.is_available() -> False)")

    # 6. Packages
    deps = check_dependencies()
    print("-" * 68)
    print("PYTHON PACKAGES")
    for name, installed in deps.items():
        status = "installed" if installed else "missing"
        print(f"  - {name:<12}: {status}")

    # 7. Realistic Model Sizing
    print("-" * 68)
    print("REALISTIC MODEL SIZING FOR THIS LAPTOP")

    tiny_cpu_params = estimate_transformer_params(
        vocab_size=8000, n_layers=4, d_model=256, d_ff=768, tie_weights=True
    )
    tiny_cpu_mem = estimate_training_memory_gb(
        num_params=tiny_cpu_params,
        batch_size=8,
        seq_len=256,
        n_layers=4,
        d_model=256,
        n_heads=4,
        vocab_size=8000,
        mixed_precision=False,
    )

    target_35m_params = estimate_transformer_params(
        vocab_size=8000, n_layers=6, d_model=512, d_ff=2560, tie_weights=True
    )
    target_35m_fp32_mem = estimate_training_memory_gb(
        num_params=target_35m_params,
        batch_size=8,
        seq_len=512,
        n_layers=6,
        d_model=512,
        n_heads=8,
        vocab_size=8000,
        mixed_precision=False,
    )
    target_35m_amp_mem = estimate_training_memory_gb(
        num_params=target_35m_params,
        batch_size=8,
        seq_len=512,
        n_layers=6,
        d_model=512,
        n_heads=8,
        vocab_size=8000,
        mixed_precision=True,
    )

    print(
        f"1) CPU-Only Tiny Config (recommended when CUDA is unavailable):\n"
        f"   4 layers, d_model=256, 4 heads, d_ff=768, ctx=256, vocab=8000\n"
        f"   Params: {tiny_cpu_params / 1e6:.2f}M | Est. Training RAM (bs=8): {tiny_cpu_mem:.2f} GB"
    )
    print(
        f"2) Target 35M Config (6 layers, d_model=512, 8 heads, d_ff=2560, ctx=512, vocab=8000):\n"
        f"   Params: {target_35m_params / 1e6:.2f}M | Est. FP32 Mem (bs=8): {target_35m_fp32_mem:.2f} GB | "
        f"Est. AMP Mem (bs=8): {target_35m_amp_mem:.2f} GB"
    )

    print("-" * 68)
    if gpu.torch_cuda_available:
        active_mode = "CUDA_GPU"
        print(f"RECOMMENDED ACTIVE MODE: CUDA GPU ({gpu.name}) -> 34M target config fits in {gpu.vram_total_mb} MiB VRAM.")
    elif gpu.detected_by_driver:
        active_mode = "CPU_ONLY (CUDA GPU present in hardware, but CUDA PyTorch not installed)"
        print(
            "RECOMMENDED ACTIVE MODE: CPU_ONLY right now (no active CUDA in PyTorch).\n"
            f"NOTE: Hardware DOES have an {gpu.name} ({gpu.vram_total_mb} MiB VRAM).\n"
            "  - CPU-only PyTorch wheel is ~200 MB (<500 MB limit) -> use config_tiny.yaml (~5.46M params).\n"
            "  - CUDA PyTorch wheel is ~2.4 GB (>500 MB limit, requires your permission) -> unlocks 34M target config."
        )
    else:
        active_mode = "CPU_ONLY"
        print("RECOMMENDED ACTIVE MODE: CPU_ONLY -> use config_tiny.yaml (~5.46M params).")

    print(f"Status: {active_mode}")
    print("=" * 68)

    # Hard safety sanity check against project limits
    assert tiny_cpu_mem < PROJECT_MAX_RAM_GB, "Tiny config exceeds 10 GB RAM cap!"
    assert disk_free_gb >= PROJECT_MAX_DISK_GB, "Not enough free disk space for 5 GB project cap!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
