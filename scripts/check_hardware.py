"""Hardware and PyTorch accelerator diagnostic script."""

from __future__ import annotations

import platform
import sys

import psutil
import torch

from src.utils import get_device


def main() -> None:
    print("[INFO] Hardware Diagnostic")
    print(f"  OS             : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python         : {sys.version.split()[0]}")
    print(
        f"  CPU Cores      : {psutil.cpu_count(logical=False)} physical / "
        f"{psutil.cpu_count(logical=True)} logical"
    )
    mem = psutil.virtual_memory()
    print(f"  System RAM     : {mem.total / (1024**3):.1f} GB ({mem.available / (1024**3):.1f} GB available)")
    print(f"  PyTorch        : {torch.__version__}")

    device = get_device()
    print(f"  Active Device  : {device}")

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"  CUDA Version   : {torch.version.cuda}")
        print(f"  GPU Name       : {props.name}")
        print(f"  VRAM           : {props.total_memory / (1024**3):.2f} GB")
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        _ = torch.matmul(x, x)
        torch.cuda.synchronize()
        print("[OK] CUDA FP16 matrix multiplication verified.")
    elif device.type == "mps":
        x = torch.randn(512, 512, device="mps")
        _ = torch.matmul(x, x)
        print("[OK] Apple MPS acceleration verified.")
    else:
        print("[WARN] No GPU accelerator detected; execution will fall back to CPU.")


if __name__ == "__main__":
    main()
